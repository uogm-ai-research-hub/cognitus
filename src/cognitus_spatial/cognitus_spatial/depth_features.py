"""Depth features of a detection box for the depth-aware box pipeline (the depth-aware method, srm-v2,
papers/02-depth-aware-spatial-relations, where the pipeline was called "V4", not the product's srm-v4).

Each detection is converted into a fixed-size feature vector consisting of
the percentile triple ``(d_p10, d_p50, d_p90)``, the dispersion ``sigma``,
the valid-depth ratio ``rho``, the back-projected 3D centroid ``p_3d``, and
the depth-quality flag ``q`` ∈ {KNOWN, NOISY, UNKNOWN}.  No point cloud is
materialised: the method summarises depth, it does not reconstruct it.

The implementation follows the method section of the paper:

* the in-box pixels with usable depth, ``Omega_i`` (inside the valid depth range ``[d_min, d_max]``);
* their share of the box, the coverage ``rho_i``;
* Eq. (2): the three percentiles ``d_p10, d_p50, d_p90`` and the half inter-decile dispersion
  ``sigma_i``;
* Eq. (3): the back-projection of ``(x_c, y_c, d_p50)``;
* Eq. (4): the reliability state ``q_i``, including the minimum-pixel guard ``|Omega_i| < 10``.

All floats are plain Python ``float`` (not NumPy scalars) so the
:class:`DepthFeatures` dataclass is trivially picklable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple

import numpy as np

from .back_projection import back_project_centroid, make_intrinsics
from .config import SpatialConfig


class QualityFlag(str, Enum):
    """Reliability state :math:`q_i` (Eq. (4))."""
    KNOWN = "KNOWN"
    NOISY = "NOISY"
    UNKNOWN = "UNKNOWN"


# Minimum number of valid depth samples required for stable decile
# estimation (Eq. (4)).
_MIN_VALID_PIXELS = 10


@dataclass
class DepthFeatures:
    """Per-detection depth feature vector.

    Attributes
    ----------
    d_p10, d_p50, d_p90
        Depth percentiles in metres (``NaN`` when ``q == UNKNOWN``).
    sigma
        Half inter-decile dispersion ``(p90 - p10) / 2`` in metres (``NaN`` when ``q == UNKNOWN``): a spread of
        depths, not a standard deviation (for a normal spread it is about 1.28 sigma).
    rho
        Valid-depth ratio in ``[0, 1]``.  Always defined.  Box engines: valid pixels over the box area.  srm-v3:
        object points over the mask's grid points; the points leave out the mask's 2-px trimmed rim, so even a
        complete reading stays below 1.
    p_3d
        Back-projected 3D centroid as a length-3 ``np.ndarray``
        (``[NaN, NaN, NaN]`` when ``q == UNKNOWN``).
    q
        Depth-quality flag.
    n_valid
        Number of valid depth samples that contributed to the percentiles.
    """

    d_p10: float
    d_p50: float
    d_p90: float
    sigma: float
    rho: float
    p_3d: np.ndarray
    q: QualityFlag
    n_valid: int = 0

    # Pickling is straightforward (np.ndarray pickles fine); we keep a
    # __reduce__-free implementation so the standard dataclass machinery
    # handles serialisation.

    def to_dict(self) -> dict:
        """JSON-friendly representation (NaNs as ``None``)."""
        def _f(x: float) -> Optional[float]:
            if x is None:
                return None
            try:
                return None if math.isnan(float(x)) else float(x)
            except (TypeError, ValueError):
                return None
        return {
            "d_p10": _f(self.d_p10),
            "d_p50": _f(self.d_p50),
            "d_p90": _f(self.d_p90),
            "sigma": _f(self.sigma),
            "rho": _f(self.rho),
            "p_3d": [_f(v) for v in self.p_3d.tolist()],
            "q": self.q.value,
            "n_valid": int(self.n_valid),
        }


def _crop_bbox(
    depth_map: np.ndarray,
    bbox: Tuple[int, int, int, int],
) -> Tuple[np.ndarray, Tuple[float, float], int]:
    """Crop the depth map to the bbox interior.

    Returns the cropped depth array, the (centre_x, centre_y) image
    coordinates of the bbox centre (used for back-projection), and the area
    of the cropped bbox in pixels.
    """
    H, W = depth_map.shape[:2]
    x_min, y_min, x_max, y_max = bbox
    # Snap to integer pixel boundaries while clamping to the image.
    x_min_i = int(max(0, math.floor(x_min)))
    y_min_i = int(max(0, math.floor(y_min)))
    x_max_i = int(min(W, math.ceil(x_max)))
    y_max_i = int(min(H, math.ceil(y_max)))
    if x_max_i <= x_min_i or y_max_i <= y_min_i:
        # Degenerate bbox: return an empty patch.
        return depth_map[0:0, 0:0], (0.5 * (x_min + x_max), 0.5 * (y_min + y_max)), 0

    patch = depth_map[y_min_i:y_max_i, x_min_i:x_max_i]
    bbox_area = max(0, (x_max_i - x_min_i) * (y_max_i - y_min_i))
    centroid_xy = (0.5 * (x_min + x_max), 0.5 * (y_min + y_max))
    return patch, centroid_xy, bbox_area


class DepthFeatureExtractor:
    """Per-frame depth-feature extractor.

    Holds a :class:`SpatialConfig` and an intrinsics matrix.  When the
    config does not pin specific intrinsics, they are recomputed lazily
    from the depth map's spatial dimensions.
    """

    def __init__(self, config: SpatialConfig):
        self.config = config
        self._cached_K: Optional[np.ndarray] = None
        self._cached_K_shape: Optional[Tuple[int, int]] = None

    # -- intrinsics handling ------------------------------------------------

    def get_intrinsics(self, depth_shape: Tuple[int, int]) -> np.ndarray:
        """Return a ``(3, 3)`` intrinsics matrix for a depth map of shape ``depth_shape``.

        Uses ``self.config.intrinsics`` if set; otherwise synthesises a
        square-pixel pinhole intrinsics matrix from ``self.config.hfov_deg``
        and the depth map dimensions.  The result is cached against the
        depth shape so that the second call on the same image avoids
        re-allocation.
        """
        H, W = depth_shape[:2]
        if self.config.intrinsics is not None:
            fx, fy, cx, cy = self.config.intrinsics
            K = np.array(
                [[fx, 0.0, cx],
                 [0.0, fy, cy],
                 [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            return K
        if self._cached_K is not None and self._cached_K_shape == (H, W):
            return self._cached_K
        K = make_intrinsics(W, H, hfov_deg=self.config.hfov_deg)
        self._cached_K = K
        self._cached_K_shape = (H, W)
        return K

    # -- public extraction API ---------------------------------------------

    def extract(
        self,
        depth_map: np.ndarray,
        bbox: Tuple[float, float, float, float],
    ) -> DepthFeatures:
        """Compute :class:`DepthFeatures` for a single bbox.

        Parameters
        ----------
        depth_map
            ``(H, W)`` depth map in metres.  May contain ``NaN`` for sensor
            holes; values outside ``[d_min, d_max]`` are filtered out.
        bbox
            ``(x_min, y_min, x_max, y_max)`` in pixels (floats accepted).

        Returns
        -------
        DepthFeatures
            All scalar fields are NaN when the bbox is degenerate or when
            the quality flag is ``UNKNOWN`` (insufficient valid pixels).
        """
        if depth_map.ndim != 2:
            raise ValueError(
                f"depth_map must be a 2D array, got shape {depth_map.shape}."
            )
        cfg = self.config
        if cfg.depth_disabled:
            # The two-dimensional configuration: report every object as
            # carrying no usable depth.  This is the same state the quality
            # policy already defines for an object the sensor could not
            # measure, so no predicate needs a special case for it.
            return DepthFeatures(
                d_p10=float("nan"), d_p50=float("nan"), d_p90=float("nan"),
                sigma=float("nan"), rho=0.0,
                p_3d=np.array([float("nan")] * 3, dtype=np.float64),
                q=QualityFlag.UNKNOWN, n_valid=0,
            )
        K = self.get_intrinsics(depth_map.shape)
        patch, _, bbox_area = _crop_bbox(depth_map, bbox)
        if bbox_area <= 0:
            return DepthFeatures(
                d_p10=float("nan"),
                d_p50=float("nan"),
                d_p90=float("nan"),
                sigma=float("nan"),
                rho=0.0,
                p_3d=np.array([float("nan")] * 3, dtype=np.float64),
                q=QualityFlag.UNKNOWN,
                n_valid=0,
            )

        flat = patch.astype(np.float64, copy=False).ravel()
        finite_mask = np.isfinite(flat)
        in_range_mask = finite_mask & (flat >= cfg.d_min) & (flat <= cfg.d_max)
        valid = flat[in_range_mask]
        n_valid = int(valid.size)
        rho = n_valid / float(bbox_area)

        # Quality-flag short-circuit for UNKNOWN: too few samples.
        if rho < cfg.rho_min or n_valid < _MIN_VALID_PIXELS:
            return DepthFeatures(
                d_p10=float("nan"),
                d_p50=float("nan"),
                d_p90=float("nan"),
                sigma=float("nan"),
                rho=float(rho),
                p_3d=np.array([float("nan")] * 3, dtype=np.float64),
                q=QualityFlag.UNKNOWN,
                n_valid=n_valid,
            )

        # Eq. (2): three percentiles.
        p10, p50, p90 = (float(x) for x in np.percentile(valid, [10.0, 50.0, 90.0]))

        # Eq. (2): half inter-decile dispersion.
        sigma = 0.5 * (p90 - p10)

        # Eq. (3): back-projection of the bbox centroid at p50.
        p_3d = back_project_centroid(bbox, p50, K)

        # Eq. (4): reliability state.
        if sigma > cfg.sigma_max:
            q = QualityFlag.NOISY
        else:
            q = QualityFlag.KNOWN

        return DepthFeatures(
            d_p10=p10,
            d_p50=p50,
            d_p90=p90,
            sigma=float(sigma),
            rho=float(rho),
            p_3d=p_3d,
            q=q,
            n_valid=n_valid,
        )

    def extract_batch(
        self,
        depth_map: np.ndarray,
        bboxes: List[Tuple[float, float, float, float]],
    ) -> List[DepthFeatures]:
        """Vectorised-ish batch wrapper.

        The current implementation iterates per-bbox in Python: the
        method's per-bbox cost is dominated by ``np.percentile`` on a flat
        slice, so the per-bbox loop is already calling into NumPy's C
        path.  A future optimisation may merge the cropping step into a
        single vectorised pass.
        """
        return [self.extract(depth_map, bbox) for bbox in bboxes]
