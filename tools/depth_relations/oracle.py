"""Per-relation oracle ground truth.

The oracle replays the method's predicate logic
(:func:`cognitus_spatial.relations.compute_relations`) on *ground-truth*
geometry rather than detected geometry.  It is the source of the
per-relation ground truth on SUN RGB-D and NYU Depth v2.

Geometry sources
----------------
* **SUN RGB-D**: each ground-truth object carries a 3D box.  The oracle
  takes the box's extent along the camera's viewing axis (the minimum and
  maximum z of its eight corners, clamped to the trusted depth range) as a
  uniform depth interval and reads the 10th and 90th percentiles of that
  interval, with the box centroid's depth as the median.
* **NYU Depth v2**: the oracle reads the percentile triple directly from
  the masked depth pixels, the same computation the depth feature
  extractor runs, with the ground-truth instance mask defining the
  object's pixels exactly instead of the box interior.

Both branches produce :class:`DepthFeatures` per object, which feed back
into :func:`compute_relations`, so the oracle output has the same shape as
the predicted output.

Behaviour under low-quality ground truth
----------------------------------------
The depth quality policy applies on the ground-truth side too: when the
mask covers fewer than ``rho_min * area`` valid-depth pixels, the oracle
marks the object ``UNKNOWN`` and only the image-plane predicates fire on
it.  This keeps the oracle honest about predicates that *cannot* be
inferred from the ground-truth geometry (for example ``in_front_of`` on a
fully occluded object).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Iterable, List, Optional, Tuple

import numpy as np

from cognitus_spatial.back_projection import back_project, make_intrinsics
from cognitus_spatial.config import SpatialConfig
from cognitus_spatial.depth_features import DepthFeatures, QualityFlag, _MIN_VALID_PIXELS
from cognitus_spatial.relations import RelationEdge, compute_relations
from variants import extract


# The samples the oracle understands: any object with the duck-typed
# attributes ``gt_objects``, ``depth``, ``instance_mask`` and
# ``intrinsics``, so the oracle does not depend on the dataset loaders.
SampleLike = object


@dataclass
class _ObjectSummary:
    """The box and the DepthFeatures of one ground-truth object."""

    bbox_2d: Tuple[float, float, float, float]
    features: DepthFeatures


class RelationOracle:
    """Compute oracle relations from per-sample ground-truth geometry.

    Parameters
    ----------
    config
        The configuration carrying the metric thresholds.  The predicted
        side uses the same configuration, so the oracle applies identical
        decision boundaries.
    """

    def __init__(self, config: SpatialConfig):
        self.config = config

    # -- per-sample API ----------------------------------------------------

    def oracle_for_sample(
        self,
        sample: SampleLike,
    ) -> List[RelationEdge]:
        """Compute the typed relations among the ground-truth objects of ``sample``."""
        objects = self._collect_objects(sample)
        if not objects:
            return []
        bboxes = [obj.bbox_2d for obj in objects]
        features = [obj.features for obj in objects]
        return compute_relations(features, bboxes, self.config)

    def oracle_for_batch(
        self, samples: Iterable[SampleLike],
    ) -> dict:
        """Compute oracle relations for a batch, keyed by ``image_id``."""
        out = {}
        for sample in samples:
            image_id = getattr(sample, "image_id", None) or getattr(sample, "id", None)
            if image_id is None:
                raise ValueError(
                    "samples must expose an `image_id` attribute for batch oracle."
                )
            out[image_id] = self.oracle_for_sample(sample)
        return out

    # ----- per-object summary builders ------------------------------------

    def _collect_objects(self, sample: SampleLike) -> List[_ObjectSummary]:
        gt_objects = getattr(sample, "gt_objects", None)
        if not gt_objects:
            return []
        summaries: List[_ObjectSummary] = []
        depth = getattr(sample, "depth", None)
        instance_mask = getattr(sample, "instance_mask", None)
        intrinsics = getattr(sample, "intrinsics", None)
        for obj in gt_objects:
            summary = self._summarise_object(
                obj=obj,
                depth=depth,
                instance_mask=instance_mask,
                intrinsics=intrinsics,
            )
            if summary is not None:
                summaries.append(summary)
        return summaries

    def _summarise_object(
        self,
        obj: dict,
        depth: Optional[np.ndarray],
        instance_mask: Optional[np.ndarray],
        intrinsics: Optional[np.ndarray],
    ) -> Optional[_ObjectSummary]:
        bbox_2d_raw = obj.get("bbox_2d")
        if bbox_2d_raw is None:
            return None
        bbox_2d = tuple(float(v) for v in bbox_2d_raw)
        if len(bbox_2d) != 4 or bbox_2d[2] <= bbox_2d[0] or bbox_2d[3] <= bbox_2d[1]:
            return None

        features: DepthFeatures
        # NYU Depth v2: the per-instance mask, when available.
        instance_id = obj.get("instance_id")
        used_mask_path = False
        if (
            instance_mask is not None
            and depth is not None
            and isinstance(instance_id, int)
            and instance_id > 0
        ):
            mask = (instance_mask == instance_id)
            if mask.any():
                features = self._features_from_mask(mask, depth, bbox_2d, intrinsics)
                used_mask_path = True

        if not used_mask_path:
            bbox_3d = obj.get("bbox_3d")
            if bbox_3d is not None:
                features = self._features_from_3d_bbox(bbox_3d, bbox_2d, intrinsics)
            elif depth is not None:
                # No 3D box and no mask: the depth inside the full ground-truth
                # 2D box, the same path the extractor takes for predictions.
                features = self._features_from_bbox_region(
                    depth, bbox_2d, intrinsics,
                )
            else:
                # No depth source at all: an UNKNOWN object, so only the
                # image-plane predicates fire.
                features = self._unknown_features()
        return _ObjectSummary(bbox_2d=bbox_2d, features=features)

    # ---- per-object summary primitives -----------------------------------

    @staticmethod
    def _bbox_centroid(bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
        return (0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3]))

    def _intrinsics_matrix(
        self, intrinsics: Optional[np.ndarray], image_shape: Optional[Tuple[int, int]],
    ) -> Optional[np.ndarray]:
        if intrinsics is not None:
            arr = np.asarray(intrinsics, dtype=np.float64)
            if arr.shape == (3, 3):
                return arr
            if arr.shape == (4,):
                fx, fy, cx, cy = (float(v) for v in arr)
                return np.array(
                    [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
                    dtype=np.float64,
                )
        if self.config.intrinsics is not None:
            fx, fy, cx, cy = self.config.intrinsics
            return np.array(
                [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
        if image_shape is None:
            return None
        h, w = image_shape
        return make_intrinsics(w, h, hfov_deg=self.config.hfov_deg)

    def _back_project(self, K: np.ndarray, u: float, v: float, d: float) -> np.ndarray:
        x, y, z = back_project(u, v, d, K)
        return np.array([x, y, z], dtype=np.float64)

    def _unknown_features(self) -> DepthFeatures:
        return DepthFeatures(
            d_p10=float("nan"),
            d_p50=float("nan"),
            d_p90=float("nan"),
            sigma=float("nan"),
            rho=0.0,
            p_3d=np.array([float("nan"), float("nan"), float("nan")], dtype=np.float64),
            q=QualityFlag.UNKNOWN,
            n_valid=0,
        )

    def _features_from_3d_bbox(
        self,
        bbox_3d: dict,
        bbox_2d: Tuple[float, float, float, float],
        intrinsics: Optional[np.ndarray],
    ) -> DepthFeatures:
        """Summarise a SUN RGB-D 3D box into the percentile triple.

        The box's extent along the camera viewing direction gives the
        (p10, p50, p90) triple: the eight corners are placed in camera
        space and their minimum and maximum z bound a uniform depth
        interval, a robust scalar summary of the depth interval the
        object occupies.
        """
        centroid = bbox_3d.get("centroid")
        extents = bbox_3d.get("extents")
        if centroid is None or extents is None:
            return self._unknown_features()
        centroid_arr = np.asarray(centroid, dtype=np.float64)[:3]
        extents_arr = np.asarray(extents, dtype=np.float64)[:3]
        rotation = bbox_3d.get("rotation")
        if rotation is not None:
            rot_arr = np.asarray(rotation, dtype=np.float64)
            if rot_arr.shape != (3, 3):
                rot_arr = np.eye(3)
        else:
            rot_arr = np.eye(3)

        half = 0.5 * extents_arr
        local_corners = np.array(
            [
                [+1, +1, +1], [+1, +1, -1], [+1, -1, +1], [+1, -1, -1],
                [-1, +1, +1], [-1, +1, -1], [-1, -1, +1], [-1, -1, -1],
            ],
            dtype=np.float64,
        ) * half
        world_corners = (rot_arr @ local_corners.T).T + centroid_arr
        zs = world_corners[:, 2]
        z_min = float(zs.min())
        z_max = float(zs.max())
        z_med = float(centroid_arr[2])

        # Clamp to the trusted depth range, the same range the predicted
        # side reads depth in.
        if z_max < self.config.d_min or z_min > self.config.d_max:
            return self._unknown_features()
        z_min = max(z_min, float(self.config.d_min))
        z_max = min(z_max, float(self.config.d_max))
        if not math.isfinite(z_med) or not (self.config.d_min <= z_med <= self.config.d_max):
            z_med = 0.5 * (z_min + z_max)

        # 10th and 90th percentiles of a uniform density on [z_min, z_max]:
        # the standard percentile-from-extents approximation when the box
        # is the only datum.
        z_p10 = z_min + 0.1 * (z_max - z_min)
        z_p90 = z_min + 0.9 * (z_max - z_min)
        sigma = 0.5 * (z_p90 - z_p10)

        # Quality flag: an object that occupies a wide z-range has an
        # untrustworthy band on the ground-truth side too (NOISY when
        # sigma exceeds sigma_max), symmetric with the predicted side.
        q = QualityFlag.NOISY if sigma > self.config.sigma_max else QualityFlag.KNOWN

        # Back-project the 2D box centroid at the median depth to get the
        # 3D centroid in image-projected camera space.
        K = self._intrinsics_matrix(intrinsics, image_shape=None)
        if K is None:
            p_3d = centroid_arr.copy()
        else:
            cx_pix, cy_pix = self._bbox_centroid(bbox_2d)
            p_3d = self._back_project(K, cx_pix, cy_pix, z_med)
        return DepthFeatures(
            d_p10=z_p10,
            d_p50=z_med,
            d_p90=z_p90,
            sigma=sigma,
            rho=1.0,  # a ground-truth box is, by construction, fully covered
            p_3d=p_3d,
            q=q,
            n_valid=8,
        )

    def _features_from_mask(
        self,
        mask: np.ndarray,
        depth: np.ndarray,
        bbox_2d: Tuple[float, float, float, float],
        intrinsics: Optional[np.ndarray],
    ) -> DepthFeatures:
        """Compute the percentile triple from the masked depth pixels."""
        cfg = self.config
        K = self._intrinsics_matrix(intrinsics, image_shape=depth.shape)
        valid_mask = mask & np.isfinite(depth)
        # The same valid-depth interval the extractor uses.
        valid_mask = valid_mask & (depth >= cfg.d_min) & (depth <= cfg.d_max)
        valid = depth[valid_mask].astype(np.float64, copy=False)
        n_valid = int(valid.size)
        bbox_area = max(
            1,
            int(round((bbox_2d[2] - bbox_2d[0]) * (bbox_2d[3] - bbox_2d[1]))),
        )
        rho = n_valid / float(bbox_area)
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
        p10, p50, p90 = (float(x) for x in np.percentile(valid, [10.0, 50.0, 90.0]))
        # The median configuration collapses the band to its median, as the
        # predicted side does (:func:`variants.collapse_band`).
        if getattr(cfg, "median_band", False):
            p10 = p50
            p90 = p50
        sigma = 0.5 * (p90 - p10)
        cx_pix, cy_pix = self._bbox_centroid(bbox_2d)
        if K is None:
            p_3d = np.array([float("nan")] * 3, dtype=np.float64)
        else:
            p_3d = self._back_project(K, cx_pix, cy_pix, p50)
        q = QualityFlag.NOISY if sigma > cfg.sigma_max else QualityFlag.KNOWN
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

    def _features_from_bbox_region(
        self,
        depth: np.ndarray,
        bbox_2d: Tuple[float, float, float, float],
        intrinsics: Optional[np.ndarray],
    ) -> DepthFeatures:
        """The extractor's descriptor of the ground-truth box, under the oracle's configuration."""
        if intrinsics is not None:
            local_cfg = self._with_explicit_intrinsics(np.asarray(intrinsics, dtype=np.float64))
        else:
            local_cfg = self.config
        return extract(local_cfg, depth, [bbox_2d])[0]

    def _with_explicit_intrinsics(self, K: np.ndarray) -> SpatialConfig:
        """Clone ``self.config`` with the supplied 3 x 3 intrinsics.

        Every other field, the median switch included, is carried over by
        ``dataclasses.replace`` rather than by hand, so no configuration
        field can be dropped here while every call site keeps working.
        """
        if K.shape != (3, 3):
            return self.config
        return replace(
            self.config,
            intrinsics=(float(K[0, 0]), float(K[1, 1]),
                        float(K[0, 2]), float(K[1, 2])),
        )
