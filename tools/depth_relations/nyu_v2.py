"""NYU Depth v2 loader for the depth-aware relation evaluation.

The labelled NYU Depth v2 release (Silberman, Hoiem, Kohli, Fergus,
*Indoor Segmentation and Support Inference from RGBD Images*, ECCV
2012) ships as a single ``nyu_depth_v2_labeled.mat`` file (about 4.5 GB)
containing:

* ``images``: ``(480, 640, 3, 1449)`` ``uint8`` RGB.
* ``rawDepths``: ``(480, 640, 1449)`` ``float32`` raw depth (m).
* ``depths``: ``(480, 640, 1449)`` ``float32`` filled depth (m).
* ``labels``: ``(480, 640, 1449)`` ``uint16`` semantic class.
* ``instances``: ``(480, 640, 1449)`` ``uint8`` per-class instance index.
* ``names``: semantic class name array.

Per-instance 2D boxes are derived from ``(labels, instances)``: each
(class, instance) pair has a box that is the tight axis-aligned envelope
of the corresponding mask.  The release has no 3D boxes, and none are
needed: the relation oracle (:class:`oracle.RelationOracle`) reads the
percentile triple directly from the mask interior.

The release uses MATLAB v7.3 HDF5 storage, which requires ``h5py``.

The loader enumerates the whole corpus, all 1,449 frames in index
order.  The evaluation draws its calibration split from that order, so
the order is part of the protocol.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np


@dataclass
class NYUDepthV2Sample:
    """Single NYU Depth v2 frame as consumed by the evaluation.

    Same shape as :class:`sun_rgbd.SUNRGBDSample` plus a per-pixel instance mask.
    """

    image_id: str
    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: np.ndarray
    gt_objects: List[Dict[str, object]] = field(default_factory=list)
    instance_mask: Optional[np.ndarray] = None
    # The measured depth (``rawDepths``): the same frame before in-painting, with
    # the sensor's holes left as NaN.
    raw_depth: Optional[np.ndarray] = None


# NYU Depth v2 publishes the standard Kinect v1 colour-aligned intrinsics
# (``camera_params.m`` of the dataset toolbox).
_NYU_FX = 5.1885790117450188e02
_NYU_FY = 5.1946961112127485e02
_NYU_CX = 3.2558244941119034e02
_NYU_CY = 2.5373616633400465e02

_NYU_DEFAULT_K = np.array(
    [[_NYU_FX, 0.0, _NYU_CX],
     [0.0, _NYU_FY, _NYU_CY],
     [0.0, 0.0, 1.0]],
    dtype=np.float64,
)


class NYUDepthV2Loader:
    """NYU Depth v2 loader over the labelled ``.mat`` release.

    Parameters
    ----------
    root_dir
        Path to the directory containing ``nyu_depth_v2_labeled.mat``
        (or ``labeled.mat``), or to the ``.mat`` file itself.
    depth_range
        ``(d_min, d_max)`` in metres outside which depth is set to NaN, or
        ``None`` (default) to keep every depth the dataset provides.  The
        evaluation passes the trusted range of its protocol, (0.30, 3.00) m.

    Raises
    ------
    FileNotFoundError
        When no labelled ``.mat`` is found at ``root_dir``, or when the file
        is present but cannot be read.
    """

    def __init__(
        self,
        root_dir: str,
        depth_range: Optional[Tuple[float, float]] = None,
    ):
        self.depth_range = depth_range
        self.root_dir: Path
        self._mat_handle: Optional[object] = None
        self._mat_indices: List[int] = []
        self._initialise_from_root(root_dir)

    # ----- initialisation -------------------------------------------------

    def _initialise_from_root(self, root_dir: str) -> None:
        candidate = Path(root_dir).expanduser().resolve()
        mat_path = self._locate_real_mat(candidate)
        if mat_path is None:
            raise FileNotFoundError(
                f"NYU Depth v2 not found at {candidate}: expected nyu_depth_v2_labeled.mat "
                "(or labeled.mat) in that directory, or the path of the .mat file itself."
            )
        try:
            self._open_real_mat(mat_path)
        except RuntimeError as exc:
            raise FileNotFoundError(
                f"NYU Depth v2 dataset present but unreadable at {mat_path}: {exc}"
            ) from exc
        self.root_dir = mat_path.parent

    @staticmethod
    def _locate_real_mat(candidate: Path) -> Optional[Path]:
        if candidate.is_file() and candidate.suffix == ".mat":
            return candidate
        if candidate.is_dir():
            for name in ("nyu_depth_v2_labeled.mat", "labeled.mat"):
                cand = candidate / name
                if cand.is_file():
                    return cand
        return None

    def _open_real_mat(self, mat_path: Path) -> None:
        """Open the NYU Depth v2 .mat using h5py (MATLAB v7.3 HDF5 format)."""
        try:
            import h5py  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "h5py is required to read NYU Depth v2's MATLAB v7.3 .mat; "
                "install h5py (`pip install h5py`)."
            ) from exc
        try:
            handle = h5py.File(str(mat_path), "r")
        except OSError as exc:
            raise RuntimeError(f"could not open .mat file at {mat_path}: {exc}") from exc

        # Sanity check expected keys.
        for key in ("images", "depths", "labels", "instances"):
            if key not in handle:
                handle.close()
                raise RuntimeError(
                    f".mat file at {mat_path} is missing required key {key!r}."
                )

        # MATLAB v7.3 HDF5 transposes axes: a MATLAB ``(480, 640, 3, 1449)``
        # array becomes ``(1449, 3, 640, 480)`` in h5py, so the *first* axis
        # holds the frame index, not the last.
        images_ds = handle["images"]
        n_frames = images_ds.shape[0]
        self._mat_handle = handle
        self._mat_indices = list(range(n_frames))

    def __del__(self) -> None:  # pragma: no cover (best-effort close)
        handle = getattr(self, "_mat_handle", None)
        if handle is not None:
            try:
                handle.close()
            except Exception:
                pass

    # ----- public API -----------------------------------------------------

    def __len__(self) -> int:
        return len(self._mat_indices)

    def __getitem__(self, idx: int) -> NYUDepthV2Sample:
        if idx < 0 or idx >= len(self):
            raise IndexError(
                f"NYUDepthV2Loader: index {idx} out of range (length {len(self)})."
            )
        return self._load_real_sample(self._mat_indices[idx])

    def __iter__(self) -> Iterator[NYUDepthV2Sample]:
        for i in range(len(self)):
            yield self[i]

    # ----- frame reader ---------------------------------------------------

    def _load_real_sample(self, frame_idx: int) -> NYUDepthV2Sample:
        handle = self._mat_handle
        if handle is None:
            raise RuntimeError("NYU Depth v2 loader has no open .mat handle.")
        # h5py exposes the array transposed relative to MATLAB.  Slicing
        # along axis 0 reads a single frame.
        rgb_raw = np.asarray(handle["images"][frame_idx, ...])  # (3, W, H) typically
        rgb = self._normalise_rgb(rgb_raw)
        depth_raw = np.asarray(handle["depths"][frame_idx, ...])  # (W, H)
        depth = self._normalise_depth(depth_raw)
        measured = self._normalise_depth(np.asarray(handle["rawDepths"][frame_idx, ...]))
        labels = np.asarray(handle["labels"][frame_idx, ...]).T.astype(np.int32)
        instances = np.asarray(handle["instances"][frame_idx, ...]).T.astype(np.int32)

        instance_mask, gt_objects = self._derive_instance_table(labels, instances, handle)
        return NYUDepthV2Sample(
            image_id=f"frame_{frame_idx:04d}",
            rgb=rgb,
            depth=self._apply_depth_range(depth, self.depth_range),
            intrinsics=_NYU_DEFAULT_K.copy(),
            gt_objects=gt_objects,
            instance_mask=instance_mask,
            raw_depth=self._apply_depth_range(measured, self.depth_range),
        )

    @staticmethod
    def _normalise_rgb(rgb_raw: np.ndarray) -> np.ndarray:
        """Bring NYU's HDF5 layout to ``(H, W, 3)`` ``uint8``."""
        arr = rgb_raw
        if arr.ndim == 3 and arr.shape[0] == 3:
            arr = np.transpose(arr, (2, 1, 0))  # (3, W, H) -> (H, W, 3)
        elif arr.ndim == 3 and arr.shape[-1] == 3:
            arr = np.transpose(arr, (1, 0, 2))
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr

    @staticmethod
    def _normalise_depth(depth_raw: np.ndarray) -> np.ndarray:
        arr = depth_raw.astype(np.float32, copy=False)
        # h5py stores transposed; flip to (H, W).
        arr = arr.T
        # NYU's depth is already in metres; treat 0 as a hole.
        arr = arr.copy()
        arr[arr <= 0.0] = np.nan
        return arr

    @staticmethod
    def _derive_instance_table(
        labels: np.ndarray,
        instances: np.ndarray,
        handle: object,
    ) -> Tuple[np.ndarray, List[Dict[str, object]]]:
        """Convert per-pixel (labels, instances) to instance boxes."""
        # Composite key: (class, instance) packed into one int.
        combined = (labels.astype(np.int64) << 16) | instances.astype(np.int64)
        unique_keys = np.unique(combined)
        # Drop the background key: class 0 is "void" in NYU Depth v2.
        unique_keys = unique_keys[(unique_keys >> 16) > 0]

        instance_mask = np.zeros_like(labels, dtype=np.int32)
        gt_objects: List[Dict[str, object]] = []

        # Class names, when the file carries them.
        names_array = NYUDepthV2Loader._read_names_array(handle)

        # ``inst_id`` is the value painted into ``instance_mask`` and is the
        # only key that indexes it.  The per-class index ``key & 0xFFFF`` is
        # *not* interchangeable with it: the two coincide only for objects of
        # the lowest-numbered class in the frame, so the oracle reads each
        # object's depth pixels through ``inst_id``.
        for inst_id, key in enumerate(unique_keys, start=1):
            class_id = int(key >> 16)
            mask = (combined == key)
            if not mask.any():
                continue
            ys, xs = np.where(mask)
            x_min = int(xs.min())
            x_max = int(xs.max()) + 1
            y_min = int(ys.min())
            y_max = int(ys.max()) + 1
            instance_mask[mask] = inst_id
            class_name = (
                names_array[class_id - 1] if names_array is not None
                and 1 <= class_id <= len(names_array) else f"class_{class_id}"
            )
            gt_objects.append({
                "class_id": class_id,
                "class_name": class_name,
                "bbox_2d": (x_min, y_min, x_max, y_max),
                "bbox_3d": None,
                "instance_id": inst_id,
            })
        return instance_mask, gt_objects

    @staticmethod
    def _read_names_array(handle: object) -> Optional[List[str]]:
        try:
            names_ds = handle["names"]  # type: ignore[index]
        except (KeyError, TypeError):
            return None
        try:
            n = names_ds.shape[1]  # type: ignore[attr-defined]
        except (AttributeError, IndexError):
            return None
        out: List[str] = []
        for i in range(n):
            try:
                ref = names_ds[0, i]  # type: ignore[index]
                target = handle[ref]  # type: ignore[index]
                arr = np.array(target).ravel()
                # MATLAB strings are stored as uint16 codepoints.
                text = "".join(chr(int(c)) for c in arr if int(c) > 0)
                out.append(text)
            except Exception:  # noqa: BLE001
                out.append(f"class_{i+1}")
        return out

    @staticmethod
    def _apply_depth_range(depth: np.ndarray, depth_range: Optional[Tuple[float, float]]) -> np.ndarray:
        """Depth with non-positive, non-finite and (if a range is given) out-of-range values set to NaN."""
        out = depth.copy()
        invalid = ~np.isfinite(out) | (out <= 0.0)
        if depth_range is not None:
            invalid |= (out < depth_range[0]) | (out > depth_range[1])
        out[invalid] = np.nan
        return out
