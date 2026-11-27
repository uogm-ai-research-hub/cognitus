"""SUN RGB-D loader for the depth-aware relation evaluation.

The SUN RGB-D release (Song, Lichtenberg, Xiao, *SUN RGB-D: A RGB-D
Scene Understanding Benchmark Suite*, CVPR 2015) ships with a directory
layout of the form::

    <root>/SUNRGBD/<sensor>/<scene>/<frame_id>/
        image/                 RGB JPEG (.jpg)
        depth_bfx/             bilateral-filtered uint16 depth
                               (millimetres after a 3-bit shift)
        intrinsics.txt         3 x 3 row-major intrinsics
        annotation3Dfinal/     per-frame 3D box JSON
        seg.mat, annotation/   2D mask and box annotations

The annotated 3D boxes are the source of the relation oracle's ground
truth.  The loader exposes one frame at a time as a
:class:`SUNRGBDSample`.

The loader enumerates the whole corpus, all 10,335 frames of every
sensor, in a fixed sorted order.  The evaluation draws its calibration
split from that order, so the order is part of the protocol.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np


logger = logging.getLogger(__name__)


@dataclass
class SUNRGBDSample:
    """Single SUN RGB-D frame as consumed by the evaluation.

    Attributes
    ----------
    image_id
        The frame directory relative to the loader root, for example
        ``SUNRGBD/<sensor>/<scene>/<frame>``.
    rgb
        ``(H, W, 3)`` ``uint8`` image.
    depth
        ``(H, W)`` ``float32`` depth map in **metres**.  ``NaN`` marks
        sensor holes and, when the loader was given a ``depth_range``,
        values outside it.
    intrinsics
        ``(3, 3)`` camera intrinsics matrix (``float64``).
    gt_objects
        Per-instance dict list with keys ``class_id``, ``class_name``,
        ``bbox_2d`` (``(x_min, y_min, x_max, y_max)``), and ``bbox_3d``
        (``{"centroid": [x, y, z], "extents": [dx, dy, dz],
        "rotation": 3x3 row-major}``).  ``bbox_3d`` is ``None`` when the
        annotation is missing.
    up_camera
        World "up" (against gravity) in the camera frame, from the frame's
        Rtilt; ``None`` when the metadata carries no Rtilt.
    """

    image_id: str
    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: np.ndarray
    gt_objects: List[Dict[str, object]] = field(default_factory=list)
    up_camera: Optional[np.ndarray] = None


# ---------------------------------------------------------------------------
# Loader implementation
# ---------------------------------------------------------------------------


class SUNRGBDLoader:
    """SUN RGB-D loader over the on-disk release.

    Parameters
    ----------
    root_dir
        Path to the dataset root: a directory holding the standard
        ``SUNRGBD/`` subtree, or the per-sensor directories (``kv1``,
        ``kv2``, ``realsense``, ``xtion``) directly.
        ``SUNRGBDMeta3DBB_v2.mat``, when present in it, supplies the 3D boxes.
    depth_range
        ``(d_min, d_max)`` in metres outside which depth is set to NaN, or
        ``None`` (default) to keep every depth the dataset provides.  The
        evaluation passes the trusted range of its protocol, (0.30, 3.00) m.

    Raises
    ------
    FileNotFoundError
        When no SUN RGB-D layout is found at ``root_dir``.
    """

    def __init__(
        self,
        root_dir: str,
        depth_range: Optional[Tuple[float, float]] = None,
    ):
        self.depth_range = depth_range
        self.root_dir: Path
        self._real_index: List[Path] = []
        # Cache for SUNRGBDMeta3DBB_v2.mat, keyed by canonical sequenceName.
        self._meta_cache: Optional[Dict[str, dict]] = None
        self._initialise_from_root(root_dir)

    # ----- initialisation -------------------------------------------------

    def _initialise_from_root(self, root_dir: str) -> None:
        candidate = Path(root_dir).expanduser().resolve()
        if not self._looks_like_real_corpus(candidate):
            raise FileNotFoundError(
                f"SUN RGB-D not found at {candidate}: expected a SUNRGBD/ subdirectory "
                "or the sensor directories kv1/, kv2/, realsense/, xtion/."
            )
        self.root_dir = candidate
        self._real_index = list(self._enumerate_real_frames(candidate))

    @staticmethod
    def _looks_like_real_corpus(path: Path) -> bool:
        """A SUN RGB-D root has either ``SUNRGBD/`` or a per-sensor subdirectory under ``path``."""
        if not path.is_dir():
            return False
        if (path / "SUNRGBD").is_dir():
            return True
        for sensor in ("kv1", "kv2", "realsense", "xtion"):
            if (path / sensor).is_dir():
                return True
        return False

    @staticmethod
    def _enumerate_real_frames(root: Path) -> Iterator[Path]:
        """Yield every frame directory of the corpus, in sorted path order.

        A frame directory is any directory that contains an ``image/``
        subdirectory.  The walk goes to arbitrary depth because SUN RGB-D
        is not uniformly three levels deep: ``xtion/sun3ddata`` nests as
        ``<sensor>/sun3ddata/<place>/<sequence>/<frame>/image``, two levels
        below the ``<sensor>/<scene>/<frame>`` layout the rest of the
        corpus uses.  A fixed three-level walk would find only 7,245 of
        the 10,335 frames and miss 3,090 of them, 91% of the Xtion frames.
        """
        sun_root = root / "SUNRGBD" if (root / "SUNRGBD").is_dir() else root
        stack = [sun_root]
        found: List[Path] = []
        while stack:
            current = stack.pop()
            try:
                children = sorted(p for p in current.iterdir() if p.is_dir())
            except OSError:
                continue
            if any(child.name == "image" for child in children):
                found.append(current)
                continue  # frame directories do not nest
            stack.extend(reversed(children))
        for frame_dir in sorted(found):
            yield frame_dir

    # ----- public API -----------------------------------------------------

    def __len__(self) -> int:
        return len(self._real_index)

    def __getitem__(self, idx: int) -> SUNRGBDSample:
        if idx < 0 or idx >= len(self):
            raise IndexError(
                f"SUNRGBDLoader: index {idx} out of range (length {len(self)})."
            )
        return self._load_real_sample(self._real_index[idx])

    def __iter__(self) -> Iterator[SUNRGBDSample]:
        for i in range(len(self)):
            yield self[i]

    # ----- frame reader ---------------------------------------------------

    def _load_real_sample(self, frame_dir: Path) -> SUNRGBDSample:
        rgb = self._read_real_rgb(frame_dir)
        depth = self._read_real_depth(frame_dir)
        K = self._read_real_intrinsics(frame_dir)
        # The precomputed SUNRGBDMeta3DBB_v2.mat metadata is preferred when
        # available: it gives the 3D boxes plus the rotation to the upright,
        # gravity-aligned world frame used by the SUN RGB-D toolbox.
        meta_seq_key = self._meta_key_for(frame_dir)
        gt_objects: List[Dict[str, object]] = []
        K_meta: Optional[np.ndarray] = None
        Rtilt_meta: Optional[np.ndarray] = None
        if meta_seq_key is not None:
            meta_index = self._meta_bbox_index()
            entry = meta_index.get(meta_seq_key) if meta_index is not None else None
            if entry is not None:
                K_meta = entry.get("K")
                Rtilt_meta = entry.get("Rtilt")
                image_h, image_w = rgb.shape[:2]
                gt_objects = self._objects_from_meta_entry(
                    entry, image_w=image_w, image_h=image_h,
                )
        # Per-frame JSON annotations when the meta index has no usable box.
        if not gt_objects:
            gt_objects = self._read_real_3d_objects(frame_dir)
        depth = self._apply_depth_range(depth, self.depth_range)
        # Image id: the frame directory relative to the root.
        rel = frame_dir.relative_to(self.root_dir)
        # The meta-supplied K replaces a per-frame intrinsics file that has
        # no usable 3 x 3 (some kv1 frames omit it).
        if K_meta is not None and (K is None or not np.all(np.isfinite(K))):
            K = K_meta
        up_camera = None
        if isinstance(Rtilt_meta, np.ndarray) and Rtilt_meta.shape == (3, 3):
            # World z is up; camera = [p_x, -p_z, p_y] with p = Rtilt^T x_world
            # (the projection used for the boxes in _objects_from_meta_entry).
            p = Rtilt_meta.T @ np.array([0.0, 0.0, 1.0])
            up_camera = np.array([p[0], -p[2], p[1]], dtype=np.float64)
            up_camera /= np.linalg.norm(up_camera)
        return SUNRGBDSample(
            image_id=str(rel),
            rgb=rgb,
            depth=depth,
            intrinsics=K if K is not None else (K_meta if K_meta is not None else np.eye(3)),
            gt_objects=gt_objects,
            up_camera=up_camera,
        )

    # ----- meta MAT helpers ----------------------------------------------

    def _meta_key_for(self, frame_dir: Path) -> Optional[str]:
        """Canonical sequenceName key used by SUNRGBDMeta3DBB_v2.mat.

        The MAT stores keys like ``SUNRGBD/kv1/NYUdata/NYU0001`` or
        ``SUNRGBD/kv2/kinect2data/<scene>/...``; the same relative path is
        derived from the on-disk frame directory.
        """
        try:
            rel = frame_dir.relative_to(self.root_dir)
        except ValueError:
            return None
        rel_str = str(rel).replace("\\", "/").strip("/")
        # The MAT keys always carry the ``SUNRGBD/`` prefix, whether or not
        # the on-disk root contains an explicit ``SUNRGBD/`` subdirectory.
        if not rel_str.startswith("SUNRGBD/"):
            return f"SUNRGBD/{rel_str}"
        return rel_str

    def _meta_bbox_index(self) -> Optional[Dict[str, dict]]:
        if self._meta_cache is not None:
            return self._meta_cache
        meta_path = self.root_dir / "SUNRGBDMeta3DBB_v2.mat"
        if not meta_path.is_file():
            self._meta_cache = {}
            return self._meta_cache
        try:
            from scipy.io import loadmat  # type: ignore
        except ImportError:
            logger.warning(
                "scipy.io is required to read SUNRGBDMeta3DBB_v2.mat; "
                "using the per-frame JSON annotations instead."
            )
            self._meta_cache = {}
            return self._meta_cache
        try:
            payload = loadmat(
                str(meta_path), squeeze_me=False, struct_as_record=False,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("could not read %s: %s", meta_path, exc)
            self._meta_cache = {}
            return self._meta_cache
        meta_arr = payload.get("SUNRGBDMeta")
        if meta_arr is None:
            self._meta_cache = {}
            return self._meta_cache
        flat = np.asarray(meta_arr).ravel()
        index: Dict[str, dict] = {}
        for entry in flat:
            try:
                seq = str(entry.sequenceName[0]).strip("/")
            except Exception:  # noqa: BLE001
                continue
            try:
                K_arr = np.asarray(entry.K, dtype=np.float64)
            except Exception:  # noqa: BLE001
                K_arr = None
            try:
                Rtilt = np.asarray(entry.Rtilt, dtype=np.float64)
            except Exception:  # noqa: BLE001
                Rtilt = None
            objs: List[dict] = []
            try:
                gt_arr = np.asarray(entry.groundtruth3DBB).ravel()
            except Exception:  # noqa: BLE001
                gt_arr = np.array([], dtype=object)
            for obj in gt_arr:
                try:
                    classname = str(obj.classname[0])
                except Exception:  # noqa: BLE001
                    continue
                try:
                    centroid = np.asarray(obj.centroid, dtype=np.float64).ravel()[:3]
                    coeffs = np.asarray(obj.coeffs, dtype=np.float64).ravel()[:3]
                    basis = np.asarray(obj.basis, dtype=np.float64)
                except Exception:  # noqa: BLE001
                    continue
                if centroid.size < 3 or coeffs.size < 3 or basis.shape != (3, 3):
                    continue
                objs.append({
                    "classname": classname,
                    "centroid_world": centroid,
                    "coeffs": coeffs,
                    "basis": basis,
                })
            index[seq] = {
                "K": K_arr,
                "Rtilt": Rtilt,
                "objects": objs,
            }
        self._meta_cache = index
        return index

    def _objects_from_meta_entry(
        self,
        entry: dict,
        image_w: int,
        image_h: int,
    ) -> List[Dict[str, object]]:
        """Convert a SUNRGBDMeta entry to gt_objects in the loader's schema.

        Coordinates: SUN RGB-D's ``centroid``/``coeffs``/``basis`` live
        in *upright world* coordinates (X right, Y forward, Z up), which
        are gravity-aligned rather than camera-aligned.  The toolbox
        (``mBB/project3dPtsTo2d.m``) undoes the gravity alignment with
        ``Rtilt'`` **before** the axis swap::

            points3d = [Rtilt' * points3d']';
            points3d(:, [2, 3]) = points3d(:, [3, 2]);
            x3 = points3d(:,1); y3 = -points3d(:,2); z3 = points3d(:,3);

        i.e. camera coordinates are ``[p_x, -p_z, p_y]`` with
        ``p = Rtilt^T x_world``.  ``Rtilt`` rotates by 21.9 degrees on
        average across the corpus, so skipping it would displace the
        projected box by tens of pixels and the camera-frame depth by
        centimetres.  The image projection then uses the per-frame
        intrinsics ``K``.
        """
        K = entry.get("K")
        if K is None or not isinstance(K, np.ndarray) or K.shape != (3, 3):
            return []
        Rtilt = entry.get("Rtilt")
        if isinstance(Rtilt, np.ndarray) and Rtilt.shape == (3, 3):
            world_to_cam_aligned = Rtilt.T
        else:
            # No Rtilt for this sequence: the identity, so the frame still
            # yields objects.
            world_to_cam_aligned = np.eye(3, dtype=np.float64)
        gt_objects: List[Dict[str, object]] = []
        for instance_id, obj in enumerate(entry.get("objects", []), start=1):
            centroid_w = obj["centroid_world"]
            coeffs = obj["coeffs"]
            basis = obj["basis"]
            # 8 corners in the object-local frame (axis-aligned around the origin).
            local = np.array(
                [[+1, +1, +1], [+1, +1, -1], [+1, -1, +1], [+1, -1, -1],
                 [-1, +1, +1], [-1, +1, -1], [-1, -1, +1], [-1, -1, -1]],
                dtype=np.float64,
            ) * coeffs
            # World-frame corners.  SUN RGB-D stores the basis row-major, with
            # the axes as basis[0,:], basis[1,:], basis[2,:], so the
            # local-to-world rotation is basis^T.
            world_corners = (basis.T @ local.T).T + centroid_w
            # Undo the gravity alignment, then swap axes:
            #   p = Rtilt^T x_world ;  camera = [p_x, -p_z, p_y]
            aligned_corners = (world_to_cam_aligned @ world_corners.T).T
            aligned_centroid = world_to_cam_aligned @ np.asarray(
                centroid_w, dtype=np.float64,
            )
            cam_corners = np.stack(
                [aligned_corners[:, 0], -aligned_corners[:, 2], aligned_corners[:, 1]],
                axis=1,
            )
            cam_centroid = np.array(
                [aligned_centroid[0], -aligned_centroid[2], aligned_centroid[1]],
                dtype=np.float64,
            )
            # Project the corners to a 2D box.
            zs = cam_corners[:, 2]
            valid_zs = zs[zs > 1e-3]
            if valid_zs.size < 4:
                continue  # box behind the camera or too close to be valid
            us = cam_corners[:, 0] / np.maximum(zs, 1e-3) * K[0, 0] + K[0, 2]
            vs = cam_corners[:, 1] / np.maximum(zs, 1e-3) * K[1, 1] + K[1, 2]
            x_min = max(0.0, float(np.min(us)))
            x_max = min(float(image_w), float(np.max(us)))
            y_min = max(0.0, float(np.min(vs)))
            y_max = min(float(image_h), float(np.max(vs)))
            if x_max <= x_min + 1.0 or y_max <= y_min + 1.0:
                continue
            # The camera-frame box is summarised by rotation = identity and the
            # extents of the camera-frame corners' span.  The span captures the
            # object's rotation in its bounding envelope, and it is what the
            # oracle reads (corner minimum, median and maximum along z, the
            # camera's forward axis).
            ext_cam = np.array(
                [
                    cam_corners[:, 0].max() - cam_corners[:, 0].min(),
                    cam_corners[:, 1].max() - cam_corners[:, 1].min(),
                    cam_corners[:, 2].max() - cam_corners[:, 2].min(),
                ],
                dtype=np.float64,
            )
            gt_objects.append({
                "class_id": 0,
                "class_name": obj["classname"],
                "bbox_2d": (
                    int(round(x_min)),
                    int(round(y_min)),
                    int(round(x_max)),
                    int(round(y_max)),
                ),
                "bbox_3d": {
                    "centroid": [
                        float(cam_centroid[0]),
                        float(cam_centroid[1]),
                        float(cam_centroid[2]),
                    ],
                    "extents": [float(ext_cam[0]), float(ext_cam[1]), float(ext_cam[2])],
                    "rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                },
                # The same box in the gravity-aligned world frame (z up), which is
                # where "resting on" is a statement about heights: the physical
                # support reference (:mod:`support_reference`) reads it.
                "bbox_world": {
                    "z_min": float(world_corners[:, 2].min()),
                    "z_max": float(world_corners[:, 2].max()),
                    "footprint": [[float(x), float(y)] for x, y in world_corners[:, :2]],
                },
                "instance_id": instance_id,
            })
        return gt_objects

    @staticmethod
    def _read_real_rgb(frame_dir: Path) -> np.ndarray:
        try:
            import cv2
        except ImportError as exc:  # pragma: no cover (cv2 is required for the corpus)
            raise ImportError(
                "cv2 is required to read SUN RGB-D RGB JPEGs; install opencv-python."
            ) from exc
        image_dir = frame_dir / "image"
        candidates = sorted(image_dir.glob("*.jpg")) + sorted(image_dir.glob("*.png"))
        if not candidates:
            raise FileNotFoundError(f"no RGB image under {image_dir}")
        bgr = cv2.imread(str(candidates[0]))
        if bgr is None:
            raise IOError(f"failed to read RGB image {candidates[0]}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _read_real_depth(frame_dir: Path) -> np.ndarray:
        """Read SUN RGB-D's bilateral-filtered depth and convert to metres.

        SUN RGB-D's ``depth_bfx/`` PNGs encode a 16-bit depth image where
        the 13 most-significant bits hold the depth in millimetres after
        a 3-bit right-rotation (the dataset's documented convention).  The
        conversion below mirrors the official MATLAB helper:
        depth_value = bitor(bitshift(raw, -3), bitshift(raw, 13)) clipped
        to 16 bits, then divided by 1000.
        """
        try:
            import cv2
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "cv2 is required to read SUN RGB-D depth PNGs; install opencv-python."
            ) from exc
        depth_dir = frame_dir / "depth_bfx"
        if not depth_dir.is_dir():
            depth_dir = frame_dir / "depth"
        candidates = sorted(depth_dir.glob("*.png"))
        if not candidates:
            raise FileNotFoundError(f"no depth PNG under {depth_dir}")
        raw = cv2.imread(str(candidates[0]), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise IOError(f"failed to read depth PNG {candidates[0]}")
        if raw.dtype != np.uint16:
            raw = raw.astype(np.uint16, copy=False)
        # Bit rotation: depth_mm = (raw >> 3) | (raw << 13) & 0xFFFF.
        rotated = ((raw >> 3) | (raw << 13)) & 0xFFFF
        depth_m = rotated.astype(np.float32) / 1000.0
        # Zero entries are sensor holes: convert to NaN.
        depth_m[depth_m <= 0.0] = np.nan
        return depth_m

    @staticmethod
    def _read_real_intrinsics(frame_dir: Path) -> Optional[np.ndarray]:
        """Read per-frame intrinsics; return ``None`` if unparseable.

        Some SUN RGB-D kv1 frames omit ``intrinsics.txt``; the loader then
        uses the K stored in ``SUNRGBDMeta3DBB_v2.mat``.
        """
        intr_file = frame_dir / "intrinsics.txt"
        if not intr_file.is_file():
            return None
        values = []
        for tok in intr_file.read_text().split():
            try:
                values.append(float(tok))
            except ValueError:
                continue
        if len(values) < 9:
            return None
        K = np.array(values[:9], dtype=np.float64).reshape(3, 3)
        return K

    @staticmethod
    def _read_real_3d_objects(frame_dir: Path) -> List[Dict[str, object]]:
        anno_dir = frame_dir / "annotation3Dfinal"
        if not anno_dir.is_dir():
            anno_dir = frame_dir / "annotation3D"
        if not anno_dir.is_dir():
            return []
        files = sorted(anno_dir.glob("*.json"))
        if not files:
            return []
        objects: List[Dict[str, object]] = []
        for fp in files:
            try:
                payload = json.loads(fp.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            entries = payload.get("objects") if isinstance(payload, dict) else None
            if entries is None and isinstance(payload, list):
                entries = payload
            if not entries:
                continue
            for entry in entries:
                obj = SUNRGBDLoader._parse_real_3d_object(entry)
                if obj is not None:
                    objects.append(obj)
        return objects

    @staticmethod
    def _parse_real_3d_object(entry: dict) -> Optional[Dict[str, object]]:
        """Parser for SUN RGB-D's 3D box annotation JSON.

        Different sensors use slightly different field names; the parser
        accepts ``centroid``/``center``/``coeffs`` and ``basis``/``rotation``
        keys.  When mandatory fields are missing the entry is dropped.
        """
        # SUN RGB-D's ``annotation3Dfinal/index.json`` stores a null in the
        # ``objects`` array for every deleted annotation, so entries are not
        # guaranteed to be dicts.  39 xtion frames carry no 3D box in the
        # meta file and are read through this path.
        if not isinstance(entry, dict):
            return None
        class_name = entry.get("classname") or entry.get("class") or entry.get("label")
        if class_name is None:
            return None
        bbox_2d = entry.get("bbox_2d") or entry.get("bbox2d")
        centroid = entry.get("centroid") or entry.get("center") or entry.get("c")
        extents = entry.get("extents") or entry.get("size") or entry.get("coeffs")
        rotation = entry.get("basis") or entry.get("rotation")
        if centroid is None or extents is None:
            return None
        try:
            centroid = [float(v) for v in centroid][:3]
            extents = [float(v) for v in extents][:3]
        except (TypeError, ValueError):
            return None
        if len(centroid) < 3 or len(extents) < 3:
            return None
        rotation_mat: List[List[float]]
        if rotation is None:
            rotation_mat = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        else:
            try:
                rotation_mat = [[float(v) for v in row][:3] for row in rotation][:3]
                while len(rotation_mat) < 3:
                    rotation_mat.append([1.0 if i == len(rotation_mat) else 0.0 for i in range(3)])
            except (TypeError, ValueError):
                rotation_mat = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

        bbox_2d_tuple: Optional[tuple]
        if bbox_2d and len(bbox_2d) >= 4:
            try:
                bbox_2d_tuple = tuple(int(round(float(v))) for v in bbox_2d[:4])
            except (TypeError, ValueError):
                bbox_2d_tuple = None
        else:
            bbox_2d_tuple = None
        return {
            "class_id": int(entry.get("class_id", 0)),
            "class_name": str(class_name),
            "bbox_2d": bbox_2d_tuple,
            "bbox_3d": {
                "centroid": centroid,
                "extents": extents,
                "rotation": rotation_mat,
            },
            "instance_id": int(entry.get("instance_id", 0)),
        }

    @staticmethod
    def _apply_depth_range(depth: np.ndarray, depth_range: Optional[Tuple[float, float]]) -> np.ndarray:
        """Depth with non-positive, non-finite and (if a range is given) out-of-range values set to NaN."""
        out = depth.copy()
        invalid = ~np.isfinite(out) | (out <= 0.0)
        if depth_range is not None:
            invalid |= (out < depth_range[0]) | (out > depth_range[1])
        out[invalid] = np.nan
        return out
