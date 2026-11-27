"""Compile the relation engine's numba kernels before anything else claims the address space.

On the Jetson (aarch64, llvmlite 0.41) numba's JIT links machine code with 32-bit relative relocations.  Once
CUDA, cuDNN and TensorRT have mapped their gigabytes, new JIT code can land too far from its symbols and the
process aborts ("overflow check failed for relocation").  Loading cached kernels links them the same way, so a
node that runs a GPU detector next to srm-v3 or srm-v4 calls :func:`warm_up` before it loads the detector: every
kernel the engine uses is compiled (or read from numba's cache) while the address space is still small.

The warm-up scene is synthetic: a floor, a back wall, a table with a cup on it, a picture on the wall and a box on
the floor, ray-cast for a level camera.  It reaches every kernel the engine calls on recorded NYU frames.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from .detection import Detection
from .engines import engine

_H, _W = 480, 640
_F = 520.0
_CAMERA_HEIGHT = 1.0          # metres above the floor; y points down, the floor is the plane y = +1.0

# axis-aligned boxes in camera coordinates: (x0, x1, y0, y1, z0, z1)
_OBJECTS: Sequence[Tuple[str, Tuple[float, ...]]] = (
    ("table", (-0.9, 0.0, 0.25, 1.0, 2.2, 2.8)),
    ("cup", (-0.5, -0.4, 0.13, 0.25, 2.4, 2.5)),
    ("cabinet", (0.2, 0.7, -0.5, 1.0, 2.1, 2.5)),
    ("box", (-1.6, -1.2, 0.6, 1.0, 2.6, 3.0)),
    ("picture", (0.9, 1.4, -0.6, -0.1, 3.38, 3.4)),
)
_WALL_Z = 3.4


def _ray_cast() -> Tuple[np.ndarray, List[np.ndarray]]:
    v, u = np.mgrid[0:_H, 0:_W].astype(np.float64)
    d = np.stack([(u - _W / 2) / _F, (v - _H / 2) / _F, np.ones_like(u)], axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_floor = np.where(d[..., 1] > 0, _CAMERA_HEIGHT / d[..., 1], np.inf)
        inv = 1.0 / d
    depth = np.minimum(t_floor, _WALL_Z)              # z of the hit: rays have unit z
    owner = np.full((_H, _W), -1)
    for k, (_, (x0, x1, y0, y1, z0, z1)) in enumerate(_OBJECTS):
        with np.errstate(invalid="ignore"):
            lo = np.stack([x0 * inv[..., 0], y0 * inv[..., 1], z0 * inv[..., 2]], axis=-1)
            hi = np.stack([x1 * inv[..., 0], y1 * inv[..., 1], z1 * inv[..., 2]], axis=-1)
            t_in = np.nanmax(np.minimum(lo, hi), axis=-1)
            t_out = np.nanmin(np.maximum(lo, hi), axis=-1)
        hit = (t_in <= t_out) & (t_in > 0) & (t_in < depth)
        depth[hit] = t_in[hit]
        owner[hit] = k
    rng = np.random.default_rng(0)                   # a little sensor noise, as real depth has
    depth = (depth * (1.0 + 0.002 * rng.standard_normal(depth.shape))).astype(np.float32)
    return depth, [owner == k for k in range(len(_OBJECTS))]


def warm_up(engine_name: str = "srm-v4", profiles: Sequence[str] = ("nyu_kinect", "limo_dabai")) -> None:
    """Run the engine once per sensor profile on the synthetic scene (both gravity paths: from depth and mount)."""
    rel = engine(engine_name)
    if not rel.physical:
        return
    depth, masks = _ray_cast()
    detections = []
    for (label, _), m in zip(_OBJECTS, masks):
        rows, cols = np.nonzero(m)
        detections.append(Detection(label, 0.9, (float(cols.min()), float(rows.min()),
                                                 float(cols.max() + 1), float(rows.max() + 1)), m))
    for profile in profiles:
        pipeline = rel.pipeline(profile, intrinsics=(_F, _F, _W / 2, _H / 2))
        pipeline.process(None, depth, detections=detections)
