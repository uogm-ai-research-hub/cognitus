"""Gravity for physical reasoning: where "up" points in the camera frame.

Two sources, chosen by the sensor profile:

* **mount** (the robot): the camera is fixed to a ground robot, so gravity is
  a constant direction in the camera frame, given by the mount's pitch and
  roll, measured from the floor while the robot stands still
  (:mod:`cognitus_spatial.mount`; until then the sensor profile's assumption);
* **depth** (any recording): estimate G1 from the depth image.  Surface
  normals from the back-projected depth (every 4th pixel, central
  differences) are oriented upward; starting from the camera's up axis, the
  normals inside a cone around the current estimate are averaged and the cone
  narrows (45, 30, 20, 15, 10 degrees).  Narrowing stops at the first cone
  with fewer than 50 normals; there is no estimate when the first cone holds
  fewer than 50.

The support forest refines the estimate by the ground plane when a floor is
found (:mod:`support_forest`).  Without gravity every gravity-dependent relation is
UNKNOWN.  The estimator reproduces the frozen reference of the method
(``gravity_frozen.estimate_up_g1``) exactly.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

STRIDE = 4
CONES_DEG = (45, 30, 20, 15, 10)
MIN_NORMALS = 50
CAMERA_UP = np.array([0.0, -1.0, 0.0])        # image rows grow downwards


def point_normals(P: np.ndarray) -> np.ndarray:
    """Unit normals (N x 3, unoriented) of a grid of back-projected points (h x w x 3), central differences."""
    n = np.cross(P[1:-1, 2:] - P[1:-1, :-2], P[2:, 1:-1] - P[:-2, 1:-1])
    norm = np.linalg.norm(n, axis=-1)
    ok = np.isfinite(norm) & (norm > 1e-9)
    return n[ok] / norm[ok][:, None]


def estimate_up(X: np.ndarray, grid_stride: int) -> Optional[np.ndarray]:
    """G1: the up direction in the camera frame, or ``None``, from the depth already back-projected every
    ``grid_stride`` pixels (the grid stage's points): every ``STRIDE // grid_stride``-th of them are the points G1
    reads, so the depth is not back-projected a second time."""
    step, rest = divmod(STRIDE, grid_stride)
    assert rest == 0, "the grid must sample every pixel G1 uses"
    n = point_normals(X[::step, ::step])
    if len(n) < MIN_NORMALS:
        return None
    if (np.abs(n @ CAMERA_UP) >= np.cos(np.deg2rad(CONES_DEG[0]))).sum() < MIN_NORMALS:
        return None
    from . import kernels               # here, not at the top: a reader of mount_up needs no compiled kernels
    return kernels.cone_mean_up(n, CAMERA_UP, np.cos(np.deg2rad(np.array(CONES_DEG, float))), MIN_NORMALS)


def mount_up(pitch_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """Up in the camera optical frame (x right, y down, z forward) of a camera pitched down by ``pitch_deg``
    and rolled by ``roll_deg`` with its right side up (counter-clockwise seen from behind the camera) on a level
    robot (:mod:`cognitus_spatial.mount`'s signs)."""
    p, r = math.radians(pitch_deg), math.radians(roll_deg)
    up = np.array([math.sin(r) * math.cos(p), -math.cos(r) * math.cos(p), -math.sin(p)])
    return up / np.linalg.norm(up)
