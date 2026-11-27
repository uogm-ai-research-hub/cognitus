"""What the views of a scene measured, from depth and poses alone (the measure an absence check needs,
``papers/04-measurement-grounded-abstention``).  Part of the scene harness:
:class:`scene.SceneBuilder` feeds it every frame and the scene state keeps its cells (``floor_plan``).

The floor plan is cut into square cells of :data:`CELL`.  A frame *measures* a cell when a confident depth reading
within the profile's trusted range falls in the cell's column between the floor and :data:`TOP` above it: whatever
stands in the column, the frame's depth reached it there.  The floor is the product's own measurement (the scene
frame's ``camera_height_m``, the camera above the floor, from srm-v3's floor fit; the last measured value carries over
frames that do not see the floor); a frame before the first one that measures it adds nothing.  A cell is *covered*
when frames measured it as often and over as long as an object must be seen to enter the object map
(``ObjectMapConfig.confirm_sightings`` and ``confirm_s``): an object standing there would have been seen enough to be
in the map.  The *coverage* of a scene is the share of the cells any frame measured that are covered.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

CELL = 0.1          # m: a cell of the floor plan, about the smallest object a person asks about seen from above
TOP = 2.0           # m above the floor: the height of a door, above which only ceilings, lamps and tall tops lie
BELOW = 0.05        # m below the floor still counted as the floor (the depth's noise at its range)
STRIDE = 2          # every second pixel in each direction: the depth images are upsampled colour-sized images


class FloorPlan:
    """The cells of a scene's floor plan and the frames that measured them."""

    def __init__(self, trusted: Tuple[float, float], cell: float = CELL):
        self.trusted = trusted
        self.cell = cell
        self.floor: Optional[float] = None                  # the floor's height in the map, last measured
        self.cells: Dict[Tuple[int, int], list] = {}        # (i, j) -> [frames, first stamp, last stamp]

    def add(self, stamp: float, depth: np.ndarray, camera: Sequence[float], pose: Optional[Sequence[float]],
            camera_height: float) -> None:
        """One frame: its depth (metres, NaN where none), camera matrix (9 values), pose (x y z qx qy qz qw of the
        optical frame in a z-up map; None: nothing measured) and the camera's height above the floor (NaN unknown)."""
        if pose is None:
            return
        if math.isfinite(camera_height):
            self.floor = float(pose[2]) - float(camera_height)
        if self.floor is None:
            return
        from scipy.spatial.transform import Rotation

        z = depth[::STRIDE, ::STRIDE].astype(float)
        v, u = np.mgrid[0:depth.shape[0]:STRIDE, 0:depth.shape[1]:STRIDE]
        keep = np.isfinite(z) & (z >= self.trusted[0]) & (z <= self.trusted[1])
        if not keep.any():
            return
        fx, cx, fy, cy = camera[0], camera[2], camera[4], camera[5]
        z = z[keep]
        points = np.column_stack([(u[keep] - cx) / fx * z, (v[keep] - cy) / fy * z, z])
        world = points @ Rotation.from_quat(pose[3:]).as_matrix().T + np.asarray(pose[:3], dtype=float)
        height = world[:, 2] - self.floor
        world = world[(height >= -BELOW) & (height <= TOP)]
        for i, j in set(map(tuple, np.floor(world[:, :2] / self.cell).astype(int).tolist())):
            entry = self.cells.get((i, j))
            if entry is None:
                self.cells[(i, j)] = [1, stamp, stamp]
            else:
                entry[0] += 1
                entry[2] = stamp

    def to_dict(self) -> dict:
        return {"cell": self.cell, "cells": [[i, j, n, round(a, 3), round(b, 3)]
                                             for (i, j), (n, a, b) in sorted(self.cells.items())]}


def coverage(record: dict, sightings: int, seconds: float) -> float:
    """The coverage of a scene (module docstring) from its state's ``coverage`` record; NaN when no frame measured
    anything."""
    cells = record["cells"]
    if not cells:
        return math.nan
    return sum(1 for _, _, n, a, b in cells if n >= sightings and b - a >= seconds) / len(cells)
