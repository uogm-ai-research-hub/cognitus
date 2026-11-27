"""Which cells of the floor plan the frames measured, and when a cell counts as covered (``floorplan.py``)."""

import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from floorplan import FloorPlan, coverage  # noqa: E402

# a level camera 1 m above the floor (the map's z = 0) looking along +x, 100 x 80 pixels
OPTICAL = np.column_stack([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
POSE = (0.0, 0.0, 1.0, *Rotation.from_matrix(OPTICAL).as_quat())
CAMERA = (100.0, 0.0, 49.5, 0.0, 100.0, 39.5, 0.0, 0.0, 1.0)
TRUSTED = (0.3, 3.5)


def wall(at):
    return np.full((80, 100), at, dtype=np.float32)


def test_a_wall_ahead_is_measured_in_the_cells_of_its_foot_and_covered_once_seen_as_long_as_an_object_must_be():
    c = FloorPlan(TRUSTED)
    for k in range(3):
        c.add(0.3 * k, wall(2.0), CAMERA, POSE, 1.0)
    cells = {(i, j) for i, j, *_ in c.to_dict()["cells"]}
    assert {i for i, _ in cells} == {20} and {j for _, j in cells} == set(range(-10, 10))   # x 2.0 m, y -1 to 1 m
    assert coverage(c.to_dict(), 4, 1.0) == 0.0                  # three frames: fewer than the map's four
    c.add(0.9, wall(2.0), CAMERA, POSE, 1.0)
    assert coverage(c.to_dict(), 4, 1.0) == 0.0                  # four frames within 0.9 s: shorter than a second
    c.add(1.2, wall(2.0), CAMERA, POSE, 1.0)
    assert coverage(c.to_dict(), 4, 1.0) == 1.0


def test_nothing_is_measured_beyond_the_trusted_range_above_the_door_height_or_before_the_floor_is_known():
    c = FloorPlan(TRUSTED)
    c.add(0.0, wall(2.0), CAMERA, POSE, math.nan)                # the floor not measured yet
    c.add(0.3, wall(4.0), CAMERA, POSE, 1.0)                     # beyond 3.5 m
    c.add(0.6, wall(2.0), CAMERA, POSE, 3.0)                     # the floor 3 m below: the wall lies above 2 m
    assert c.to_dict()["cells"] == [] and math.isnan(coverage(c.to_dict(), 4, 1.0))
    c.add(0.9, wall(2.0), CAMERA, POSE, math.nan)                # the floor last measured 3 m below carries over
    assert c.to_dict()["cells"] == []
    c.add(1.2, wall(2.0), CAMERA, POSE, 1.0)
    c.add(1.5, wall(2.0), CAMERA, POSE, math.nan)                # now 1 m below, carried over
    assert {n for _, _, n, _, _ in c.to_dict()["cells"]} == {2}
