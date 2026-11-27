"""The abstention paper's figure 1 (``answerability_coverage.py``) on hand-made data: covered cells, the floor under the
camera, the walls' direction and the plan's turn, the cells and the structure drawn where they lie, a frame's fan, the
distance to a footprint, the coverage colours, and the question decided as the layer decides, with its named search,
without and with the coverage gate."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from answerability_coverage import (COVERED, CUT, FAINT, FAINT_OPACITY, MEASURED, SOLID, STRUCTURE,  # noqa: E402
                                    PlanFrame, covered_cells, decisions, fan, floor_height, floor_layer, nearest_on,
                                    plan_turn, search_place, turn, wall_angle)
from test_pointcloud import DICHROMACY, lab, srgb_linear  # noqa: E402

# cells (i, j, frames, first stamp, last stamp): covered; too few frames; enough frames but under a second
PLAN = {"cell": 0.1, "cells": [[0, 0, 4, 0.0, 1.0], [-1, 2, 3, 0.0, 5.0], [3, -1, 9, 2.0, 2.5]]}


def walls(width: float, depth: float, degrees: float, step: float = 0.005) -> np.ndarray:
    """The outline of a width x depth room, turned by ``degrees``, as points along the floor."""
    s, t = np.arange(0, width, step), np.arange(0, depth, step)
    outline = np.vstack([np.column_stack([s, 0 * s]), np.column_stack([s, 0 * s + depth]),
                         np.column_stack([0 * t, t]), np.column_stack([0 * t + width, t])])
    return turn(outline, degrees)


def test_covered_cells_need_both_the_frames_and_the_time():
    assert covered_cells(PLAN, 4, 1.0).tolist() == [True, False, False]


def test_the_floor_is_the_fullest_band_under_the_camera_not_a_ceiling_or_a_stray_point():
    rng = np.random.default_rng(0)
    floor = np.column_stack([rng.uniform(0, 4, (3000, 2)), rng.normal(-0.58, 0.004, 3000)])
    ceiling = np.column_stack([rng.uniform(0, 4, (5000, 2)), np.full(5000, 1.9)])
    table = np.column_stack([rng.uniform(0, 1, (800, 2)), np.full(800, -0.1)])
    stray = np.array([[1.0, 1.0, -0.9]])
    assert abs(floor_height(np.vstack([floor, ceiling, table, stray]), 0.2) + 0.58) < 0.01


def test_the_walls_direction_is_found_and_turned_onto_the_image_sides_wide_with_the_object_left():
    room = walls(6.0, 3.0, 23.0)
    assert abs(wall_angle(room) - 23.0) <= 1.0
    sofa = turn(np.array([[5.5, 1.5]]), 23.0)[0]                      # near the room's far short wall
    degrees = plan_turn(wall_angle(room), room, sofa)
    uv = turn(room, degrees)
    width, height = uv.max(axis=0) - uv.min(axis=0)
    assert width > 1.9 * height
    assert turn(sofa[None], degrees)[0, 0] < uv[:, 0].mean()


def test_cells_are_drawn_where_they_lie_with_the_cut_solid_lower_things_faint_and_unmeasured_space_white():
    wall = np.tile([0.41, -0.15, CUT[0] + 0.1], (SOLID, 1))           # stands in the plan's cut
    table = np.tile([0.41, 0.31, CUT[0] - 0.4], (SOLID, 1))           # as many points, all below the cut
    crumb = np.tile([0.25, 0.25, CUT[0] + 0.1], (FAINT - 1, 1))       # too few to draw
    structure = np.vstack([wall, table, crumb])
    frame = PlanFrame(0.0, -0.2, 0.4, 100.0, (70, 60))               # x from -0.2 to 0.5 m, y from -0.2 to 0.4 m
    image = floor_layer(frame, PLAN, 4, 1.0, structure)
    ss = image.shape[1] / frame.size[0]

    def at(x, y):
        col, row = frame.pixels(np.array([[x, y]]), 1)[0] * ss
        return image[int(row), int(col)].round()

    assert at(0.05, 0.05).tolist() == list(COVERED)
    assert at(-0.05, 0.25).tolist() == list(MEASURED)
    assert at(0.25, 0.25).tolist() == [255, 255, 255]
    assert at(0.41, -0.15).tolist() == list(STRUCTURE)
    faint = 255 * (1 - FAINT_OPACITY) + np.asarray(STRUCTURE) * FAINT_OPACITY
    assert np.allclose(at(0.41, 0.31), faint, atol=1)
    assert frame.inches((-0.2, -0.2)) == [0.0, 0.0] and frame.inches((0.5, 0.4)) == [round(70 / 300, 3), 0.2]


def test_a_fan_spans_only_the_directions_the_depth_measured_out_to_the_farthest_point():
    optical_to_map = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)   # looking along the map's +x
    pose = (1.0, 2.0, 1.2, *Rotation.from_matrix(optical_to_map).as_quat())
    width, height, f = 80, 60, 40.0
    camera = (f, 0.0, width / 2, 0.0, f, height / 2, 0.0, 0.0, 1.0)
    depth = np.full((height, width), 2.0)
    depth[:, : width // 2] = np.nan                                  # nothing measured left of the optical axis
    points = fan(depth, camera, pose)
    assert np.allclose(points[0], (1.0, 2.0))
    flat = points[1:] - points[0]
    bearing = np.degrees(np.arctan2(flat[:, 1], flat[:, 0]))
    assert (bearing <= 2.0).all() and bearing.min() < -40.0           # the right half only: towards -y
    reach = np.hypot(flat[:, 0], flat[:, 1])
    assert reach.max() <= 2.0 / math.cos(math.atan(width / 2 / f)) + 1e-6 and reach.min() >= 2.0 - 1e-6


def test_the_distance_to_a_footprint_is_along_the_floor_and_zero_inside():
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    distance, point = nearest_on(square, (3.0, 0.5, 1.4))
    assert math.isclose(distance, 2.0) and np.allclose(point, (1.0, 0.5))
    assert nearest_on(square, (0.5, 0.5))[0] == 0.0


def test_coverage_colours_stay_apart_for_colour_blind_viewers():
    for matrix in DICHROMACY.values():
        covered, measured = (lab(np.clip(np.array(matrix) @ srgb_linear(c), 0, 1)) for c in (COVERED, MEASURED))
        assert np.linalg.norm(covered - measured) >= 60


def scan_state(seen):
    """A scan's state: a chair in the map, half of the floor plan covered, one keyframe that saw ``seen``."""
    chair = {"label": "chair", "alternatives": [], "position": [0.0, 0.0, 0.4], "size": [0.5, 0.9], "whole": True,
             "holder": -1, "holder_kind": "floor", "sightings": 9}
    return {"objects": {"1": chair}, "colours": {}, "held": [], "ended": [], "against": [],
            "floor_plan": {"cell": 0.1, "cells": [[0, 0, 5, 0.0, 2.0], [0, 1, 1, 0.0, 0.0]]},
            "views": [{"t": 12.0, "seen": seen}]}


def test_the_question_is_decided_with_the_named_search_without_and_with_the_gate():
    sofa = {"label": "sofa", "confidence": 0.31, "object": None, "position": [2.0, 0.5, 0.4], "size": [1.8, 0.8],
            "whole": False, "colours": None, "relations": []}
    labels, by_meaning = ["chair", "sofa"], lambda word: [word] if word in ("chair", "sofa") else []
    found = decisions(scan_state([sofa]), labels, "sofa", by_meaning, 0.73)      # coverage 0.5: not explored
    assert found["explored"] is False and found["explored_at"] == 0.73
    assert (found["without_gate"]["act"], found["without_gate"]["reason"]) == ("answer", "fits")
    assert (found["with_gate"]["act"], found["with_gate"]["reason"]) == ("answer", "unchecked")
    assert found["search"] == {"word": "sofa", "keyframes": 1, "found": True, "key": "v0.0", "view": 0,
                               "detection": 0, "t": 12.0, "label": "sofa", "confidence": 0.31,
                               "position": [2.0, 0.5, 0.4]}
    square = np.array([[1.5, 0.0], [2.5, 0.0], [2.5, 1.0], [1.5, 1.0]])
    placed = search_place(found["search"], square, 10.0)
    assert placed["t_s"] == 2.0 and placed["footprint_m"] == 0.0
    missed = decisions(scan_state([]), labels, "sofa", by_meaning, 0.73)
    assert (missed["without_gate"]["act"], missed["without_gate"]["reason"]) == ("correct", "absent")
    assert (missed["with_gate"]["act"], missed["with_gate"]["reason"]) == ("decline", "unexplored")
    assert missed["search"] == {"word": "sofa", "keyframes": 1, "found": False}
    assert search_place(missed["search"], square, 10.0) == missed["search"]
    assert decisions(scan_state([]), labels, "chair", by_meaning, 0.73)["search"] is None    # held: no search
    with pytest.raises(ValueError):
        decisions({k: v for k, v in scan_state([]).items() if k != "views"}, labels, "sofa", by_meaning, 0.73)
