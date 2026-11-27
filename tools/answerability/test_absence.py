"""What a frame shows of an annotated box, and why an annotated object of an absent kind was missed (``absence.py``)."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from absence import (CAUSES, cause, face_samples, footprint_covered, inside_box, separation,  # noqa: E402
                     shown_share)

# a level camera at the world's origin, 1 m above the floor, looking along +x of a z-up world (the optical frame's
# x right, y down, z ahead), and a 40 cm cube 3 m ahead of it
OPTICAL = np.column_stack([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
POSE = (0.0, 0.0, 1.0, *Rotation.from_matrix(OPTICAL).as_quat())
CAMERA = (100.0, 0.0, 49.5, 0.0, 100.0, 39.5, 0.0, 0.0, 1.0)            # 100 x 80 pixels
CUBE = (np.array([3.0, 0.0, 1.0]), np.full(3, 0.4), np.eye(3))
TRUSTED, NOISE = (0.3, 3.5), (0.0032, 0.0014)


def wall(at):
    return np.full((80, 100), at, dtype=np.float32)


def test_the_samples_cover_the_six_faces_with_outward_normals():
    points, normals = face_samples(*CUBE, spacing=0.1)
    local = points - CUBE[0]
    assert np.all(np.abs(local) <= 0.2 + 1e-9)
    assert np.allclose(np.abs(local[np.arange(len(local)), np.abs(normals).argmax(axis=1)]), 0.2)   # on its face
    assert np.all(np.einsum("ij,ij->i", normals, local) > 0) and np.allclose(np.linalg.norm(normals, axis=1), 1.0)
    assert len(points) == 6 * 5 * 5


def test_a_box_in_front_of_the_measured_surface_is_shown_and_one_behind_another_object_is_not():
    points, normals = face_samples(*CUBE)
    assert shown_share(points, normals, wall(3.2), CAMERA, POSE, TRUSTED, NOISE) == 1.0    # the room's wall behind
    assert shown_share(points, normals, wall(2.8), CAMERA, POSE, TRUSTED, NOISE) == 1.0    # its own front face
    assert shown_share(points, normals, wall(1.5), CAMERA, POSE, TRUSTED, NOISE) == 0.0    # something nearer hides it
    assert shown_share(points, normals, wall(np.nan), CAMERA, POSE, TRUSTED, NOISE) == 0.0  # no confident depth


def test_a_box_beyond_the_trusted_range_or_out_of_the_image_is_not_shown():
    far = (np.array([4.0, 0.0, 1.0]), np.full(3, 0.4), np.eye(3))
    points, normals = face_samples(*far)
    assert shown_share(points, normals, wall(4.5), CAMERA, POSE, TRUSTED, NOISE) == 0.0
    behind = (np.array([-3.0, 0.0, 1.0]), np.full(3, 0.4), np.eye(3))
    points, normals = face_samples(*behind)
    assert shown_share(points, normals, wall(3.2), CAMERA, POSE, TRUSTED, NOISE) == 0.0
    half_out = (np.array([3.0, -1.5, 1.0]), np.array([0.4, 1.0, 0.4]), np.eye(3))   # its right half off the image
    points, normals = face_samples(*half_out)
    share = shown_share(points, normals, wall(3.2), CAMERA, POSE, TRUSTED, NOISE)
    assert 0.2 < share < 0.6


def test_a_map_point_is_inside_a_turned_box_grown_by_the_margin():
    quarter = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    turned = (np.array([1.0, 1.0, 0.5]), np.array([1.0, 0.2, 1.0]), quarter)
    assert inside_box((1.0, 1.5, 0.5), *turned)            # 0.5 m along the box's first axis, now the world's y
    assert not inside_box((1.5, 1.0, 0.5), *turned)        # 0.5 m across its thin axis
    assert inside_box((1.13, 1.0, 0.5), *turned) and not inside_box((1.17, 1.0, 0.5), *turned)


@pytest.mark.parametrize("times, inside, expected", [
    ([], False, CAUSES[0]),
    ([1.0, 1.3, 1.6], True, CAUSES[1]),                    # three frames: fewer than the map's four sightings
    ([1.0, 1.1, 1.2, 1.3], False, CAUSES[1]),              # four frames within 0.3 s: shorter than a second
    ([1.0, 1.3, 1.6, 2.0], True, CAUSES[2]),
    ([1.0, 1.3, 1.6, 2.0], False, CAUSES[3]),
])
def test_a_missed_object_gets_the_first_cause_that_explains_it(times, inside, expected):
    assert cause(times, inside, 4, 1.0) == expected


def test_the_footprint_of_a_box_counts_the_cells_under_it_measured_long_enough():
    # a 40 cm cube centred at (3.0, 0.0): the 16 cells with centres under it, 8 of them covered, one measured briefly
    cells = [[i, j, 4, 0.0, 1.0] for i in range(28, 32) for j in range(-2, 0)] + [[28, 0, 3, 0.0, 2.0]]
    assert footprint_covered({"cell": 0.1, "cells": cells}, *CUBE, 4, 1.0) == 0.5
    assert footprint_covered({"cell": 0.1, "cells": []}, *CUBE, 4, 1.0) == 0.0


def test_separation_is_the_chance_a_positive_exceeds_a_negative():
    assert separation([1.0, 1.0], [0.0, 0.5]) == 1.0
    assert separation([1.0, 0.5], [0.5]) == 0.75
    assert np.isnan(separation([], [0.5]))
