"""Tests for :mod:`cognitus_spatial.back_projection`: the back-projected box centre (paper 02, Eq. (3))."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cognitus_spatial.back_projection import (
    back_project,
    back_project_centroid,
    make_intrinsics,
)


def project(point, K):
    """The forward pinhole projection ``(u, v, Z)``, for the round trip."""
    X, Y, Z = point
    return K[0, 0] * X / Z + K[0, 2], K[1, 1] * Y / Z + K[1, 2], Z


def test_make_intrinsics_known_hfov() -> None:
    """For a 90 ° HFOV, ``fx == fy == width / 2``.  Principal point at the centre."""
    K = make_intrinsics(640, 480, hfov_deg=90.0)
    assert K.shape == (3, 3)
    assert K[0, 0] == pytest.approx(640.0 / 2.0)
    assert K[1, 1] == pytest.approx(640.0 / 2.0)
    assert K[0, 2] == pytest.approx(319.5)
    assert K[1, 2] == pytest.approx(239.5)
    assert K[2, 2] == pytest.approx(1.0)


def test_make_intrinsics_60deg() -> None:
    """At 60 ° HFOV, ``fx == width / (2 tan 30°) ≈ width * sqrt(3) / 2``."""
    K = make_intrinsics(640, 480, hfov_deg=60.0)
    expected_fx = (640.0 / 2.0) / math.tan(math.radians(30.0))
    assert K[0, 0] == pytest.approx(expected_fx, rel=1e-9)
    assert K[1, 1] == pytest.approx(expected_fx, rel=1e-9)


def test_make_intrinsics_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        make_intrinsics(0, 480)
    with pytest.raises(ValueError):
        make_intrinsics(640, -1)
    with pytest.raises(ValueError):
        make_intrinsics(640, 480, hfov_deg=0.0)
    with pytest.raises(ValueError):
        make_intrinsics(640, 480, hfov_deg=180.0)


def test_back_project_round_trip() -> None:
    """Projecting then back-projecting recovers the original 3D point."""
    K = make_intrinsics(640, 480, hfov_deg=70.0)
    points = [
        (0.0, 0.0, 1.5),     # principal axis, mid range
        (0.10, -0.20, 0.50),  # close, off-axis
        (-0.40, 0.05, 2.80),  # far, off-axis
        (0.001, 0.0, 0.30),   # near sensor minimum
    ]
    for X, Y, Z in points:
        u, v, d = project((X, Y, Z), K)
        X2, Y2, Z2 = back_project(u, v, d, K)
        assert X2 == pytest.approx(X, abs=1e-9)
        assert Y2 == pytest.approx(Y, abs=1e-9)
        assert Z2 == pytest.approx(Z, abs=1e-12)


def test_back_project_principal_axis() -> None:
    """A pixel at the principal point back-projects to ``(0, 0, d)``."""
    K = make_intrinsics(640, 480, hfov_deg=60.0)
    cx, cy = K[0, 2], K[1, 2]
    X, Y, Z = back_project(cx, cy, 1.20, K)
    assert X == pytest.approx(0.0, abs=1e-12)
    assert Y == pytest.approx(0.0, abs=1e-12)
    assert Z == pytest.approx(1.20)


def test_back_project_invalid_K() -> None:
    """The function rejects malformed intrinsics."""
    with pytest.raises(ValueError):
        back_project(100.0, 100.0, 1.0, np.eye(2))
    bad_K = np.zeros((3, 3))
    bad_K[2, 2] = 1.0
    with pytest.raises(ValueError):
        back_project(100.0, 100.0, 1.0, bad_K)


def test_back_project_centroid_array_form() -> None:
    """``back_project_centroid`` returns a length-3 NumPy array."""
    K = make_intrinsics(640, 480)
    bbox = (100.0, 50.0, 200.0, 150.0)  # centre at (150, 100)
    p = back_project_centroid(bbox, depth_value=1.0, K=K)
    assert isinstance(p, np.ndarray)
    assert p.shape == (3,)
    expected = back_project(150.0, 100.0, 1.0, K)
    np.testing.assert_allclose(p, expected, atol=1e-12)

