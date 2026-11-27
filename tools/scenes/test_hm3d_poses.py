"""The pure functions of ``hm3d_poses.py`` (no simulator): the camera's conventions, the cylinder that scores every
yaw at once, the search and the depth encoding."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hm3d_poses as hp  # noqa: E402


def test_intrinsics_square_pixels_centred():
    k = hp.intrinsics(1920, 1080, 90.0)
    assert k[0, 0] == pytest.approx(960.0) and k[1, 1] == pytest.approx(960.0)
    assert (k[0, 2], k[1, 2]) == (959.5, 539.5)


def test_rotation_yaw_turns_left_and_pitch_looks_up():
    forward = np.array([0.0, 0.0, -1.0])
    assert hp.camera_rotation(90.0) @ forward == pytest.approx([-1.0, 0.0, 0.0], abs=1e-12)
    assert hp.camera_rotation(0.0, 30.0) @ forward == pytest.approx([0.0, 0.5, -math.sqrt(3) / 2], abs=1e-12)
    w, x, y, z = hp.quaternion_wxyz(hp.camera_rotation(90.0))
    assert (w, x, y, z) == pytest.approx([math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0])


def test_optical_frame_looks_forward_with_y_down():
    m = hp.optical_to_world([1.0, 2.0, 3.0], hp.camera_rotation(90.0))
    assert m[:3, 2] == pytest.approx([-1.0, 0.0, 0.0], abs=1e-12)          # optical z: where the camera looks
    assert m[:3, 1] == pytest.approx([0.0, -1.0, 0.0], abs=1e-12)          # optical y: down
    assert m[:3, 3] == pytest.approx([1.0, 2.0, 3.0])
    assert np.linalg.det(m[:3, :3]) == pytest.approx(1.0)


def test_area_downsample():
    img = np.arange(4 * 6 * 1, dtype=np.uint8).reshape(4, 6, 1)
    out = hp.area_downsample(img, 2)
    assert out.shape == (2, 3, 1) and out[0, 0, 0] == pytest.approx((0 + 1 + 6 + 7) / 4)
    with pytest.raises(ValueError):
        hp.area_downsample(img, 4)


def world(direction):
    """A smooth panorama painted on the directions: colour from the azimuth (positive to the left of -z) and the
    elevation."""
    az = np.arctan2(-direction[..., 0], -direction[..., 2])
    el = np.arctan2(direction[..., 1], np.hypot(direction[..., 0], direction[..., 2]))
    return np.stack([np.sin(az) + 0.3 * np.sin(3 * az + 1.0), np.cos(2 * az) * np.cos(el), el], axis=-1)


def pinhole(width, height, yaw_deg):
    """The image of :func:`world` seen by a 90-degree camera at ``yaw_deg`` (integer pixel centres)."""
    k = hp.intrinsics(width, height, 90.0)
    u, v = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    cam = np.stack([(u - k[0, 2]) / k[0, 0], -(v - k[1, 2]) / k[1, 1], -np.ones_like(u)], axis=-1)
    return world(cam @ hp.camera_rotation(yaw_deg).T)


def test_cylinder_recovers_yaw():
    coords_q = hp.cylinder_coords(240, 135)
    coords_r = hp.cylinder_coords(240, 240)
    panorama = np.concatenate([hp.to_cylinder(pinhole(240, 240, 90.0 * i), coords_r) for i in range(4)], axis=1)
    assert panorama.shape[1] == 720
    for yaw in (0.0, 37.5, 181.0, 300.5):
        errors = hp.yaw_errors(hp.to_cylinder(pinhole(240, 135, yaw), coords_q), panorama)
        assert np.argmin(errors) * hp.YAW_STEP_DEG == pytest.approx(yaw)
        assert errors.min() < 0.01 * np.median(errors)


def test_yaw_errors_is_the_direct_sum():
    rng = np.random.default_rng(0)
    pano, query = rng.random((5, 40, 3)), rng.random((5, 7, 3))
    errors = hp.yaw_errors(query, pano)
    for s in (0, 13, 38):
        direct = np.mean((query - pano[:, (np.arange(7) + s) % 40]) ** 2)
        assert errors[s] == pytest.approx(direct)


def test_cylinder_stays_inside_the_frame():
    with pytest.raises(ValueError):
        hp.cylinder_coords(240, 135, t_max=0.6)


def test_thin_keeps_one_point_per_cell():
    pts = np.array([[0.01, 0.0, 0.01], [0.1, 0.0, 0.1], [0.3, 0.0, 0.1], [0.01, 2.0, 0.01]])
    assert hp.thin(pts, 0.25, 0.5).tolist() == pts[[0, 2, 3]].tolist()


def test_pose_matrix_round_trip_and_move():
    pose = np.array([0.5, 1.2, -2.0, 33.0, 4.0, -2.0])
    assert hp.pose_from_matrix(hp.optical_to_world(pose[:3], hp.camera_rotation(*pose[3:]))) == pytest.approx(pose)
    forward = hp.move([0, 1, 0, 90.0, 0, 0], [0, 0, 0.5, 0, 0, 0])          # optical z: where the camera looks
    assert forward == pytest.approx([-0.5, 1, 0, 90.0, 0, 0], abs=1e-12)
    turned = hp.move([0, 1, 0, 10.0, 0, 0], [0, 0, 0, 0, -math.radians(5.0), 0])  # about optical y (down): left
    assert turned == pytest.approx([0, 1, 0, 15.0, 0, 0], abs=1e-9)


def wall(pose, width=320, height=180):
    """Grey image and planar depth of a textured wall at world z = -3 seen from ``pose``."""
    k = hp.intrinsics(width, height)
    m = hp.optical_to_world(pose[:3], hp.camera_rotation(*pose[3:]))
    v, u = np.mgrid[0:height, 0:width].astype(float)
    rays = np.stack([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(u)], axis=-1) @ m[:3, :3].T
    t = (-3.0 - m[2, 3]) / rays[..., 2]
    x, y = m[0, 3] + t * rays[..., 0], m[1, 3] + t * rays[..., 1]
    grey = 128 + 50 * np.sin(4 * x) * np.cos(3 * y) + 30 * np.sin(2.3 * x + 1.7 * y + 0.5) + 20 * np.cos(9 * x)
    return grey.astype(np.float32), t.astype(np.float32)


def test_direct_alignment_converges_on_a_wall():
    truth = np.array([0.1, 1.0, 0.2, 5.0, 2.0, -1.0])
    target, _ = wall(truth)
    k, pixels = hp.intrinsics(320, 180), (slice(None), slice(None))
    pose = truth + [0.01, -0.008, 0.012, 0.3, -0.2, 0.25]
    first = None
    for _ in range(15):
        grey, depth = wall(pose)
        delta, cost = hp.twist_step(grey, depth, target, k, pixels)
        first = cost if first is None else first
        pose = hp.move(pose, delta)
    assert hp.twist_step(*wall(pose), target, k, pixels)[1] < 1e-4 * first
    assert pose[3:] == pytest.approx(truth[3:], abs=0.01) and pose[:3] == pytest.approx(truth[:3], abs=1e-3)


def test_acceptance_rule():
    assert hp.match_ratio(0.1, [4.0, 2.0]) == pytest.approx(0.05)
    assert hp.accepted(0.05, [2.0] * 12)
    assert hp.accepted(0.9, [2.0] * 12)                            # a rendering floor: perturbed poses still worse
    assert not hp.accepted(1.5, [2.0] * 12)                        # a perturbed pose nearly as good
    assert not hp.accepted(0.0, [0.0] * 12)                        # an image the pose does not change


def test_pose_record_agent_below_camera():
    r = hp.pose_record(7, [1.0, 2.0, 3.0, 90.0, 0.0, 0.0], 1.0)
    assert r["rgb"] == "00007-rgb.png" and r["depth"] == "00007-depth.png"
    assert r["agent_position"] == pytest.approx([1.0, 1.0, 3.0])
    assert np.array(r["camera_to_world"])[:3, 2] == pytest.approx([-1.0, 0.0, 0.0], abs=1e-8)


def test_perturbations():
    out = hp.perturbations([1, 2, 3, 10, 0, 0], 0.01, 0.1)
    assert len(out) == 12
    assert out[0].tolist() == [1.01, 2, 3, 10, 0, 0] and out[7].tolist() == [1, 2, 3, 9.9, 0, 0]


def test_depth_png_millimetres():
    d = np.array([[0.0, 1.2344, np.nan], [70.0, 0.0004, 2.5]])
    assert hp.depth_png(d).tolist() == [[0, 1234, 0], [0, 0, 2500]]


def test_steps_between_accepted_frames():
    rows = [hp.pose_record(k, pose, 1.0) for k, pose in enumerate(
        [[0, 1, 0, 170.0, 0, 0], [0, 1, 0, -175.0, 0, 0], [0.15, 1, -0.2, -175.0, 0, 0], [9, 1, 9, 0, 0, 0]])]
    for r, ok in zip(rows, (True, True, True, False)):
        r["accepted"] = ok
    distance, turn, index = hp.steps(rows)
    assert distance == pytest.approx([0.0, 0.25]) and turn == pytest.approx([15.0, 0.0]) and index == [1, 2]
    assert hp.step(rows[0], rows[1]) == pytest.approx((0.0, 15.0))
    assert [len(v) for v in hp.steps(rows[2:])] == [0, 0, 0]
    assert hp.modes(np.array([0.25, 0.2501, 0.0, 0.25]), 3) == [[0.25, 3], [0.0, 1]]


def test_failed_chains():
    poses = [[0, 1, 0, 0.0, 0, 0], [0, 1, 0, 15.0, 0, 0], [0, 1, 0, 30.0, 0, 0], [0, 1, 0, 45.0, 0, 0],
             [0, 1, 0, 45.0, 0, 0], [0, 1, 0, 52.0, 0, 0]]
    rows = [hp.pose_record(k, pose, 1.0) for k, pose in enumerate(poses)]
    for r, ok in zip(rows, (True, False, False, True, True, False)):
        r["accepted"] = ok
        r["match"] = {"error": 1.0, "ratio": 0.6, "perturbed_min": 2.0}
    out = hp.failed_chains("e", rows, 0.25, 15.0)
    assert [r["index"] for r in out] == [1, 2, 5]
    assert out[0]["chain"] == [1, 2] and out[0]["chain_anchors"] == 2 and out[0]["chain_steps_one_action"]
    assert out[2]["chain"] == [5, 5] and out[2]["chain_anchors"] == 1 and not out[2]["chain_steps_one_action"]


def test_one_action():
    distance = np.array([0.2501, 0.0002, 0.003, 0.28, 0.12, 0.25, 0.0, 0.249])
    turn = np.array([0.001, -15.002, 14.95, 0.0, 0.0, 15.0, 0.0, 0.0])
    assert hp.actions(distance, turn) == (0.25, 15.0)
    assert hp.one_action(distance, turn, 0.25, 15.0).tolist() == [True, True, True, False, False, False, False, True]
    assert hp.one_action(distance, turn, 0.2, 10.0).tolist() == [False] * 8
    assert hp.actions(np.array([0.0, 0.0]), np.array([10.0, -10.0])) == (None, 10.0)
    assert hp.one_action(np.array([0.2, 0.0]), np.array([0.0, 10.0]), None, 10.0).tolist() == [False, True]
