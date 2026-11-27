"""The ARKitScenes reader (``arkitscenes.py``) on a tiny synthetic scan written as Apple writes one: colour and depth
paired by time, depth brought to the colour image by nearest neighbour without unreliable readings, the pose put in
the product's convention, the boxes in the same map."""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arkitscenes import _upright, boxes, frames  # noqa: E402
from rgbd import RGBDFrame  # noqa: E402
from cognitus_spatial.pipeline import place_in_world  # noqa: E402

VIDEO = "40000001"
COLOUR = ("100.000", "100.033", "100.067", "100.100", "100.300")
DEPTH = ("100.000", "100.017", "100.033", "100.050", "100.100", "100.117", "100.300")   # 100.067 has none
POSES = ((100.000, 0.0, (1.0, 2.0, 1.5)), (100.100, 30.0, (1.2, 2.0, 1.5)))           # time, yaw (deg), centre


def level_camera(yaw_deg):
    """The optical frame's axes in a z-up world (columns) for a level camera looking along +x turned by ``yaw_deg``."""
    a = math.radians(yaw_deg)
    forward, left = np.array([math.cos(a), math.sin(a), 0.0]), np.array([-math.sin(a), math.cos(a), 0.0])
    return np.column_stack([-left, [0.0, 0.0, -1.0], forward])


def write_scan(root, annotation=None, camera=None):
    """``camera(yaw)``: the optical frame's axes in the world, a level camera held upright unless given."""
    camera = camera or level_camera
    scan = root / VIDEO
    for folder in ("vga_wide", "vga_wide_intrinsics", "lowres_depth", "confidence"):
        (scan / folder).mkdir(parents=True)
    for k, stamp in enumerate(COLOUR):
        cv2.imwrite(str(scan / "vga_wide" / f"{VIDEO}_{stamp}.png"), np.full((30, 40, 3), k, dtype=np.uint8))
        (scan / "vga_wide_intrinsics" / f"{VIDEO}_{stamp}.pincam").write_text("40 30 50 50 20 15")
    rows, cols = np.mgrid[0:12, 0:16]
    confidence = np.full((12, 16), 2, dtype=np.uint8)
    confidence[0, :] = 1
    confidence[1, 0] = 0
    for stamp in DEPTH:
        cv2.imwrite(str(scan / "lowres_depth" / f"{VIDEO}_{stamp}.png"), (1000 + 20 * rows + cols).astype(np.uint16))
        cv2.imwrite(str(scan / "confidence" / f"{VIDEO}_{stamp}.png"), confidence)
    lines = []
    for time, yaw, centre in POSES:        # world to camera, the axis-angle by Apple's own call (cv2.Rodrigues)
        to_camera = camera(yaw).T
        rotvec = cv2.Rodrigues(to_camera)[0].ravel()
        lines.append(" ".join(str(v) for v in (time, *rotvec, *(-to_camera @ np.asarray(centre)))))
    (scan / "lowres_wide.traj").write_text("\n".join(lines) + "\n")
    (scan / f"{VIDEO}_3dod_annotation.json").write_text(json.dumps(annotation or {"skipped": False, "data": []}))
    return scan


def test_colour_frames_pair_with_depth_taken_with_them_and_a_pose_within_the_trajectory(tmp_path):
    scan = write_scan(tmp_path)
    got = list(frames(scan))
    assert [f.index for f in got] == [0, 1, 3]          # 100.067: depth 17 ms away; 100.300: after the last pose
    assert [round(f.stamp, 3) for f in got] == [0.0, 0.033, 0.1]
    assert [f.bgr[0, 0, 0] for f in got] == [0, 1, 3]
    assert [f.index for f in frames(scan, every_s=0.05)] == [0, 3]


def test_depth_takes_the_depth_pixel_each_colour_pixel_falls_in_and_drops_unconfident_readings(tmp_path):
    frame = next(frames(write_scan(tmp_path)))
    depth = frame.depth_m
    assert depth.shape == (30, 40) and depth.dtype == np.float32
    assert np.isnan(depth[0:2]).all()                    # depth row 0: confidence 1
    assert np.isnan(depth[2:5, 0:2]).all() and not np.isnan(depth[2:5, 2]).any()   # depth pixel (1, 0): confidence 0
    # colour pixel centre (u + 0.5) / 2.5 in depth pixels: u 1 -> 0, u 2 -> 1, u 39 -> 15; v 5 -> 2, v 29 -> 11
    assert depth[5, 1] == pytest.approx(1.040) and depth[5, 2] == pytest.approx(1.041)
    assert depth[29, 39] == pytest.approx(1.235)
    kept = np.unique(depth[~np.isnan(depth)])
    assert np.isin(np.round(kept * 1000), 1000 + 20 * np.arange(12)[:, None] + np.arange(16)).all()   # no blending


def test_a_known_world_point_comes_back_at_its_pixel_through_the_products_pose_convention(tmp_path):
    first, second, last = frames(write_scan(tmp_path))
    fx, _, cx, _, fy, cy, _, _, _ = first.camera_matrix
    assert (fx, fy, cx, cy) == (50.0, 50.0, 19.5, 14.5)    # pincam origin at the corner, a pixel's centre at its index
    # 3 m ahead of the first camera, 0.5 m to its right, 0.2 m below it: camera point (0.5, 0.2, 3)
    world = np.array([1.0 + 3.0, 2.0 - 0.5, 1.5 - 0.2])
    u, v = fx * 0.5 / 3 + cx, fy * 0.2 / 3 + cy
    seen = SimpleNamespace(objects=[SimpleNamespace(position=((u - cx) / fx * 3, (v - cy) / fy * 3, 3.0))])
    place_in_world(seen, first.pose[:3], first.pose[3:])
    assert np.allclose(seen.objects[0].world, world)
    assert (u, v) == pytest.approx((27.8333, 17.8333), abs=1e-3)
    # between the two poses: a third of the way at 100.033 (interpolated), the second pose at 100.100
    for frame, w in ((second, 0.33), (last, 1.0)):
        ahead = SimpleNamespace(objects=[SimpleNamespace(position=(0.0, 0.0, 1.0))])
        place_in_world(ahead, frame.pose[:3], frame.pose[3:])
        forward = np.asarray(ahead.objects[0].world) - np.asarray(frame.pose[:3])
        assert math.degrees(math.atan2(forward[1], forward[0])) == pytest.approx(30.0 * w, abs=1e-6)
        assert forward[2] == pytest.approx(0.0, abs=1e-9)
        assert frame.pose[:3] == pytest.approx((1.0 + 0.2 * w, 2.0, 1.5))


def world_points(frame):
    """Every pixel with depth back-projected through the frame's camera matrix and pose: (n x 3), sorted."""
    fx, _, cx, _, fy, cy, _, _, _ = frame.camera_matrix
    v, u = np.nonzero(np.isfinite(frame.depth_m))
    z = frame.depth_m[v, u].astype(float)
    camera = np.column_stack([(u - cx) / fx * z, (v - cy) / fy * z, z])
    world = Rotation.from_quat(frame.pose[3:]).apply(camera) + frame.pose[:3]
    return world[np.lexsort(np.round(world, 6).T)]


@pytest.mark.parametrize("turns, shape", [(1, (40, 30)), (2, (30, 40)), (3, (40, 30))])
def test_a_turned_frame_sees_the_same_world_points(tmp_path, turns, shape):
    recorded = next(frames(write_scan(tmp_path)))
    turned = RGBDFrame(0.0, 0, *_upright(recorded.bgr, recorded.depth_m, recorded.camera_matrix, recorded.pose, turns))
    assert turned.bgr.shape[:2] == turned.depth_m.shape == shape
    assert np.isnan(turned.depth_m).sum() == np.isnan(recorded.depth_m).sum()
    assert np.allclose(world_points(turned), world_points(recorded), atol=1e-9)
    if turns == 1:          # a clockwise quarter turn of a 30-pixel-high image: (u, v) goes to (29 - v, u)
        assert turned.depth_m[2, 29 - 5] == recorded.depth_m[5, 2]


def test_a_scan_held_on_its_side_is_turned_upright_by_gravity(tmp_path):
    def sideways(yaw):      # the image's right points up: a quarter turn counter-clockwise brings it upright
        a = math.radians(yaw)
        right = np.array([math.sin(a), -math.cos(a), 0.0])
        return np.column_stack([[0.0, 0.0, 1.0], right, np.cross([0.0, 0.0, 1.0], right)])

    assert next(frames(write_scan(tmp_path / "upright"))).bgr.shape[:2] == (30, 40)
    frame = next(frames(write_scan(tmp_path / "sideways", camera=sideways)))
    assert frame.bgr.shape[:2] == (40, 30)
    assert Rotation.from_quat(frame.pose[3:]).inv().apply([0.0, 0.0, 1.0]) == pytest.approx([0.0, -1.0, 0.0], abs=1e-9)


def test_boxes_keep_apples_corners_in_the_same_map(tmp_path):
    axes = [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0]         # rows: the box's axes, turned 90 degrees about z
    item = {"label": "TV_Monitor", "segments": {"obbAligned": {
        "centroid": [1.0, 2.0, 0.5], "axesLengths": [2.0, 1.0, 0.4], "normalizedAxes": axes}}}
    scan = write_scan(tmp_path, {"skipped": False, "data": [item]})
    (box,) = boxes(scan)
    assert box.label == "tv monitor"
    assert np.allclose(box.rotation[:, 0], [0, 1, 0]) and np.allclose(box.rotation[:, 2], [0, 0, 1])
    corners = box.corners()
    assert np.allclose(np.ptp(corners, axis=0), [1.0, 2.0, 0.4])
    # Apple's compute_box_3d (box_utils.py:38-59): rotmat transposed times the half-length corners, plus the centroid
    l, h, w = 1.0, 0.5, 0.2
    local = np.array([[l, l, -l, -l, l, l, -l, -l], [h, -h, -h, h, h, -h, -h, h], [w, w, w, w, -w, -w, -w, -w]])
    apple = (np.reshape(axes, (3, 3)).T @ local).T + [1.0, 2.0, 0.5]
    assert np.allclose(np.unique(np.round(corners, 9), axis=0), np.unique(np.round(apple, 9), axis=0))
    for bit, length in ((4, 2.0), (2, 1.0), (1, 0.4)):              # corners one bit apart share an edge
        assert np.allclose(np.linalg.norm(corners - corners[np.arange(8) ^ bit], axis=1), length)


def test_a_skipped_scan_has_no_ground_truth(tmp_path):
    with pytest.raises(ValueError):
        boxes(write_scan(tmp_path, {"skipped": True, "data": []}))
