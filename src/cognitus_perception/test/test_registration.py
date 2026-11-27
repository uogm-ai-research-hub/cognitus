"""Depth registered to the colour camera, checked on synthetic scenes with a known geometry (no ROS)."""

import numpy as np
import pytest

from cognitus_perception.registration import (FOOTPRINT_MARGIN_PX, QUADRANTS, DepthRegistration, Intrinsics,
                                              Rectifier, edge_alignment, extrinsics_problems)

IDENTITY = np.eye(3)
DEPTH = Intrinsics(64, 40, 48.0, 48.0, 31.5, 19.5)


def plane(cam: Intrinsics, z_mm: int) -> np.ndarray:
    return np.full((cam.height, cam.width), z_mm, dtype=np.uint16)


def numpy_register(reg: DepthRegistration, depth_mm: np.ndarray) -> np.ndarray:
    """The vectorised NumPy formulation the compiled kernel replaced: one row of footprint targets per depth pixel,
    written far to near so that the nearest surface is written last."""
    c = reg.color
    flat = depth_mm.reshape(-1)
    index = np.flatnonzero(flat)
    out = np.zeros(c.height * c.width + 1, dtype=np.uint16)
    z = flat[index].astype(np.float32)
    px, py, pz = (ray[index] * z + shift for ray, shift in zip(reg._rays, reg._shift))
    ahead = pz >= 0.5
    z, px, py, pz = z[ahead], px[ahead], py[ahead], pz[ahead]
    if z.size == 0:
        return out[:-1].reshape(c.height, c.width)
    inv = np.float32(1.0) / pz
    x, y = c.fx * px * inv + c.cx, c.fy * py * inv + c.cy
    scale = z * inv
    half_x = reg._half[0] * scale + np.float32(FOOTPRINT_MARGIN_PX)
    half_y = reg._half[1] * scale + np.float32(FOOTPRINT_MARGIN_PX)
    x0, y0 = np.ceil(x - half_x), np.ceil(y - half_y)
    x1, y1 = np.maximum(np.ceil(x + half_x), x0 + 1), np.maximum(np.ceil(y + half_y), y0 + 1)
    x0, x1 = np.clip(x0, 0, c.width).astype(np.int32), np.clip(x1, 0, c.width).astype(np.int32)
    y0, y1 = np.clip(y0, 0, c.height).astype(np.int32), np.clip(y1, 0, c.height).astype(np.int32)
    reach_x, reach_y = int((x1 - x0).max()), int((y1 - y0).max())
    targets = np.full((z.size, reach_y * reach_x), c.height * c.width, dtype=np.int32)
    corner = y0 * c.width + x0
    for dy in range(reach_y):
        for dx in range(reach_x):
            hit = (x0 + dx < x1) & (y0 + dy < y1)
            targets[hit, dy * reach_x + dx] = corner[hit] + (dy * c.width + dx)
    value = np.minimum(np.rint(pz), 65535).astype(np.uint16)
    order = np.argsort(value, kind="stable")[::-1]
    out[targets[order].reshape(-1)] = np.repeat(value[order], reach_y * reach_x)
    return out[:-1].reshape(c.height, c.width)


def test_the_compiled_kernel_gives_the_numpy_registration_bit_for_bit():
    # a Dabai-like pair: 640 x 400 depth, 640 x 480 colour, a 25 mm baseline and a few milliradians of rotation
    import cv2
    depth_cam = Intrinsics(640, 400, 452.0, 452.0, 320.5, 199.2)
    color_cam = Intrinsics(640, 480, 520.0, 519.0, 318.0, 242.0)
    rotation = cv2.Rodrigues(np.array([0.002, -0.003, 0.001]))[0].reshape(-1)
    reg = DepthRegistration(depth_cam, color_cam, rotation, [-0.025, 0.0003, 0.001])
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:400, 0:640]
    depth = (1500 + 800 * np.sin(xx / 60.0) + 300 * (yy / 400) + rng.normal(0, 8, xx.shape)).astype(np.uint16)
    depth[rng.random(depth.shape) < 0.1] = 0                              # holes
    depth[100:200, 200:300] = 700                                         # a near box: occlusion edges
    depth[300:320, 0:40] = 60000                                          # far readings beyond the image
    out = reg.register(depth)
    assert out.dtype == np.uint16 and np.array_equal(out, numpy_register(reg, depth))
    assert (out > 0).mean() > 0.8


def test_intrinsics_from_a_camera_info_k():
    k = [489.9, 0.0, 316.5, 0.0, 489.8, 210.6, 0.0, 0.0, 1.0]
    cam = Intrinsics.from_k(k, 640, 480)
    assert (cam.width, cam.height, cam.fx, cam.fy, cam.cx, cam.cy) == (640, 480, 489.9, 489.8, 316.5, 210.6)
    assert np.allclose(cam.matrix, np.array(k).reshape(3, 3))


def test_identical_cameras_reproduce_the_depth_image():
    depth = np.random.default_rng(0).integers(300, 3000, size=(DEPTH.height, DEPTH.width)).astype(np.uint16)
    depth[5:9, 10:20] = 0                                                  # holes stay holes
    out = DepthRegistration(DEPTH, DEPTH, IDENTITY, [0, 0, 0]).register(depth)
    assert out.dtype == np.uint16 and np.array_equal(out, depth)


def test_a_sideways_baseline_shifts_by_the_disparity_and_the_nearest_surface_wins():
    # wall at 2 m, a box at 1 m; colour camera 10 cm to the right of the depth camera (x_colour = x_depth - 0.1):
    # f * 0.1 / Z = 2.4 px for the wall and 4.8 px for the box, to the left in the colour image
    depth = plane(DEPTH, 2000)
    depth[10:30, 20:40] = 1000
    out = DepthRegistration(DEPTH, DEPTH, IDENTITY, [-0.1, 0, 0]).register(depth)
    box = np.argwhere(out == 1000)
    assert box[:, 0].min() == 10 and box[:, 0].max() == 29                # rows unchanged
    assert box[:, 1].min() == 15 and box[:, 1].max() == 34                # columns 20..39 moved by 4.8 px
    assert np.all(out[15, :15] == 2000)                                    # the box hides the wall it overlaps
    assert np.all(out[15, 35:37] == 0)                                     # wall the depth camera could not see
    assert np.all(out[15, 37:62] == 2000)                                  # columns 40..63 moved by 2.4 px
    assert np.all(out[:, 62:] == 0)                                       # outside the depth camera's view


def test_a_wider_colour_image_is_covered_without_gaps():
    # larger focal length and a taller image with an offset centre, as on the Dabai (640 x 400 depth, 640 x 480
    # colour): every colour pixel the plane reaches gets a reading, no striped gaps from the scale change
    color = Intrinsics(64, 48, 50.0, 50.0, 31.0, 23.0)
    out = DepthRegistration(DEPTH, color, IDENTITY, [-0.03, 0, 0]).register(plane(DEPTH, 1500))
    rows, cols = np.nonzero(out)
    covered = out[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    assert np.all(covered == 1500)
    # rows: the footprints of depth rows 0 .. 39 reach from 23 + 50 / 48 * (-0.5 - 19.5) - margin to
    # 23 + 50 / 48 * (39.5 - 19.5) + margin; the taller colour image keeps empty rows above and below
    top = 23 + 50 / 48 * -20.0 - FOOTPRINT_MARGIN_PX
    bottom = 23 + 50 / 48 * 20.0 + FOOTPRINT_MARGIN_PX
    assert rows.min() == int(np.ceil(top)) > 0 and rows.max() == int(np.ceil(bottom)) - 1 < color.height - 1


def test_a_sloped_noisy_surface_has_no_cracks():
    # a floor-like ramp with millimetre noise seen across a 3 cm baseline and a slightly larger colour focal length
    rng = np.random.default_rng(1)
    ramp = np.linspace(800, 2500, DEPTH.height)[:, None] + rng.normal(0, 8, (DEPTH.height, DEPTH.width))
    color = Intrinsics(64, 40, 49.3, 49.3, 31.5, 19.5)
    out = DepthRegistration(DEPTH, color, IDENTITY, [-0.03, 0, 0]).register(ramp.astype(np.uint16))
    inner = out[1:-1, 4:-4]
    assert np.all(inner > 0)


def test_the_value_is_the_range_along_the_colour_cameras_axis():
    # colour camera 10 cm behind the depth camera (x_colour = x_depth + (0, 0, 0.1)): a plane at 1 m reads 1.1 m
    out = DepthRegistration(DEPTH, DEPTH, IDENTITY, [0, 0, 0.1]).register(plane(DEPTH, 1000))
    assert set(np.unique(out)) <= {0, 1100} and (out == 1100).sum() > 0


def test_a_rotation_moves_the_image_by_the_focal_length_times_the_angle():
    angle = 2.0 / 48.0                                                    # 2 px about the vertical axis
    c, s = np.cos(angle), np.sin(angle)
    rotation = [[c, 0, s], [0, 1, 0], [-s, 0, c]]                         # x_colour = R x_depth: points move right
    depth = plane(DEPTH, 2000)
    depth[:, 30] = 1000                                                   # a near pole one pixel wide
    out = DepthRegistration(DEPTH, DEPTH, rotation, [0, 0, 0]).register(depth)
    pole = np.unique(np.argwhere((out[19:21] > 0) & (out[19:21] < 1500))[:, 1])
    assert list(pole) == [32]


def test_the_shape_must_match_the_calibration():
    with pytest.raises(ValueError):
        DepthRegistration(DEPTH, DEPTH, IDENTITY, [0, 0, 0]).register(np.zeros((10, 10), np.uint16))


def test_an_empty_depth_image_gives_an_empty_registration():
    out = DepthRegistration(DEPTH, DEPTH, IDENTITY, [0, 0, 0]).register(plane(DEPTH, 0))
    assert out.shape == (DEPTH.height, DEPTH.width) and not out.any()


def test_rectification_moves_a_distorted_point_to_its_pinhole_position():
    cv2 = pytest.importorskip("cv2")
    cam = Intrinsics(160, 120, 100.0, 100.0, 79.5, 59.5)
    distortion = [0.3, -0.1, 0.0005, 0.0007, 0.0]
    pinhole = np.array([[0.6, 0.4, 1.0]])                                 # projects to (139.5, 99.5) undistorted
    seen, _ = cv2.projectPoints(pinhole, np.zeros(3), np.zeros(3), cam.matrix, np.array(distortion))
    u, v = np.rint(seen.reshape(2)).astype(int)
    image = np.zeros((cam.height, cam.width, 3), np.uint8)
    image[v - 1:v + 2, u - 1:u + 2] = 255
    rectified = Rectifier(cam, distortion).rectify(image)
    ys, xs = np.nonzero(rectified[:, :, 0] > 100)
    assert abs(xs.mean() - 139.5) < 1.0 and abs(ys.mean() - 99.5) < 1.0
    assert abs(u - 139.5) > 3                                            # the distortion did move it


def test_no_distortion_leaves_the_image_untouched():
    image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    rectifier = Rectifier(Intrinsics(2, 2, 1.0, 1.0, 0.5, 0.5), [0.0] * 5)
    assert rectifier.identity and rectifier.rectify(image) is image


def test_the_depth_cameras_lens_distortion_is_undone_on_every_ray():
    import cv2
    distortion = [-0.08, 0.12, 0.001, -0.0005, 0.0]
    reg = DepthRegistration(DEPTH, DEPTH, IDENTITY, [0, 0, 0], distortion)
    pixels = np.array([[0.0, 0.0], [63.0, 39.0], [31.5, 19.5]])
    expected = cv2.undistortPoints(pixels.reshape(-1, 1, 2), DEPTH.matrix, np.array(distortion)).reshape(-1, 2)
    flat = [int(v) * DEPTH.width + int(u) for u, v in [(0, 0), (63, 39)]]
    for k, index in enumerate(flat):
        assert reg._rays[0][index] == pytest.approx(expected[k, 0], abs=1e-6)
        assert reg._rays[1][index] == pytest.approx(expected[k, 1], abs=1e-6)
    plain = DepthRegistration(DEPTH, DEPTH, IDENTITY, [0, 0, 0], [0.0] * 5)
    assert all(np.array_equal(a, b) for a, b in zip(plain._rays, DepthRegistration(DEPTH, DEPTH, IDENTITY,
                                                                                    [0, 0, 0])._rays))


def test_a_calibration_that_cannot_be_right_is_reported():
    assert extrinsics_problems(IDENTITY, [-0.025, 0, 0]) == ([], [])
    errors, _ = extrinsics_problems(np.diag([1.0, 1.0, 2.0]), [-0.025, 0, 0])
    assert errors and "not a rotation" in errors[0]
    _, warnings = extrinsics_problems(IDENTITY, [0.0, 0.0, 0.0])
    assert warnings and "0.0 mm" in warnings[0]


def test_edge_alignment_finds_a_registration_shift_per_quadrant():
    gray = np.full((240, 320), 40, np.uint8)
    depth = np.full((240, 320), 3000, np.uint16)
    for y0, x0 in ((30, 40), (30, 200), (140, 40), (140, 200)):      # one box in each quadrant
        gray[y0:y0 + 60, x0:x0 + 70] = 200
        depth[y0:y0 + 60, x0 + 2:x0 + 72] = 1200                     # depth lands 2 px to the right
    shifts = edge_alignment(gray, depth, min_edges=50)
    assert set(shifts) == set(QUADRANTS) and all(s == (-2, 0) for s in shifts.values())
    aligned = edge_alignment(gray, np.where(gray > 100, 1200, 3000).astype(np.uint16), min_edges=50)
    assert all(s == (0, 0) for s in aligned.values())
    assert all(s is None for s in edge_alignment(gray, np.full((240, 320), 3000, np.uint16)).values())
    hidden = depth.copy()                                            # an object coloured like the wall behind it
    hidden[100:130, 60:120] = 1500                                   # (depth edges with no colour edge near them)
    assert edge_alignment(gray, hidden, min_edges=50)["top left"] == (-2, 0)    # not pulled to the border
    far = np.full((240, 320), 3000, np.uint16)                      # a shift beyond the search: no number claimed
    for y0, x0 in ((30, 40), (30, 200), (140, 40), (140, 200)):
        far[y0:y0 + 60, x0 + 9:x0 + 79] = 1200
    assert all(s is None for s in edge_alignment(gray, far, min_edges=50).values())
