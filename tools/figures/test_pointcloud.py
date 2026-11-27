"""The point-cloud renderer (``pointcloud.py``) on hand-made clouds: fusion of frames, the camera, the z-buffer,
eye-dome lighting, occluded overlays, the outcome palette, determinism and the PDF it writes."""

import sys
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scenes"))
from pointcloud import (FAILED, HELD, PALETTE, THEMES, UNDECIDED, Lines, box_edges, frustum, fuse,  # noqa: E402
                        look_at, polyline, render, save_pdf)
from rgbd import RGBDFrame  # noqa: E402

FRONT = look_at((0, 0, 0), (0, 0, 1), (0, -1, 0), fov_deg=60.0)    # the eye of a cloud in its own optical frame
CAMERA = (100.0, 0.0, 2.0, 0.0, 100.0, 1.0, 0.0, 0.0, 1.0)         # fx 0 cx 0 fy cy 0 0 1 of a 5 x 3 test image
COLOUR = (200, 120, 40)


def frame(depth, pose=None, rgb=(10, 20, 30)):
    bgr = np.zeros(depth.shape + (3,), dtype=np.uint8)
    bgr[:] = rgb[::-1]
    return RGBDFrame(0.0, 0, bgr, np.asarray(depth, dtype=np.float32), CAMERA, pose)


def plane(z, x=(-1.0, 1.0), y=(-1.0, 1.0), step=0.01):
    """A grid of points on a plane facing the camera at depth ``z``, all in :data:`COLOUR`."""
    xs, ys = np.meshgrid(np.arange(x[0], x[1], step), np.arange(y[0], y[1], step))
    points = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, z)], axis=1).astype(np.float32)
    return points, np.tile(np.array(COLOUR, dtype=np.uint8), (len(points), 1))


def has_point(points, xyz):
    return bool(np.isclose(points, xyz, atol=1e-6).all(axis=1).any())


def test_fuse_back_projects_measured_pixels_and_moves_them_by_the_pose():
    depth = np.full((3, 5), 2.0)
    depth[0, 0] = np.nan                                            # an unmeasured pixel adds no point
    points, colours = fuse([frame(depth)], voxel=0)
    assert points.shape == (14, 3) and points.dtype == np.float32
    assert colours.shape == (14, 3) and colours.dtype == np.uint8 and (colours == (10, 20, 30)).all()
    assert has_point(points, (0, 0, 2)) and has_point(points, (0.04, 0.02, 2))   # pixels (2, 1) and (4, 2)
    quarter_turn = (1, 2, 3, 0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4))         # 90 degrees about z, then moved
    moved, _ = fuse([frame(depth, quarter_turn)], voxel=0)
    assert has_point(moved, (1 - 0.02, 2 + 0.04, 5))


def test_fuse_averages_a_voxel_skips_frames_and_refuses_unposed_frames_together():
    still = (0, 0, 0, 0, 0, 0, 1)
    near, far = frame(np.full((1, 1), 2.0), still, (10, 20, 30)), frame(np.full((1, 1), 2.4), still, (30, 40, 50))
    points, colours = fuse([near, far], voxel=1.0, support=0)       # both in the cube [-1, -1, 2] to [0, 0, 3]
    assert np.allclose(points, [[-0.044, -0.022, 2.2]]) and (colours == [[20, 30, 40]]).all()
    points, _ = fuse([near, near, far], every=2, voxel=1.0, support=0)   # frames 0 and 2
    assert np.allclose(points[:, 2], 2.2)
    with pytest.raises(ValueError):
        fuse([frame(np.full((1, 1), 2.0)), frame(np.full((1, 1), 2.0))])
    a, _ = fuse([frame(np.full((3, 5), 2.0))], voxel=0, max_points=5)
    b, _ = fuse([frame(np.full((3, 5), 2.0))], voxel=0, max_points=5)
    assert len(a) == 5 and a.tobytes() == b.tobytes()


def test_fuse_drops_a_pixel_floating_between_surfaces_but_keeps_both_sides_of_a_step():
    depth = np.full((5, 6), 2.0)
    depth[:, 3:] = 3.0                                              # a step: every pixel has three or more like it
    assert len(fuse([frame(depth)], voxel=0)[0]) == 30
    depth[2, 1] = 2.5                                               # a mixed pixel inside the near surface
    assert len(fuse([frame(depth)], voxel=0)[0]) == 29
    assert len(fuse([frame(depth)], voxel=0, support=0)[0]) == 30


def test_look_at_centres_the_target_with_up_at_the_top():
    camera = look_at((2, 0, 1), (0, 0, 1), (0, 0, 1))               # in a z-up map, looking along -x
    assert np.allclose(camera.rotation @ camera.rotation.T, np.eye(3)) and np.isclose(np.linalg.det(camera.rotation), 1)
    target, above = camera.optical([(0, 0, 1), (0, 0, 2)])
    assert np.allclose(target, (0, 0, 2)) and above[1] < 0          # optical y points down the image


def test_render_gives_rgb_uint8_and_the_same_bytes_every_time():
    rng = np.random.default_rng(1)
    points = rng.uniform((-1, -1, 1.5), (1, 1, 3), (5000, 3)).astype(np.float32)
    colours = rng.integers(0, 256, (5000, 3), dtype=np.uint8)
    classes = rng.integers(0, 4, 5000)
    lines = [Lines(box_edges((0, 0, 2), (0.5, 0.5, 0.5)), PALETTE[HELD]),
             Lines(frustum(CAMERA, (5, 3), depth=0.5), (0, 0, 0), occluded=False)]
    for theme in THEMES:
        a = render(points, colours, FRONT, (64, 48), classes=classes, lines=lines, theme=theme)
        b = render(points.copy(), colours.copy(), FRONT, (64, 48), classes=classes.copy(), lines=lines, theme=theme)
        assert a.shape == (48, 64, 3) and a.dtype == np.uint8
        assert a.tobytes() == b.tobytes()


def test_a_near_point_hides_a_far_one_on_the_same_ray_in_either_order():
    points = np.array([[0, 0, 2.0], [0, 0, 1.0]], dtype=np.float32)
    colours = np.array([[0, 0, 255], [255, 0, 0]], dtype=np.uint8)
    for k in (slice(None), slice(None, None, -1)):
        image = render(points[k], colours[k], FRONT, (33, 33), point_size=0.05, edl_strength=0)
        assert tuple(image[16, 16]) == (255, 0, 0)


def test_a_splat_shrinks_with_depth_and_a_disc_covers_less_than_a_square():
    def covered(z, round_):
        image = render(np.array([[0, 0, z]], dtype=np.float32), np.zeros((1, 3), dtype=np.uint8), FRONT, (33, 33),
                       point_size=0.2, round_splats=round_, edl_strength=0)
        return int((image < 255).any(axis=2).sum())
    assert covered(1.0, False) > covered(2.0, False) > 0
    assert covered(1.0, True) < covered(1.0, False)


def test_eye_dome_lighting_leaves_a_facing_plane_unshaded_and_darkens_behind_a_step():
    points, colours = plane(2.0)
    image = render(points, colours, FRONT, (40, 40), point_size=0.03)
    assert (image[10:30, 10:30] == COLOUR).all()
    near, far = plane(2.0, x=(-1.0, 0.0)), plane(2.4, x=(0.0, 1.0))
    image = render(np.vstack([near[0], far[0]]), np.vstack([near[1], far[1]]), FRONT, (40, 40), point_size=0.03)
    row = image[20].astype(int)
    assert row[20].sum() < row[30].sum() / 2                        # the far side of the step, darkened
    assert (row[30] == COLOUR).all() and (row[17] == COLOUR).all()  # the far interior and the near side, untouched


def test_box_edges_hide_behind_a_nearer_surface_unless_drawn_on_top():
    wall, colours = plane(2.0)
    behind = Lines(box_edges((0, 0, 3), (0.6, 0.6, 0.6)), PALETTE[FAILED])
    in_front = Lines(box_edges((0, 0, 1.5), (0.3, 0.3, 0.3)), PALETTE[FAILED])
    on_wall = Lines(polyline([(-0.5, 0.2, 2.0), (0.5, 0.2, 2.0)]), PALETTE[FAILED])   # lies on the wall itself

    def changed(lines):
        base = render(wall, colours, FRONT, (40, 40))
        return int((render(wall, colours, FRONT, (40, 40), lines=lines) != base).any(axis=2).sum())
    assert changed([behind]) == 0
    assert changed([replace(behind, occluded=False)]) > 20
    assert changed([in_front]) > 20 and changed([on_wall]) > 10


def srgb_linear(rgb):
    c = np.asarray(rgb, dtype=float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def wcag_contrast(a, b):
    la, lb = (float(srgb_linear(c) @ (0.2126, 0.7152, 0.0722)) for c in (a, b))
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def lab(linear):
    """CIELAB (D65) of a linear sRGB colour."""
    xyz = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]) @ linear
    t = xyz / (0.9505, 1.0, 1.089)
    f = np.where(t > (6 / 29) ** 3, np.cbrt(t), t / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


# Machado, Oliveira and Fernandes, "A physiologically-based model for simulation of color vision deficiency"
# (IEEE TVCG 15(6), 2009): full protanopia, deuteranopia and tritanopia on linear sRGB
DICHROMACY = {
    "protan": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
    "deutan": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
    "tritan": [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]],
}


def test_outcome_colours_stand_out_on_both_themes_and_for_colour_blind_viewers():
    for theme in THEMES.values():
        for colour in PALETTE.values():                             # WCAG 2's 3:1 for graphics, at both texture ends
            for factor in theme.texture:
                assert wcag_contrast(np.clip(np.array(colour) * factor, 0, 255), theme.background) >= 3.0
        lo, hi = theme.rest                                         # the undecided grey is not the greyed room
        grey = PALETTE[UNDECIDED][0] / 255 * np.array(theme.texture)
        assert (grey.max() <= lo - 0.1) or (grey.min() >= hi + 0.1)
    for matrix in DICHROMACY.values():              # a CIELAB distance of 20 reads at a glance (2.3 is just noticeable)
        held, failed = (lab(np.clip(np.array(matrix) @ srgb_linear(PALETTE[c]), 0, 1)) for c in (HELD, FAILED))
        assert np.linalg.norm(held - failed) >= 20


def test_pdf_embeds_the_raster_pixel_for_pixel_on_a_page_of_its_size_at_300_dpi(tmp_path):
    image = np.zeros((30, 40, 3), dtype=np.uint8)
    image[:, :20] = (255, 128, 0)
    image[:10] = (0, 64, 255)
    save_pdf(tmp_path / "figure.pdf", image)
    data = (tmp_path / "figure.pdf").read_bytes()
    assert data.startswith(b"%PDF") and data.rstrip().endswith(b"%%EOF")
    assert b"/MediaBox [0 0 9.6 7.2]" in data                       # 40 x 30 pixels at 300 dpi, in points
    head = data.index(b"/Subtype /Image")
    assert b"/Width 40 /Height 30" in data[head:head + 200]
    length = int(data[head:].split(b"/Length ")[1].split(b" ")[0])
    start = data.index(b"stream\n", head) + len(b"stream\n")
    assert zlib.decompress(data[start:start + length]) == image.tobytes()
