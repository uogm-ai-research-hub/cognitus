"""srm-v4: with every change off it decides exactly as srm-v3 (on the srm-v3 parity frames); each change does what
it was decided for, on small ray-cast scenes (a level camera, axis-aligned boxes, a floor and a back wall)."""

import numpy as np
import pytest

from cognitus_spatial import kernels, kernels4, srm3, srm4
from cognitus_spatial.engines import ENGINES, engine
from cognitus_spatial.geometry4 import ground_plane_regions4, normals4, object_points4
from cognitus_spatial.occlusion import mask_box
from cognitus_spatial.physical_relations import FALSE, LABELS, TRUE, UNKNOWN
from cognitus_spatial.scene_geometry import (RegionIndex, back_project, egocentric_axes, ground_plane_regions,
                                             normals, object_points, structure)
from cognitus_spatial.srm3 import PhysicalConfig
from cognitus_spatial.support_forest import base_visibility

from test_srm_v3_parity import REFERENCE, frame_inputs

H, W, F = 240, 320, 260.0
K = np.array([[F, 0.0, W / 2], [0.0, F, H / 2], [0.0, 0.0, 1.0]])
UP = np.array([0.0, -1.0, 0.0])                  # a level camera: image rows grow downwards


def ray_cast(camera_height, boxes, wall_z=6.0, floor=True):
    """Depth (m, float32, NaN = none) and one mask per box (x0, x1, y0, y1, z0, z1 in camera coordinates), for a
    level camera ``camera_height`` above the floor (the plane y = camera_height) in front of a wall at wall_z."""
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    d = np.stack([(u - W / 2) / F, (v - H / 2) / F, np.ones_like(u)], axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_floor = np.where(d[..., 1] > 0, camera_height / d[..., 1], np.inf) if floor else np.inf
        inv = 1.0 / d
    depth = np.minimum(t_floor, np.full((H, W), wall_z))
    owner = np.full((H, W), -1)
    for k, (x0, x1, y0, y1, z0, z1) in enumerate(boxes):
        with np.errstate(invalid="ignore"):
            lo = np.stack([x0 * inv[..., 0], y0 * inv[..., 1], z0 * inv[..., 2]], axis=-1)
            hi = np.stack([x1 * inv[..., 0], y1 * inv[..., 1], z1 * inv[..., 2]], axis=-1)
            t_in = np.nanmax(np.minimum(lo, hi), axis=-1)
            t_out = np.nanmin(np.maximum(lo, hi), axis=-1)
        hit = (t_in <= t_out) & (t_in > 0) & (t_in < depth)
        depth[hit] = t_in[hit]
        owner[hit] = k
    return depth.astype(np.float32), [owner == k for k in range(len(boxes))]


def bbox(mask):
    rows, cols = np.nonzero(mask)
    return [float(cols.min()), float(rows.min()), float(cols.max() + 1), float(rows.max() + 1)]


def off_and_on(change, depth, masks, config=None):
    """The scene by srm-v4 with every change off (srm-v3's decisions) and with only ``change`` on."""
    boxes = [bbox(m) for m in masks]
    config = config or PhysicalConfig(mount_up=tuple(UP))
    v3 = srm4.Options.srm_v3()
    return [srm4.analyse(depth, K, masks, boxes, config, options=o) for o in (v3, v3.only(change))]


# --------------------------------------------------------------------------- srm-v3 inside srm-v4
@pytest.mark.parametrize("index", range(len(REFERENCE["frames"])))
def test_with_every_change_off_srm_v4_decides_as_srm_v3(index):
    rec, depth, K_nyu, masks = frame_inputs(index)
    v3 = srm3.analyse(depth, K_nyu, masks, rec["boxes"])
    v4 = srm4.analyse(depth, K_nyu, masks, rec["boxes"], options=srm4.Options.srm_v3())
    assert np.array_equal(v3.up, v4.up)
    assert [None if o is None else len(o.P) for o in v3.objects] == [None if o is None else len(o.P) for o in v4.objects]
    assert {k: (e.holder, e.type, e.path) for k, e in v3.forest.edges.items()} == \
        {k: (e.holder, e.type, e.path) for k, e in v4.forest.edges.items()}
    for label in LABELS:
        assert np.array_equal(v3.relations.state[label], v4.relations.state[label]), label
    assert {k: (v.valid, v.plus, v.minus) for k, v in v3.occlusion.items()} == \
        {k: (v.valid, v.plus, v.minus) for k, v in v4.occlusion.items()}


def test_the_options_name_every_change_and_reject_an_unknown_point_set():
    assert srm4.Options().points == "core" and srm4.Options.srm_v3().points == "mask"
    assert not any(getattr(srm4.Options.srm_v3(), c) for c in srm4.CHANGES if c != "points")
    assert srm4.Options.srm_v3().only("robust_base").robust_base
    with pytest.raises(ValueError):
        srm4.Options(points="hull")


# --------------------------------------------------------------------------- grazing surfaces
def test_a_floor_seen_at_a_grazing_angle_keeps_its_normals_and_stays_one_layer():
    depth, _ = ray_cast(0.2, [], wall_z=8.0)
    grid = back_project(depth, K)
    far = grid.ok & (grid.Z > 1.8) & (grid.Z < 3.0)
    up_v3 = (normals(grid.X, grid.ok) @ UP)[far]
    up_v4 = (normals4(grid.X, grid.ok) @ UP)[far]
    assert np.mean(up_v3 > 0.95) < 0.1                     # srm-v3's gate drops a grazing floor's normals
    assert np.mean(up_v4 > 0.95) > 0.8
    floor = (grid.ok & (grid.Z < 7.5)).astype(np.int64)    # the floor as one region (the wall is not part of it)
    v3 = kernels.depth_layer_cores(floor, grid.Z, 1, 0.10, 0.02, 0.02)
    v4 = kernels4.depth_layers4(floor, grid.Z, 1, 0, 0.10, 0.02, 0.02, True)
    assert v4[floor > 0].mean() > 0.95 > v3[floor > 0].mean()


def test_the_base_of_a_box_on_a_grazing_floor_is_visible():
    from cognitus_spatial.forest4 import base_visibility4
    depth, (box,) = ray_cast(0.2, [(-0.2, 0.2, -0.1, 0.2, 2.0, 2.3)])
    grid = back_project(depth, K)
    labels = np.where(grid.ok, 2, 0)                       # the floor and the wall: region 2
    labels[box[::2, ::2]] = 1
    pix = np.flatnonzero(labels.ravel() == 1)
    assert base_visibility(pix, labels, 2, grid.Z)[0] < 0.5      # srm-v3: the floor's perspective reads as an occluder
    assert base_visibility4(pix, labels, 2, grid.Z)[0] >= 0.5


def test_a_box_standing_behind_a_nearer_box_still_has_a_hidden_base():
    from cognitus_spatial.forest4 import base_visibility4
    depth, (far, near) = ray_cast(0.6, [(-0.3, 0.3, -0.4, 0.6, 2.5, 2.8), (-0.4, 0.4, 0.2, 0.6, 1.6, 1.9)])
    grid = back_project(depth, K)
    labels = np.where(grid.ok, 3, 0)
    labels[far[::2, ::2]] = 1
    labels[near[::2, ::2]] = 2
    visible, occluders = base_visibility4(np.flatnonzero(labels.ravel() == 1), labels, 3, grid.Z)
    assert visible < 0.5 and occluders == {2}


def test_no_normal_is_smoothed_across_a_depth_edge_and_no_level_grows_along_one():
    depth, _ = ray_cast(1.0, [(-0.6, 0.6, -0.15, 0.4, 1.2, 1.5)], wall_z=2.5, floor=False)
    grid = back_project(depth, K)                          # a box front before a wall: every surface faces the camera
    n_v3 = normals4(grid.X, grid.ok, False, False)
    n_v4 = normals4(grid.X, grid.ok, False, True)
    tilted_v3, tilted_v4 = [int((np.nan_to_num(n @ np.array([0.0, 0.0, -1.0]), nan=1.0) < np.cos(np.radians(30))).sum())
                            for n in (n_v3, n_v4)]
    assert tilted_v3 > 500 and tilted_v4 == 0             # srm-v3: the lines beside the edge tilt by up to 90 deg
    assert np.isfinite(n_v4[..., 0]).sum() > 0.85 * np.isfinite(n_v3[..., 0]).sum()
    grid.n = n_v3
    assert any(s.kind == "H" for s in structure(grid, UP)[1])    # srm-v3: a level along the box's bottom edge
    grid.n = n_v4
    assert all(s.kind == "V" for s in structure(grid, UP)[1])


# --------------------------------------------------------------------------- the object's own layer
def test_the_object_points_leave_out_background_inside_the_mask():
    depth, (box,) = ray_cast(0.6, [(-0.2, 0.2, -0.2, 0.2, 1.5, 1.7)], wall_z=4.0)
    grid = back_project(depth, K)
    bled = box.copy()
    rows, cols = np.nonzero(box)
    bled[rows.min():rows.max(), cols.max():cols.max() + 12] = True    # the mask spills onto the wall beside it
    axes = egocentric_axes(UP)
    v3 = object_points(grid, bled, mask_box(bled), axes)
    v4 = object_points4(grid, bled, mask_box(bled), axes)
    assert v3.P[:, 2].max() > 3.9                           # srm-v3 takes the wall in
    assert v4.P[:, 2].max() < 1.8 and len(v4.P) >= 20


# --------------------------------------------------------------------------- occlusion (srm-v3's comparison)
def test_a_box_in_front_of_another_box_occludes_it_as_in_srm_v3():
    depth, masks = ray_cast(1.0, [(-0.3, 0.1, 0.2, 1.0, 1.5, 1.8), (-0.1, 0.5, 0.0, 1.0, 2.6, 3.0)], wall_z=5.0)
    v3, v4 = off_and_on("noise_eps", depth, masks)           # 0.8 m apart: far beyond any tolerance
    for s in (v3, v4):
        assert s.relations.state["occludes"][0, 1] == TRUE and s.relations.state["occluded_by"][1, 0] == TRUE
        assert s.relations.state["occludes"][1, 0] == FALSE


# --------------------------------------------------------------------------- relations
def test_the_table_is_not_left_of_the_book_lying_on_it():
    depth, masks = ray_cast(1.3, [(-0.9, 0.5, 0.55, 1.3, 2.0, 2.8), (0.05, 0.3, 0.5, 0.55, 2.2, 2.4)], wall_z=4.0)
    boxes = [bbox(m) for m in masks]
    config = PhysicalConfig(mount_up=tuple(UP))
    v3 = srm3.analyse(depth, K, masks, boxes, config)
    v4 = srm4.analyse(depth, K, masks, boxes, config)
    assert v3.relations.state["left_of"][0, 1] == TRUE
    assert v4.relations.state["left_of"][0, 1] != TRUE and v4.relations.state["right_of"][0, 1] != TRUE


def test_a_book_measured_on_the_table_is_above_it_however_thin():
    depth, masks = ray_cast(1.3, [(-0.9, 0.5, 0.55, 1.3, 2.0, 2.8), (0.05, 0.3, 0.53, 0.55, 2.2, 2.4)], wall_z=4.0)
    v3, v4 = off_and_on("on_above", depth, masks)          # the book is 2 cm thick: its top is within EPS
    for s in (v3, v4):
        assert s.relations.state["on"][1, 0] == TRUE
    assert v3.relations.state["above"][1, 0] == FALSE
    assert v4.relations.state["above"][1, 0] == TRUE


def test_a_book_on_a_bookcase_s_lower_shelf_is_not_above_the_bookcase():
    depth, masks = ray_cast(1.1, [(-0.5, 0.5, 0.7, 1.1, 2.0, 2.5), (-0.5, 0.5, -0.3, 0.2, 2.0, 2.5),
                                  (-0.15, 0.0, 0.5, 0.7, 2.15, 2.3)], wall_z=4.0)
    v3, v4 = off_and_on("on_above", depth, [masks[0] | masks[1], masks[2]])   # a shelf 0.9 m above the book
    for s in (v3, v4):
        assert s.relations.state["on"][1, 0] == TRUE
        assert s.relations.state["above"][1, 0] == FALSE and s.relations.state["below"][0, 1] == FALSE


def test_two_pictures_on_one_wall_share_its_surface_whatever_their_heights():
    depth, masks = ray_cast(1.2, [(-0.9, -0.5, -0.4, -0.1, 2.98, 3.0), (0.3, 0.7, 0.0, 0.3, 2.98, 3.0)], wall_z=3.0)
    v3, v4 = off_and_on("same_surface", depth, masks)      # bottoms 0.4 m apart
    for s in (v3, v4):
        assert s.forest.edges[1].type == s.forest.edges[2].type == "behind"
        assert s.relations.state["coplanar"][0, 1] == TRUE


def test_two_items_on_different_steps_of_one_holder_are_not_coplanar():
    depth, masks = ray_cast(1.1, [(-0.6, 0.0, 0.7, 1.1, 2.0, 2.5), (0.0, 0.6, 0.3, 1.1, 2.0, 2.5),
                                  (-0.35, -0.2, 0.55, 0.7, 2.15, 2.3), (0.2, 0.35, 0.15, 0.3, 2.15, 2.3)], wall_z=4.0)
    v3, v4 = off_and_on("same_surface", depth, [masks[0] | masks[1], masks[2], masks[3]])   # steps 0.4 and 0.8 m
    for s in (v3, v4):
        assert s.relations.state["on"][1, 0] == TRUE and s.relations.state["on"][2, 0] == TRUE
    assert v3.relations.state["coplanar"][1, 2] == TRUE
    assert v4.relations.state["coplanar"][1, 2] == FALSE


def test_two_fronts_within_twice_the_depth_noise_are_not_ordered_in_depth():
    depth, masks = ray_cast(1.0, [(-0.25, 0.25, 0.5, 1.0, 5.0, 5.06), (-0.6, 0.6, -0.2, 1.0, 5.07, 5.5)], wall_z=8.0)
    v3, v4 = off_and_on("noise_eps", depth, masks)         # 7 cm apart at 5 m: 2 sigma(z) = 8.4 cm > 7 cm > EPS
    assert v3.relations.state["in_front_of"][0, 1] == TRUE
    assert v4.relations.state["in_front_of"][0, 1] == FALSE


def test_occlusion_is_unknown_between_nested_masks():
    depth, (table, book) = ray_cast(1.3, [(-0.9, 0.5, 0.55, 1.3, 2.0, 2.8), (0.05, 0.3, 0.45, 0.55, 2.2, 2.4)],
                                    wall_z=4.0)
    v3, v4 = off_and_on("overlap_unknown", depth, [table | book, book])    # the table's mask holds the book's
    assert v3.relations.state["occludes"][0, 1] == v3.relations.state["occludes"][1, 0] == FALSE
    assert v4.relations.state["occludes"][0, 1] == v4.relations.state["occludes"][1, 0] == UNKNOWN


# --------------------------------------------------------------------------- ground root
def test_a_desk_with_floor_seen_below_it_is_not_the_floor():
    depth, (desk,) = ray_cast(1.6, [(-1.5, 1.5, 0.85, 0.9, 1.5, 3.5)], wall_z=5.0)
    grid = back_project(depth, K)
    grid.n = normals(grid.X, grid.ok)
    labels = np.zeros(grid.shape, np.int64)
    labels[desk[::2, ::2] & grid.ok] = 1
    floor = grid.ok & ~desk[::2, ::2] & (np.nan_to_num(grid.n @ UP) > 0.95)
    rr, cc = np.nonzero(floor)
    labels[rr, cc] = 2 + (rr // 4) * 1000 + cc // 4       # the floor in tiny patches, none a candidate on its own
    _, labels = np.unique(labels, return_inverse=True)
    labels = labels.reshape(grid.shape)
    desk_id = int(labels[desk[::2, ::2] & grid.ok][0])
    index = RegionIndex(labels, labels)
    ground_v3, _ = ground_plane_regions(index, grid, UP, 0.5)
    ground_v4, _ = ground_plane_regions4(index, grid, UP, 0.5)
    assert ground_v3 == {desk_id}
    assert desk_id not in ground_v4


def test_a_picture_on_the_far_wall_is_not_above_the_cabinet_through_a_pitched_mount():
    pitch = np.radians(3.0)                                # the mount's up 3 deg off: far points read higher
    config = PhysicalConfig(mount_up=(0.0, -np.cos(pitch), np.sin(pitch)))
    depth, masks = ray_cast(1.2, [(-0.3, 0.3, 0.4, 1.2, 2.0, 2.4), (-0.3, 0.3, -0.4, 0.45, 3.98, 4.0)], wall_z=4.0)
    v3, v4 = off_and_on("floor_up", depth, masks, config)  # the picture's bottom is 5 cm below the cabinet's top
    assert np.degrees(np.arccos(np.clip(v4.up @ UP, -1, 1))) < 0.5 < np.degrees(np.arccos(v3.up @ UP))
    assert v3.relations.state["above"][1, 0] == TRUE
    assert v4.relations.state["above"][1, 0] == FALSE


# --------------------------------------------------------------------------- support forest
def test_a_legged_table_standing_on_the_floor_is_measured_there():
    legs = [(x, x + 0.04, 0.3, 1.0, z, z + 0.04) for x in (-0.6, 0.56) for z in (2.6, 3.36)]
    depth, masks = ray_cast(1.0, [(-0.6, 0.6, 0.25, 0.3, 2.6, 3.4)] + legs, wall_z=6.0)
    table = np.logical_or.reduce(masks)
    v3, v4 = off_and_on("robust_base", depth, [table])
    assert (v3.forest.edges[1].path, v3.forest.edges[1].measured) == ("large", False)
    assert (v4.forest.edges[1].path, v4.forest.edges[1].measured) == ("ground_contact", True)
    assert v3.forest.edges[1].holder == v4.forest.edges[1].holder in v4.forest.ground


def test_a_picture_is_not_on_the_picture_hanging_below_it():
    depth, masks = ray_cast(1.2, [(-0.3, 0.3, -0.4, -0.1, 2.98, 3.0), (-0.3, 0.3, -0.08, 0.3, 2.98, 3.0)], wall_z=3.0)
    v3, v4 = off_and_on("physical_tops", depth, masks)     # the lower picture's top edge faces the camera, not up
    assert v3.relations.state["on"][0, 1] == TRUE
    assert v4.relations.state["on"][0, 1] == FALSE
    assert v4.forest.edges[1].type == "behind" and v4.forest.edges[1].measured     # on the wall


def test_a_cabinet_seen_over_a_box_in_front_of_it_is_not_on_the_box():
    depth, masks = ray_cast(1.0, [(-0.35, 0.35, 0.6, 1.0, 1.8, 2.2), (-0.2, 0.2, 0.1, 1.0, 2.23, 2.63)], wall_z=4.0)
    v3, v4 = off_and_on("centroid_contact", depth, masks)  # 3 cm behind the box; its lower contour is the box's top
    assert v3.relations.state["on"][1, 0] == TRUE
    assert v4.relations.state["on"][1, 0] == UNKNOWN and not v4.forest.edges[2].measured


def test_a_lamp_hanging_in_front_of_a_wardrobe_is_not_attached_to_it():
    depth, masks = ray_cast(1.2, [(-0.6, 0.6, -1.0, 1.2, 3.0, 3.6), (-0.15, 0.15, -0.4, -0.1, 1.9, 2.1)], wall_z=5.0)
    v3, v4 = off_and_on("surround_depth", depth, masks)    # the wardrobe surrounds the lamp in the image, 1 m behind
    assert v3.forest.edges[2].path == "surrounded" and v3.relations.state["attached_to"][1, 0] == TRUE
    assert v4.relations.state["attached_to"][1, 0] == UNKNOWN and not v4.forest.edges[2].measured


def test_the_box_hiding_another_box_s_base_is_not_its_holder_and_stays_in_front_of_it():
    depth, masks = ray_cast(0.6, [(-0.2, 0.2, 0.1, 0.6, 2.5, 2.8), (-0.4, 0.4, 0.2, 0.6, 1.6, 1.9)])
    config = PhysicalConfig(mount_up=tuple(UP), camera_height_min=0.45)       # a camera 0.6 m above the floor
    v3, v4 = off_and_on("beneath_not_occluder", depth, masks, config)
    for s in (v3, v4):
        assert s.relations.state["occludes"][1, 0] == TRUE
    assert (v3.forest.edges[1].holder, v3.forest.edges[1].path) == (2, "beneath")
    assert v3.relations.state["in_front_of"][1, 0] == UNKNOWN
    assert v4.forest.edges[1].holder != 2
    assert v4.relations.state["in_front_of"][1, 0] == TRUE


# --------------------------------------------------------------------------- the engine
def test_srm_v4_is_a_selectable_physical_engine_with_its_own_reasoner():
    from cognitus_spatial.detection import Detection
    assert ENGINES["srm-v4"].physical and ENGINES["srm-v4"].relations == ENGINES["srm-v3"].relations
    depth, masks = ray_cast(1.0, [(-0.9, 0.0, 0.25, 1.0, 2.2, 2.8), (-0.5, -0.4, 0.13, 0.25, 2.4, 2.5)])
    pipeline = engine("srm-v4").pipeline("nyu_kinect", intrinsics=(F, F, W / 2, H / 2))
    frame = pipeline.process(None, depth, detections=[Detection("table", 0.9, tuple(bbox(masks[0])), masks[0]),
                                                      Detection("cup", 0.9, tuple(bbox(masks[1])), masks[1])])
    assert frame.engine == "srm-v4" and any(k.startswith("srm4_") for k in frame.timing_ms)
    assert len(frame.objects) == 2 and frame.support[1] is not None
