"""srm-v3 through the perception chain: the scene frame carries exactly the engine's decisions."""

import threading

import numpy as np
import pytest

from cognitus_spatial import Detection
from cognitus_spatial.engines import engine
from cognitus_spatial.physical_relations import TRUE, UNKNOWN
from cognitus_spatial.pipeline import frame_from_dict, is_unknown, mask_contour
from cognitus_spatial.profiles import physical
from cognitus_spatial.srm3 import analyse

from test_srm_v3_parity import REFERENCE, frame_inputs


def test_scene_frame_carries_states_support_and_point_descriptors():
    rec, depth, K, masks = frame_inputs(3)
    detections = [Detection(f"thing{k}", 0.9, tuple(b), m) for k, (b, m) in enumerate(zip(rec["boxes"], masks))]
    pipeline = engine("srm-v3").pipeline("nyu_kinect")
    pipeline.set_intrinsics(np.ravel(REFERENCE["K"]))
    frame = pipeline.process(None, depth, detections=detections)
    scene = analyse(depth, K, masks, rec["boxes"], physical("nyu_kinect"))
    held = {(e.src_idx, e.dst_idx, e.label) for e in frame.relations if not is_unknown(e)}
    unknown = {(e.src_idx, e.dst_idx, e.label) for e in frame.relations if is_unknown(e)}
    assert held == {(i, j, label) for i, j, label, _ in scene.relations.edges(TRUE)}
    assert unknown == {(i, j, label) for i, j, label, _ in scene.relations.edges(UNKNOWN)}
    assert frame.engine == "srm-v3" and len(frame.support) == len(frame.objects) == len(masks)
    for obj, op, sup in zip(frame.objects, scene.objects, frame.support):
        assert (op is None) == (not obj.has_depth)
        if op is not None:
            assert obj.features.n_valid == len(op.P)
        assert sup is None or sup["holder_kind"] in ("object", "floor", "surface", "hidden", "none")
    again = frame_from_dict(frame.to_dict())                  # session logs keep states and support
    assert again.engine == "srm-v3" and again.support == frame.support
    assert sum(is_unknown(e) for e in again.relations) == len(unknown)


def test_srm_v3_objects_are_placed_in_the_gravity_frame_and_the_floor_gives_the_camera_height():
    rec, depth, K, masks = frame_inputs(3)
    detections = [Detection(f"thing{k}", 0.9, tuple(b), m) for k, (b, m) in enumerate(zip(rec["boxes"], masks))]
    pipeline = engine("srm-v3").pipeline("nyu_kinect")
    pipeline.set_intrinsics(np.ravel(REFERENCE["K"]))
    frame = pipeline.process(None, depth, detections=detections)
    scene = analyse(depth, K, masks, rec["boxes"], physical("nyu_kinect"))
    placed = 0
    for obj, op in zip(frame.objects, scene.objects):
        if op is None or op.hrng.size == 0:
            continue
        placed += 1
        assert obj.distance == obj.range_m == pytest.approx(float(np.median(op.hrng)))     # not the optical z
        assert obj.bearing_deg == pytest.approx(float(np.degrees(op.tc)))
        assert obj.low_m == pytest.approx(float(np.percentile(op.h, 5)))
        assert obj.high_m == pytest.approx(float(np.percentile(op.h, 95)))
    assert placed > 0
    plane = scene.forest.plane if scene.forest else None
    if plane is not None:
        assert frame.camera_height_m == pytest.approx(-plane[1])
    again = frame_from_dict(frame.to_dict())                  # session logs keep the placement
    for a, b in zip(frame.objects, again.objects):
        assert (a.range_m == pytest.approx(b.range_m, abs=1e-3)) or (np.isnan(a.range_m) and np.isnan(b.range_m))
    assert np.isnan(frame.camera_height_m) == np.isnan(again.camera_height_m)


def test_a_depth_spread_far_beyond_the_width_is_flagged_noisy():
    from cognitus_spatial.pipeline import features_from_points
    from cognitus_spatial.scene_geometry import ObjectPoints

    def points(xs, zs):
        P = np.column_stack([xs, np.zeros_like(xs), zs])
        empty = np.zeros(0)
        return ObjectPoints(P, empty, empty, (0.0, 0.0), 0.0, None, empty, P, P.min(0), P.max(0), np.zeros((0, 2)))

    rng = np.random.default_rng(0)
    pole = points(rng.uniform(-0.02, 0.02, 200), rng.uniform(1.0, 3.0, 200))     # 4 cm wide, 2 m deep
    box = points(rng.uniform(-0.2, 0.2, 200), rng.uniform(1.0, 1.3, 200))
    assert features_from_points(pole, 200).q.value == "NOISY"
    assert features_from_points(box, 200).q.value == "KNOWN"


def test_srm_v3_refuses_detections_without_masks():
    rec, depth, _, _ = frame_inputs(0)
    pipeline = engine("srm-v3").pipeline("nyu_kinect")
    try:
        pipeline.process(None, depth, detections=[Detection("cup", 0.9, tuple(rec["boxes"][0]))])
    except ValueError:
        return
    raise AssertionError("srm-v3 accepted a detection without a mask")


def _boxes_and_masks(n, shape=(480, 640)):
    out = []
    for k in range(n):
        r, c = 40 + 25 * (k % 15), 30 + 38 * k % 560
        m = np.zeros(shape, bool)
        m[r:r + 30, c:c + 30] = True
        out.append(Detection(f"thing{k}", 0.9, (c, r, c + 30, r + 30), m))
    return out


@pytest.mark.parametrize("profile", ["nyu_kinect", "limo_dabai"])
@pytest.mark.parametrize("case", ["empty", "no_depth", "one", "many"])
def test_srm_v3_edge_cases_keep_the_frame_consistent(profile, case):
    depth = np.full((480, 640), np.nan if case == "no_depth" else 1.5, np.float32)
    if case not in ("no_depth",):
        depth[300:, :] = np.linspace(1.0, 2.9, 180)[:, None]        # a floor-like ramp below a wall
    n = {"empty": 0, "no_depth": 3, "one": 1, "many": 18}[case]
    pipeline = engine("srm-v3").pipeline(profile, intrinsics=(520.0, 520.0, 320.0, 240.0))
    frame = pipeline.process(None, depth, detections=_boxes_and_masks(n))
    assert len(frame.objects) == len(frame.support) == n and frame.engine == "srm-v3"
    assert frame.gravity in ("mount", "depth", "none")
    if case == "no_depth":
        assert all(not o.has_depth for o in frame.objects)
        assert not [e for e in frame.relations if not is_unknown(e) and e.label in ("above", "below", "on")]
    again = frame_from_dict(frame.to_dict())
    assert again.support == frame.support and len(again.relations) == len(frame.relations)


def test_srm_v3_refuses_masks_of_another_size():
    depth = np.full((480, 640), 2.0, np.float32)
    pipeline = engine("srm-v3").pipeline("nyu_kinect", intrinsics=(520.0, 520.0, 320.0, 240.0))
    with pytest.raises(ValueError):
        pipeline.process(None, depth, detections=_boxes_and_masks(1, shape=(240, 320)))


def test_non_objects_go_to_the_context_not_the_scene_graph():
    rec, depth, _, masks = frame_inputs(3)
    room = np.ones_like(masks[0])
    detections = [Detection("home interior", 0.8, (0, 0, 640, 480), room),
                  Detection("kitchen floor", 0.7, (0, 300, 640, 480), room)]
    detections += [Detection(f"thing{k}", 0.9, tuple(b), m) for k, (b, m) in enumerate(zip(rec["boxes"], masks))]
    pipeline = engine("srm-v3").pipeline("nyu_kinect")
    pipeline.set_intrinsics(np.ravel(REFERENCE["K"]))
    frame = pipeline.process(None, depth, detections=detections)
    assert [o.label for o in frame.objects] == [f"thing{k}" for k in range(len(masks))]
    assert frame.dropped == 0 and [t["category"] for t in frame.context] == ["place_generic", "structure"]


def test_the_depth_only_stages_run_while_the_detector_does_and_change_nothing():
    rec, depth, K, masks = frame_inputs(3)
    detections = [Detection(f"thing{k}", 0.9, tuple(b), m) for k, (b, m) in enumerate(zip(rec["boxes"], masks))]
    threads = []

    class Detector:
        has_masks = True

        def __call__(self, bgr):
            threads.append({t.name.split("_")[0] for t in threading.enumerate()})
            return list(detections)
    pipeline = engine("srm-v3").pipeline("nyu_kinect", Detector())
    pipeline.set_intrinsics(np.ravel(REFERENCE["K"]))
    overlapped = pipeline.process(np.zeros((*depth.shape, 3), np.uint8), depth)
    direct = pipeline.process(None, depth, detections=detections)
    assert "srm3-geometry" in threads[0]                         # the worker existed while the detector ran
    assert "srm3_geometry_wait" in overlapped.timing_ms and "srm3_geometry_wait" not in direct.timing_ms
    edges = lambda f: [(e.src_idx, e.dst_idx, e.label, e.attributes) for e in f.relations]  # noqa: E731
    assert edges(overlapped) == edges(direct) and overlapped.support == direct.support
    assert [(o.range_m, o.bearing_deg, o.features.d_p50) for o in overlapped.objects] == \
        [(o.range_m, o.bearing_deg, o.features.d_p50) for o in direct.objects]


def test_confirmed_srm_v3_objects_carry_a_mask_outline_that_survives_the_log():
    rec, depth, K, masks = frame_inputs(3)
    detections = [Detection(f"thing{k}", 0.9, tuple(b), m) for k, (b, m) in enumerate(zip(rec["boxes"], masks))]
    pipeline = engine("srm-v3").pipeline("nyu_kinect")
    pipeline.set_intrinsics(np.ravel(REFERENCE["K"]))
    frame = pipeline.process(None, depth, detections=detections)
    assert all(o.contour == () for o in frame.objects)           # drawn only for what the tracker confirms
    frame.objects[-1].confirmed = False
    for obj in frame.objects[:-1]:
        obj.confirmed = True
    pipeline.outline(frame)
    assert frame.objects[-1].contour == ()
    step = 2
    for obj in frame.objects[:-1]:
        assert len(obj.contour) % 2 == 0 and 3 <= len(obj.contour) // 2 <= 48
        xs, ys = np.array(obj.contour[0::2]), np.array(obj.contour[1::2])
        x0, y0, x1, y1 = obj.bbox
        assert xs.min() >= x0 - step and xs.max() <= x1 + step and ys.min() >= y0 - step and ys.max() <= y1 + step
    record = frame.to_dict()
    assert all(isinstance(o["contour"], list) for o in record["objects"])
    again = frame_from_dict(record)
    assert [o.contour for o in again.objects] == [o.contour for o in frame.objects]
    for o in record["objects"]:                              # logs written before the outline existed
        del o["contour"]
    assert all(o.contour == () for o in frame_from_dict(record).objects)


def test_mask_contour_keeps_the_largest_part_within_the_vertex_budget():
    mask = np.zeros((480, 640), bool)
    yy, xx = np.mgrid[:480, :640]
    mask[(xx - 300) ** 2 + (yy - 200) ** 2 < 120 ** 2] = True     # a disc: many vertices before simplification
    mask[400:404, 600:604] = True                                 # a small separate blob, not the outline
    flat = mask_contour(mask, max_points=12)
    xs, ys = np.array(flat[0::2]), np.array(flat[1::2])
    assert 3 <= len(xs) <= 12 and xs.max() < 600 and abs(xs.mean() - 300) < 10 and abs(ys.mean() - 200) < 10
    assert len(mask_contour(mask)) // 2 <= 48
    assert mask_contour(np.zeros((480, 640), bool)) == ()
    line = np.zeros((480, 640), bool)
    line[100, 50:200] = True                                      # one pixel thick: no polygon
    assert mask_contour(line) == ()
