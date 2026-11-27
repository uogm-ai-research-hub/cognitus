"""Search for a named object: newest view first, measured by the frame's relation engine."""

import json

import numpy as np

from cognitus_spatial import Detection, KeyframeBuffer, ObjectFinder, SceneFrame, SceneObject, search_record
from cognitus_spatial.grounding import Found, Keyframe, SearchResult
from cognitus_spatial.pipeline import depth_to_metres
from cognitus_spatial.depth_features import DepthFeatures, QualityFlag
from cognitus_spatial.engines import engine

from test_srm_v3_parity import REFERENCE, frame_inputs


def box_pipeline():
    pipeline = engine("srm-v2").pipeline("nyu_kinect")
    pipeline.set_intrinsics([520.0, 0, 320.0, 0, 520.0, 240.0, 0, 0, 1])
    return pipeline


class Matcher:
    """Maps phrases to detector labels by a fixed table, and counts encoder releases."""

    def __init__(self, table):
        self.table = table
        self.asked = []
        self.released = 0

    def __call__(self, phrase):
        self.asked.append(phrase)
        return self.table.get(phrase, [])

    def release(self):
        self.released += 1


BLIND = DepthFeatures(np.nan, np.nan, np.nan, np.nan, 0.0, np.full(3, np.nan), QualityFlag.UNKNOWN, 0)


def keyframe(buffer, stamp, detections=(), table_depth=2.0):
    """A view of a confirmed table (track 1) and ``detections``, each behind one object of the frame."""
    depth = np.full((480, 640), 3.0, np.float32)
    depth[300:480, 100:500] = table_depth                       # a table
    depth[200:300, 300:360] = table_depth - 0.05                # something standing on it
    table = SceneObject("table", 0.9, (100, 300, 500, 479),
                        DepthFeatures(table_depth, table_depth, table_depth, 0.0, 1.0,
                                      np.array([0.0, 0.5, table_depth]), QualityFlag.KNOWN, 1000),
                        track_id=1, name="table#1", confirmed=True)
    seen = [SceneObject(d.label, d.confidence, d.bbox, BLIND) for d in detections]
    buffer.offer(stamp, SceneFrame(stamp, 640, 480, [table, *seen], [], {},
                                   detections=[Detection("table", 0.9, table.bbox), *detections]), depth)


def test_search_finds_the_newest_sighting_by_meaning_and_relates_it():
    buffer = KeyframeBuffer(seconds=10, every_s=0.5)
    kettle = Detection("kettle", 0.6, (300, 200, 360, 300))
    keyframe(buffer, 1.0, [kettle])
    keyframe(buffer, 2.0, [kettle, Detection("chair", 0.8, (10, 10, 60, 120))])
    matcher = Matcher({"teapot": ["kettle", "electric kettle"]})
    result = ObjectFinder(matcher, box_pipeline(), matcher.release).search(["Teapot"], buffer.frames)
    assert matcher.asked == ["teapot"] and matcher.released == 1
    assert result.frames_searched == 1                          # found in the newest view, no further search
    found = result.found[0]
    assert found.query == "teapot" and found.label == "kettle" and found.stamp == 2.0
    assert abs(found.features.d_p50 - 1.95) < 1e-6
    assert ("on_refined", 1) in found.relations                  # with the table, by its track
    assert found.track_id is None and found.name is None       # a detection the tracker has not confirmed
    assert [s.label for s in result.similar] == ["table", "chair"]
    assert result.matched == {"teapot": ["kettle", "electric kettle"]}   # the labels the name means, for the brain
    record = search_record(5.0, result, origin=1.0)
    assert record["found"][0]["captured"] == 1.0 and record["t"] == 5.0


def test_search_finds_a_label_written_with_capitals():
    buffer = KeyframeBuffer(seconds=10, every_s=0.5)
    keyframe(buffer, 1.0, [Detection("CD", 0.7, (300, 200, 360, 300)), Detection("chair", 0.8, (10, 10, 60, 120))])
    result = ObjectFinder(Matcher({"cd": ["cd"]}), box_pipeline()).search(["CD"], buffer.frames)   # the matcher's
    assert [f.label for f in result.found] == ["CD"]                                           # names are lower case
    assert [s.label for s in result.similar] == ["table", "chair"]        # not listed as something else seen


def test_a_search_record_is_plain_json_when_a_hit_has_no_depth():
    hit = Found("cup", "cup", 0.7, (1.0, 2.0, 3.0, 4.0), BLIND, float("nan"), 2.0)
    record = search_record(3.0, SearchResult(["cup"], [hit], [], 1))
    found = json.loads(json.dumps(record, allow_nan=False))["found"][0]
    assert found["bearing_deg"] is None and found["distance"] is None and found["position"] == [None] * 3


def test_search_reports_nothing_found():
    buffer = KeyframeBuffer(seconds=10, every_s=0.5)
    keyframe(buffer, 1.0, [Detection("chair", 0.8, (10, 10, 60, 120))])
    keyframe(buffer, 2.0)
    seen_elsewhere = ObjectFinder(Matcher({"laptop": ["laptop"]}), box_pipeline()).search(["laptop"], buffer.frames)
    assert seen_elsewhere.found == [] and seen_elsewhere.frames_searched == 2
    assert seen_elsewhere.matched == {"laptop": ["laptop"]}       # matched, though not in these views
    no_label = ObjectFinder(Matcher({}), box_pipeline()).search(["flux capacitor"], buffer.frames)
    assert no_label.found == [] and no_label.frames_searched == 2   # no label for it: none of these views shows it
    assert no_label.matched == {}


def test_the_box_engines_keep_the_received_depth_and_measure_on_it():
    raw = np.full((480, 640), 2000, np.uint16)
    raw[:10] = 0                                                # no reading
    kept = Keyframe(1.0, SceneFrame(1.0, 640, 480), raw, 0.001)
    assert kept.depth_raw.dtype == np.uint16                    # 2 bytes a pixel, not a float image
    assert np.array_equal(kept.depth_m(), depth_to_metres(raw), equal_nan=True)


def test_srm_v3_search_reads_the_found_object_from_the_stored_frame():
    rec, depth, _, masks = frame_inputs(3)
    detections = [Detection(f"thing{k}", 0.9, tuple(b), m) for k, (b, m) in enumerate(zip(rec["boxes"], masks))]
    pipeline = engine("srm-v3").pipeline("nyu_kinect")
    pipeline.set_intrinsics(np.ravel(REFERENCE["K"]))
    whole = pipeline.process(None, depth, detections=detections)
    hidden = len(detections) - 1                 # the object asked for
    frame = pipeline.process(None, depth, detections=detections)
    for k, o in enumerate(frame.objects):
        o.track_id, o.name, o.confirmed = 100 + k, f"thing{k}#1", True
    buffer = KeyframeBuffer(seconds=10, every_s=0.5)
    buffer.offer(1.0, frame)
    assert buffer.frames[0].depth_raw is None and all(d.mask is None for d in buffer.frames[0].frame.detections)
    result = ObjectFinder(Matcher({"kettle": [f"thing{hidden}"]}), pipeline).search(["kettle"], buffer.frames)
    held = [e for e in whole.relations if e.attributes.get("state") != "unknown"]
    expected = {(e.label, 100 + e.dst_idx) for e in held if e.src_idx == hidden}
    expected |= {(e.label, 100 + e.src_idx) for e in held                         # symmetric labels, stored once
                 if e.dst_idx == hidden and e.label in ("near", "overlap", "coplanar")}
    assert set(result.found[0].relations) == expected
    found, measured = result.found[0], whole.objects[hidden]
    assert (found.track_id, found.name) == (100 + hidden, f"thing{hidden}#1")
    assert found.features.n_valid == measured.features.n_valid and found.range_m == measured.range_m
    assert found.bearing_deg == measured.bearing_deg and (found.low_m, found.high_m) == (measured.low_m,
                                                                                         measured.high_m)


def test_an_srm_v3_search_reasons_about_no_view_again():
    rec, depth, _, masks = frame_inputs(3)
    detections = [Detection(f"thing{k}", 0.9, tuple(b), m) for k, (b, m) in enumerate(zip(rec["boxes"], masks))]
    pipeline = engine("srm-v3").pipeline("nyu_kinect")
    pipeline.set_intrinsics(np.ravel(REFERENCE["K"]))
    frame = pipeline.process(None, depth, detections=detections)
    buffer = KeyframeBuffer(seconds=10, every_s=0.5)
    buffer.offer(1.0, frame)
    calls = []
    process = pipeline.process
    pipeline.process = lambda *a, **k: calls.append(1) or process(*a, **k)
    result = ObjectFinder(Matcher({"kettle": ["thing0"]}), pipeline).search(["kettle"], buffer.frames)
    assert len(result.found) == 1 and len(result.similar) == len(detections) - 1 and not calls


def test_a_search_hits_relations_get_the_scene_memorys_voice_guards():
    import types
    from cognitus_spatial.language import voiced_in_frame

    def edge(src, label, dst):
        return types.SimpleNamespace(src_idx=src, dst_idx=dst, label=label, attributes={})
    cup, table, shelf, mug = range(4)
    frame = types.SimpleNamespace(
        objects=[types.SimpleNamespace(high_m=h) for h in (-0.4, -0.3, 0.5, -0.4)],
        support=[{"holder": table, "holder_kind": "object", "type": "below", "measured": True, "evidence": "depth"},
                 None, None,
                 {"holder": table, "holder_kind": "object", "type": "below", "measured": True, "evidence": "depth"}],
        relations=[edge(table, "occludes", cup)])
    assert voiced_in_frame(frame, "on", cup, table) == "seems_on"        # the table hides the cup's base
    assert voiced_in_frame(frame, "on", mug, shelf) is None              # the shelf's top is above the camera
    assert voiced_in_frame(frame, "attached_to", cup, table) is None     # no depth evidence of hanging
    assert voiced_in_frame(frame, "left_of", cup, mug) is None           # both on the table: no sideways
    assert voiced_in_frame(frame, "near", cup, mug) == "near"
