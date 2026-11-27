"""Identity, label belief, the name said and physical gating of the tracker; how memory follows a relabelled
object."""

import math

import numpy as np
import pytest

from cognitus_spatial import QualityFlag, SceneFrame, SceneMemory, SceneObject
from cognitus_spatial.depth_features import DepthFeatures
from cognitus_spatial.memory import ObjectRecord, seen_together
from cognitus_spatial.tracking import LATEST_NAMING, NAMING_ENGINES, ObjectTracker, TrackingConfig, naming_engine

FX = 500.0


def obj(label, bbox, z=None, x=0.0, conf=0.9):
    """A detection; ``z=None`` means no usable depth."""
    if z is None:
        nan = float("nan")
        f = DepthFeatures(d_p10=nan, d_p50=nan, d_p90=nan, sigma=nan, rho=0.0, p_3d=np.full(3, nan),
                          q=QualityFlag.UNKNOWN, n_valid=0)
        size = (nan, nan)
    else:
        f = DepthFeatures(d_p10=z - 0.05, d_p50=z, d_p90=z + 0.05, sigma=0.05, rho=0.9,
                          p_3d=np.array([x, 0.0, z]), q=QualityFlag.KNOWN, n_valid=500)
        size = ((bbox[2] - bbox[0]) * z / FX, (bbox[3] - bbox[1]) * z / FX)
    return SceneObject(label, conf, bbox, f, bearing_deg=math.degrees(math.atan2(x, z or 1.0)), size_m=size)


def frame(t, objects):
    return SceneFrame(t, 640, 480, list(objects), [], {})


BOX = (200, 150, 300, 260)


def run(tracker, labels, z=2.0, start=0.0, dt=0.1):
    out = None
    for k, label in enumerate(labels):
        out = tracker.update(frame(start + k * dt, [obj(label, BOX, z)])).objects[0]
    return out


def test_a_flicker_does_not_change_the_label():
    tracker = ObjectTracker()
    o = run(tracker, ["coffee machine"] * 6 + ["kettle"] + ["coffee machine"] * 2)
    assert (o.label, o.name) == ("coffee machine", "coffee maker#1")      # WordNet's word for the sense


def test_a_track_is_named_once_its_share_reaches_the_calibrated_threshold():
    """Six unanimous sightings: 6 / (6 + 1.5) reaches 0.78, five do not; confirmed after three, unnamed until then."""
    tracker = ObjectTracker()
    names = [run(tracker, ["coffee machine"], start=k * 0.1) for k in range(6)]
    assert [o.confirmed for o in names] == [False, False, True, True, True, True]
    assert [o.name for o in names] == [None] * 5 + ["coffee maker#1"]


def test_the_evidence_of_two_kinds_names_the_category_they_share():
    tracker = ObjectTracker()
    o = run(tracker, ["armchair", "swivel chair"] * 4)
    assert o.name == "chair#1"


def test_a_lasting_change_relabels_the_same_object_and_keeps_its_first_name():
    tracker = ObjectTracker()
    first = run(tracker, ["coffee machine"] * 6)
    o = run(tracker, ["kettle"] * 12, start=0.6)
    assert o.track_id == first.track_id
    assert (o.label, first.name, o.name) == ("kettle", "coffee maker#1", "coffee maker#1")
    assert "coffee machine" in o.label_alternatives and o.label_certainty < 1.0


def test_old_evidence_fades_so_the_label_can_recover():
    tracker = ObjectTracker(TrackingConfig(label_half_life_s=1.0))
    run(tracker, ["coffee machine"] * 40)                     # four seconds of one label
    o = run(tracker, ["kettle"] * 30, start=4.0)              # then three seconds of another
    assert o.label == "kettle"


def test_measured_confident_detections_outweigh_faint_depthless_ones():
    tracker = ObjectTracker()
    for k in range(10):
        label, z, conf = ("cup", 1.5, 0.9) if k % 3 == 0 else ("bowl", None, 0.3)
        o = tracker.update(frame(k * 0.1, [obj(label, BOX, z, conf=conf)])).objects[0]
    assert o.label == "cup"                                   # 4 strong votes beat 6 faint ones


def test_an_impossible_jump_in_depth_is_another_object():
    tracker = ObjectTracker()
    near = run(tracker, ["chair"] * 4, z=1.5)
    far = tracker.update(frame(0.4, [obj("chair", BOX, z=4.0)])).objects[0]   # same box, 2.5 m further
    assert far.track_id != near.track_id


def test_a_metric_size_change_beyond_the_limit_is_another_object():
    tracker = ObjectTracker(TrackingConfig(max_size_ratio=2.0))
    small = run(tracker, ["box"] * 4, z=2.0)
    big = tracker.update(frame(0.4, [obj("box", (180, 120, 420, 400), z=2.0)])).objects[0]
    assert big.track_id != small.track_id


def test_faint_objects_need_more_sightings_to_be_confirmed():
    def frames_to_confirm(z, conf):
        tracker = ObjectTracker(TrackingConfig(min_hits=3, min_evidence=1.5))
        for k in range(30):
            if tracker.update(frame(k * 0.1, [obj("person", BOX, z, conf=conf)])).objects[0].confirmed:
                return k + 1
        return None
    strong, faint = frames_to_confirm(2.0, 0.9), frames_to_confirm(None, 0.3)
    assert strong == 3
    assert faint >= 3 * strong                               # 0.3 x 0.5 per sighting, fading


def test_memory_follows_a_relabelled_object_under_its_first_name_and_keeps_its_history():
    tracker, memory = ObjectTracker(), SceneMemory()
    events = []
    for k in range(18):
        label = "coffee machine" if k < 6 else "kettle"
        events += memory.update(tracker.update(frame(k * 0.1, [obj(label, BOX, 2.0)])))
    rec = memory.find("coffee maker#1")
    assert (rec.label, rec.first_seen, rec.span_start) == ("kettle", 0.2, 0.5)   # confirmed at 0.2, named at 0.5
    assert [e.kind for e in events] == ["appeared"]


def test_one_missed_detection_does_not_end_visibility_and_a_short_gap_writes_nothing():
    tracker, memory = ObjectTracker(), SceneMemory()
    events = []
    for k in range(10):
        objects = [] if k == 6 else [obj("lamp", BOX, 2.0)]
        events += memory.update(tracker.update(frame(k * 0.1, objects)))
    assert memory.find("lamp#1").visible and [e.kind for e in events] == ["appeared"]
    assert memory.update(tracker.update(frame(2.0, []))) == []            # out of view, the span still open
    assert not memory.find("lamp#1").visible
    events = memory.update(tracker.update(frame(9.5, [])))
    assert [(e.kind, e.stamp, e.since) for e in events] == [("left_view", 0.9, 0.5)]   # the span from its naming


def test_the_visibility_grace_follows_the_frame_rate():
    tracker, memory = ObjectTracker(TrackingConfig(min_hits=2)), SceneMemory()
    t = 0.0
    for k in range(10):                                   # recorded scenes: about 1.8 frames a second
        objects = [] if k == 8 else [obj("lamp", BOX, 2.0)]
        memory.update(tracker.update(frame(t, objects)))
        if k == 8:
            assert memory.find("lamp#1").visible            # one missed frame of 0.56 s is no absence
        t += 0.56
    assert memory.visible_grace_s == 2.5 * 0.56


def test_an_object_back_after_it_left_view_opens_a_new_span():
    tracker, memory = ObjectTracker(), SceneMemory(left_view_after_s=3.0)
    for k in range(6):
        memory.update(tracker.update(frame(k * 0.1, [obj("lamp", BOX, 2.0)])))
    events = memory.update(tracker.update(frame(4.0, [])))
    assert [e.kind for e in events] == ["left_view"]
    events = []
    for k in range(3):                                     # within the tracker's re-acquisition time
        events += memory.update(tracker.update(frame(4.5 + k * 0.1, [obj("lamp", BOX, 2.0)])))
    assert [e.kind for e in events] == ["returned"] and memory.find("lamp#1").span_start == 4.7


def test_objects_of_one_label_seen_in_the_same_frame_are_certainly_two():
    tracker, memory = ObjectTracker(), SceneMemory()
    for k in range(6):
        memory.update(tracker.update(frame(k * 0.1, [obj("chair", (20, 200, 140, 470), 1.6, -0.6),
                                                     obj("chair", (400, 200, 520, 470), 1.6, 0.6)])))
    one, two = memory.find("chair#1"), memory.find("chair#2")
    assert one.seen_with == {two.track_id} and two.seen_with == {one.track_id}


def test_only_records_seen_in_the_same_frames_count_as_different_objects():
    a, b, c = (ObjectRecord(k, f"chair#{k}", "chair", 0.0, 1.0, 0.9) for k in (1, 2, 3))
    a.seen_with, b.seen_with = {2}, {1}            # c never shared a frame with them: maybe a broken track
    assert [r.track_id for r in seen_together([a, b, c])] == [1, 2]
    assert [r.track_id for r in seen_together([c])] == [3] and seen_together([]) == []


def test_a_forgotten_record_leaves_no_trace_in_the_others():
    tracker, memory = ObjectTracker(), SceneMemory(forget_after_s=5.0)
    for k in range(6):
        memory.update(tracker.update(frame(k * 0.1, [obj("chair", (20, 200, 140, 470), 1.6, -0.6),
                                                     obj("chair", (400, 200, 520, 470), 1.6, 0.6)])))
    assert all(rec.seen_with for rec in memory.objects.values())
    for k in range(16):                            # the left chair is gone, and forgotten
        memory.update(tracker.update(frame(0.5 + k * 0.5, [obj("chair", (400, 200, 520, 470), 1.6, 0.6)])))
    [right] = memory.objects.values()
    assert right.seen_with == set()


def test_a_box_cut_by_the_border_keeps_its_track_whatever_its_size():
    tracker = ObjectTracker(TrackingConfig(max_size_ratio=2.0))
    full = run(tracker, ["sofa"] * 4, z=2.0)
    cut = tracker.update(frame(0.4, [obj("sofa", (0, 150, 300, 260), z=2.0)])).objects[0]   # 3x wider, at the edge
    assert cut.track_id == full.track_id


def test_a_turn_of_the_camera_does_not_break_a_track():
    tracker = ObjectTracker()
    still = run(tracker, ["cup"] * 4, z=1.8)
    turned = (BOX[0] - 160, BOX[1], BOX[2] - 160, BOX[3])                  # the whole view moved 160 px left
    o = tracker.update(frame(0.4, [obj("cup", turned, z=1.8)]), shift=(-160.0, 0.0)).objects[0]
    assert o.track_id == still.track_id
    unknown = ObjectTracker()
    first = run(unknown, ["cup"] * 4, z=1.8)
    assert unknown.update(frame(0.4, [obj("cup", turned, z=1.8)])).objects[0].track_id != first.track_id


def test_a_lost_track_does_not_jump_in_depth_onto_another_object():
    tracker = ObjectTracker()
    run(tracker, ["chair"] * 4, z=1.5)
    # 1.4 m deeper 0.4 s later: farther than the camera can travel along its line of sight, although within what a
    # turn of the camera could sweep across it
    later = tracker.update(frame(0.7, [obj("chair", BOX, z=2.9)])).objects[0]
    assert later.track_id != 1


def test_a_label_held_for_long_stays_an_alternative_after_its_evidence_fades():
    tracker = ObjectTracker(TrackingConfig(label_half_life_s=1.0))
    run(tracker, ["coffee machine"] * 20)
    o = run(tracker, ["kettle"] * 25, start=2.0)
    assert o.label == "kettle" and o.label_alternatives == ("coffee machine",)


def test_labels_of_one_kind_vote_together_and_keep_one_name():
    """The detector names one table three ways; together they are a table, certain, with one name throughout."""
    tracker = ObjectTracker()
    o = run(tracker, ["cocktail table", "table", "cocktail table", "kitchen table"] * 3)
    assert o.name == "table#1" and o.label in ("cocktail table", "table", "kitchen table")
    assert o.label_certainty == 1.0 and o.label_alternatives == ()


def test_another_kind_must_outweigh_the_whole_kind_to_take_over():
    """Two tables' worth of labels against one chair label: the chair evidence is an alternative, not a switch."""
    tracker = ObjectTracker()
    o = run(tracker, ["cocktail table", "kitchen table"] * 4 + ["chair"] * 3)
    assert o.name == "table#1" and o.label_alternatives == ("chair",)


def test_a_lost_object_is_reacquired_by_its_kind():
    tracker = ObjectTracker()
    first = run(tracker, ["cocktail table", "kitchen table"] * 3)
    for k in range(25):                                        # out of view long enough for the track to end
        tracker.update(frame(0.6 + k * 0.1, []))
    again = run(tracker, ["kitchen table"] * 3, start=3.1)
    assert again.track_id == first.track_id and first.name == again.name == "table#1"


def test_a_reacquired_track_goes_on_with_the_evidence_of_the_lost_one():
    """Five sightings leave the first track unnamed (5 / 6.5); the new track's own two sightings before it was
    confirmed stay with the identity it gives up, and its next sightings add to the faded five."""
    tracker = ObjectTracker()
    first = run(tracker, ["cocktail table"] * 5)
    for k in range(25):
        tracker.update(frame(0.5 + k * 0.1, []))
    seen = [run(tracker, ["kitchen table"], start=3.0 + k * 0.1) for k in range(6)]
    assert first.name is None and all(o.track_id == first.track_id for o in seen[2:])
    named = next(k for k, o in enumerate(seen) if o.name)
    assert seen[named].name == "table#1" and named == 4    # (5 x 0.5^(2.5/4) + 3) / (that + 1.5) passes 0.78


# ---------------------------------------------------------------------------- the naming engines
# The tests above run the default, naming-v2; naming-v1 (the label vote) stays selectable as the baseline.

def label_vote(**overrides):
    return ObjectTracker(TrackingConfig(naming_engine="naming-v1", **overrides))


def test_both_naming_engines_are_registered_and_the_latest_is_the_default():
    assert sorted(NAMING_ENGINES) == ["naming-v1", "naming-v2"]
    assert LATEST_NAMING == TrackingConfig().naming_engine == "naming-v2"
    assert naming_engine().name == LATEST_NAMING and naming_engine("naming-v1").name == "naming-v1"
    assert all(e.title and e.reference for e in NAMING_ENGINES.values())
    with pytest.raises(KeyError, match="naming-v3"):
        naming_engine("naming-v3")


def test_the_label_vote_names_a_track_after_its_kind_once_it_is_confirmed():
    tracker = label_vote()
    o = run(tracker, ["coffee machine"] * 6 + ["kettle"] + ["coffee machine"] * 2)
    assert (o.label, o.name) == ("coffee machine", "coffee machine#1")
    first = run(label_vote(), ["coffee machine"] * 3)
    assert first.confirmed and first.name == "coffee machine#1"


def test_the_label_vote_renames_a_relabelled_object_and_says_the_old_kind_as_what_it_could_be():
    tracker = label_vote()
    first = run(tracker, ["coffee machine"] * 4)
    o = run(tracker, ["kettle"] * 7, start=0.4)
    assert o.track_id == first.track_id
    assert (o.label, o.name) == ("kettle", "kettle#1")
    assert "coffee machine" in o.label_alternatives and "coffee machine" in o.name_alternatives


def test_memory_keeps_the_old_name_of_a_relabelled_object_as_an_alias_under_the_label_vote():
    tracker, memory = label_vote(), SceneMemory()
    events = []
    for k in range(16):
        label = "coffee machine" if k < 4 else "kettle"
        events += memory.update(tracker.update(frame(k * 0.1, [obj(label, BOX, 2.0)])))
    rec = memory.find("kettle#1")
    assert rec is memory.find("coffee machine#1")             # one object, found by either name
    assert (rec.label, rec.aliases, rec.first_seen) == ("kettle", ["coffee machine#1"], 0.2)
    assert [e.kind for e in events].count("appeared") == 1
    relabel = next(e for e in events if e.kind == "relabelled")
    assert (relabel.subject, relabel.obj) == ("kettle#1", "coffee machine#1")


def test_hierarchical_naming_says_no_alternatives_and_keeps_its_first_name():
    tracker = ObjectTracker()
    first = run(tracker, ["coffee machine"] * 6)
    o = run(tracker, ["kettle"] * 12, start=0.6)
    assert (first.name, o.name, o.name_alternatives) == ("coffee maker#1", "coffee maker#1", ())
