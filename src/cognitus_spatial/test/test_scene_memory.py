"""Tracking, scene memory and fact generation on synthetic scene frames."""

import math

import numpy as np
import pytest

from cognitus_spatial import QualityFlag, SceneFrame, SceneMemory, SceneObject
from cognitus_spatial.depth_features import DepthFeatures
from cognitus_spatial.language import (describe_object, is_informative, relation_from, relation_sentence,
                                       scene_facts, select_relations, voiced)
from cognitus_spatial.memory import ObjectRecord
from cognitus_spatial.relations import RelationEdge
from cognitus_spatial.tracking import ObjectTracker, TrackingConfig


def obj(label, bbox, z, x=0.0, conf=0.9):
    f = DepthFeatures(d_p10=z - 0.05, d_p50=z, d_p90=z + 0.05, sigma=0.05, rho=0.9,
                      p_3d=np.array([x, 0.0, z]), q=QualityFlag.KNOWN, n_valid=500)
    return SceneObject(label, conf, bbox, f, bearing_deg=math.degrees(math.atan2(x, z)))


def frame(t, objects, relations=()):
    return SceneFrame(t, 640, 480, list(objects), [RelationEdge(*r) for r in relations], {})


def test_tracker_keeps_identity_and_confirms_after_min_hits():
    tracker = ObjectTracker(TrackingConfig(min_hits=3))
    names = []
    for k in range(6):
        f = tracker.update(frame(k * 0.1, [obj("cup", (100 + 2 * k, 100, 140 + 2 * k, 150), 1.2)]))
        names.append((f.objects[0].track_id, f.objects[0].confirmed, f.objects[0].name))
    assert len({n[0] for n in names}) == 1
    assert [n[1] for n in names] == [False, False, True, True, True, True]
    assert [n[2] for n in names] == [None] * 5 + ["cup#1"]     # named once its share reaches the threshold


def test_tracker_label_vote_absorbs_synonym_flicker_and_the_name_says_what_the_evidence_settles():
    tracker = ObjectTracker(TrackingConfig(min_hits=2))
    for k, label in enumerate(["cabinet", "cabinet", "shelf", "cabinet", "cabinet", "cabinet"]):
        f = tracker.update(frame(k * 0.1, [obj(label, (10, 10, 200, 300), 2.0)]))
    assert f.objects[0].label == "cabinet"
    assert f.objects[0].name == "instrumentality#1"     # cabinet and shelf: only the category above both


def test_tracker_reacquires_a_recently_lost_object():
    tracker = ObjectTracker(TrackingConfig(min_hits=2, max_age_s=0.5, reacquire_s=5.0))
    for k in range(3):
        first = tracker.update(frame(k * 0.1, [obj("fridge", (20, 20, 200, 400), 1.5)])).objects[0]
    tracker.update(frame(1.0, []))                       # turned away: the track expires
    for k in range(5):                                   # turned back: a new track, same identity
        f = tracker.update(frame(2.0 + k * 0.1, [obj("fridge", (400, 20, 600, 400), 1.5)]))
    assert f.objects[0].track_id == first.track_id and f.objects[0].name == "refrigerator#1"   # WordNet's word


def _confirmed(name, label, bbox, z, x=0.0, track_id=1):
    o = obj(label, bbox, z, x)
    o.track_id, o.name, o.confirmed = track_id, name, True
    return o


def test_a_missed_detection_does_not_end_a_relation_seen_from_here_but_leaving_the_view_does():
    memory = SceneMemory()
    cup = _confirmed("cup#1", "cup", (100, 200, 140, 240), 1.20, track_id=1)
    bowl = _confirmed("bowl#1", "bowl", (400, 200, 440, 240), 1.20, track_id=2)
    for k in range(8):                                   # 2 frames a second: left of, stated
        memory.update(frame(k * 0.5, [cup, bowl], [(0, 1, "left_of", {})]))
    assert [label for _, label, _, _ in memory.stable_relations()] == ["left_of"]
    memory.update(frame(4.0, [cup]))                     # the bowl missed once: still in view, nothing changes
    memory.update(frame(4.5, [cup, bowl], [(0, 1, "left_of", {})]))
    assert [label for _, label, _, _ in memory.stable_relations()] == ["left_of"]
    for k in range(10):                                  # the bowl gone for 5 s: it has left the view
        memory.update(frame(5.0 + k * 0.5, [cup]))
    memory.update(frame(10.0, [cup, bowl], [(0, 1, "left_of", {})]))
    assert memory.stable_relations() == []               # seen again: the relation from here starts again


def test_evidence_against_a_relation_is_kept_and_a_watched_one_is_refuted_by_false_frames_alone():
    memory = SceneMemory()
    cup = _confirmed("cup#1", "cup", (300, 200, 340, 240), 1.20, track_id=1)
    table = _confirmed("table#1", "table", (200, 240, 500, 400), 1.25, track_id=2)
    for k in range(10):
        memory.update(frame(k * 0.25, [cup, table], [(0, 1, "on", {})]))
    refuted = []
    for k in range(10, 60):                                  # the cup taken off: FALSE frame after frame
        memory.update(frame(k * 0.25, [cup, table]))
        refuted.append((1, "on", 2) in memory.refuted_relations())
    assert refuted[-1] and all(refuted[refuted.index(True):])   # once against, it stays known (never dropped at 0)
    fresh = SceneMemory()                                    # a new session: the map still keeps "on" open
    fresh.update(frame(0.0, [cup, table]))
    fresh.watch([(1, "on", 2)])
    for k in range(1, 6):
        fresh.update(frame(k * 0.25, [cup, table]))
    assert (1, "on", 2) in fresh.refuted_relations() and not fresh.stable_relations()


def test_memory_reports_appearance_and_a_relation_once_its_evidence_is_enough():
    memory = SceneMemory()
    cup = _confirmed("cup#1", "cup", (300, 200, 340, 240), 1.20, track_id=1)
    table = _confirmed("table#1", "table", (200, 240, 500, 400), 1.25, track_id=2)
    kinds, stable = [], []
    for k in range(8):                                   # 2 frames a second
        events = memory.update(frame(k * 0.5, [cup, table], [(0, 1, "on", {})]))
        kinds += [(e.kind, e.relation) for e in events]
        stable.append(bool(memory.stable_relations()))
    assert ("appeared", None) in kinds
    assert stable.index(True) == 6                       # after 3 s of frames (each counts its half second, the
                                                         # first, with no interval known yet, nothing)
    assert kinds.count(("relation", "on")) == 1          # announced once, when it became stable
    assert [(a.name, label, b.name) for a, label, b, _ in memory.stable_relations()] == \
        [("cup#1", "on", "table#1")]


def test_an_undecided_frame_adds_nothing_while_a_false_one_counts_against():
    cup = _confirmed("cup#1", "cup", (300, 200, 340, 240), 1.20, track_id=1)
    table = _confirmed("table#1", "table", (200, 240, 500, 400), 1.25, track_id=2)
    held, unknown = [(0, 1, "on", {})], [(0, 1, "on", {"state": "unknown"})]
    results = []
    for middle in (unknown, []):                         # the sensor could not decide / decided FALSE
        memory = SceneMemory()
        for k, edges in enumerate([held] * 7 + [middle] * 4 + [held] * 2):
            memory.update(frame(k * 0.5, [cup, table], edges))
        results.append([label for _, label, _, _ in memory.stable_relations()])
    assert results == [["on"], []]


def test_a_relation_near_its_threshold_does_not_flicker():
    memory = SceneMemory()
    cup = _confirmed("cup#1", "cup", (300, 200, 340, 240), 1.20, track_id=1)
    bowl = _confirmed("bowl#1", "bowl", (360, 200, 400, 240), 1.20, track_id=2)
    clear, borderline = [(0, 1, "near", {"value": 0.1})], [(0, 1, "near", {"value": 0.49})]
    said = []
    for k in range(40):                                  # a clear start, then the gap hovers at the threshold
        edges = clear if k < 6 else (borderline if k % 2 else [])
        said += [e for e in memory.update(frame(k * 0.5, [cup, bowl], edges)) if e.kind == "relation"]
    assert len(said) == 1 and not memory.stable_relations()     # stated once, then given up, never again


def test_left_and_right_start_again_when_the_camera_moves_but_on_persists():
    memory = SceneMemory()
    edges = [(0, 1, "left_of", {"value": 20.0}), (0, 1, "on", {})]
    for k in range(8):
        cup = _confirmed("cup#1", "cup", (300, 200, 340, 240), 1.2, track_id=1)
        table = _confirmed("table#1", "table", (200, 240, 500, 400), 1.25, track_id=2)
        memory.update(frame(k * 0.5, [cup, table], edges))
    assert sorted(label for _, label, _, _ in memory.stable_relations()) == ["left_of", "on"]
    cup = _confirmed("cup#1", "cup", (300, 200, 340, 240), 2.2, track_id=1)          # the camera stepped back 1 m
    table = _confirmed("table#1", "table", (200, 240, 500, 400), 2.25, track_id=2)
    memory.update(frame(4.0, [cup, table], edges))
    assert [label for _, label, _, _ in memory.stable_relations()] == ["on"]


def test_facts_put_the_nearest_object_first_and_state_distances():
    memory = SceneMemory()
    memory.update(frame(0.0, [_confirmed("sink#1", "sink", (400, 200, 500, 260), 3.0, 0.8, 1),
                              _confirmed("chair#1", "chair", (100, 250, 220, 470), 0.9, -0.3, 2)]))
    lines = scene_facts(memory).splitlines()
    assert lines[1].startswith("- chair#1: 0.9 m")
    assert "sink#1: 3.0 m" in lines[2]


def _record(name, label, bbox, z=1.0):
    return ObjectRecord(1, name, label, 0.0, 0.0, 0.9, distance=z, position=np.array([0.0, 0.0, z]), bbox=bbox)


def test_only_measured_support_is_voiced():
    cup = _record("cup#1", "cup", (300, 200, 340, 240))
    table = _record("table#1", "table", (200, 240, 500, 400))
    assert is_informative(cup, "on", table)                   # srm-v3: a measured support edge
    assert not is_informative(cup, "on_refined", table)       # srm-v1/v2: an image-plane contact, not support


def test_relation_is_rephrased_from_the_subject_side():
    trash = _record("trash can#1", "trash can", (0, 200, 80, 340))
    table = _record("table#1", "table", (100, 240, 500, 400))
    assert relation_from(trash, table, "left_of", trash) == "trash can#1 is to the right of table#1"
    assert relation_from(trash, trash, "behind", table).startswith("trash can#1 is behind table#1")


def test_directional_relations_are_dropped_between_distant_objects():
    memory = SceneMemory()
    near = [_confirmed("cup#1", "cup", (100, 200, 140, 240), 1.0, -0.2, 1),
            _confirmed("bowl#1", "bowl", (160, 200, 200, 240), 1.0, 0.0, 2),
            _confirmed("clock#1", "clock", (500, 20, 540, 60), 4.0, 2.0, 3)]
    for k in range(8):
        memory.update(frame(k * 0.5, near, [(0, 1, "left_of", {}), (0, 2, "left_of", {})]))
    pairs = {(a.name, b.name) for a, _, b, _ in select_relations(memory)}
    assert ("cup#1", "bowl#1") in pairs
    assert ("cup#1", "clock#1") not in pairs


def test_symmetric_relation_is_stable_whatever_the_detection_order():
    memory = SceneMemory()
    cup = _confirmed("cup#1", "cup", (100, 200, 140, 240), 1.0, -0.2, 1)
    bowl = _confirmed("bowl#1", "bowl", (160, 200, 200, 240), 1.0, 0.0, 2)
    events = []
    for k in range(8):
        objects = [cup, bowl] if k % 2 == 0 else [bowl, cup]     # the detector reorders boxes every frame
        events += memory.update(frame(k * 0.5, objects, [(0, 1, "near_three_d", {})]))
    assert [e.kind for e in events if e.kind == "relation"] == ["relation"]
    assert len(memory.stable_relations()) == 1


def _placed(name, label, rng, bearing, low, high, z=None, track_id=1, noisy=False):
    """A confirmed srm-v3 object at horizontal range ``rng`` (its optical depth ``z`` differs off axis)."""
    o = _confirmed(name, label, (300, 200, 340, 240), z or rng * 0.9, 0.0, track_id)
    o.range_m, o.bearing_deg, o.low_m, o.high_m = rng, bearing, low, high
    if noisy:
        o.features = DepthFeatures(d_p10=1.0, d_p50=2.0, d_p90=3.0, sigma=1.0, rho=0.9, p_3d=o.features.p_3d,
                                   q=QualityFlag.NOISY, n_valid=500)
    return o


def test_spoken_distance_is_the_horizontal_range_and_height_is_above_the_floor():
    memory = SceneMemory()
    f = frame(0.0, [_placed("cup#1", "cup", 2.0, 15.0, -0.6, -0.4)])
    f.camera_height_m = 1.2
    memory.update(f)
    cup = memory.find("cup#1")
    line = describe_object(cup, memory.stamp, memory.camera_height)
    assert line == "cup#1: 2.0 m from me, slightly to my right, at table height (0.7 m above the floor)"
    assert memory.height_above_floor(cup) == (pytest.approx(0.6), pytest.approx(0.8))
    high = _placed("lamp#1", "lamp", 2.0, -40.0, 0.5, 0.7, track_id=2)
    memory.update(frame(0.5, [high]))
    assert "on my left, above me (1.8 m above the floor)" in describe_object(memory.find("lamp#1"), 0.5, 1.2)


def test_a_distance_that_went_stale_in_view_and_an_unclear_one_are_not_spoken():
    memory = SceneMemory()
    memory.update(frame(0.0, [_placed("cup#1", "cup", 2.0, 0.0, -0.6, -0.4)]))
    nan = float("nan")
    lost = SceneObject("cup", 0.9, (300, 200, 340, 240),
                       DepthFeatures(d_p10=nan, d_p50=nan, d_p90=nan, sigma=nan, rho=0.0, p_3d=np.full(3, nan),
                                     q=QualityFlag.UNKNOWN, n_valid=0), 1, "cup#1", True, 0.0)
    for k in range(1, 6):                                    # still in view, its depth gone
        memory.update(frame(k * 0.5, [lost]))
    cup = memory.find("cup#1")
    assert cup.visible and "m from me" not in describe_object(cup, memory.stamp)
    assert "straight ahead of me" in describe_object(cup, memory.stamp)          # the bearing stays fresh
    memory.update(frame(3.0, [_placed("pole#1", "pole", 2.0, 0.0, -0.6, 0.4, track_id=2, noisy=True)]))
    assert "distance unclear" in describe_object(memory.find("pole#1"), memory.stamp)


def test_an_object_out_of_view_is_told_with_when_it_was_last_seen():
    memory = SceneMemory()
    memory.update(frame(0.0, [_placed("cup#1", "cup", 2.0, 0.0, -0.6, -0.4)]))
    memory.update(frame(40.0, []))
    assert describe_object(memory.find("cup#1"), memory.stamp).endswith("; when I last saw it, 40 s ago")


def test_relation_numbers_are_the_engines_measured_values():
    cup, kettle = _record("cup#1", "cup", (300, 200, 340, 240), 1.0), _record("kettle#1", "kettle", (300, 200, 360,
                                                                                                    260), 1.9)
    assert relation_sentence(cup, "in_front_of", kettle, {"value": 0.42}) == \
        "cup#1 is in front of kettle#1, 0.4 m closer to me"                    # not the 0.9 m between centroids
    assert relation_sentence(cup, "near", kettle, {"value": 0.18}) == \
        "cup#1 is within half a metre of kettle#1 (0.2 m between them)"
    assert relation_sentence(cup, "in_front_of", kettle) == "cup#1 is in front of kettle#1"   # no value: no number


def _guarded(support, relations, cup_high=-0.5, table_high=-0.3):
    """A cup and a table seen in 8 frames (4 s) with these support records and srm-v3 relations; heights along
    gravity with the camera at 0 (the table's top below the camera unless ``table_high`` > 0)."""
    memory = SceneMemory()
    for k in range(8):
        cup = _placed("cup#1", "cup", 1.5, -5.0, cup_high - 0.1, cup_high, track_id=1)
        table = _placed("table#1", "table", 1.6, 5.0, -0.9, table_high, track_id=2)
        f = frame(k * 0.5, [cup, table], relations)
        f.support = support
        memory.update(f)
    return memory, memory.find("cup#1"), memory.find("table#1")


def test_attached_to_is_said_only_with_depth_evidence():
    image = [{"holder": 1, "holder_kind": "object", "type": "behind", "measured": True, "evidence": "image"}, None]
    memory, cup, table = _guarded(image, [(0, 1, "attached_to", {"value": None})])
    assert memory.holds(cup, "attached_to", table) and voiced(memory, cup, "attached_to", table) is None
    depth = [dict(image[0], evidence="depth"), None]
    memory, cup, table = _guarded(depth, [(0, 1, "attached_to", {"value": None})])
    assert voiced(memory, cup, "attached_to", table) == "attached_to"


def test_on_is_held_back_from_below_the_holder_and_hedged_when_the_holder_hides_the_object():
    held = [{"holder": 1, "holder_kind": "object", "type": "below", "measured": True, "evidence": "depth"}, None]
    memory, cup, table = _guarded(held, [(0, 1, "on", {})])
    assert voiced(memory, cup, "on", table) == "on"
    memory, cup, table = _guarded(held, [(0, 1, "on", {})], table_high=0.2)          # its top is above the camera
    assert voiced(memory, cup, "on", table) is None
    memory, cup, table = _guarded(held, [(0, 1, "on", {}), (1, 0, "occludes", {"value": 0.9})])
    assert voiced(memory, cup, "on", table) == "seems_on"
    assert "cup#1 seems to be on table#1" in scene_facts(memory)


def test_no_left_or_right_between_stacked_objects_or_on_one_holder():
    held = [{"holder": 1, "holder_kind": "object", "type": "below", "measured": True, "evidence": "depth"}, None]
    memory, cup, table = _guarded(held, [(0, 1, "on", {}), (0, 1, "left_of", {"value": 10.0})])
    assert memory.holds(cup, "left_of", table) and voiced(memory, cup, "left_of", table) is None
    floor = [{"holder": None, "holder_kind": "floor", "type": "below", "measured": True, "evidence": "depth"}] * 2
    memory, cup, table = _guarded(floor, [(0, 1, "left_of", {"value": 10.0})])
    assert voiced(memory, cup, "left_of", table) == "left_of"           # the floor is not a shared holder


def test_an_object_gets_and_keeps_its_place_in_the_map():
    from cognitus_spatial.pipeline import place_in_world, frame_from_dict
    import math as _m
    f = frame(0.0, [obj("chair", (10, 10, 60, 90), 2.0, 0.5)])
    # the optical frame (x right, y down, z forward) of a camera at (1, 2, 0.2) facing the map's +x
    q = (0.5, -0.5, 0.5, -0.5)
    place_in_world(f, (1.0, 2.0, 0.2), q)
    x, y, z = f.objects[0].world
    assert _m.isclose(x, 3.0, abs_tol=1e-9) and _m.isclose(y, 1.5, abs_tol=1e-9) and _m.isclose(z, 0.2, abs_tol=1e-9)
    assert frame_from_dict(f.to_dict()).objects[0].world == (3.0, 1.5, 0.2)
