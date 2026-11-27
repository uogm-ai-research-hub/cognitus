"""The object map of a place, on synthetic frames whose camera, boxes and depth view agree (the depth view shows what
the camera would measure: the background 3.5 m away, an object's own surface where ``occupied`` puts it).

Into the map: an object enters after enough sightings and says nothing before; a detector's passing mistake leaves
no record.  Which object: one object called by two names stays one record, by its most frequent name, on one track or
on a new one; one object seen by a track that broke stays one record; objects seen together stay apart (two of a
kind, or two kinds side by side), also in a later session; a height seen whole tells two boxes apart while a part or
another side does not; a track id given again elsewhere moves no record; records matched in one frame are never
merged away meanwhile.  Still there: an object only missed by the detector while depth shows its surface is never
gone, nor one hidden, out of view, beyond the measured depth or behind the camera, nor one lying flat on a surface;
an object whose place depth shows empty is gone (one event); another one of its kind in its place replaced it; the
same one elsewhere moved; at its place again it is back, once seen enough (a glimpse is not enough).  The rest: a
loop closure moves the objects with their node; relations begin and end, a symmetric one under one key; two records
of one object fold together after two places merged, the surer weighing more; records gone long ago are pruned;
each time keeps whether the clock was trusted; people are not kept."""

import math

import numpy as np
import pytest

from cognitus_spatial import SceneFrame
from cognitus_spatial.appearance import histogram
from cognitus_spatial.depth_features import DepthFeatures, QualityFlag
from cognitus_spatial.object_map import MapObject, ObjectMap, ObjectMapConfig, PoseGraph, Relation, quaternion_matrix
from cognitus_spatial.pipeline import SceneObject
from cognitus_spatial.vocabulary import vocabulary

FX, CX, CY, W, H = 525.0, 320.0, 240.0, 640, 480
ROWS, COLS = 24, 32
RED = tuple(histogram(np.zeros(200), np.ones(200), np.full(200, 0.8)))
BLUE = tuple(histogram(np.full(200, 0.62), np.ones(200), np.full(200, 0.8)))


def camera(x=0.0, y=0.0, yaw=0.0, z=0.3):
    """The optical frame's pose in the map of a level camera at (x, y, z) facing ``yaw``: x, y, z, qx, qy, qz, qw."""
    c, s = math.cos(yaw), math.sin(yaw)
    ahead, left = np.array([c, s, 0.0]), np.array([-s, c, 0.0])
    R = np.column_stack([-left, [0.0, 0.0, -1.0], ahead])              # optical x right, y down, z ahead
    w = math.sqrt(max(1e-12, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
    q = ((R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w)
    assert np.allclose(quaternion_matrix(*q), R, atol=1e-9)
    return (x, y, z) + q


def optical(world, pose):
    t, R = np.array(pose[:3]), quaternion_matrix(*pose[3:])
    return R.T @ (np.asarray(world, float) - t)


def thing(label, world, pose, track=None, colour=RED, size=(0.1, 0.12), whole=True, confirmed=True, radius=0.05,
          placed=True):
    """A detection of ``label`` at ``world`` as the camera at ``pose`` sees it: its box from the projection
    (``placed`` False: perception gave it no position, as for an object without depth)."""
    p = optical(world, pose)
    u, v, half = FX * p[0] / p[2] + CX, FX * p[1] / p[2] + CY, radius * FX / p[2]
    f = DepthFeatures(d_p10=p[2] - 0.02, d_p50=p[2], d_p90=p[2] + 0.02, sigma=0.01, rho=0.9, p_3d=p,
                      q=QualityFlag.KNOWN, n_valid=500)
    return SceneObject(label, 0.9, (u - half, v - half, u + half, v + half), f, track, f"{label}#{track}",
                       confirmed, world=tuple(float(w) for w in world) if placed else None, colour=colour,
                       extent_m=size, extent_whole=whole)


def occupied(pose, *places, radius=0.05):
    """Depth-view patches where objects (or the surface they lie on) are: each place's blocks at its depth."""
    out = []
    for world in places:
        p = optical(world, pose)
        u, v, half = FX * p[0] / p[2] + CX, FX * p[1] / p[2] + CY, radius * FX / p[2] + 20
        rows = slice(max(0, int((v - half) * ROWS / H)), int((v + half) * ROWS / H) + 1)
        cols = slice(max(0, int((u - half) * COLS / W)), int((u + half) * COLS / W) + 1)
        out.append(((rows, cols), p[2]))
    return out


def frame(stamp, pose, objects, far=3.5, near=(), support=None):
    """A frame from ``pose`` whose depth view sees ``far`` everywhere, each detected object with a position at its
    depth over its box (it was measured there), and each of ``near`` ((blocks, depth))."""
    view = np.full((ROWS, COLS), int(far * 1000), np.uint16)
    for o in objects:
        if o.world is not None:
            u0, v0, u1, v1 = o.bbox
            view[max(0, int(v0 * ROWS / H)):int(v1 * ROWS / H) + 1,
                 max(0, int(u0 * COLS / W)):int(u1 * COLS / W) + 1] = int(o.features.d_p50 * 1000)
    for blocks, depth in near:
        view[blocks] = int(depth * 1000)
    return SceneFrame(stamp, W, H, objects, support=support or [None] * len(objects), intrinsics=(FX, FX, CX, CY),
                      camera_pose=pose, depth_view=view)


def run(m, frames, wall0=1000.0, clock_ok=True):
    events = []
    for f in frames:
        events += m.observe(f, wall0 + f.stamp, clock_ok=clock_ok)
    return events


POSE = camera()
CUP = (1.5, 0.0, 0.3)                       # straight ahead, at the camera's height
SIDE = camera(yaw=math.pi / 2)              # turned left: the counter
COUNTER = (0.0, 1.6, 0.3)


def seen_for(m, start, pose, things, n=12, near=()):
    return run(m, [frame(start + 0.25 * k, pose, things(), near=near) for k in range(n)])


def known_cup(colour=RED):
    m = ObjectMap("place-1")
    seen_for(m, 0.0, POSE, lambda: [thing("cup", CUP, POSE, track=1, colour=colour)])
    m.end_session()
    return m


# ------------------------------------------------------------------ into the map
def test_an_object_enters_the_map_after_enough_sightings_and_says_nothing_before():
    m = ObjectMap("place-1")
    events = seen_for(m, 0.0, POSE, lambda: [thing("cup", CUP, POSE, track=1)], n=4)    # 0.75 s
    assert m.objects == {} and len(m.tentative) == 1 and events == []
    events = seen_for(m, 1.0, POSE, lambda: [thing("cup", CUP, POSE, track=1)], n=1)
    assert [e.kind for e in events] == ["new"] and set(m.objects) == {1} and m.tentative == {}
    assert m.linked(1) is m.objects[1] and m.dirty == {1}


def test_a_detector_s_passing_mistake_leaves_no_record():
    m = ObjectMap("place-1")
    events = run(m, [frame(0.0, POSE, [thing("lizard", CUP, POSE, track=9)])])
    events += run(m, [frame(0.25 * k, POSE, []) for k in range(1, 30)])                # 7 s, not seen again
    assert events == [] and m.objects == {} and m.tentative == {} and 9 not in m.links and not m.dirty


# ------------------------------------------------------------------ which object
def test_one_object_called_by_two_names_stays_one_record_by_its_most_frequent_name():
    assert vocabulary().spoken("locker") != vocabulary().spoken("door")     # two kinds to the vocabulary
    m = ObjectMap("place-1")
    door = (1.4, 0.1, 0.6)
    names = ["locker"] * 10 + ["door"] * 2                          # "door" too rare to be one of its names yet
    run(m, [frame(0.25 * k, POSE, [thing(name, door, POSE, track=19, radius=0.3, size=(0.6, 0.58))])
            for k, name in enumerate(names)])                                          # one track, renamed
    m.end_session()
    seen_for(m, 5.0, POSE, lambda: [thing("door", door, POSE, track=227, radius=0.3, size=(0.6, 0.58))], n=6)
    assert len(m.objects) == 1 and m.tentative == {}                                  # a new track, the other name
    obj = m.objects[1]
    assert obj.label == "locker" and set(obj.labels) == {"locker", "door"} and obj.sightings == 18
    assert "door" in obj.alternatives                                # now it is


def test_one_object_seen_by_a_track_that_broke_stays_one_record():
    m = ObjectMap("place-1")
    run(m, [frame(0.25 * k, POSE, [thing("cup", (1.5 + 0.01 * (k % 3), 0.0, 0.3), POSE, track=1)]) for k in range(8)])
    run(m, [frame(2.0 + 0.25 * k, POSE, [thing("cup", CUP, POSE, track=7)]) for k in range(4)])     # a new track
    assert len(m.objects) == 1 and m.tentative == {}
    obj = m.objects[1]
    assert obj.sightings == 12 and obj.position[0] == pytest.approx(1.51, abs=0.02)
    assert obj.colour.shape == (len(RED),) and obj.whole and obj.height == pytest.approx(0.12)


def test_objects_seen_together_stay_apart_two_of_a_kind_or_two_kinds_side_by_side_also_later():
    m = ObjectMap("place-1")
    a, b, c = (1.5, 0.06, 0.3), (1.5, -0.06, 0.3), (1.5, -0.16, 0.3)    # inside each other's gates
    seen_for(m, 0.0, POSE, lambda: [thing("cup", a, POSE, track=1), thing("cup", b, POSE, track=2),
                                    thing("bowl", c, POSE, track=3)], n=8)
    assert len(m.objects) == 3 and {(1, 2), (2, 3)} <= m.dirty_apart  # two cups; a cup and the bowl beside it
    m.end_session()                                                  # a later session: each seen alone, still apart
    seen_for(m, 5.0, POSE, lambda: [thing("cup", a, POSE, track=11)], n=6)
    seen_for(m, 9.0, POSE, lambda: [thing("bowl", c, POSE, track=12)], n=6)
    assert len(m.objects) == 3 and m.tentative == {}                 # none swallowed another


def test_a_height_seen_whole_tells_two_boxes_apart_while_a_part_or_another_side_does_not():
    m = ObjectMap("place-1")
    box = lambda size, whole=True, track=1: [thing("box", CUP, POSE, track=track, size=size, whole=whole,   # noqa
                                                   radius=0.2)]
    seen_for(m, 0.0, POSE, lambda: box((0.60, 0.60)), n=8)
    for n, (size, whole) in enumerate((((0.30, 0.60), True), ((0.25, 0.30), False))):
        m.end_session()                                              # its narrow side; then a part of it
        seen_for(m, 5.0 + 5 * n, POSE, lambda: box(size, whole, track=2 + n), n=6)
        assert len(m.objects) == 1 and m.tentative == {}
    m.end_session()
    seen_for(m, 20.0, POSE, lambda: box((0.15, 0.05), track=9), n=6)
    assert len(m.objects) == 2                                       # a low box seen whole is another one


def test_a_track_id_given_again_elsewhere_moves_no_record():
    m = ObjectMap("place-1")
    seen_for(m, 0.0, POSE, lambda: [thing("cup", CUP, POSE, track=1)], n=6)
    seen_for(m, 5.0, SIDE, lambda: [thing("cup", COUNTER, SIDE, track=1)], n=6)    # perception restarted: id 1 again
    assert len(m.objects) == 2 and m.objects[1].position[0] == pytest.approx(1.5, abs=0.01)


def test_records_matched_in_one_frame_are_never_merged_away_meanwhile():
    m = ObjectMap("place-1")
    seen_for(m, 0.0, POSE, lambda: [thing("cup", (1.5, 0.04, 0.3), POSE, track=1)], n=6)
    twin = MapObject(2, "cup", {"cup": 5.0}, np.array([1.5, -0.04, 0.3]), 0.0009, 0.0009, 0.05, 2000.0, 2000.0,
                     sightings=6, existence=3.0, colour=np.array(RED), colour_weight=6.0, width=0.1, height=0.12,
                     whole=True)
    m.objects[2], m.next_id = twin, 3                                # a record of the other one, never seen with it
    m.end_session()
    seen_for(m, 10.0, POSE, lambda: [thing("cup", (1.5, 0.04, 0.3), POSE, track=5),
                                     thing("cup", (1.5, -0.04, 0.3), POSE, track=6)], n=3)
    assert set(m.objects) == {1, 2} and m.apart[1] == {2}            # both matched: neither merged into the other


# ------------------------------------------------------------------ still there?
def test_one_object_detected_twice_in_a_frame_under_two_names_is_not_kept_as_two_for_ever():
    m = ObjectMap("place-1")
    both = lambda: [thing("rag doll", CUP, POSE, track=1, radius=0.12, size=(0.24, 0.3)),          # noqa: E731
                    thing("storage box", CUP, POSE, track=2, radius=0.12, size=(0.24, 0.3))]
    seen_for(m, 0.0, POSE, both)
    doll, box = (o for o in m.objects.values())
    assert box.id not in m.apart.get(doll.id, set())                 # one volume: not known to be two
    seen_for(m, 10.0, POSE, lambda: [thing("rag doll", CUP, POSE, track=1, radius=0.12, size=(0.24, 0.3))])
    assert len(m.objects) == 1                                        # one record of the one object
    m2 = ObjectMap("place-1")
    pair = lambda: [thing("cup", CUP, POSE, track=1), thing("cup", (1.5, 0.3, 0.3), POSE, track=2)]    # noqa: E731
    seen_for(m2, 0.0, POSE, pair)
    a, b = m2.objects.values()
    assert b.id in m2.apart[a.id]                                     # two cups side by side: two objects


def test_an_object_only_missed_by_the_detector_while_depth_shows_its_surface_is_never_gone():
    m = known_cup()
    events = run(m, [frame(10.0 + 0.25 * k, POSE, [], near=occupied(POSE, CUP)) for k in range(200)])   # 50 s
    assert events == [] and not m.objects[1].gone and m.objects[1].existence == pytest.approx(4.0)


def test_what_the_camera_could_not_see_is_never_counted_against_an_object_nor_what_lies_flat_on_a_surface():
    m = known_cup()
    obj = m.objects[1]
    run(m, [frame(10.0 + 0.25 * k, POSE, [], near=[((slice(None), slice(None)), 0.8)]) for k in range(40)])  # hidden
    run(m, [frame(30.0 + 0.25 * k, camera(yaw=math.pi), []) for k in range(40)])                 # looking away
    run(m, [frame(50.0 + 0.25 * k, POSE, [], far=0.0) for k in range(40)])     # nothing measured (beyond the range)
    run(m, [frame(70.0 + 0.25 * k, camera(x=2.0), []) for k in range(40)])     # it is behind the camera
    run(m, [frame(90.0 + 0.25 * k, POSE, [thing("cup", CUP, POSE, track=2, placed=False)]) for k in range(40)])
    run(m, [frame(110.0 + 0.25 * k, POSE, [thing("cup", CUP, POSE, track=3, confirmed=False)]) for k in range(40)])
    assert not obj.gone and obj.existence == pytest.approx(4.0)
    flat = (1.5, 0.0, 0.0)                                           # a cable on the carpet: the carpet behind it
    m.objects[1].position = np.array(flat)
    run(m, [frame(130.0 + 0.25 * k, POSE, [], near=occupied(POSE, flat)) for k in range(80)])
    assert not obj.gone


def test_an_object_whose_place_depth_shows_empty_is_gone_with_one_event():
    m = known_cup()
    events = run(m, [frame(10.0 + 0.25 * k, POSE, []) for k in range(20)])      # 5 s: not yet
    assert events == [] and not m.objects[1].gone
    events = run(m, [frame(15.0 + 0.25 * k, POSE, []) for k in range(20)])
    assert [e.kind for e in events] == ["gone"] and m.objects[1].gone


def test_an_open_frame_whose_place_reads_through_while_it_is_seen_is_gone_only_when_replaced():
    m = ObjectMap("place-1")
    bed = (1.8, 0.0, 0.3)
    through = [((slice(None), slice(None)), 3.5)]                    # the wall behind, seen between its rails
    seen_for(m, 0.0, POSE, lambda: [thing("bed frame", bed, POSE, track=1, radius=0.3, size=(0.6, 0.4))],
             near=through)
    m.end_session()
    obj = m.objects[1]
    assert obj.through > m.config.see_through                         # its place reads empty while it is there
    events = run(m, [frame(10.0 + 0.25 * k, POSE, []) for k in range(80)])   # 20 s not detected, read through
    assert events == [] and not obj.gone
    events = seen_for(m, 40.0, POSE, lambda: [thing("bed frame", bed, POSE, track=2, radius=0.3, size=(0.6, 0.4))],
                      n=4, near=through)
    assert events == [] and not obj.gone and len(m.objects) == 1      # still the same record


def test_a_new_object_seen_together_with_a_look_alike_is_not_taken_for_it_moved():
    m = known_cup()
    run(m, [frame(10.0 + 0.25 * k, POSE, []) for k in range(40)])          # the cup found gone
    old = m.objects[1]
    assert old.gone
    new = MapObject(9, "cup", {"cup": 5.0}, np.array(COUNTER), 0.01, 0.01, 0.05, 1030.0, 1031.0,
                    colour=np.array(RED), sightings=4)
    m.objects[9] = new
    m.apart[9] = {1}                                                        # the two were seen in one frame
    assert m._moved_into(new, 1.5, 1031.0) is None and old.gone
    m.apart[9] = set()
    assert m._moved_into(new, 1.5, 1031.0).kind == "moved"                 # else: the one cup, moved


def test_a_record_of_an_object_seen_again_folded_into_its_gone_one_is_there():
    m = known_cup()
    run(m, [frame(10.0 + 0.25 * k, POSE, []) for k in range(40)])
    old = m.objects[1]
    assert old.gone
    fresh = MapObject(7, "cup", {"cup": 5.0}, np.array(CUP), 0.01, 0.01, 0.05, 1030.0, 1040.0, sightings=6)
    m.objects[7] = fresh
    m._fuse_into(old, fresh)
    assert not old.gone and old.sightings > 6


def test_a_side_the_camera_did_not_measure_neither_hides_an_empty_place_nor_empties_a_full_one():
    def known_box():
        m = ObjectMap("place-1")
        seen_for(m, 0.0, POSE, lambda: [thing("box", CUP, POSE, track=1, size=(0.4, 0.4), radius=0.2)])
        m.end_session()
        return m
    # a box 0.4 m wide 1.5 m ahead: its middle (u 320) in block column 16, its sides (u 285, 355) in 14 and 17
    middle, left, right = ((slice(11, 14), slice(c, c + 1)) for c in (16, 14, 17))
    m = known_box()
    events = run(m, [frame(10.0 + 0.25 * k, POSE, [], near=[(right, 0.0)]) for k in range(40)])
    assert [e.kind for e in events] == ["gone"]                      # the floor seen through its middle
    m = known_box()
    events = run(m, [frame(10.0 + 0.25 * k, POSE, [], near=[(right, 0.0), (left, 1.5)]) for k in range(40)])
    assert events == [] and not m.objects[1].gone                    # measured at its depth beside the middle
    m = known_box()
    events = run(m, [frame(10.0 + 0.25 * k, POSE, [], near=[(middle, 0.0)]) for k in range(40)])
    assert events == [] and not m.objects[1].gone                    # its middle unmeasured: no evidence


def test_another_one_of_its_kind_in_its_place_replaced_it_though_depth_shows_something_there():
    m = known_cup(colour=BLUE)
    events = run(m, [frame(100.0 + 0.25 * k, POSE, [thing("cup", CUP, POSE, track=5, colour=RED)],
                           near=occupied(POSE, CUP)) for k in range(60)])
    assert len(m.objects) == 2                                       # a red cup is not the blue one
    blue, red = m.objects[1], m.objects[2]
    assert blue.gone and not red.gone
    assert [(e.kind, e.id, e.other) for e in events] == [("new", 2, None), ("replaced", 1, 2)]   # one event


def test_the_same_object_elsewhere_moved_and_at_its_place_again_is_back_once_seen_enough():
    m = known_cup()
    events = run(m, [frame(10.0 + 0.25 * k, POSE, []) for k in range(40)])     # its place in view, empty
    obj = m.objects[1]
    assert obj.gone and [e.kind for e in events] == ["gone"]
    events = seen_for(m, 30.0, SIDE, lambda: [thing("cup", COUNTER, SIDE, track=2)], n=6)
    assert len(m.objects) == 1 and [e.kind for e in events] == ["moved"]
    assert not obj.gone and obj.position[1] == pytest.approx(1.6, abs=0.01)
    assert events[0].previous[0] == pytest.approx(1.5, abs=0.01)
    events = run(m, [frame(40.0 + 0.25 * k, SIDE, []) for k in range(40)])
    events += seen_for(m, 60.0, SIDE, lambda: [thing("cup", COUNTER, SIDE, track=3)], n=1)    # a glimpse
    assert [e.kind for e in events] == ["gone"] and obj.gone and obj.returning == 1
    events = run(m, [frame(61.0 + 0.25 * k, SIDE, []) for k in range(4)])       # empty again: the glimpse is void
    assert events == [] and obj.returning == 0
    events = seen_for(m, 70.0, SIDE, lambda: [thing("cup", COUNTER, SIDE, track=4)], n=4)
    assert [e.kind for e in events] == ["back"] and not obj.gone and len(m.objects) == 1


def test_a_look_alike_long_after_one_was_found_gone_is_a_new_object():
    m = known_cup()
    run(m, [frame(10.0 + 0.25 * k, POSE, []) for k in range(40)])
    events = seen_for(m, 4000.0, SIDE, lambda: [thing("cup", COUNTER, SIDE, track=2)], n=6)     # an hour later
    assert [e.kind for e in events] == ["new"] and m.objects[1].gone and len(m.objects) == 2


# ------------------------------------------------------------------ the rest
def test_people_and_animals_are_not_kept():
    m = ObjectMap("place-1")
    seen_for(m, 0.0, POSE, lambda: [thing("person", (2.0, 0.0, 0.5), POSE, track=1, radius=0.3),
                                    thing("dog", (1.5, 0.5, 0.1), POSE, track=2, radius=0.2)], n=8)
    assert m.objects == {} and m.tentative == {}


def test_a_loop_closure_moves_the_objects_with_their_node():
    m = ObjectMap("place-1")
    m.set_graph(PoseGraph([10, 11], np.array([[0.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]])))
    seen_for(m, 0.0, POSE, lambda: [thing("cup", CUP, POSE, track=1)], n=6)
    obj = m.objects[1]
    assert obj.node == 10 and obj.offset[0] == pytest.approx(1.5, abs=0.01)
    m.dirty.clear()
    m.set_graph(PoseGraph([10, 11], np.array([[0.002, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]])))
    assert not m.dirty                                               # moved 2 mm: not written again
    m.set_graph(PoseGraph([10, 11], np.array([[0.2, -0.1, 0.0, math.pi / 2], [3.0, 0.0, 0.0, 0.0]])))
    assert obj.position[:2] == pytest.approx([0.2, 1.4], abs=0.01) and obj.id in m.dirty
    m.set_graph(PoseGraph([11], np.array([[3.0, 0.0, 0.0, 0.0]])))   # its node left the graph: it stays put
    assert obj.position[:2] == pytest.approx([0.2, 1.4], abs=0.01)


def test_support_and_relations_begin_and_end_and_a_symmetric_one_is_one():
    m = ObjectMap("place-1")
    table, cup = (1.5, 0.0, 0.0), (1.5, 0.0, 0.3)
    things = lambda: [thing("dining table", table, POSE, track=1, size=(0.8, 0.7), radius=0.4,   # noqa: E731
                            colour=BLUE), thing("cup", cup, POSE, track=2)]
    support = [{"holder": None, "holder_kind": "floor", "measured": True, "type": "below"},
               {"holder": 0, "holder_kind": "object", "measured": True, "type": "below"}]
    for k in range(6):
        m.observe(frame(0.25 * k, POSE, things(), support=support), 1000.0 + 0.25 * k,
                  stable=[(2, "on", 1), (2, "left_of", 1), (1, "near", 2)])
    t, c = m.linked(1), m.linked(2)
    assert m.holds(c) is t and t.holder_kind == "floor"
    assert set(m.relations) == {(c.id, "on", t.id), (min(t.id, c.id), "near", max(t.id, c.id))}   # left of: viewer's
    m.observe(frame(2.0, POSE, things(), support=support), 1005.0, stable=[(2, "near", 1)])       # the other order
    near = m.relations[(min(t.id, c.id), "near", max(t.id, c.id))]
    assert near.ended is None and near.last == 1005.0
    assert m.relations[(c.id, "on", t.id)].ended is None             # not stated now is no evidence it ended ...
    m.observe(frame(2.25, POSE, things(), support=support), 1005.25, stable=[(2, "near", 1)],
              refuted=[(2, "on", 1)])
    assert m.relations[(c.id, "on", t.id)].ended == 1005.25          # ... measured not to hold is
    assert m.open_relations() == [(1, "near", 2)] or m.open_relations() == [(2, "near", 1)]   # the memory weighs


def test_a_holder_whose_top_is_above_the_camera_is_not_kept_its_contact_is_not_seen():
    m = ObjectMap("place-1")
    shelf, box = (1.5, 0.0, 0.5), (1.5, 0.0, 0.8)
    things = [thing("shelf", shelf, POSE, track=1, size=(0.8, 1.6), radius=0.4), thing("box", box, POSE, track=2)]
    things[0].high_m = 0.6                                              # its top 0.6 m above the camera
    support = [{"holder": None, "holder_kind": "floor", "measured": True, "type": "below"},
               {"holder": 0, "holder_kind": "object", "measured": True, "type": "below"}]
    for k in range(6):
        m.observe(frame(0.25 * k, POSE, list(things), support=support), 1000.0 + 0.25 * k)
    assert m.holds(m.linked(2)) is None and m.linked(1).holder_kind == "floor"
    things[0].high_m = -0.2                                             # a lower shelf, a box hung on its front
    hung = [support[0], {"holder": 0, "holder_kind": "object", "measured": True, "type": "behind"}]
    for k in range(6):
        m.observe(frame(2.0 + 0.25 * k, POSE, list(things), support=hung), 1002.0 + 0.25 * k)
    assert m.holds(m.linked(2)) is None                                 # the map keeps what a thing stands on


def test_two_records_of_one_object_fold_together_after_two_places_merged_the_surer_weighing_more():
    m = ObjectMap("place-1")
    seen_for(m, 0.0, POSE, lambda: [thing("cup", CUP, POSE, track=1)], n=6)
    m.objects[1].var_xy = 0.0009
    loose = MapObject(101, "cup", {"cup": 2.0}, np.array([1.6, 0.0, 0.3]), 0.0081, 0.0009, 0.05, 5000.0, 5000.0,
                      sightings=4, existence=2.0, colour=np.array(RED), colour_weight=4.0, width=0.1, height=0.12,
                      whole=True)
    far = MapObject(102, "cup", {"cup": 2.0}, np.array([0.0, 2.0, 0.3]), 0.0009, 0.0009, 0.05, 5000.0, 5000.0,
                    sightings=4, existence=2.0)
    m.objects.update({101: loose, 102: far})                         # place-2's records joined place-1's
    assert m.consolidate() == 1 and set(m.objects) == {1, 102}       # the older keeps its identity
    assert m.objects[1].position[0] == pytest.approx(1.51, abs=0.002)    # nearer the surer of the two


def test_records_gone_long_ago_are_pruned_and_times_keep_the_clock_trust():
    m = ObjectMap("place-1")
    seen_for(m, 0.0, POSE, lambda: [thing("cup", CUP, POSE, track=1)], n=8)
    m.observe(frame(2.0, POSE, [thing("cup", CUP, POSE, track=1)]), 1002.0, clock_ok=False)
    assert m.objects[1].seen_clock_ok is False
    m.end_session()
    run(m, [frame(10.0 + 0.25 * k, POSE, []) for k in range(40)], clock_ok=True)
    assert m.objects[1].gone and m.objects[1].gone_clock_ok is True
    m.relations[(1, "near", 5)] = Relation(1000.0, 1001.0)
    assert m.prune(before=m.objects[1].gone_at - 1.0) == 0           # not long enough ago
    assert m.prune(before=m.objects[1].gone_at + 1.0) == 1
    assert m.objects == {} and m.relations == {} and 1 in m.deleted


def test_a_frame_without_the_camera_s_pose_changes_nothing_and_the_config_follows_the_measurement():
    m = ObjectMap("place-1", ObjectMapConfig())
    assert m.observe(SceneFrame(1.0, W, H, [thing("cup", CUP, POSE, track=1)]), 1000.0) == []
    assert m.objects == {} and m.tentative == {}
    assert ObjectMapConfig().colour_gate == 0.5 and ObjectMapConfig().size_gate == 6.0
