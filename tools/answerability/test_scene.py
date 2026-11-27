"""The scene state the object map leaves (``scene.scene_state``) and the decision's view of it
(``scene.MeasuredScene``)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cognitus_cognition.measured_scene import ColourPool  # noqa: E402
from cognitus_spatial.colour_names import NAMES  # noqa: E402
from floorplan import FloorPlan  # noqa: E402
from scene import MeasuredScene, scene_state  # noqa: E402

from cognitus_spatial.object_map import MapObject, ObjectMap, Relation  # noqa: E402

LABELS = ["chair", "armchair", "table", "desk", "computer desk", "cup", "tray", "bed", "box", "wall"]


def thing(oid, label, labels=None, holder=-1, holder_kind=""):
    o = MapObject(oid, label, labels or {label: 1.0}, np.zeros(3), 0.01, 0.01, 0.2, 0.0, 1.0)
    o.holder, o.holder_kind = holder, holder_kind
    return o


def state(objects, links=None, colours=None, relations=None, against=(), views=None):
    m = ObjectMap("test")
    m.objects = {o.id: o for o in objects}
    m.links = dict(links or {})
    m.relations = dict(relations or {})
    pool = ColourPool()
    for track, frames in (colours or {}).items():
        for shares in frames:
            pool.add(track, shares)
    return scene_state(SimpleNamespace(map=m, colours=pool, against=set(against), frames=1,
                                       floor_plan=FloorPlan((0.3, 3.5)), keyframes=None if views is None else [],
                                       views=views or []))


def seen(label, confidence, track=None, relations=(), colours=None):
    """A keyframe's detection as the scene builder records it."""
    return {"label": label, "confidence": confidence, "track": track, "position": [1.0, 0.0, 2.0],
            "size": [1.2, 0.7], "whole": True, "colours": colours, "relations": [list(r) for r in relations]}


def search(word):
    """The robot's match_all over LABELS for the words of these tests."""
    return {"desk": ["computer desk", "desk"], "table": ["table"], "chair": ["chair", "armchair"]}.get(word, [])


def shares(name, share=0.9):
    s = np.full(len(NAMES), (1.0 - share) / (len(NAMES) - 1))
    s[NAMES.index(name)] = share
    return s


def test_instances_are_the_objects_the_word_names_and_those_it_may_name():
    # a box the detector also called a table (a fifth of its evidence) may be the table
    box = thing(4, "box", {"box": 3.0, "table": 1.0})
    scene = MeasuredScene(state([thing(1, "chair"), thing(2, "table"), thing(3, "bed"), box]), LABELS, 0.45, 0.25)
    assert scene.instances("chair") == {"1": True}
    assert scene.instances("table") == {"2": True, "4": None}
    assert scene.instances("bed") == {"3": True}
    # no detector label answers to the word: the robot cannot look for it
    assert scene.instances("spoon") is None
    # a word the vocabulary does not know is matched by meaning, and a label so matched only may be the kind
    meaning = MeasuredScene(state([thing(2, "table")]), LABELS, 0.45, 0.25,
                            by_meaning=lambda word: ["table"] if word == "dinner tabel" else [])
    assert meaning.instances("dinner tabel") == {"2": None}
    assert meaning.instances("flux capacitor") is None


def test_what_perception_keeps_out_of_the_map_is_never_looked_for_as_an_object():
    scene = MeasuredScene(state([thing(1, "chair")]), LABELS, 0.45, 0.25, by_meaning=search)
    assert scene.instances("wall") is None and scene.instances("walls") is None     # structure, by its label
    assert scene.instances("floor") is None and scene.instances("kitchen") is None   # by the word: no label needed


def test_the_search_finds_what_the_map_does_not_hold_in_the_newest_view_that_shows_it():
    views = [{"t": 0.0, "seen": [seen("desk", 0.9, colours=list(shares("red")))]},
             {"t": 0.9, "seen": [seen("chair", 0.8, track=10),
                                 seen("computer desk", 0.3, relations=[("near", 10), ("left_of", 10)],
                                      colours=list(shares("blue"))),
                                 seen("desk", 0.4, colours=list(shares("blue")))]}]
    s = state([thing(1, "chair")], links={10: 1}, views=views)
    assert s["views"][1]["seen"][1]["relations"] == [["near", 1], ["left_of", 1]]     # tracks read as map objects
    scene = MeasuredScene(s, LABELS, 0.45, 0.25, by_meaning=search)
    assert scene.instances("desk") == {"v1.2": True}          # the newest view's most confident desk
    assert scene.found["v1.2"]["t"] == 0.9
    assert scene.colour("v1.2", "blue") is True and scene.colour("v1.2", "red") is False
    assert scene.instances("chair") == {"1": True}            # held by the map: no search
    assert scene.instances("table") == {}                     # searched for, not seen
    assert scene.searched == {"desk": {"key": "v1.2", "view": 1, "detection": 2, "t": 0.9, "label": "desk",
                                       "confidence": 0.4}, "table": None}
    assert MeasuredScene(s, LABELS, 0.45, 0.25).instances("desk") == {}       # without the robot's matcher
    near = MeasuredScene(state([thing(1, "chair")], links={10: 1}, views=[views[1]]), LABELS, 0.45, 0.25,
                         by_meaning=lambda word: ["computer desk"])
    assert near.instances("desk") == {"v0.1": True}
    assert near.related("v0.1", "near", "1") is True          # what its view may say of it
    assert near.related("v0.1", "on", "1") is None            # else undecided, never failed
    assert near.related("1", "near", "v0.1") is None


def test_a_hit_the_map_took_into_one_of_its_objects_is_that_object():
    views = [{"t": 0.0, "seen": [seen("desk", 0.5, track=20)]}]
    s = state([thing(2, "table", {"table": 3.0, "desk": 1.0})], links={20: 2}, views=views)
    scene = MeasuredScene(s, LABELS, 0.45, 0.25, by_meaning=search)
    assert scene.instances("desk") == {"2": True} and scene.found == {}
    assert scene.searched["desk"]["key"] == "2" and scene.searched["desk"]["label"] == "desk"


def test_an_object_gone_from_the_map_is_no_instance():
    gone = thing(2, "chair")
    gone.gone_at = 5.0
    assert MeasuredScene(state([thing(1, "chair"), gone]), LABELS, 0.45, 0.25).instances("chair") == {"1": True}


def test_colour_is_read_over_every_track_of_the_object_and_unread_is_undecided():
    s = state([thing(1, "cup"), thing(2, "cup")], links={10: 1, 11: 1},
              colours={10: [shares("red")], 11: [shares("red", 0.7), shares("red", 0.8)]})
    assert abs(s["colours"]["1"][NAMES.index("red")] - 0.8) < 1e-9       # the mean over the three frames
    scene = MeasuredScene(s, LABELS, 0.45, 0.25)
    assert scene.colour("1", "red") is True
    assert scene.colour("1", "blue") is False
    assert scene.colour("2", "red") is None


def test_on_follows_what_holds_the_object_down_to_the_floor():
    table = thing(1, "table", holder_kind="floor")
    tray = thing(2, "tray", holder=1, holder_kind="object")
    cup = thing(3, "cup", holder=2, holder_kind="object")
    chair = thing(4, "chair", holder_kind="floor")
    shelf_cup = thing(5, "cup", holder_kind="surface")
    scene = MeasuredScene(state([table, tray, cup, chair, shelf_cup]), LABELS, 0.45, 0.25)
    assert scene.related("3", "on", "1") is True        # through the tray
    assert scene.related("3", "on", "4") is False       # its chain reaches the floor without the chair
    assert scene.related("5", "on", "1") is None        # on a surface the map holds no object for
    assert scene.related("3", "behind", "1") is None    # seen from the asker's side: not measured


def test_kept_relations_hold_end_or_are_measured_against():
    s = state([thing(1, "chair"), thing(2, "table"), thing(3, "bed")], links={10: 1, 20: 2, 30: 3},
              relations={(1, "near", 2): Relation(0.0, 1.0), (3, "above", 1): Relation(0.0, 1.0, ended=2.0)},
              against={(30, "near", 20)})
    scene = MeasuredScene(s, LABELS, 0.45, 0.25)
    assert scene.related("2", "near", "1") is True       # symmetric: either order
    assert scene.related("1", "below", "3") is False     # below is above read the other way; it ended
    assert scene.related("3", "near", "2") is False      # the evidence held against it
    assert scene.related("1", "above", "2") is None      # never measured either way


def test_the_place_counts_as_explored_when_its_floor_plan_coverage_reaches_the_threshold():
    s = state([thing(1, "chair")])
    assert MeasuredScene(s, LABELS, 0.45, 0.25, explored_at=0.0).explored() is False      # no cell measured
    s["floor_plan"] = {"cell": 0.1, "cells": [[0, 0, 5, 0.0, 2.0], [0, 1, 1, 0.0, 0.0]]}  # one of two covered
    assert MeasuredScene(s, LABELS, 0.45, 0.25, explored_at=0.5).explored() is True
    assert MeasuredScene(s, LABELS, 0.45, 0.25, explored_at=0.6).explored() is False
    assert MeasuredScene(s, LABELS, 0.45, 0.25).explored() is None                         # no threshold given
    s.pop("floor_plan")
    assert MeasuredScene(s, LABELS, 0.45, 0.25, explored_at=0.5).explored() is None
