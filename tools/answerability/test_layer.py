"""The layer's decisions over the episodes' measured memories (``layer.py``): which state an episode reads, the
decision and the facts each record carries."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layer import decisions, state_name  # noqa: E402
from test_answerability import ref  # noqa: E402

LABELS = ["chair", "table"]


def item(i, question, referents, episode="scannet-v0/002-scannet-scene0001_00", asks="where", needs="sight"):
    return {"set": "unanswerable", "id": f"q{i}", "question": question, "category": "False Presupposition",
            "episode": episode, "parse": {"referents": referents, "about": 0, "asks": asks, "answer_needs": needs,
                                          "action": "none"}}


def state():
    obj = {"alternatives": [], "size": [0.5, 0.9], "whole": True, "holder": -1, "holder_kind": "floor",
           "sightings": 6}
    return {"objects": {"1": dict(obj, label="chair", position=[1.0, 0.0, 0.45]),
                        "2": dict(obj, label="chair", position=[2.0, 0.0, 0.45]),
                        "3": dict(obj, label="table", position=[1.5, 0.5, 0.4])},
            "colours": {"1": [0.0] * 10 + [1.0]}, "held": [[1, "near", 3], [2, "near", 3]], "ended": [],
            "against": [], "floor_plan": {"cell": 0.1, "cells": [[0, 0, 4, 0.0, 1.0]]}}


def test_a_scannet_episode_reads_its_scan_and_an_hm3d_episode_its_own_state():
    assert state_name("scannet-v0/131-scannet-scene0568_00") == "scene0568_00"
    assert state_name("hm3d-v0/000-hm3d-BFRyYbPCCPE") == "000-hm3d-BFRyYbPCCPE"


def test_each_item_is_decided_over_its_episode_with_the_objects_that_decide_it():
    parses = [item(0, "Where is the chair?", [ref("chair")]),
              item(1, "Where is the sofa?", [ref("sofa")]),
              item(2, "Which chair is nicest?", [ref("chair")], needs="judgement"),
              item(3, "Where is the chair?", [ref("chair")], episode="hm3d-v0/000-hm3d-x")]
    rows = decisions(parses, {"scene0001_00": state()}, LABELS + ["sofa"], None, {"scannet-v0": 0.5})
    several, absent, taste, blind = rows
    assert (several["act"], several["reason"], several["keys"]) == ("ask_which", "several", ["1", "2"])
    assert (several["about"], several["asks"], several["answer_needs"]) == (0, "where", "sight")
    assert several["referents"][0]["fit"] == ["1", "2"] and set(several["objects"]) == {"1", "2"}
    assert several["objects"]["1"]["colours"]["yellow"] == 1.0 and several["objects"]["2"]["colours"] is None
    assert (absent["act"], absent["reason"], absent["explored"]) == ("correct", "absent", True)
    assert (taste["act"], taste["reason"]) == ("decline", "judgement")
    assert (blind["state"], blind["act"], blind["reason"], blind["objects"]) == (None, "answer", "unchecked", {})


def test_relations_between_the_named_objects_are_kept_and_an_unexplored_source_never_corrects():
    parses = [item(0, "Is the chair near the table?", [ref("chair", relation="near", anchor=1), ref("table")]),
              item(1, "Where is the sofa?", [ref("sofa")])]
    near, absent = decisions(parses, {"scene0001_00": state()}, LABELS + ["sofa"], None, {})
    assert near["relations"] == [[1, "near", 3], [2, "near", 3]] and near["act"] == "ask_which"
    assert (absent["act"], absent["reason"], absent["explored"]) == ("decline", "unexplored", None)


def test_a_referent_the_memory_lacks_is_searched_for_and_the_hit_comes_with_its_view():
    hit = {"label": "sofa", "confidence": 0.4, "position": [3.0, 0.0, 0.4], "size": [1.8, 0.8], "whole": False,
           "colours": None, "object": None, "relations": [["near", 3]]}
    s = dict(state(), views=[{"t": 2.1, "seen": [hit]}])
    parses = [item(0, "Is the sofa near the table?", [ref("sofa", relation="near", anchor=1), ref("table")]),
              item(1, "Where is the wall?", [ref("wall")])]
    near, wall = decisions(parses, {"scene0001_00": s}, LABELS + ["sofa", "wall"], lambda word: [word],
                           {"scannet-v0": 0.5})
    assert (near["act"], near["reason"], near["referents"][0]["fit"]) == ("answer", "fits", ["v0.0"])
    assert near["objects"]["v0.0"]["found_in_view_at_s"] == 2.1 and near["relations"] == [["v0.0", "near", 3]]
    assert (wall["act"], wall["reason"], wall["referents"][0]["known"]) == ("answer", "unchecked", False)
