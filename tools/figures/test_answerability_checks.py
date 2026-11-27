"""The abstention paper's checks figure (``answerability_checks.py``) on hand-made data: outlines drawn where the
product put them, the memory's objects a frame shows, the replay compared with the stored state, tags placed inside
their objects without overlap, the colour shares and their largest term, the TikZ tag lines, and the decision and checks
recorded for each question, over the layer's scene with its named search, and an earlier run's readings kept question by
question."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from answerability_checks import (BAR_CM, DPI, QUESTIONS, REPLACED, annotated, decided, differences,  # noqa: E402
                                  in_frame, largest, outline_px, place_tags, readings, shares, tag_size, tikz)
from layer import measured_scene  # noqa: E402
from cognitus_cognition.presupposition import as_dict, read  # noqa: E402
from truth import WORDS, TruthScene  # noqa: E402


def square(x0, y0, side):
    return np.array([[x0, y0], [x0 + side, y0], [x0 + side, y0 + side], [x0, y0 + side]], dtype=float)


def test_an_outline_keeps_its_pixel_centres_when_the_frame_is_drawn_larger():
    xy = outline_px([0, 0, 9, 0, 9, 9], 2.0)
    assert xy.tolist() == [[0.5, 0.5], [18.5, 0.5], [18.5, 18.5]]
    assert outline_px([3, 4], 1.0).tolist() == [[3.0, 4.0]]


def test_a_frame_shows_the_objects_the_map_keeps_once_each_with_the_largest_outline():
    small, large = [0, 0, 4, 0, 4, 4, 0, 4], [0, 0, 10, 0, 10, 10, 0, 10]
    replayed = {"frames": {"5": [{"track": 1, "outline": small}, {"track": 2, "outline": large},
                                 {"track": 3, "outline": large}, {"track": 4, "outline": large}]},
                "links": {"1": 7, "2": 7, "3": 9}}
    kept = {"7": {}, "8": {}}
    assert in_frame(replayed, 5, kept) == [{"id": "7", "outline": large}]    # track 3's object is not kept, 4 unlinked
    assert in_frame(replayed, 6, kept) == []


def test_the_replay_must_leave_the_stored_state():
    state = {"frames": 3, "objects": {"1": {}}, "colours": {}, "held": [[1, "near", 2]], "ended": [], "against": [],
             "floor_plan": {"cell": 0.1}, "seconds": 9.0}
    assert differences(dict(state, seconds=12.5), state) == []                 # the run's time is no part of it
    assert differences(dict(state, held=[]), state) == ["held"]


def test_tags_go_beside_their_objects_hide_no_small_object_and_never_overlap():
    shape = (300, 400)
    polygons = [square(40, 40, 60), square(200, 120, 50), square(260, 120, 30), square(0, 200, 400)]
    sizes = [(60.0, 20.0), (50.0, 20.0), (40.0, 20.0), (80.0, 20.0)]
    tags = place_tags(polygons, sizes, shape, step=2)
    boxes = [(x, y, x + w, y + h) for (x, y), (w, h) in zip(tags, sizes)]
    for (a, b, c, d) in boxes:
        assert 0 <= a and 0 <= b and c <= shape[1] and d <= shape[0]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]
    for (a, b, c, d), poly in zip(boxes[:3], polygons[:3]):          # beside its object, on none of the small ones
        x0, y0 = poly.min(axis=0)
        x1, y1 = poly.max(axis=0)
        assert max(x0 - c, a - x1, y0 - d, b - y1) <= 6
        for other in polygons[:3]:
            p0, p1 = other.min(axis=0), other.max(axis=0)
            assert c <= p0[0] + 1 or a >= p1[0] - 1 or d <= p0[1] + 1 or b >= p1[1] - 1
    with pytest.raises(ValueError):
        place_tags([square(0, 0, 10)], [(500.0, 20.0)], shape)


def test_the_shares_are_listed_largest_first_and_the_tag_shows_the_largest():
    values = [0.0] * 11
    values[8], values[5], values[10] = 0.71, 0.14, 0.02                         # red, orange, yellow
    by_term = shares(values)
    assert list(by_term)[:3] == ["red", "orange", "yellow"] and by_term["red"] == 0.71
    assert largest(by_term) == ("red", 0.71) and largest(shares(None)) is None
    wide, high = tag_size("42", "cleaning product", ("red", 0.71))             # the name is the wider line
    assert wide > tag_size("4", "cup", ("red", 0.71))[0] and high == tag_size("4", "cup", None)[1]
    assert wide < 3.0 / 2.54 * DPI                                              # a tag is a few centimetres at most


def test_a_tag_line_carries_the_place_the_name_and_the_largest_share():
    shown = [{"id": "47", "name": "thermos", "shares": {"red": 0.71, "orange": 0.14}, "tag_cm": [1.234, -2.0]},
             {"id": "38", "name": "oven", "shares": {}, "tag_cm": [0.5, -0.25]}]
    assert tikz(shown) == [f"\\ckTag{{1.23}}{{-2.00}}{{47}}{{thermos}}{{red}}{{0.71}}{{{0.71 * BAR_CM:.3f}}}",
                           "\\ckTag{0.50}{-0.25}{38}{oven}{}{}{}"]


class Counter:
    """A kitchen counter: a mug measured not next to the faucet, which the word "tap" may name."""

    def instances(self, kind):
        return {"mug": {"44": True}, "tap": {"40": None}, "chair": {"2": True}}.get(kind)

    def colour(self, key, colour):
        return None

    def attribute(self, key, word):
        return None

    def related(self, key, relation, anchor):
        return False if {key, anchor} == {"44", "40"} else None

    def seen(self, key, region):
        return None

    def explored(self):
        return True


def ref(kind, relation="none", anchor=-1):
    return {"kind": kind, "reference": "definite", "number": 0, "colour": "", "attributes": [], "relation": relation,
            "relation_words": "", "anchor": anchor, "room": ""}


def question(*referents, needs="sight", action="none"):
    return read({"referents": list(referents), "about": 0, "asks": "state", "answer_needs": needs, "action": action})


def test_each_question_records_its_act_and_every_check_on_each_object_of_a_kind():
    d = decided(question(ref("mug", "near", 1), ref("tap")), Counter())
    assert (d["act"], d["reason"], d["objects"], d["word"]) == ("correct", "relation", ["44"], "near")
    mug, tap = d["referents"]
    assert mug["checks"] == {"44": [["kind", "mug", "held"], ["relation", "near", "failed"]]}
    assert (mug["fit"], mug["open"], mug["out"]) == ([], [], {"44": ["relation", "near"]})
    assert tap["checks"] == {"40": [["kind", "tap", "undecided"]]} and tap["open"] == ["40"]
    # the words decide before any check: no checks are recorded
    d = decided(question(ref("towel"), needs="action", action="touch_or_test"), Counter())
    assert (d["act"], d["reason"], d["word"]) == ("decline", "action", "touch_or_test")
    assert d["referents"] == [{"kind": "towel", "presupposed": True}]


def test_the_annotation_decides_only_the_kinds_it_names():
    truth = TruthScene(["chair", "sink", "tv monitor"], WORDS["arkitscenes"])
    assert annotated(question(ref("mug", "near", 1), ref("tap")), truth) == {"decided_by": None,
                                                                             "unnamed": ["mug", "tap"]}
    assert annotated(question(ref("chair")), truth) == {"decided_by": "annotation", "act": "answer",
                                                        "reason": "fits", "unrecorded": []}
    assert annotated(question(ref("chair"), needs="judgement"), truth) == {"decided_by": "words", "act": "decline",
                                                                           "reason": "judgement"}


def test_a_referent_the_memory_lacks_is_searched_for_in_the_keyframes_as_the_layer_searches():
    mug = {"label": "mug", "alternatives": [], "position": [0.0, 0.0, 0.9], "size": [0.1, 0.1], "whole": True,
           "holder": -1, "holder_kind": "surface", "sightings": 9}
    faucet = {"label": "faucet", "confidence": 0.6, "object": None, "position": [0.3, 0.0, 1.0], "size": [0.1, 0.2],
              "whole": False, "colours": None, "relations": [["near", 44]]}
    state = {"objects": {"44": mug}, "colours": {}, "held": [], "ended": [], "against": [],
             "floor_plan": {"cell": 0.1, "cells": [[0, 0, 5, 0.0, 2.0]]}, "views": [{"t": 3.0, "seen": [faucet]}]}
    scene = measured_scene(state, ["mug", "faucet"], lambda word: [word] if word in ("mug", "faucet") else [], 0.73)
    d = decided(question(ref("faucet", "near", 1), ref("mug")), scene)
    assert (d["act"], d["reason"]) == ("answer", "fits")
    faucet_row, mug_row = d["referents"]
    assert faucet_row["checks"] == {"v0.0": [["kind", "faucet", "held"], ["relation", "near", "held"]]}
    assert faucet_row["fit"] == ["v0.0"] and mug_row["fit"] == ["44"]
    assert scene.searched == {"faucet": {"key": "v0.0", "view": 0, "detection": 0, "t": 3.0, "label": "faucet",
                                         "confidence": 0.6}}


class Reader:
    """A language model that reads every question as one faucet, and keeps what it was asked."""

    def __init__(self):
        self.asked = []

    def chat(self, system, question, max_tokens, schema):
        self.asked.append(question)
        return SimpleNamespace(text=json.dumps({"referents": [ref("faucet")], "about": 0, "asks": "state",
                                                "answer_needs": "sight", "action": "none"}))


def test_an_earlier_run_keeps_its_readings_question_by_question_and_only_the_others_are_read(tmp_path):
    asked = [q["question"] for q in QUESTIONS + REPLACED]
    towel = {"referents": [ref("towel")], "about": 0, "asks": "colour", "answer_needs": "sight", "action": "none"}
    earlier = [{"question": q, "parse": towel, "latency_s": 0.9, "act": "ask_which"} for q in asked if q != asked[2]]
    record = tmp_path / "checks.json"
    record.write_text(json.dumps({"model": "m", "questions": earlier[:3] + [{**earlier[0], "question": "unasked"}],
                                  "replaced": earlier[3:]}))
    reader = Reader()
    out = readings(record, "m", lambda: reader)
    assert reader.asked == [asked[2]]                                    # only the question the record lacks
    kept = [{k: q[k] for k in ("question", "parse", "latency_s")} for q in earlier]
    assert out["questions"][:2] + out["questions"][3:] + out["replaced"] == kept
    assert out["questions"][2]["parse"] == as_dict(read(json.loads(reader.chat("", "", 0, None).text)))
    assert out["model"] == "m"
    with pytest.raises(ValueError):                                      # another model read the record
        readings(record, "other", lambda: reader)
