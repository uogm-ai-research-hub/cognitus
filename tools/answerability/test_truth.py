"""The template questions decided over a scene's annotation and over its measured state (``truth.py``)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from truth import WORDS as DATASETS, annotation, compare, sweep  # noqa: E402

WORDS = {"chair": "chair", "sofa": "sofa", "stool": "stool"}
LABELS = ["chair", "couch", "stool"]


def state(*labels):
    return {"objects": {str(i): {"label": label, "alternatives": [], "holder": -1, "holder_kind": ""}
                        for i, label in enumerate(labels, 1)},
            "colours": {}, "held": [], "ended": [], "against": [],
            "floor_plan": {"cell": 0.1, "cells": [[0, 0, 4, 0.0, 1.0]]}}            # every measured cell covered


def test_a_measured_scene_like_its_annotation_decides_every_template_alike():
    report = compare([("room", ["chair", "chair", "sofa"], state("chair", "chair", "couch"))], WORDS, LABELS,
                     0.45, 0.25)
    assert report["confusion"]["where is the"] == {"answer -> answer": 1, "ask_which -> ask_which": 1,
                                                   "correct -> correct": 1}
    assert report["confusion"]["the two"] == {"answer -> answer": 1, "correct -> correct": 2}
    counts = {c["kind"]: (c["annotated"], c["measured"], c["maybe"]) for c in report["counts"]}
    assert counts == {"chair": (2, 2, 0), "sofa": (1, 1, 0), "stool": (0, 0, 0)}


def test_a_sofa_the_robot_missed_is_a_correction_the_annotation_does_not_support():
    report = compare([("room", ["chair", "sofa"], state("chair"))], WORDS, LABELS, 0.45, 0.25)
    where = report["agreement"]["where is the"]
    assert (where["correct"]["said"], where["correct"]["agreed"]) == (2, 1)       # the sofa and the stool
    assert (where["answer"]["annotated"], where["answer"]["found"]) == (2, 0.5)  # the chair found, the sofa not


def test_the_sweep_keeps_the_corrections_of_the_scenes_measured_well_enough():
    sparse = state("chair")
    sparse["floor_plan"]["cells"].append([0, 1, 1, 0.0, 0.0])                     # half of its cells covered
    scenes = [("covered", ["chair", "sofa"], state("chair")), ("sparse", ["chair", "sofa"], sparse)]
    per_scene = compare(scenes, WORDS, LABELS, 0.45, 0.25)["per_scene"]
    # the two chairs, sofas and stools: fewer than two in the annotation as well (supported)
    assert per_scene[1] == {"scene": "sparse", "coverage": 0.5,
                            "where is the": {"corrections": 2, "unsupported": 1},
                            "the two": {"corrections": 3, "unsupported": 0},
                            "all": {"corrections": 5, "unsupported": 1}}
    rows = sweep(per_scene)
    assert [r["explored_at"] for r in rows] == [1.0, 0.5]
    # where is the sofa (the robot missed it: unsupported) and the stool (supported), first in the covered scene only
    assert rows[0]["where is the"] == {"corrections": 2, "unsupported": 1}
    assert rows[1]["where is the"] == {"corrections": 4, "unsupported": 2}


def test_scannet_is_asked_about_seventeen_classes_read_from_the_exported_instances(tmp_path):
    assert len(DATASETS["scannet"]) == 17 and not {"wall", "floor", "otherfurniture"} & set(DATASETS["scannet"])
    (tmp_path / "scene0000_00.json").write_text(json.dumps(
        {"instances": [{"benchmark": "chair"}, {"benchmark": ""}, {"benchmark": "wall"}]}))
    assert annotation("scannet", tmp_path)(Path("anywhere/scene0000_00")) == ["chair", "", "wall"]
