"""The answering engines: the registry, and the brain's question path with answer-v2 (measurement-grounded
abstention), without a language model.  answer-v1's path is pinned down by test_brain.py and test_agent.py; the rule
itself by tools/answerability/test_answerability.py."""

import json
import math

import numpy as np
import pytest

from cognitus_cognition import presupposition
from cognitus_cognition.answer_v2 import NOT_READ
from cognitus_cognition.answering import ANSWER_ENGINES, LATEST_ANSWER, answer_engine
from cognitus_cognition.brain import CAMERA_SILENT, READING_KINDS, Brain
from cognitus_cognition.episodic import EpisodicMemory
from cognitus_spatial import QualityFlag, SceneFrame, SceneObject, SearchResult
from cognitus_spatial.depth_features import DepthFeatures


def obj(name, label, bbox, z, x=0.0, track_id=1):
    f = DepthFeatures(d_p10=z - 0.05, d_p50=z, d_p90=z + 0.05, sigma=0.05, rho=0.9,
                      p_3d=np.array([x, 0.0, z]), q=QualityFlag.KNOWN, n_valid=500)
    return SceneObject(label, 0.9, bbox, f, track_id, name, True, math.degrees(math.atan2(x, z)))


def scene(t):
    return SceneFrame(t, 640, 480, [obj("table#1", "table", (100, 240, 500, 470), 1.3, 0.0, 1),
                                    obj("chair#1", "chair", (20, 200, 140, 470), 1.6, -0.6, 2)], [], {})


def brain_in_scene(**kwargs):
    brain = Brain(episodic=EpisodicMemory(), **kwargs)
    for k in range(30):
        brain.observe(scene(k * 0.1))
    brain._greeted = True
    return brain


def reading(kind, needs="sight", asks="where"):
    referent = {"kind": kind, "reference": "definite", "number": 0, "colour": "", "attributes": [],
                "relation": "none", "relation_words": "", "anchor": -1, "room": ""}
    return json.dumps({"referents": [referent], "about": 0, "asks": asks, "answer_needs": needs, "action": "none"})


def test_the_registry_names_both_engines_and_the_latest_is_the_default():
    assert sorted(ANSWER_ENGINES) == ["answer-v1", "answer-v2"] and LATEST_ANSWER == "answer-v2"
    assert answer_engine().name == "answer-v2" and answer_engine("answer-v1").name == "answer-v1"
    assert {e.first_kind for e in ANSWER_ENGINES.values()} == READING_KINDS
    with pytest.raises(KeyError, match="answer-v1, answer-v2"):
        answer_engine("answer-v9")
    assert Brain().answers.name == "answer-v2" and Brain(answer_engine="answer-v1").answers.name == "answer-v1"


def test_a_question_is_first_read_for_what_it_takes_for_granted_by_the_larger_model():
    brain = brain_in_scene()
    brain.ask("Where is the table?", 3.0)
    request = brain.next_request(3.1)
    assert request.kind == "read" and request.question == "Where is the table?"
    assert request.system == presupposition.SYSTEM and request.schema == presupposition.SCHEMA
    assert not request.fast
    assert brain.next_request(3.2) is None and brain.answering        # waits for the reading


def test_a_reply_that_is_no_reading_is_asked_again_never_guessed():
    brain = brain_in_scene()
    brain.ask("Where is the table?", 3.0)
    request = brain.next_request(3.1)
    assert brain.finish(request, "the table, I think", 0.4, 3.5) is None
    said = brain.next_request(3.6)
    assert said.kind == "reply" and said.text == NOT_READ
    assert not brain.answering


def test_a_matter_of_taste_is_declined_in_fixed_words_without_a_search():
    brain = brain_in_scene()
    brain.ask("Is the table pretty?", 3.0)
    request = brain.next_request(3.1)
    brain.finish(request, reading("table", needs="judgement", asks="attribute"), 0.4, 3.5)
    assert brain.pending_search() is None
    answer = brain.next_request(3.6)
    assert answer.kind == "answer" and answer.max_tokens == 0
    assert answer.text == "That is a matter of taste, which I cannot measure."


def test_no_view_means_no_decision():
    brain = brain_in_scene()
    brain.ask("Where is the table?", 3.0)
    request = brain.next_request(3.1)
    brain.finish(request, reading("table"), 0.4, 3.5)
    brain.camera_silent(3.5)
    if brain.pending_search():                          # whatever it wanted to search for, no view came
        brain.search_done(SearchResult(brain.pending_search(), [], [], 0))
    assert brain.next_request(3.6).text == "My camera has stopped sending me pictures."
    answer = brain.next_request(3.7)
    assert answer.kind == "answer" and answer.text == CAMERA_SILENT


def test_a_failed_request_lets_the_question_go():
    brain = brain_in_scene()
    brain.ask("Where is the table?", 3.0)
    request = brain.next_request(3.1)
    brain.abandon(request)
    assert not brain.answering and brain.answers.reading is None
