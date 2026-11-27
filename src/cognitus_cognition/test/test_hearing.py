from pathlib import Path

import pytest
import yaml

from cognitus_spatial import INDOOR_VOCABULARY
from cognitus_cognition.hearing import closest_name, match_names, skeleton

SCENARIOS = Path(__file__).resolve().parents[2] / "cognitus_sim" / "scenarios"


def match(text, seen=()):
    return match_names(text, INDOOR_VOCABULARY, seen)


def test_alike_spellings_share_a_skeleton():
    assert skeleton("trashkin") == skeleton("trash can")


@pytest.mark.parametrize("heard, meant", [
    ("is there a trashkin in here?", "is there a trash can in here?"),
    ("Is there a trash-kin?", "Is there a trash can?"),
    ("What is in front of the picture from?", "What is in front of the picture frame?"),
    ("Is that a taster?", "Is that a toaster?"),
    ("Where is the refridgerator", "Where is the refrigerator"),
])
def test_misheard_names_are_matched(heard, meant):
    assert match(heard) == meant


@pytest.mark.parametrize("text", [
    "Is there a biscuit?",                  # shares a skeleton with "basket", but is another word
    "What is next to the sink?",
    "Is there anyone here?",
    "Where is the sandwich maker?",         # an object outside the vocabulary stays as asked
    "Which is closer to you, the chair or the tv?",
])
def test_other_words_pass_unchanged(text):
    assert match(text) == text


def test_every_scenario_question_passes_unchanged():
    questions = [q["text"] for f in sorted(SCENARIOS.glob("*.yaml"))
                 for q in yaml.safe_load(f.read_text())["questions"]]
    assert questions
    for text in questions:
        assert match(text) == text


def test_an_object_seen_wins_a_tie():
    names = ["mixer tap", "mixer top"]           # two names that sound the same
    assert closest_name("mixertop", names, seen=["mixer tap"]) == "mixer top"   # spelling decides first
    assert closest_name("mixer tep", names, seen=["mixer tap"]) == "mixer tap"
    assert closest_name("mixer tep", names, seen=["mixer top"]) == "mixer top"


def test_learned_names_take_part():
    assert match("Is there a sandwitch maker?", seen=["sandwich maker"]) == "Is there a sandwitch maker?"
    assert match_names("Is there a sandwitch maker?", list(INDOOR_VOCABULARY) + ["sandwich maker"]) \
        == "Is there a sandwich maker?"
