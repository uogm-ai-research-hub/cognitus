"""Activation and onboarding (what to keep an eye out for), without a language model or ROS."""

import json
import math
from pathlib import Path

import numpy as np

from cognitus_cognition.onboarding import (QUESTION, Onboarding, Profile, ProfileStore, can_answer, parse_objects,
                                           yes_or_no)
from cognitus_spatial.naming import NameMatcher

# The LIMO Pro's discovery report (cognitus_platform, schema cognitus.platform/1), trimmed to what is read here.
REPORT = json.loads((Path(__file__).parent / "data" / "platform_limo_pro.json").read_text())
INTRO = "Hi, I'm Kogi!"


class Talk:
    """Plays the robot's turns (2 s of speech each) and the person's, and keeps the transcript."""

    def __init__(self, ob: Onboarding, t: float = 0.0):
        self.ob, self.t, self.lines = ob, t, []

    def robot(self):
        said = []
        while True:
            speech = self.ob.next_utterance(self.t)
            if speech is None:
                return said
            self.lines.append(f"ROBOT: {speech.text}")
            said.append(speech.text)
            self.t += 2.0
            self.ob.spoke_until(self.t)

    def person(self, text):
        self.lines.append(f"PERSON: {text}")
        self.t += 1.0
        assert self.ob.on_heard(text)
        return self.robot()

    def silence(self, seconds=9.0):
        self.lines.append("PERSON: (silence)")
        self.t += seconds
        return self.robot()

    def touch(self, step, value):
        self.lines.append(f"TOUCH: {step} = {value}")
        self.t += 1.0
        accepted = self.ob.on_touch(step, value)
        return accepted, self.robot()


def activated(tmp_path, site="home", **kw):
    ob = Onboarding(ProfileStore(str(tmp_path)), site=site, **kw)
    ob.on_activate(REPORT)
    return ob, Talk(ob)


HINT = "Say Hey Kogi to talk to me."
READY = f"I'm ready to look around now. {HINT}"


# ------------------------------------------------------------------ the whole dialogue
def test_the_question_by_voice_with_a_misheard_answer_a_correction_and_silence(tmp_path):
    ob = Onboarding(ProfileStore(str(tmp_path)), site="home")
    assert ob.on_activate(REPORT)
    assert not ob.on_activate(REPORT)                     # a second press changes nothing
    talk = Talk(ob)
    talk.robot()
    talk.person("My keys and the trashkin.")   # "trash can", misheard
    talk.silence()                             # no answer to the confirmation: asked again
    talk.person("No, my keys and the laptop.")  # corrected instead of a plain no
    talk.person("Yes.")
    assert talk.lines == [
        f"ROBOT: {INTRO}",
        f"ROBOT: {QUESTION}",
        "PERSON: My keys and the trashkin.",
        "ROBOT: Keys and trash can, is that right?",
        "PERSON: (silence)",
        "ROBOT: Sorry, I didn't hear you. Keys and trash can, is that right?",
        "PERSON: No, my keys and the laptop.",
        "ROBOT: Keys and laptop, is that right?",
        "PERSON: Yes.",
        f"ROBOT: I'll keep an eye out for keys and laptop. {READY}",
    ]
    assert not ob.active and ob.phase == "done"
    assert not ob.on_heard("where is the cup?")          # the brain answers questions again
    stored = ProfileStore(str(tmp_path)).load("home")
    assert stored == Profile("home", objects=["keys", "laptop"], complete=True)


def test_the_robot_asks_nothing_about_the_person_or_the_room(tmp_path):
    ob, talk = activated(tmp_path)
    said = " ".join(talk.robot()).lower()
    for word in ("name", "room", "language", "get to know"):
        assert word not in said
    assert set(ob.profile.to_json()) == {"site", "objects", "complete"}


def test_a_complete_site_is_not_asked_again_and_an_older_profile_loses_the_name(tmp_path):
    store = ProfileStore(str(tmp_path))
    store.path("home").write_text(json.dumps({"site": "home", "person": "Erhan", "room": "study", "language": "en",
                                              "language_requested": None, "objects": ["keys"],
                                              "answered": {"name": "voice"}, "complete": True}))
    ob, talk = activated(tmp_path)
    assert talk.robot() == [f"{INTRO} {HINT}"] and not ob.active
    assert json.loads(store.path("home").read_text()) == {"site": "home", "objects": ["keys"], "complete": True}


# ------------------------------------------------------------------ re-asking
def test_no_unclear_and_silent_replies_are_asked_again_then_left_for_the_next_activation(tmp_path):
    ob, talk = activated(tmp_path)
    talk.robot()
    assert talk.person("the laptop") == ["Laptop, is that right?"]
    assert talk.person("Know.") == [f"Oh, sorry. {QUESTION}"]                   # a lone "no", misheard
    assert talk.person("I don't know") == [f"Sorry, I didn't catch that. {QUESTION}"]
    assert talk.silence() == [f"Let's leave that for later. {READY}"]
    assert not ob.active and not ob.profile.complete
    assert not ProfileStore(str(tmp_path)).path("home").exists()              # nothing stored
    again, talk = activated(tmp_path)
    assert talk.robot() == [INTRO, QUESTION]                                  # the next activation asks again


def test_a_repeated_answer_counts_as_yes_and_an_unclear_verdict_is_asked_again(tmp_path):
    ob, talk = activated(tmp_path)
    talk.robot()
    assert talk.person("my keys") == ["Keys, is that right?"]
    assert talk.person("Hmm, what?") == ["Just say yes or no, please. Keys, is that right?"]
    assert talk.person("keys") == [f"I'll keep an eye out for keys. {READY}"]          # repeated: a yes


def test_no_timeout_while_the_person_speaks_or_before_the_question_is_spoken(tmp_path):
    ob, talk = activated(tmp_path)
    talk.robot()
    ob.person_speaking(math.inf)
    assert ob.next_utterance(talk.t + 60.0) is None
    ob.person_speaking(talk.t + 61.0)
    assert ob.next_utterance(talk.t + 62.0) is None              # 1 s after the person stopped: transcribing
    assert ob.next_utterance(talk.t + 69.0).text == f"Sorry, I didn't hear you. {QUESTION}"


def test_nothing_of_interest_is_a_valid_answer(tmp_path):
    ob, talk = activated(tmp_path)
    talk.robot()
    assert talk.person("Nothing, thanks.") == ["Nothing in particular, is that right?"]
    assert talk.person("yes") == [f"All right. {READY}"]
    assert ob.profile.complete and ob.profile.objects == []


# ------------------------------------------------------------------ touch and the Console state
def test_the_question_can_be_answered_by_touch_and_the_state_shows_it(tmp_path):
    ob, talk = activated(tmp_path, vocabulary=["cup", "laptop"])
    assert ob.state()["question"] is None                         # not asked yet
    talk.robot()
    state = ob.state()
    assert set(state) == {"phase", "site", "question", "profile"} and state["phase"] == "onboarding"
    q = state["question"]
    assert (q["step"], q["kind"], q["input"], q["options"]) == ("objects", "answer", "multi", ["cup", "laptop"])
    assert talk.touch("room", ["cup"])[0] is False                # not the question being asked
    talk.person("the cup")
    q = ob.state()["question"]
    assert (q["kind"], q["input"], q["options"], q["candidate"]) == ("confirm", "yes_no", ["yes", "no"], ["cup"])
    assert talk.touch("objects", "no") == (True, [f"Oh, sorry. {QUESTION}"])
    accepted, said = talk.touch("objects", ["cup", "laptop"])     # no confirmation needed
    assert accepted and said == [f"I'll keep an eye out for cup and laptop. {READY}"]
    assert ob.profile.objects == ["cup", "laptop"] and ob.profile.complete
    assert ob.state()["phase"] == "done" and ob.state()["question"] is None


def test_skip_by_touch_leaves_the_question_for_later(tmp_path):
    ob, talk = activated(tmp_path)
    talk.robot()
    assert talk.touch("objects", "skip") == (True, [f"Let's leave that for later. {READY}"])
    assert not ob.profile.complete


# ------------------------------------------------------------------ the introduction
def test_the_introduction_is_short_and_asks_only_when_it_can_be_answered(tmp_path):
    assert can_answer(REPORT) and can_answer(None)
    assert can_answer({"audio": {"microphones": []}, "displays": [{"touch": "QDtech MPI7003"}]})
    assert not can_answer({"audio": {"microphones": []}, "displays": []})
    ob = Onboarding(ProfileStore(str(tmp_path)))
    ob.on_activate(None)                                   # no report yet: taken to hear and be answered
    assert ob.next_utterance(0.0).text == INTRO
    assert ob.next_utterance(2.0).text == QUESTION
    deaf = Onboarding(ProfileStore(str(tmp_path)), site="lab")
    deaf.on_activate({"audio": {"microphones": []}, "displays": [], "capabilities": []})
    assert deaf.next_utterance(0.0).text == INTRO
    assert not deaf.active and deaf.next_utterance(1.0) is None


# ------------------------------------------------------------------ answers
def test_answers_are_read_from_natural_replies():
    assert parse_objects("Nothing in particular") == [] and parse_objects("no") == []
    assert parse_objects("No, nothing") == [] and parse_objects("Well, no, none") == []          # refusals only
    assert parse_objects("Kogi, my keys and the laptop") == ["keys", "laptop"]                   # the name is none
    assert parse_objects("I'm interested in my keys, the remote and the refridgerator",
                         vocabulary=["refrigerator"]) == ["keys", "remote", "refrigerator"]
    assert parse_objects("Sorry?") is None and parse_objects("...") is None
    assert yes_or_no("Yes, that's right") == (True, "") and yes_or_no("Yeah, my keys") == (True, "my keys")
    assert yes_or_no("That's correct.") == (True, "")
    assert yes_or_no("Nope, the laptop.") == (False, "the laptop.")
    assert yes_or_no("the laptop") == (None, "the laptop")


def test_objects_of_interest_are_matched_to_detector_labels_by_meaning():
    vectors = {"refrigerator": [1, 0, 0], "fridge": [0.9, 0.1, 0], "table": [0, 1, 0], "dog": [0, 0, 1]}

    def embed(texts):
        return np.array([np.array(vectors[t], dtype=float) / np.linalg.norm(vectors[t]) for t in texts])

    matcher = NameMatcher(embed, [["refrigerator", "fridge"], ["table"], ["dog"]])
    matcher.prepare()
    matcher.set_labels(["refrigerator", "table"])
    assert parse_objects("the fridge and my dog", vocabulary=["refrigerator", "table"],
                         match=matcher.match) == ["refrigerator", "dog"]     # no label for dogs: kept for search


# ------------------------------------------------------------------ profile for the brain
def test_the_profile_gives_the_brain_its_watch_list():
    assert Profile("home", objects=["keys", "laptop"]).facts() == \
        ["WATCHED FOR: keys, laptop (I was asked to keep an eye out for these)"]
    assert Profile("x").facts() == []


def test_profiles_are_kept_per_site_and_a_broken_file_starts_again(tmp_path):
    store = ProfileStore(str(tmp_path))
    store.save(Profile("home", objects=["keys"]))
    store.save(Profile("lab / 2", objects=["laptop"]))
    assert store.load("home").objects == ["keys"] and store.load("lab / 2").objects == ["laptop"]
    assert store.path("lab / 2").name == "lab_2.json" and not list(tmp_path.glob("*.tmp"))
    store.path("home").write_text("{not json")
    assert store.load("home") == Profile("home")
    store.path("home").write_text("[]")
    assert store.load("home") == Profile("home")


def test_a_recorded_scene_run_is_introduced_and_the_question_waits_for_the_camera(tmp_path):
    ob = Onboarding(ProfileStore(str(tmp_path)))
    ob.on_activate(REPORT, onboard=False, closing="Pick a scene.")
    talk = Talk(ob)
    assert talk.robot() == [f"{INTRO} Pick a scene. {HINT}"]
    assert not ob.active and ob.phase == "done"
    assert ob.begin_onboarding("Now I see through my own camera.")
    assert talk.robot() == [f"Now I see through my own camera. {QUESTION}"]
    assert ob.state()["question"]["step"] == "objects"
    assert not ob.begin_onboarding()                       # already asking


def test_onboarding_does_not_begin_before_an_introduction_or_for_a_complete_site(tmp_path):
    ob = Onboarding(ProfileStore(str(tmp_path)))
    assert not ob.begin_onboarding()
    store = ProfileStore(str(tmp_path))
    store.save(Profile("home", objects=["keys"], complete=True))
    known = Onboarding(store)
    known.on_activate(REPORT, onboard=False, closing="Choose a recorded scene.")
    assert Talk(known).robot()[0].endswith(f"Choose a recorded scene. {HINT}")      # the closing stays
    assert not known.begin_onboarding()


def test_sleep_drops_the_introduction_and_the_next_activate_starts_afresh(tmp_path):
    ob = Onboarding(ProfileStore(str(tmp_path)))
    ob.on_activate(REPORT)
    assert ob.active
    ob.on_sleep()
    assert not ob.active and ob.next_utterance(0.0) is None
    assert ob.on_activate(REPORT) and Talk(ob).robot()[0].startswith(INTRO)
