"""The brain's decisions, without a language model."""

import functools
import json
import math

import numpy as np
import pytest

from cognitus_cognition.answer_v1 import as_in_question, is_existence_question, mentioned, parse_objects
from cognitus_cognition.brain import Brain as AnyBrain
from cognitus_cognition.brain import Request, canonical, clean_reply, first_person, similar
from cognitus_cognition.episodic import EpisodicMemory
from cognitus_spatial import QualityFlag, RelationEdge, SceneFrame, SceneObject, SearchResult
from cognitus_spatial.depth_features import DepthFeatures

# The question path these tests pin down is answer-v1's (look up and answer from the measured scene); answer-v2's is
# in test_answering.py.  Everything else the brain does is the same for both.
Brain = functools.partial(AnyBrain, answer_engine="answer-v1")


def obj(name, label, bbox, z, x=0.0, track_id=1):
    f = DepthFeatures(d_p10=z - 0.05, d_p50=z, d_p90=z + 0.05, sigma=0.05, rho=0.9,
                      p_3d=np.array([x, 0.0, z]), q=QualityFlag.KNOWN, n_valid=500)
    return SceneObject(label, 0.9, bbox, f, track_id, name, True, math.degrees(math.atan2(x, z)))


def scene(t):
    return SceneFrame(t, 640, 480, [obj("table#1", "table", (100, 240, 500, 470), 1.3, 0.0, 1),
                                    obj("chair#1", "chair", (20, 200, 140, 470), 1.6, -0.6, 2)], [], {})


def test_greeting_comes_first_then_nothing_is_said_over_a_person():
    brain = Brain()
    for k in range(30):
        brain.observe(scene(k * 0.1))
    request = brain.next_request(3.0)
    assert request.kind == "greeting" and request.text == "Hello! Let me have a look around."  # no estimate yet
    brain.finish(request, request.text, 0.0, 4.0)
    brain.spoke_until(6.0)
    brain.person_speaking(math.inf)
    assert brain.next_request(10.0) is None


def test_a_question_is_parsed_then_searched_then_answered_with_a_yes():
    brain = Brain(episodic=EpisodicMemory())
    for k in range(30):
        brain.observe(scene(k * 0.1))
    brain._greeted = True
    brain.ask("Is there a sandwich maker?", 3.0)
    parse = brain.next_request(3.1)
    assert parse.kind == "parse" and parse.schema["required"] == ["objects"]
    brain.finish(parse, json.dumps({"objects": ["sandwich maker"]}), 0.5, 3.6)
    assert brain.pending_search() == ["sandwich maker"]
    assert brain.next_request(3.7) is None                     # waits for the search
    from cognitus_spatial import Found
    hit = Found("sandwich maker", "sandwich maker", 0.6, (300, 150, 360, 200),
                scene(0).objects[0].features, 5.0, 3.6, [("left_of", 1)])     # left of track 1, the table
    brain.search_done(SearchResult(["sandwich maker"], [hit], [], 1))
    answer = brain.next_request(4.0)
    assert answer.kind == "answer"
    assert "FOUND by searching" in answer.user
    assert "start with 'Yes,'" in answer.user


def test_a_name_is_matched_once_and_then_found_in_memory():
    """"desk" is not a label the detector used: the search matches it to "table", which the object vocabulary
    holds to be broader (a table may be a desk, not every table is one), so the yes is hedged; the next question
    about the desk needs neither the language model nor a search."""
    brain = Brain(episodic=EpisodicMemory())
    for k in range(30):
        brain.observe(scene(k * 0.1))
    brain._greeted = True
    brain.ask("Is there a desk?", 3.0)
    parse = brain.next_request(3.1)
    assert parse.kind == "parse"
    brain.finish(parse, json.dumps({"objects": ["desk"]}), 0.5, 3.6)
    assert brain.pending_search() == ["desk"]                  # not a label the detector has used
    brain.search_done(SearchResult(["desk"], [], [], 3, matched={"desk": ["table"]}))
    answer = brain.next_request(4.0)
    assert "The answer is probably yes" in answer.user and "could also be a table" in answer.user
    brain.finish(answer, "Yes, there is one.", 1.0, 5.0)
    brain.ask("Where is the desk?", 6.0)
    again = brain.next_request(6.1)
    assert again.kind == "answer" and brain.pending_search() is None and "table#1" in again.refs


def test_existence_of_something_never_seen_is_answered_no():
    brain = Brain(episodic=EpisodicMemory())
    brain.observe(scene(0.0))
    brain._greeted = True
    brain.ask("Is there a laptop here?", 1.0)
    brain.finish(brain.next_request(1.0), '{"objects": ["laptop"]}', 0.3, 1.3)
    brain.search_done(SearchResult(["laptop"], [], [], 12))
    answer = brain.next_request(2.0)
    assert answer.text == "Hmm, I haven't spotted a laptop yet. I'll keep my eyes open for it." and not answer.user


def test_question_helpers():
    assert parse_objects('{"objects": ["Paper Towel"]}') == ["paper towel"]
    assert parse_objects("not json") == []
    assert as_in_question("towel", "Is there any paper towel?") == "paper towel"
    assert as_in_question("chair", "Which is closer, the chair or the fridge?") == "chair"
    assert not mentioned("toilet", "What is next to the sink?")
    assert canonical("fridge") == "fridge" and canonical("chairs") == "chair"     # no fixed synonym table
    assert canonical("sofas", known=["couch"], names={"sofa": "couch"}) == "couch"   # matched by meaning before
    assert canonical("fridge", known=["fridge"], names={"fridge": "refrigerator"}) == "fridge"   # its own label
    assert is_existence_question("Do you see a kettle?") and not is_existence_question("Where is it?")


def test_reply_cleanup():
    assert clean_reply("The chair#3 is **near** the table#1. It is red. More.", 2) == \
        "The chair is near the table. It is red."
    assert first_person("The cup is closer to you than the bowl.") == "The cup is closer to me than the bowl."
    assert first_person("The lamp is 3.5 meters straight ahead of you.") == "The lamp is 3.5 meters straight ahead of me."
    assert similar("The table is ahead of me.", "The table is right ahead of me.")


def test_episodic_memory_finds_episodes_by_label():
    memory = EpisodicMemory()
    memory.record(5.0, "appeared", "refrigerator#1 appeared, 1.6 m to the left", subject="refrigerator#1",
                  label="refrigerator", distance=1.6, bearing="to the left")
    memory.record(6.0, "utterance", "I see a refrigerator.")
    episodes = memory.about_labels(["refrigerator"])
    assert [e.subject for e in episodes] == ["refrigerator#1"]
    assert memory.search(["refrigerator"])


def test_an_object_not_found_is_announced_when_it_comes_into_view():
    brain = Brain(episodic=EpisodicMemory(), min_gap_s=0.0)
    brain.observe(scene(0.0))
    brain._greeted = True
    brain.ask("Is there a kettle?", 1.0)
    brain.finish(brain.next_request(1.0), '{"objects": ["kettle"]}', 0.3, 1.3)
    brain.search_done(SearchResult(["kettle"], [], [], 10))
    brain.finish(brain.next_request(2.0), "No, I have not seen a kettle so far.", 1.0, 3.0)
    kettle = obj("kettle#1", "kettle", (300, 150, 360, 220), 1.4, 0.2, 3)
    for k in range(3):
        f = scene(5.0 + k * 0.1)
        f.objects.append(kettle)
        brain.observe(f)
    request = brain.next_request(6.0)
    assert request.kind == "narration" and request.refs == ["kettle#1"]
    assert "Is there a kettle?" in request.user


def test_relational_question_is_answered_from_measured_relations():
    brain = Brain(episodic=EpisodicMemory(), vocabulary=["table", "chair", "cup"])
    cup = obj("cup#1", "cup", (300, 200, 340, 240), 1.25, 0.1, 3)
    for k in range(10):                            # 5 s at 2 frames a second: enough evidence for "on"
        f = scene(k * 0.5)
        f.objects.append(cup)
        from cognitus_spatial.relations import RelationEdge
        f.relations = [RelationEdge(2, 0, "on", {})]
        brain.observe(f)
    brain._greeted = True
    brain.ask("What is on the table?", 5.0)
    answer = brain.next_request(5.0)              # names only known objects: answered without a parse call
    assert answer.kind == "answer"
    assert "ANSWER: on the table: cup" in answer.user
    assert answer.refs[:2] == ["table#1", "cup#1"]


def test_a_second_object_of_the_asked_kind_does_not_hide_measured_relations():
    brain = Brain(episodic=EpisodicMemory(), vocabulary=["table", "chair", "toaster"])
    stray = obj("toaster#1", "toaster", (10, 300, 60, 340), 0.8, -2.5, 3)    # nearest toaster, next to nothing
    toaster = obj("toaster#2", "toaster", (330, 200, 380, 240), 1.4, 0.3, 4)  # 0.3 m from the table
    for k in range(20):                                                        # 2 s: the relation is stated
        f = scene(k * 0.1)
        f.objects += [stray, toaster]
        f.relations += near(3, 0, 0.3)                                         # measured by the engine
        brain.observe(f)
    brain._greeted = True
    brain.ask("What is next to the toaster?", 1.0)
    answer = brain.next_request(1.0)
    assert "ANSWER: next to the toaster: table" in answer.user
    assert answer.refs[:2] == ["toaster#2", "table#1"]


def test_comparison_is_decided_from_measured_distances():
    brain = Brain(episodic=EpisodicMemory(), vocabulary=["table", "chair"])
    for k in range(5):
        brain.observe(scene(k * 0.1))                 # table 1.3 m, chair 1.6 m
    brain._greeted = True
    brain.ask("Which is closer to you, the chair or the table?", 1.0)
    answer = brain.next_request(1.0)
    assert "ANSWER: the table (1.3 m) is closer to me than the chair (1.6 m)" in answer.user


def _two(views):
    brain = Brain(episodic=EpisodicMemory(), vocabulary=["table", "chair"])
    for start, count, objects in views:
        for k in range(count):
            brain.observe(SceneFrame(start + k * 0.1, 640, 480, [o() for o in objects], [], {}))
    return brain


def test_distances_within_the_noise_band_are_about_the_same():
    brain = _two([(0.0, 10, [lambda: obj("table#1", "table", (100, 240, 500, 470), 2.04, 0.0, 1),
                             lambda: obj("chair#1", "chair", (20, 200, 140, 470), 2.01, -0.6, 2)])])
    request = _ask(brain, "Which is closer to you, the chair or the table?")
    assert "are about the same distance from me" in request.user and "is closer to me" not in request.user


def test_objects_not_seen_at_the_same_time_are_not_compared():
    brain = _two([(0.0, 10, [lambda: obj("chair#1", "chair", (20, 200, 140, 470), 1.0, -0.6, 2)]),
                  (20.0, 10, [lambda: obj("table#1", "table", (100, 240, 500, 470), 2.5, 0.0, 1)])])
    request = _ask(brain, "Which is closer to you, the chair or the table?")
    assert "I can only compare objects I can see at the same time" in request.user
    assert "when I last saw it 20 s ago" in request.user and "is closer to me" not in request.user


def test_first_person_negations():
    assert first_person("No, you have not seen anyone here.") == "No, I have not seen anyone here."


def near(a, b, gap):
    """srm-v3's near edge between the objects at indices ``a`` and ``b`` (symmetric), with its measured gap."""
    return [RelationEdge(a, b, "near", {"value": gap}), RelationEdge(b, a, "near", {"value": gap})]


def _ask(brain, question):
    brain._greeted = True
    brain.ask(question, 1.0)
    return brain.next_request(1.0)


def _scene_with(*extra, frames=10, relations=()):
    brain = Brain(episodic=EpisodicMemory(), vocabulary=["table", "chair", "toaster", "kettle", "coffee machine",
                                                         "sink", "refrigerator"])
    for k in range(frames):
        f = scene(k * 0.1)
        f.objects += list(extra)
        f.relations += list(relations)
        brain.observe(f)
    return brain


def test_an_object_that_may_be_the_asked_one_gives_a_hedged_yes():
    machine = obj("coffee machine#1", "coffee machine", (300, 150, 360, 220), 1.4, 0.2, 3)
    machine.label_alternatives, machine.label_certainty = ("kettle",), 0.55
    machine.name_alternatives = ("kettle",)                          # what naming-v1 says it could also be
    request = _ask(_scene_with(machine), "Is there a kettle?")
    assert "The answer is probably yes" in request.user and "could also be a coffee machine" in request.user
    assert "could also be a kettle" in request.user                  # the facts say it too


def test_two_objects_of_the_asked_kind_are_counted():
    left = obj("toaster#1", "toaster", (60, 200, 110, 240), 1.4, -0.6, 3)
    right = obj("toaster#2", "toaster", (500, 200, 550, 240), 1.4, 0.6, 4)
    request = _ask(_scene_with(left, right), "Is there a toaster?")
    assert "The answer is yes: I can see 2 of them right now." in request.user
    request = _ask(_scene_with(left, right), "How many toasters do you see?")
    assert "The answer: I can see 2 of them right now." in request.user


def _chair(n, track, x=-0.6):
    return obj(f"chair#{n}", "chair", (20, 200, 140, 470), 1.6, x, track)


def _table():
    return obj("table#1", "table", (100, 240, 500, 470), 1.3, 0.0, 1)


def _brain_seeing(views):
    """A brain that observed ``views``: (start, count, step, objects) runs of frames."""
    brain = Brain(episodic=EpisodicMemory(), vocabulary=["table", "chair"])
    for start, count, step, objects in views:
        for k in range(count):
            brain.observe(SceneFrame(start + k * step, 640, 480, [o() for o in objects], [], {}))
    return brain


def test_a_broken_track_is_not_counted_twice():
    # the chair's track breaks: the same chair is chair#1, then chair#2, both still counted as visible
    brain = _brain_seeing([(0.0, 10, 0.1, [_table, lambda: _chair(1, 2)]),
                           (1.0, 5, 0.1, [_table, lambda: _chair(2, 7)])])
    assert {r.name for r in brain.memory.visible()} >= {"chair#1", "chair#2"}
    request = _ask(brain, "Is there a chair?")
    assert "The answer is yes: I can see one chair right now." in request.user and "of them" not in request.user


def _earlier_and_now():
    """chair#1 on my left, out of view for 20 s, then chair#2 on my right."""
    return _brain_seeing([(0.0, 10, 0.1, [_table, lambda: _chair(1, 2)]),
                          (1.0, 19, 1.0, [_table]),
                          (20.0, 10, 0.1, [_table, lambda: _chair(2, 7, x=0.6)])])


def test_by_default_only_what_is_in_view_is_counted():
    request = _ask(_earlier_and_now(), "Is there a chair?")
    assert "The answer is yes: I can see one chair right now." in request.user
    assert "somewhere else" not in request.user


def test_a_question_about_others_or_the_room_adds_an_earlier_sighting_as_it_is():
    told = "I can see one chair right now. 20 seconds ago I saw one somewhere else."
    for question in ("Is there another chair?", "How many chairs are in the room?"):
        request = _ask(_earlier_and_now(), question)
        assert f"The answer: {told}" in request.user                  # no "yes": it may be the same chair
    lone = _brain_seeing([(0.0, 10, 0.1, [_table, lambda: _chair(1, 2)])])
    assert "The answer: I can see only one chair right now." in _ask(lone, "Is there another chair?").user


def test_an_object_out_of_view_is_answered_from_when_it_was_seen():
    brain = _brain_seeing([(0.0, 10, 0.1, [_table, lambda: _chair(1, 2)]), (1.0, 30, 1.0, [_table])])
    request = _ask(brain, "Is there a chair?")
    assert "The answer is yes, from earlier: I cannot see one right now; I saw one 30 seconds ago." in request.user


def test_two_objects_of_the_asked_kind_are_answered_apart():
    left = obj("toaster#1", "toaster", (60, 200, 110, 240), 1.6, -0.5, 3)      # 0.1 m from the chair
    right = obj("toaster#2", "toaster", (330, 200, 380, 240), 1.4, 0.3, 4)     # 0.3 m from the table
    request = _ask(_scene_with(left, right, relations=near(2, 1, 0.1) + near(3, 0, 0.3), frames=20),
                   "What is next to the toaster?")
    assert "ANSWER: there are 2 of them; next to " in request.user
    assert "the toaster slightly to my left: chair (0.1 m from the toaster)" in request.user
    assert "the toaster slightly to my right: table (0.3 m from the toaster)" in request.user


def test_a_relabelled_object_is_remembered_under_its_new_label():
    brain = Brain(episodic=EpisodicMemory(), vocabulary=["kettle", "coffee machine"])
    for k in range(6):
        f = scene(k * 0.1)
        f.objects.append(obj("coffee machine#1" if k < 3 else "kettle#1",
                             "coffee machine" if k < 3 else "kettle", (300, 150, 360, 220), 1.4, 0.2, 3))
        brain.observe(f)
    assert "kettle" in brain.episodic.labels()
    assert brain.memory.find("coffee machine#1").label == "kettle"


def test_news_of_a_watched_object_survives_its_relabelling():
    brain = Brain(episodic=EpisodicMemory(), vocabulary=["table", "chair", "coffee machine", "kettle"])
    brain.observe(scene(0.0))
    brain._greeted = True
    brain.ask("Is there a coffee machine?", 0.1)
    assert brain.next_request(0.1) is None                 # first a search of the recent views
    brain.search_done(SearchResult(["coffee machine"], [], [], 10))
    request = brain.next_request(0.5)
    assert request.text.startswith("Hmm, I haven't spotted a coffee machine yet")
    brain.finish(request, request.text, 0.0, 1.1)
    for k in range(6):                                     # it comes into view, then is recognised as a kettle
        f = scene(2.0 + k * 0.1)
        f.objects.append(obj("coffee machine#1" if k < 3 else "kettle#1",
                             "coffee machine" if k < 3 else "kettle", (300, 150, 360, 220), 1.4, 0.2, 3))
        brain.observe(f)
    request = brain.next_request(12.0)                     # long after an ordinary event would have expired
    assert request.kind == "narration" and request.refs == ["coffee machine#1"]
    assert "Is there a coffee machine?" in request.user


def test_the_onboarding_profile_reaches_the_vocabulary_and_answers_and_names_nobody():
    from cognitus_cognition.onboarding import Profile
    brain = Brain(episodic=EpisodicMemory(), vocabulary=["table"], profile=Profile("home", objects=["keys"]))
    for k in range(30):
        brain.observe(scene(k * 0.1))
    greeting = brain.next_request(3.0)
    assert greeting.kind == "greeting" and greeting.text == "Hello! Let me have a look around."
    assert "keys" in brain._vocabulary
    brain.finish(greeting, greeting.text, 0.0, 4.0)
    brain.spoke_until(4.0)
    brain.ask("what is near the table?", 5.0)
    answer = brain.next_request(6.0)
    assert answer.kind == "answer" and "WATCHED FOR: keys" in answer.user and "PERSON" not in answer.user


def test_an_object_of_interest_is_announced_once_whenever_it_comes_into_view():
    from cognitus_cognition.onboarding import Profile
    brain = Brain(episodic=EpisodicMemory(), min_gap_s=0.0, profile=Profile("home", objects=["keys"]))
    for k in range(30):
        brain.observe(scene(k * 0.1))
    brain.finish(brain.next_request(3.0), "Hello.", 1.0, 3.0)
    brain.spoke_until(3.0)
    keys = obj("key#1", "key", (300, 300, 330, 320), 1.2, 0.1, 3)
    for k in range(30, 40):
        frame = scene(k * 0.1)
        frame.objects.append(keys)
        brain.observe(frame)
    request = brain.next_request(4.5)
    assert request.kind == "narration" and request.refs == ["key#1"]
    assert "keep an eye out for keys" in request.user
    assert brain._interest_hit(brain.memory.find("key#1"), 5.0) is None       # said once per object


def test_a_watched_name_is_announced_under_the_detector_label_it_means():
    """"tv" from the onboarding card is the detector's "television", once the perception side has matched it."""
    from cognitus_cognition.onboarding import Profile
    brain = Brain(episodic=EpisodicMemory(), min_gap_s=0.0, profile=Profile("home", objects=["tv"]))
    assert brain.names_to_match() == ["tv"]
    brain.names_matched({"tv": "television"})
    assert brain.names_to_match() == []
    for k in range(30):
        brain.observe(scene(k * 0.1))
    brain.finish(brain.next_request(3.0), "Hello.", 1.0, 3.0)
    brain.spoke_until(3.0)
    tv = obj("television#1", "television", (300, 100, 420, 200), 2.0, 0.1, 3)
    for k in range(30, 40):
        frame = scene(k * 0.1)
        frame.objects.append(tv)
        brain.observe(frame)
    request = brain.next_request(4.5)
    assert request.kind == "narration" and request.refs == ["television#1"]


def test_the_place_estimate_is_said_as_an_impression_never_as_a_fact():
    brain = Brain()
    for k in range(30):
        brain.observe(scene(k * 0.1))
    from types import SimpleNamespace
    brain.memory.place = SimpleNamespace(current="laboratory", certainty=0.95, alternatives=[])
    assert brain.next_request(3.0).text == "Hello! This looks like a laboratory to me."
    brain.memory.place.certainty = 0.5
    assert brain._place_impression() == "This might be a laboratory."
    brain.memory.place.certainty = 0.2
    assert brain._place_impression() is None


def test_a_quiet_robot_greets_sums_up_once_then_speaks_only_on_news():
    brain = Brain(episodic=EpisodicMemory(), min_gap_s=0.0, narration="quiet")
    for k in range(30):
        brain.observe(scene(k * 0.1))
    greeting = brain.next_request(3.0)
    brain.finish(greeting, greeting.text, 0.0, 3.0)
    summary = brain.next_request(4.0)
    assert summary.kind == "overview"                              # one look around after the greeting
    brain.finish(summary, "In front of me there's a table.", 0.5, 4.5)
    brain.spoke_until(5.0)
    lamp = obj("lamp#1", "lamp", (400, 50, 460, 200), 2.0, 0.5, 4)
    for k in range(20):                                             # a new object, then a long quiet time
        f = scene(6.0 + k * 0.5)
        f.objects.append(lamp)
        brain.observe(f)
    assert brain.next_request(20.0) is None                         # no narration, no idle remark
    brain.ask("Is there a kettle?", 21.0)
    assert brain.next_request(21.0) is not None                     # questions are always answered


def test_small_talk_gets_its_own_prompt_and_an_acknowledgement_goes_first():
    brain = Brain(episodic=EpisodicMemory())
    for k in range(30):
        brain.observe(scene(k * 0.1))
    brain._greeted = True
    brain.chat("How are you today?", 3.0)
    brain.reply("I'm listening.")
    ack = brain.next_request(3.0)
    assert ack.kind == "reply" and ack.text == "I'm listening."
    chat = brain.next_request(3.5)
    assert chat.kind == "chat" and chat.system != ack.system and "How are you today?" in chat.user
    assert "SCENE FACTS" not in chat.user and "table" not in chat.user.lower()     # nothing about the view
    said = brain.finish(chat, "I'm doing well, thanks for asking!", 0.5, 4.0)
    assert said.text == "I'm doing well, thanks for asking!" and said.refs == []


def test_small_talk_remembers_the_last_turns_and_knows_the_time():
    from datetime import datetime
    brain = Brain(episodic=EpisodicMemory(), clock=lambda: datetime(2026, 10, 6, 16, 40))
    brain._greeted = True
    brain.chat("How are you?", 1.0)
    first = brain.next_request(1.0)
    assert "Tuesday afternoon, 4:40 pm" in first.user and first.history == () and first.temperature == 0.7
    assert brain.finish(first, "You: Pretty good! Nice to hear from you.", 0.4, 2.0).text == \
        "Pretty good! Nice to hear from you."                          # no "from me", no copied "You:"
    brain.chat("Me too, thanks.", 3.0)
    second = brain.next_request(3.0)
    assert second.history == (("How are you?", "Pretty good! Nice to hear from you."),)


def test_stale_news_is_dropped_every_frame_even_while_the_robot_cannot_speak():
    brain = Brain(event_ttl_s=6.0)
    brain.person_speaking(math.inf)                       # a person "talking" with no end: nothing is said
    for k in range(400):                                  # 40 s of frames, objects coming and going
        f = scene(k * 0.1)
        if k % 20 < 10:
            f.objects.append(obj(f"cup#{k // 20}", "cup", (300, 150, 360, 220), 1.4, 0.2, 100 + k // 20))
        brain.observe(f)
    assert all(40.0 - c.stamp <= 6.0 + 0.1 or c.score >= 10.0 for c in brain._candidates)
    assert len(brain._candidates) < 20


def test_a_lost_end_of_speech_releases_the_robot_after_the_longest_utterance():
    from cognitus_cognition.brain import PERSON_SPEAKING_MAX_S, speech_end_lost
    assert not speech_end_lost(None, 100.0)
    assert not speech_end_lost(100.0, 100.0 + PERSON_SPEAKING_MAX_S)
    assert speech_end_lost(100.0, 100.0 + PERSON_SPEAKING_MAX_S + 0.1)
    assert PERSON_SPEAKING_MAX_S > 15.0                   # longer than the longest utterance the recogniser keeps


def test_an_earlier_session_is_recalled_with_when_but_without_where_the_robot_stood(tmp_path):
    from cognitus_cognition.episodic import EpisodeStore
    store = EpisodeStore(str(tmp_path / "e.sqlite"))
    earlier = Brain(episodic=EpisodicMemory(store, session="s1", site="home", clock_ok=lambda: False))
    for k in range(10):
        earlier.observe(scene(k * 0.1))
    now = Brain(episodic=EpisodicMemory(store, session="s2", site="home", clock_ok=lambda: False))
    lines = now._memory_lines("where was the chair?")
    assert lines and all(line.startswith("- in an earlier session:") for line in lines)
    assert not any(" m " in line for line in lines)       # no distance or direction from another session
    same = earlier._memory_lines("where was the chair?")
    assert same and same[0].startswith("- just now: I saw chair#1, 1.6 m")   # this session: where, too


def test_a_measured_floor_contact_is_told_only_when_asked_where():
    brain = Brain(episodic=EpisodicMemory(), vocabulary=["table", "chair"])
    for k in range(10):
        f = scene(k * 0.1)
        f.support = [None, {"holder": None, "holder_kind": "floor", "type": "below", "measured": True,
                            "evidence": "depth"}]
        brain.observe(f)
    where = _ask(brain, "Where is the chair?")
    assert "it stands on the floor (contact measured)" in where.user
    brain._question = None
    other = _ask(brain, "What is next to the chair?")
    assert "on the floor" not in other.user


def test_an_answer_is_spoken_from_its_first_sentence_and_remembered_whole():
    brain = Brain(episodic=EpisodicMemory(), vocabulary=["table", "chair"])
    for k in range(10):
        brain.observe(scene(k * 0.1))
    request = _ask(brain, "Where is the chair?")
    first = brain.first_sentence(request, "Yes, the chair#1 is on my left.")
    assert first.text == "Yes, the chair is on my left." and first.kind == "answer"
    rest = brain.finish(request, "Yes, the chair#1 is on my left. It is 1.6 m from me.", 0.8, 2.0, first.text)
    assert rest.text == "It is 1.6 m from me."
    assert brain._history[-1] == "Yes, the chair is on my left. It is 1.6 m from me."   # what was said, whole
    assert brain.first_sentence(Request("narration", "x", [], max_tokens=48), "The cup is here.") is None


def test_a_silent_camera_is_said_once_and_nothing_is_told_from_the_old_view():
    brain = Brain(episodic=EpisodicMemory(), vocabulary=["table", "chair"])
    for k in range(30):
        brain.observe(scene(k * 0.1))
    brain._greeted = True
    brain.camera_silent(3.0)
    brain.camera_silent(4.0)                                   # said once
    reply = brain.next_request(6.0)
    assert reply.kind == "reply" and reply.text == "My camera has stopped sending me pictures."
    assert brain.next_request(30.0) is None                    # no narration from a stale view
    brain.ask("Where is the chair?", 20.0)
    answer = brain.next_request(20.0)
    assert answer.text.startswith("No new view has reached me for 17 seconds")
    brain.finish(answer, answer.text, 0.0, 20.5)
    brain.camera_back()
    brain.ask("Where is the chair?", 21.0)
    assert "chair#1" in brain.next_request(21.0).user
    brain.camera_silent(30.0, camera_on=True)                 # the camera sends, perception takes nothing in
    assert brain.next_request(31.0).text == "My camera is on, but I've stopped taking in its pictures."


def test_an_answer_decided_in_code_gets_only_its_own_objects():
    request = _ask(_scene_with(), "Which is closer to you, the chair or the table?")
    assert "ANSWER: the table" in request.user and "IN VIEW NOW" not in request.user


def test_an_object_found_by_the_search_in_the_view_just_taken_is_compared():
    """The lamp is remembered, the table only found by the search (the detector named it otherwise): its measured
    distance is compared, not reported missing next to the line that states it."""
    from cognitus_spatial import Found
    brain = Brain(episodic=EpisodicMemory(), vocabulary=["table", "lamp"])
    for k in range(10):
        brain.observe(SceneFrame(k * 0.1, 640, 480, [obj("lamp#1", "lamp", (300, 50, 360, 200), 2.3, 0.0, 1)], [], {}))
    brain._greeted = True
    brain.ask("Which is closer to you, the table or the lamp?", 1.0)
    request = brain.next_request(1.0)
    if request is not None and request.kind == "parse":
        brain.finish(request, json.dumps({"objects": ["table", "lamp"]}), 0.1, 1.0)
    assert brain.pending_search() and "table" in brain.pending_search()
    hit = Found("table", "dining table", 0.7, (20, 240, 300, 470), obj("x#9", "x", (0, 0, 1, 1), 1.6, -0.5).features,
                -17.0, 0.9)
    brain.search_done(SearchResult(brain.pending_search(), [hit], [], 1))
    answer = brain.next_request(1.0)
    assert "ANSWER: the table (1.6 m) is closer to me than the lamp (2.3 m)" in answer.user
    assert "no distance" not in answer.user and answer.refs == ["lamp#1"]


def test_a_search_hit_from_an_older_view_is_not_compared():
    from cognitus_spatial import Found
    brain = Brain(episodic=EpisodicMemory(), vocabulary=["table", "lamp"])
    for k in range(40):
        brain.observe(SceneFrame(k * 0.1, 640, 480, [obj("lamp#1", "lamp", (300, 50, 360, 200), 2.3, 0.0, 1)], [], {}))
    brain._greeted = True
    brain.ask("Which is closer to you, the table or the lamp?", 4.0)
    request = brain.next_request(4.0)
    if request is not None and request.kind == "parse":
        brain.finish(request, json.dumps({"objects": ["table", "lamp"]}), 0.1, 4.0)
    hit = Found("table", "dining table", 0.7, (20, 240, 300, 470), obj("x#9", "x", (0, 0, 1, 1), 1.6, -0.5).features,
                -17.0, 0.5)                     # 3.4 s before the newest view
    brain.search_done(SearchResult(brain.pending_search(), [hit], [], 1))
    answer = brain.next_request(4.0)
    assert "I have no distance for the table" in answer.user and "is closer to me" not in answer.user


def test_a_name_stands_for_its_finer_kinds_in_a_relational_question():
    """The detector calls the table "kitchen table"; "What is on the table?" is answered from its measured relations
    and in the person's word; a "table lamp" is a lamp, not a table."""
    from cognitus_spatial.relations import RelationEdge
    brain = Brain(episodic=EpisodicMemory(), vocabulary=["table", "cup"])
    table = obj("kitchen table#1", "kitchen table", (100, 240, 500, 470), 1.3, 0.0, 1)
    lamp = obj("table lamp#1", "table lamp", (420, 60, 480, 200), 1.5, 0.4, 2)
    cup = obj("cup#1", "cup", (300, 200, 340, 240), 1.25, 0.1, 3)
    for k in range(10):
        brain.observe(SceneFrame(k * 0.5, 640, 480, [table, lamp, cup], [RelationEdge(2, 0, "on", {})], {}))
    brain._greeted = True
    brain.ask("What is on the table?", 5.0)
    request = brain.next_request(5.0)                  # the vocabulary knows a kitchen table is a table: no search
    assert brain.pending_search() is None
    assert "ANSWER: on the table: cup" in request.user
    assert request.refs[:2] == ["kitchen table#1", "cup#1"]


def test_a_request_to_move_is_refused_while_the_wheels_are_off():
    brain = _scene_with()
    brain._greeted = True
    brain.move("come closer to the table", 1.0)
    reply = brain.next_request(1.0)
    assert reply.kind == "reply" and "wheels are switched off" in reply.text and not brain.plans


def test_a_request_to_move_is_parsed_validated_and_planned():
    brain = _scene_with()
    brain._greeted = True
    brain.motion_ready = True
    brain.pose = (0.0, 0.0, 0.0)                         # the robot's place in the map
    brain.move("come closer to the table", 1.0)
    request = brain.next_request(1.0)
    assert request.kind == "move" and request.schema["required"] == ["command"]
    brain.finish(request, json.dumps({"command": "approach", "target": "table"}), 0.3, 1.3)
    plan = brain.plans.popleft()
    assert [s.kind for s in plan.steps] == ["approach"] and plan.steps[0].target == "table#1"
    assert brain.next_request(1.4).text == "Coming closer to the table."
    brain.move("go to the lamp", 2.0)
    request = brain.next_request(2.0)
    brain.finish(request, json.dumps({"command": "go_to", "target": "lamp"}), 0.3, 2.3)
    assert not brain.plans and brain.next_request(2.4).text == "I haven't seen a lamp so far."
    brain.move("dance for me", 3.0)
    request = brain.next_request(3.0)
    brain.finish(request, "{}", 0.3, 3.3)
    assert "didn't get how you want me to move" in brain.next_request(3.4).text
    brain.move("go back", 4.0)                           # a metre the person never said: the back-off's own
    request = brain.next_request(4.0)
    brain.finish(request, json.dumps({"command": "back_off", "distance_m": 1.0}), 0.3, 4.3)
    assert brain.plans.popleft().steps[0].value == 0.3


def test_go_to_uses_the_place_in_the_map_once_the_robot_knows_its_pose():
    table = obj("table#1", "table", (100, 240, 500, 470), 1.3, 0.0, 1)
    table.world = (3.0, 1.0, 0.4)
    brain = Brain(episodic=EpisodicMemory(), vocabulary=["table"])
    for k in range(10):
        brain.observe(SceneFrame(k * 0.1, 640, 480, [table], [], {}))
    brain._greeted = True
    brain.motion_ready = True
    brain.move("go to the table", 1.0)
    brain.finish(brain.next_request(1.0), json.dumps({"command": "go_to", "target": "table"}), 0.3, 1.3)
    assert not brain.plans and "where I am" in brain.next_request(1.4).text   # no pose yet
    brain.pose = (0.0, 1.0, 0.0)
    brain.move("go to the table", 2.0)
    brain.finish(brain.next_request(2.0), json.dumps({"command": "go_to", "target": "table"}), 0.3, 2.3)
    plan = brain.plans.popleft()
    assert plan.steps[0].kind == "navigate" and plan.steps[0].goal[:2] == (2.5, 1.0)


def test_a_stop_voids_the_command_being_parsed_and_waiting_requests():
    brain = _scene_with()
    brain._greeted = True
    brain.motion_ready = True
    brain.pose = (0.0, 0.0, 0.0)
    brain.move("come closer to the table", 1.0)
    request = brain.next_request(1.0)                      # the model is parsing it ...
    brain.move("turn to the table", 1.1)                   # ... and another request waits
    brain.stop_motion()                                    # "stop", or the Console's STOP
    brain.finish(request, json.dumps({"command": "approach", "target": "table"}), 0.3, 1.3)
    after = brain.next_request(1.4)                        # neither the waiting request nor a word about the void one
    assert not brain.plans and (after is None or after.kind not in ("move", "reply"))
    brain.move("come closer to the table", 2.0)            # a request after the stop moves again
    brain.finish(brain.next_request(2.0), json.dumps({"command": "approach", "target": "table"}), 0.3, 2.3)
    assert brain.plans


# ------------------------------------------------------------------ the place's object map
OPTICAL = (-0.5, 0.5, -0.5, 0.5)                 # a level camera facing the map's +x: optical z ahead, x right


def _mapped(label, oid, x, y, hours_ago, gone=False, holder=-1):
    """A record of the place's object map, named after its label (its track was named), last seen ``hours_ago``."""
    import time
    from cognitus_spatial.object_map import MapObject
    seen = time.time() - hours_ago * 3600.0
    return MapObject(oid, label, {label: 5.0}, np.array([x, y, 0.9]), 0.001, 0.001, 0.1, seen - 60.0, seen,
                     holder=holder, holder_kind="object" if holder >= 0 else "", sightings=20, existence=3.0,
                     gone_at=seen + 600.0 if gone else None, name=label)


def _with_map(*records, pose=(0.0, 0.0, 0.0)):
    from cognitus_spatial.object_map import ObjectMap
    brain = _scene_with()
    brain.objects = ObjectMap("place-1")
    brain.objects.objects = {r.id: r for r in records}
    brain.pose = pose
    return brain


def _answer(brain, question, objects):
    """The answer request to ``question``: parsed (``objects``) when the brain asks, searched for in the recent
    views (nothing found) when it does."""
    brain._greeted = True
    brain.ask(question, 1.0)
    request = brain.next_request(1.0)
    if request is not None and request.kind == "parse":
        brain.finish(request, json.dumps({"objects": objects}), 0.3, 1.3)
        request = brain.next_request(1.5)
    if request is None and brain.pending_search():
        brain.search_done(SearchResult(brain.pending_search(), [], [], 12))
        request = brain.next_request(2.0)
    return request


def test_an_object_neither_in_view_nor_seen_a_moment_ago_is_answered_from_the_place_s_map():
    kettle = _mapped("kettle", 1, 2.0, 2.0, hours_ago=0.5, holder=2)
    brain = _with_map(kettle, _mapped("dining table", 2, 2.0, 2.1, hours_ago=0.5))
    request = _answer(brain, "Where is the kettle?", ["kettle"])
    assert ("- the kettle, from my map of this place: last seen 30 minutes ago, on the dining table, 2.8 m from me, "
            "on my left") in request.user
    assert "have not seen it" not in request.user                   # no word against what the map says
    brain = _with_map(kettle, _mapped("dining table", 2, 2.0, 2.1, hours_ago=0.5))
    request = _answer(brain, "Is there a kettle?", ["kettle"])
    assert "The answer is yes, from my map of this place: I saw one 30 minutes ago." in request.user


def test_an_object_the_map_found_gone_is_said_to_be_gone_and_is_not_gone_to():
    brain = _with_map(_mapped("kettle", 1, 2.0, 2.0, hours_ago=0.5, gone=True))
    request = _answer(brain, "Is there a kettle?", ["kettle"])
    assert request.text == "I saw a kettle here before, but it wasn't there when I last looked."
    brain.motion_ready = True
    brain.move("go to the kettle", 3.0)
    brain.finish(brain.next_request(3.0), json.dumps({"command": "go_to", "target": "kettle"}), 0.3, 3.3)
    assert not brain.plans
    assert brain.next_request(3.4).text == ("The kettle wasn't where I last saw it when I looked there, so I don't know "
                                            "where it is now.")


def test_go_to_takes_an_object_s_place_from_the_map_when_it_is_out_of_view():
    brain = _with_map(_mapped("kettle", 1, 3.0, 0.0, hours_ago=2))
    brain._greeted = True
    brain.motion_ready = True
    brain.move("go to the kettle", 1.0)
    brain.finish(brain.next_request(1.0), json.dumps({"command": "go_to", "target": "kettle"}), 0.3, 1.3)
    plan = brain.plans.popleft()
    assert plan.steps[0].kind == "navigate" and plan.steps[0].target == "kettle#m1"
    assert plan.steps[0].goal[:2] == (2.5, 0.0)


def _cup_frame(t, seen=True):
    """A live frame from a camera at (0, 0, 0.3) facing +x, the wall 3.5 m away; ``seen``: the cup 1.5 m ahead is
    detected (and measured at its depth)."""
    from cognitus_spatial import SceneFrame as Frame
    objects = []
    view = np.full((24, 32), 3500, np.uint16)
    if seen:
        view[11:13, 15:17] = 1500
        f = DepthFeatures(d_p10=1.48, d_p50=1.5, d_p90=1.52, sigma=0.01, rho=0.9, p_3d=np.array([0.0, 0.0, 1.5]),
                          q=QualityFlag.KNOWN, n_valid=500)
        objects.append(SceneObject("cup", 0.9, (302.5, 222.5, 337.5, 257.5), f, 1, "cup#1", True, 0.0,
                                   world=(1.5, 0.0, 0.3)))
    return Frame(t, 640, 480, objects, [], {}, support=[None] * len(objects), intrinsics=(525.0, 525.0, 320.0, 240.0),
                 camera_pose=(0.0, 0.0, 0.3) + OPTICAL, depth_view=view)


def test_a_change_in_an_object_it_knows_well_is_said_once_even_in_quiet_narration_and_remembered():
    from cognitus_spatial.object_map import ObjectMap
    brain = Brain(episodic=EpisodicMemory(), narration="quiet", objects=ObjectMap("place-1"))
    brain._greeted, brain._summarised = True, True
    for k in range(12):
        brain.observe(_cup_frame(0.25 * k))
    for k in range(40):                                              # its place in view, the cup not there
        brain.observe(_cup_frame(10.0 + 0.25 * k, seen=False))
    assert brain.objects.objects[1].gone and not brain.memory.visible()     # nothing in view: still said
    request = brain.next_request(19.8)
    assert request.text == "The cup I saw here before isn't there any more."
    brain.finish(request, request.text, 0.0, 19.8)
    brain.spoke_until(21.0)
    assert brain.next_request(25.0) is None                          # said once
    assert any("no longer" in e.text for e in brain.episodic.about_labels(["cup"]))
    plain = Brain(episodic=EpisodicMemory(), narration="quiet")      # without a map nothing of the kind happens
    plain._greeted, plain._summarised = True, True
    for k in range(12):
        plain.observe(_cup_frame(0.25 * k))
    for k in range(40):
        plain.observe(_cup_frame(10.0 + 0.25 * k, seen=False))
    assert plain.next_request(19.8) is None


def test_the_map_finds_an_object_by_any_name_the_vocabulary_knows_for_it():
    brain = _with_map(_mapped("couch", 1, 2.0, -1.0, hours_ago=0.5))
    request = _answer(brain, "Where is the sofa?", ["sofa"])
    assert "- the sofa, from my map of this place: last seen 30 minutes ago" in request.user


def test_an_object_the_map_found_gone_is_not_answered_from_a_moment_ago():
    from cognitus_spatial.object_map import ObjectMap
    brain = Brain(episodic=EpisodicMemory(), narration="quiet", objects=ObjectMap("place-1"),
                  vocabulary=["cup", "table"])
    for k in range(12):
        brain.observe(_cup_frame(0.25 * k))
    for k in range(40):
        brain.observe(_cup_frame(10.0 + 0.25 * k, seen=False))
    assert brain.memory.recently_seen() and brain.objects.objects[1].gone       # a moment ago, and found gone
    brain._candidates.clear()
    request = _answer(brain, "Is there a cup?", ["cup"])
    assert request.text == "I saw a cup here before, but it wasn't there when I last looked."


def test_a_change_of_an_object_barely_known_is_remembered_not_said_and_two_alike_sentences_are_both_said():
    from cognitus_spatial.object_map import ObjectMap
    brain = Brain(episodic=EpisodicMemory(), narration="quiet", objects=ObjectMap("place-1"))
    brain._greeted, brain._summarised = True, True
    for k in range(4):                                               # seen four times: in the map, barely known
        brain.observe(_cup_frame(0.5 * k))
    for k in range(40):
        brain.observe(_cup_frame(10.0 + 0.25 * k, seen=False))
    assert brain.objects.objects[1].gone and brain.next_request(19.8) is None
    assert any("no longer" in e.text for e in brain.episodic.about_labels(["cup"]))
    brain._history.append("The mug I saw here before isn't there any more.")
    brain._candidates.append(brain_change("The cup I saw here before isn't there any more.", 20.0))
    request = brain.next_request(20.0)
    assert brain.finish(request, request.text, 0.0, 20.0) is not None     # not dropped as a repeat of the mug's


def brain_change(text, stamp):
    from cognitus_cognition.brain import _Candidate
    return _Candidate(3.0, stamp, [], [], [("change", "place-1", "gone", 9, stamp)], text=text)


def test_a_command_that_takes_no_target_is_not_refused_over_an_object_the_map_found_gone():
    brain = _with_map(_mapped("kettle", 1, 2.0, 2.0, hours_ago=0.5, gone=True))
    brain._greeted = True
    brain.motion_ready = True
    brain.move("look around for the kettle", 1.0)
    brain.finish(brain.next_request(1.0), json.dumps({"command": "look_around", "target": "kettle"}), 0.3, 1.3)
    assert [s.kind for s in brain.plans.popleft().steps] == ["look_around"]


def test_a_request_is_completed_alike_on_the_robot_and_in_the_replay():
    import types
    from cognitus_cognition.brain import Request
    asked = []

    class Client:
        def __init__(self, model):
            self.model = model

        def chat(self, system, user, max_tokens, schema, history, temperature, on_sentence=None):
            asked.append((self.model, user, history, temperature))
            return types.SimpleNamespace(text="A cup.", latency_s=0.4)

    llm, narrator = Client("large"), Client("small")
    fixed = Request("reply", "", [], max_tokens=0, text="Stopping.")
    assert fixed.complete(llm, narrator)[:3] == ("Stopping.", 0.0, "") and asked == []    # fixed words: no model
    answer = Request("answer", "what do you see?", [], 40, history=(("hi", "hello"),), temperature=0.2)
    assert answer.complete(llm, narrator)[:3] == ("A cup.", 0.4, "large")
    assert asked == [("large", "what do you see?", (("hi", "hello"),), 0.2)]
    assert Request("narration", "x", [], 20).complete(llm, narrator)[2] == "small"


def test_the_robot_s_pose_when_an_object_was_measured_is_found_between_the_poses_kept():
    brain = Brain()
    brain.note_pose(10.0, (0.0, 0.0, 3.0))
    brain.note_pose(10.5, (0.1, 0.0, -3.0))                 # turning left across the half-turn
    x, y, yaw = brain.pose_at(10.25)
    assert (x, y) == pytest.approx((0.05, 0.0)) and math.cos(yaw) == pytest.approx(math.cos(3.0 + 0.1416), abs=1e-3)
    assert brain.pose_at(9.0) is None and brain.pose_at(11.0) is None and brain.pose == (0.1, 0.0, -3.0)
