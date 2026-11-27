"""Brain v2: the tools on a real brain and scene, the grounding check, and turns of the agent with a scripted model."""

import functools
import json
import math
import types

import numpy as np
import pytest

from cognitus_cognition import skills
from cognitus_cognition.agent import DECLINED, FAULT, OFFLINE, OFFLINE_LOCAL, Agent, Exchange
from cognitus_cognition.brain import Brain as AnyBrain
from cognitus_cognition.brain import singular
from cognitus_cognition.capabilities import Call, Gate
from cognitus_cognition.episodic import EpisodicMemory
from cognitus_cognition.llm_client import ModelTurn, first_sentence
from cognitus_cognition.verify import distances_in, objects_in, unmeasured_objects, unsupported
from cognitus_spatial import QualityFlag, SceneFrame, SceneObject, SearchResult
from cognitus_spatial.depth_features import DepthFeatures

# The look-up tool these tests pin down is answer-v1's (its arguments name the objects and what is asked about them);
# answer-v2's question path is in test_answering.py.
Brain = functools.partial(AnyBrain, answer_engine="answer-v1")
build = functools.partial(skills.build, answer_engine="answer-v1")


def obj(name, label, bbox, z, x=0.0, track_id=1):
    f = DepthFeatures(d_p10=z - 0.05, d_p50=z, d_p90=z + 0.05, sigma=0.05, rho=0.9,
                      p_3d=np.array([x, 0.0, z]), q=QualityFlag.KNOWN, n_valid=500)
    return SceneObject(label, 0.9, bbox, f, track_id, name, True, math.degrees(math.atan2(x, z)))


def scene(t):
    return SceneFrame(t, 640, 480, [obj("table#1", "table", (100, 240, 500, 470), 1.3, 0.0, 1),
                                    obj("chair#1", "chair", (20, 200, 140, 470), 1.6, -0.6, 2)], [], {})


class FakeRobot(skills.Robot):
    def __init__(self, brain, ready=False):
        self.brain, self.ready, self.searched, self.stopped, self.ended = brain, ready, [], 0, 0

    def dispatch(self, fn):
        return fn(self.brain)

    def search(self, phrases):
        self.searched.append(list(phrases))
        return SearchResult(list(phrases), [], [], 3)

    def motion_ready(self):
        return self.ready

    def active(self):
        return True

    def stop(self):
        self.stopped += 1

    def end_conversation(self):
        self.ended += 1
        return "Bye for now!"

    def sleep(self):
        self.slept = getattr(self, "slept", 0) + 1

    def place(self):
        return {"name": "kitchen", "known": True, "visited_before": True}


def brain_in_scene():
    brain = Brain(episodic=EpisodicMemory())
    for k in range(30):
        brain.observe(scene(k * 0.1))
    return brain


class ScriptedModel:
    """The model's turns in order; a reply's first sentence is streamed as a real client streams it (before the
    calls of the same turn, which a real model can write after words)."""

    model = "scripted"

    def __init__(self, *turns, answers=()):
        self.turns, self.seen = list(turns), []
        self.answers, self.read = list(answers), []          # the answer reader's readings, and what it was given

    def chat(self, system, user, max_tokens=80, schema=None, **kwargs):
        self.read.append(user)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return types.SimpleNamespace(text=json.dumps({"answer": answer}), latency_s=0.0)

    def converse(self, system, messages, tools, max_tokens=90, temperature=None, on_sentence=None):
        self.seen.append(([t["name"] for t in tools], list(messages)))
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        if turn.text and on_sentence is not None:
            sentence = first_sentence(turn.text + " ")
            if sentence:
                on_sentence(sentence)
        return turn


# ------------------------------------------------------------------------------------------------- the grounding check
def test_objects_and_distances_are_read_from_a_sentence():
    assert objects_in("The cup is on the table, on my left side.") == {"cup", "table"}
    assert objects_in("Two chairs and a trash can.") == {"chair", "trash can"}
    assert objects_in("Sorry, I can't fly. Watch out!") == set()          # verbs, not a can, a fly, a watch
    assert distances_in("about 1.4 m away, then two metres, 30 cm") == [1.4, 0.3, 2.0]


def test_a_reply_may_state_only_distances_that_were_measured_and_other_objects_are_noted():
    evidence = ["- couch#1: 2.43 m from me, slightly to my left"]
    assert unsupported("The sofa is about 2.4 m away, two meters at most.", evidence) == []   # rounded as people do
    assert unsupported("It's 4 m to my left.", evidence) == ["states 4 m, which was not measured"]
    assert unsupported("I see a good spot, and no arms on me.", evidence) == []              # never blocked
    assert unmeasured_objects("There's a lamp next to the sofa, not a giraffe.",
                              [*evidence, "is there a giraffe?"]) == ["lamp"]
    leading = "Is the couch 4 metres away?"                       # the person's number is no measurement
    assert unsupported("Yes, it's about 4 metres away.", evidence, leading) == ["states 4 m, which was not measured"]
    assert unsupported("Not 4 metres: it's about 2.4 m away.", evidence, leading) == []   # quoted beside the measured


# ----------------------------------------------------------------------------------------------------------- the tools
def test_a_count_is_decided_in_code_and_an_object_never_seen_is_searched_then_said_in_fixed_words():
    brain = brain_in_scene()
    robot = FakeRobot(brain)
    registry = build(robot)
    robot.said_last = "how many chairs are there?"
    counted = registry.tools["look_up_objects"].run({"objects": ["chairs"], "ask": "count"})
    assert any("I can see one chair right now" in line for line in counted.facts) and counted.refs == ["chair#1"]
    assert robot.searched == []                                    # in view: nothing to search
    robot.said_last = "is there a giraffe?"
    missing = registry.tools["look_up_objects"].run({"objects": ["giraffe"], "ask": "exists"})
    assert robot.searched == [["giraffe"]]
    assert missing.said == "Hmm, I haven't spotted a giraffe yet. I'll keep my eyes open for it."
    assert brain.answers._targets == [] and brain.pending_search() is None   # let go after the answer
    view = registry.tools["describe_view"].run({})
    assert any("table" in line for line in view.facts)


def test_motion_is_offered_only_to_a_robot_that_can_move_and_far_or_unseen_goals_are_asked_first():
    brain = brain_in_scene()
    assert "go_to" not in [t.name for t in build(FakeRobot(brain)).offered()]
    registry = build(FakeRobot(brain, ready=True))
    assert {"turn", "approach", "go_to", "explore"} <= {t.name for t in registry.offered()}
    assert registry.tools["explore"].confirm({}) == "Shall I explore this place on my own?"
    assert registry.tools["go_to"].confirm({"target": "chair"}) is None    # in view, 1.7 m away
    assert brain.motion_target("chair") == (pytest.approx(1.7, abs=0.1), True)   # the one validate drives to
    assert registry.tools["turn"].confirm({"angle_deg": 90}) is None


def test_a_stop_while_the_model_decides_voids_the_turns_motion_and_the_action_waiting_for_a_yes():
    brain = brain_in_scene()
    robot = FakeRobot(brain, ready=True)
    registry = build(robot)
    robot.asked_at_stop = brain.stops                     # the person asked to turn ...
    brain.stop_motion()                                   # ... and said "stop" while the model decided
    assert registry.tools["turn"].run({"angle_deg": 90}).said == "I'm holding still." and not brain.plans
    robot.asked_at_stop = brain.stops                     # a request after the stop moves the robot again
    registry.tools["turn"].run({"angle_deg": 90})
    assert len(brain.plans) == 1
    robot.said_last = "go back a bit"                     # a distance the person did not name is not taken
    registry.tools["back_off"].run({"distance_m": 1.0})
    assert brain.plans[-1].steps[0].value == 0.3
    agent = Agent(ScriptedModel(), registry)
    agent.pending = Call("explore", {}, "c1")
    agent.drop_pending()                                  # a stop: a yes afterwards runs nothing
    assert agent.pending is None


def test_with_the_camera_silent_the_tools_say_so_instead_of_the_last_frames_view():
    brain = brain_in_scene()
    robot = FakeRobot(brain)
    registry = build(robot)
    brain.camera_silent(1.0)
    robot.said_last = "is there a chair?"
    asked = registry.tools["look_up_objects"].run({"objects": ["chair"], "ask": "exists"})
    assert asked.said.startswith("No new view has reached me") and not asked.refs
    assert registry.tools["describe_view"].run({}).said == asked.said
    brain.camera_back()
    assert "I can see one chair right now" in " ".join(
        registry.tools["look_up_objects"].run({"objects": ["chair"], "ask": "exists"}).facts)


def test_a_spoken_word_is_singular_as_the_vocabulary_holds_it():
    assert [singular(w) for w in ("Chairs", "the boxes", "glasses", "a cup", "batteries")] == \
        ["chair", "box", "glasses", "cup", "battery"]


# ------------------------------------------------------------------------------------------------------------- a turn
def test_a_question_is_looked_up_then_phrased_and_said_early_only_from_a_step_without_tools():
    brain = brain_in_scene()
    robot = FakeRobot(brain)
    turns = (ModelTurn(calls=[Call("look_up_objects", {"objects": ["table"], "ask": "where"}, "c1")]),
             ModelTurn(text="The table is about 1.3 m in front of me. The chair is next to it."))
    heard, model = [], ScriptedModel(*turns)
    reply = Agent(model, build(robot)).respond(
        "where is the table?", "WHAT I SEE NOW: table#1, chair#1", heard.append)
    assert heard == [] and reply.first == "" and reply.text.startswith("The table")    # tools offered: said whole
    tools, messages = model.seen[1]
    assert messages[-1]["role"] == "tool" and messages[-1]["results"][0][1]["status"] == "ok"
    assert "end_conversation" in tools and "go_to" not in tools
    agent = Agent(ScriptedModel(*turns), build(robot), max_steps=2)            # its last step offers none
    robot.said_last = "thanks, where is the table?"
    reply = agent.respond("thanks, where is the table?", "WHAT I SEE NOW: table#1, chair#1", heard.append)
    assert heard == ["The table is about 1.3 m in front of me."]
    assert reply.text == "The table is about 1.3 m in front of me. The chair is next to it."
    assert reply.first == heard[0] and reply.kind == "answer" and "table#1" in reply.refs


def test_words_decided_in_code_are_said_without_a_second_model_call():
    robot = FakeRobot(brain_in_scene())
    model = ScriptedModel(ModelTurn(calls=[Call("end_conversation", {}, "c1")]))
    agent = Agent(model, build(robot))
    agent.history.append(Exchange("hello", "hi there"))
    reply = agent.respond("thanks, that's all", "")
    assert reply.text == "Bye for now!" and robot.ended == 1 and len(model.seen) == 1
    assert [turn[:2] for turn in agent.history] == [("thanks, that's all", "Bye for now!")]   # started again


def test_a_physical_action_waits_for_the_answer_read_before_anything_else():
    brain = brain_in_scene()
    robot = FakeRobot(brain, ready=True)
    model = ScriptedModel(ModelTurn(text="Sure, I'll explore now.", calls=[Call("explore", {}, "c1")]),
                          ModelTurn(calls=[Call("explore", {}, "c2")]),
                          ModelTurn(calls=[Call("explore", {}, "c3")]),
                          ModelTurn(text="The kitchen is not a place I know yet."),
                          answers=["yes", "no", "other"])
    agent = Agent(model, build(robot))
    heard = []
    asked = agent.respond("go and explore", "", heard.append)
    assert asked.kind == "confirm" and asked.text == "Shall I explore this place on my own?" and not brain.plans
    assert heard == [] and asked.first == ""          # the promise written before the call was never said
    assert "confirm" not in model.seen[0][0]           # no tool to say yes with: the answer is read, not chosen
    done = agent.respond("yes, of course", "")
    assert model.read == ['The robot asked: "Shall I explore this place on my own?"\nThe person replied: "yes, of course"']
    assert len(model.seen) == 1                        # a yes runs the held action without the conversation's model
    assert len(brain.plans) == 1 and brain.plans[0].command.kind == "explore" and done.text == brain.plans[0].said
    agent.respond("explore again", "")
    assert agent.respond("not now", "").text == DECLINED and len(brain.plans) == 1
    agent.respond("explore", "")
    other = agent.respond("what about the kitchen?", "")
    assert other.text == "The kitchen is not a place I know yet." and agent.pending is None and len(brain.plans) == 1


def test_an_answer_that_cannot_be_read_offline_leaves_the_question_waiting():
    brain = brain_in_scene()
    model = ScriptedModel(ModelTurn(calls=[Call("explore", {}, "c1")]), answers=[ConnectionError("no network"), "yes"])
    agent = Agent(model, build(FakeRobot(brain, ready=True)))
    agent.respond("explore", "")
    assert agent.respond("yes", "").kind == "offline" and agent.pending is not None
    assert agent.respond("yes", "").text == brain.plans[0].said


def test_an_unreachable_model_is_said_aloud_and_a_refused_call_is_explained():
    robot = FakeRobot(brain_in_scene())
    offline = Agent(ScriptedModel(ConnectionError("no network")), build(robot))
    reply = offline.respond("where is the table?", "")
    assert reply.text == OFFLINE and reply.kind == "offline" and not offline.history
    model = ScriptedModel(ModelTurn(calls=[Call("fly", {"to": "kitchen"}, "c1")]),
                          ModelTurn(text="Sorry, I can't fly."))
    agent = Agent(model, build(robot))
    reply = agent.respond("fly to the kitchen", "")
    assert reply.text == "Sorry, I can't fly."
    refused = model.seen[1][1][-1]["results"][0][1]
    assert refused == {"status": "refused", "reason": "there is no tool called fly"}
    local = Agent(ScriptedModel(ConnectionError("ollama down")), build(robot), offline=OFFLINE_LOCAL)
    assert local.respond("where is the table?", "").text == OFFLINE_LOCAL    # local mode: no cloud blamed


def test_a_fault_in_the_turns_code_is_said_as_one_and_a_check_that_fails_fails_only_its_call():
    robot = FakeRobot(brain_in_scene())
    registry = build(robot)

    class Busy(Gate):
        def check(self, call, registry, confirmed=False):
            raise TimeoutError("the brain did not answer within 10 s")

    model = ScriptedModel(ModelTurn(calls=[Call("describe_view", {}, "c1")]), ModelTurn(text="I couldn't look."))
    reply = Agent(model, registry, gate=Busy()).respond("what do you see?", "")
    assert reply.text == "I couldn't look." and model.seen[1][1][-1]["results"][0][1]["status"] == "failed"
    broken = Agent(ScriptedModel(ModelTurn(text="Hello.")), registry)
    broken.registry = None                                           # a bug in the turn's own code
    reply = broken.respond("hello", "")
    assert reply.text == FAULT and reply.kind == "failed" and not broken.history


def test_an_unmeasured_distance_makes_the_model_answer_again_and_objects_are_only_noted():
    records = []
    model = ScriptedModel(ModelTurn(text="Why did the chicken cross the road? To get a good view of the lamp!"),
                          ModelTurn(text="The table is 5 m away."), ModelTurn(text="The table is in front of me."))
    agent = Agent(model, build(FakeRobot(brain_in_scene())),
                  tracer=type("T", (), {"forgets": 0, "write": lambda self, r, since=None: records.append(r)})())
    joke = agent.respond("tell me a joke", "WHAT I SEE NOW: table#1 1.3 m, chair#1")
    assert joke.text.startswith("Why did the chicken cross the road?")
    assert {"kind": "note"}.items() <= records[0]["steps"][-1].items()       # the lamp is noted, not blocked
    near = agent.respond("how far is the table?", "WHAT I SEE NOW: table#1 1.3 m, chair#1")
    assert near.text == "The table is in front of me."
    model.turns += [ModelTurn(text="The table is 5 m away. It has a chair by it."),        # its answer falls:
                    ModelTurn(text="The table is 1.3 m away. It has a chair by it. It is 9 m long.")]   # once more
    again = agent.respond("how far is the table?", "WHAT I SEE NOW: table#1 1.3 m, chair#1")
    assert again.text == "The table is 1.3 m away. It has a chair by it."   # a later unmeasured one only dropped


def test_the_memory_s_numbers_are_taken_off_object_names_in_tool_calls():
    brain = brain_in_scene()
    brain.pose = (0.0, 0.0, 0.0)                         # the robot knows where it is in the map
    robot = FakeRobot(brain, ready=True)
    registry = build(robot)
    robot.said_last = "where is the chair?"
    found = registry.tools["look_up_objects"].run({"objects": ["chair#1"], "ask": "where"})
    assert found.refs == ["chair#1"] and robot.searched == []
    said = registry.tools["approach"].run({"target": "chair#1"})
    assert len(brain.plans) == 1 and brain.plans[0].command.target == "chair" and "#" not in said.said


def test_a_turn_still_running_when_the_conversation_is_reset_writes_nothing_back():
    brain = brain_in_scene()
    robot = FakeRobot(brain, ready=True)
    agent = Agent(ScriptedModel(), build(robot))

    class ResetMeanwhile(ScriptedModel):
        def converse(self, *args, **kwargs):
            agent.reset()                                          # Sleep or forget while the model decides
            return super().converse(*args, **kwargs)

    agent.client = ResetMeanwhile(ModelTurn(text="I see a table."))
    assert agent.respond("what do you see?", "WHAT I SEE NOW: table#1").text == "I see a table."
    agent.client = ResetMeanwhile(ModelTurn(calls=[Call("explore", {}, "c1")]))
    assert agent.respond("go and explore", "").kind == "confirm"
    assert not agent.history and agent.pending is None            # neither the reply nor the held call stays


def test_asked_to_sleep_the_robot_says_so_in_fixed_words_and_sleeps():
    robot = FakeRobot(brain_in_scene())
    model = ScriptedModel(ModelTurn(calls=[Call("go_to_sleep", {}, "c1")]))
    reply = Agent(model, build(robot)).respond("you can go to sleep now", "")
    assert reply.text.startswith("Going to sleep.") and robot.slept == 1 and len(model.seen) == 1
    assert "Hey Kogi" not in reply.text                     # its own echo must not wake it again


def test_a_held_action_stays_in_the_history_as_the_call_that_was_held():
    brain = brain_in_scene()
    model = ScriptedModel(ModelTurn(calls=[Call("explore", {}, "c1")]), ModelTurn(text="Okay."), answers=["no"])
    agent = Agent(model, build(FakeRobot(brain, ready=True)))
    agent.respond("explore this place", "")
    agent.respond("not now", "")
    agent.respond("how are you?", "")
    messages = model.seen[-1][1]                      # what the model sees on the third turn
    roles = [m["role"] for m in messages]
    assert roles == ["user", "model", "tool", "model", "user", "model", "user"]
    assert messages[1]["calls"][0].name == "explore"
    assert messages[2]["results"][0][1] == {"status": "waiting for the person's yes",
                                            "ask": "Shall I explore this place on my own?"}
    assert messages[3]["text"] == "Shall I explore this place on my own?"


def test_a_past_turn_keeps_its_calls_and_what_they_did_but_not_the_facts_of_then():
    brain = brain_in_scene()
    model = ScriptedModel(ModelTurn(calls=[Call("turn", {"angle_deg": 90}, "c1")]),
                          ModelTurn(calls=[Call("look_up_objects", {"objects": ["chair"], "ask": "where"}, "c2")]),
                          ModelTurn(text="It is to my left."), ModelTurn(text="Fine, thanks."))
    agent = Agent(model, build(FakeRobot(brain, ready=True)))
    assert agent.respond("turn left 90 degrees", "").text == "Turning left."
    agent.respond("where is the chair?", "")
    agent.respond("how are you?", "")
    messages = model.seen[-1][1]                      # what the model sees on the third turn
    roles = [m["role"] for m in messages]
    assert roles == ["user", "model", "tool", "model", "user", "model", "tool", "model", "user"]
    assert messages[1]["calls"][0].name == "turn"
    assert messages[2]["results"][0][1] == {"status": "ok", "say_exactly": "Turning left."}
    assert messages[3]["text"] == "Turning left."     # the words came with the call that did it
    assert messages[5]["calls"][0].name == "look_up_objects"
    assert messages[6]["results"][0][1] == {"status": "ok"}    # the chair's place of then is not kept
