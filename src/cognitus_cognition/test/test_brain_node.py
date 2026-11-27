"""The brain node: the language model loads after perception, a reply is spoken from its first sentence, a live
camera that stops delivering is noticed, and a robot activated with its wheels on looks through its own camera and
says why a command failed, and its memories follow the place it is in, with ROS replaced by small stand-ins."""

import importlib
import json
import sys
import time
import types

import pytest

from cognitus_spatial import SceneFrame


class Message:
    def __init__(self, data=None, **fields):
        self.data = data
        self.__dict__.update(fields)


class Publisher:
    def __init__(self):
        self.sent = []

    def publish(self, msg):
        self.sent.append(msg)


class Node:
    overrides: dict = {}

    def __init__(self, name):
        self.params, self.subs, self.pubs = {}, {}, {}
        self.clock_s = 100.0
        self.called = {}                    # service name -> requests (only the input selection answers)
        self.publishers = {}                # topic -> how many publish it (1 when not set)

    def declare_parameter(self, name, default):
        self.params[name] = self.overrides.get(name, default)

    def get_parameter(self, name):
        return types.SimpleNamespace(value=self.params[name])

    def create_publisher(self, kind, topic, qos):
        return self.pubs.setdefault(topic, Publisher())

    def create_subscription(self, kind, topic, callback, qos, raw=False):
        self.subs.setdefault(topic, []).append(callback)
        return topic, callback

    def destroy_subscription(self, sub):
        self.subs[sub[0]].remove(sub[1])

    def create_client(self, kind, name):
        calls = self.called.setdefault(name, [])
        return types.SimpleNamespace(service_is_ready=lambda: name == "/cognitus/input/select",
                                     call_async=calls.append)

    def create_timer(self, period, callback):
        return None

    def count_publishers(self, topic):
        return self.publishers.get(topic, 1)

    def create_guard_condition(self, callback):
        return types.SimpleNamespace(trigger=callback)          # this executor runs it at once

    def get_clock(self):
        return types.SimpleNamespace(now=lambda: types.SimpleNamespace(nanoseconds=int(self.clock_s * 1e9)))

    def get_logger(self):
        log = lambda text: None  # noqa: E731
        return types.SimpleNamespace(info=log, warning=log, error=log, debug=log)

    def send(self, topic, msg):
        for callback in list(self.subs.get(topic, [])):
            callback(msg)


class Client:
    """The Ollama client, recording what the node asks of it."""

    calls: list = []

    def __init__(self, base_url, model, num_thread=0, context=0):
        self.model, self.base_url = model, base_url

    def ready(self):
        return True

    def unload(self):
        self.calls.append("unload")

    def warm_up(self, system):
        self.calls.append(("warm_up", system[:20]))

    def placement(self):
        return None


@pytest.fixture
def brain_node(monkeypatch, tmp_path):
    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)

    kind = lambda name: type(name, (Message,), {})  # noqa: E731
    module("rclpy", ok=lambda: True, init=lambda **k: None, spin=lambda node: None, try_shutdown=lambda: None)
    module("rclpy.node", Node=Node)
    module("rclpy.qos", DurabilityPolicy=types.SimpleNamespace(TRANSIENT_LOCAL=1),
           ReliabilityPolicy=types.SimpleNamespace(RELIABLE=1), QoSProfile=lambda **k: k)
    for name in ("std_msgs", "sensor_msgs", "cognitus_msgs", "cognitus_perception"):
        module(name)
    module("std_msgs.msg", Bool=kind("Bool"), Empty=kind("Empty"), String=kind("String"), UInt32=kind("UInt32"))
    module("sensor_msgs.msg", CameraInfo=kind("CameraInfo"))
    module("cognitus_msgs.msg", SceneGraph=kind("SceneGraph"), SceneReset=kind("SceneReset"),
           SpeechAudio=kind("SpeechAudio"), Utterance=kind("Utterance"), Place=type("Place", (Message,), {"NONE": 0, "RECOGNISING": 1, "KNOWN": 2,
                                                                       "NEW": 3, "MOVED": 4}))
    module("cognitus_msgs.srv", FindObjects=kind("FindObjects"),
           SelectInput=types.SimpleNamespace(Request=lambda source: source))
    module("cognitus_perception.conversions", stamp_to_sec=lambda stamp: float(stamp), sec_to_stamp=lambda t: t,
           msg_to_frame=lambda msg: msg.frame, msg_to_object=lambda msg: msg)
    module("rtabmap_msgs")
    module("rtabmap_msgs.msg", MapGraph=kind("MapGraph"))
    monkeypatch.delitem(sys.modules, "cognitus_cognition.brain_node", raising=False)
    node_module = importlib.import_module("cognitus_cognition.brain_node")
    monkeypatch.setattr(node_module, "OllamaClient", Client)
    Client.calls = []
    Node.overrides = {"episodic_db": str(tmp_path / "episodes.sqlite"), "profile_dir": str(tmp_path / "profiles"),
                      "object_db": str(tmp_path / "objects.sqlite"), "settings_dir": str(tmp_path / "settings"),
                      "perception_wait_s": 5.0, "llm_mode_default": "local",   # the stand-in Ollama answers
                      "robot_profile": "limo_pro"}
    node = node_module.BrainNode()
    yield node, node_module
    node.store.close()
    node.object_store.close()
    sys.modules.pop("cognitus_cognition.brain_node", None)


def test_the_robot_s_outline_reaches_its_motion_commands(brain_node):
    node, _ = brain_node
    from cognitus_motion.robot import load_profile
    assert node.brain.motion_limits.front == load_profile("limo_pro").footprint.front > 0.0


def awake(node):
    """As after a person pressed Activate (without the introduction it starts)."""
    node._asleep = False
    node._set_active(True)


def wait_for(condition, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end and not condition():
        time.sleep(0.02)
    return condition()


def test_the_language_model_loads_only_after_perception_announced_its_input(brain_node):
    node, _ = brain_node
    assert wait_for(lambda: "unload" in Client.calls)
    time.sleep(0.2)
    assert not node._ready and not any(isinstance(c, tuple) for c in Client.calls)   # perception first
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))
    assert wait_for(lambda: node._ready)
    assert Client.calls[-1] == ("warm_up", "You are COGNITUS, Ko")      # the answer prompt, cached from the start


def test_a_reply_is_spoken_from_its_first_sentence_then_the_rest(brain_node):
    node, node_module = brain_node
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))
    request = node_module.Request("answer", "facts", [], max_tokens=70, question="Where is the chair?")
    node.brain._question = request.question
    node._publish_first(request, "Yes, the chair is on my left.")
    node._publish(request, "Yes, the chair is on my left. It is 1.6 m from me.", 0.9)
    said = [m.text for m in node.pubs["/cognitus/utterance"].sent]
    assert said == ["Yes, the chair is on my left.", "It is 1.6 m from me."]


def test_a_live_camera_that_stops_delivering_is_noticed(brain_node):
    node, _ = brain_node
    awake(node)
    node.send("/cognitus/input/active", Message(json.dumps({"input": "camera"})))
    node._tick()
    assert node.brain._silent_since is None                 # it never delivered yet: not "stopped"
    node.send("/cognitus/scene_graph", Message(header=types.SimpleNamespace(stamp=100.0),
                                               frame=SceneFrame(100.0, 640, 480, [], [], {})))
    node._frame_at -= 5.0
    node._tick()
    assert node.brain._silent_since is not None
    node.send("/cognitus/scene_graph", Message(header=types.SimpleNamespace(stamp=101.0),
                                               frame=SceneFrame(101.0, 640, 480, [], [], {})))
    assert node.brain._silent_since is None
    for _ in range(3):                                      # the base turns: frames arrive, none is measured
        node._frame_at -= 2.0
        node.send("/cognitus/perception/ready", b"")
        node._tick()
    assert node.brain._silent_since is None                 # no scene graph for 6 s, yet the camera delivers


def test_asking_the_language_model_what_a_question_is_about_preloads_the_name_encoder(brain_node):
    node, node_module = brain_node
    awake(node)
    node._ready = True
    asked = [node_module.Request("chat", "", [], max_tokens=20, text="Hello."),
             node_module.Request("parse", "Question: is there a kettle?", [], max_tokens=40, question="kettle?")]
    node.brain.pending_search = lambda: None
    for request in asked:
        node.brain.next_request = lambda now, r=request: r
        node._tick()
        assert wait_for(lambda: not node._results.empty())
        while not node._results.empty():                                # the reply itself is not under test
            node._results.get()
        node._thinking = False
    assert len(node.pubs["/cognitus/names/preload"].sent) == 1          # only for the parse: a search may follow


def test_watched_names_are_matched_to_the_detector_labels_once_and_kept_across_worlds(brain_node, monkeypatch):
    node, node_module = brain_node
    awake(node)
    from cognitus_cognition.onboarding import Profile
    asked = []

    class Future:
        def __init__(self, response):
            self.response = response

        def add_done_callback(self, callback):
            callback(self)

        def result(self):
            return self.response

    def call_async(request):
        asked.append(list(request.queries))
        return Future(types.SimpleNamespace(found=[], similar=[], frames_searched=3, elapsed_s=0.1,
                                            matched=[types.SimpleNamespace(query="tv", labels=["television"]),
                                                     types.SimpleNamespace(query="kettle", labels=[])]))

    monkeypatch.setattr(node_module.FindObjects, "Request", Message, raising=False)
    node.find_client = types.SimpleNamespace(service_is_ready=lambda: True, call_async=call_async)
    node.brain.use_profile(Profile("home", objects=["tv", "kettle"], complete=True))
    node._ready = True
    node._tick()                                        # asks perception what the watched names mean
    node._tick()                                        # and takes the answer
    assert asked == [["tv", "kettle"]] and node.brain.names == {"tv": "television", "kettle": ""}
    assert node.brain._label_for("tv") == "television" and node.brain._label_for("kettle") == "kettle"
    node.send("/cognitus/scene/reset", Message(stamp=200.0, input="dataset", scene="kitchen_0010", reason="scene"))
    node._tick()
    assert node.brain.names["tv"] == "television" and asked == [["tv", "kettle"]]   # a new world: not asked again


def test_a_perception_started_again_in_a_recorded_scene_starts_the_scene_memory_but_files_it_under_the_scene(brain_node):
    node, _ = brain_node
    node.send("/cognitus/scene/reset", Message(stamp=200.0, input="dataset", scene="kitchen_0010", reason="scene"))
    node.brain.episodic.record(201.0, "seen", "I saw a kettle.", label="kettle")
    node.brain.episodic.flush()
    world = node._world
    node.send("/cognitus/scene/reset", Message(stamp=250.0, input="dataset", scene="", reason="perception restarted"))
    assert node._world == world + 1                                     # its tracks start again: so does the memory
    assert node._memory_site == "scene:kitchen_0010"                    # the same scene: its memories stay filed there
    assert "kettle" in node.store.labels("scene:kitchen_0010")
    node.send("/cognitus/scene/reset", Message(stamp=300.0, input="camera", scene="", reason="input camera"))
    assert node._memory_site == "home"


def test_before_activate_the_robot_is_asleep_quiet_and_not_active_whatever_the_input(brain_node):
    node, _ = brain_node
    assert node._asleep and node.pubs["/cognitus/robot/active"].sent[-1].data is False
    node.send("/cognitus/input/active", Message(json.dumps({"input": "camera"})))     # the camera chosen as input
    node.send("/cognitus/scene_graph", Message(header=types.SimpleNamespace(stamp=100.0),
                                               frame=SceneFrame(100.0, 640, 480, [], [], {})))
    node._frame_at -= 5.0                                                            # and then silent
    for _ in range(5):
        node._tick()
    time.sleep(0.2)
    assert not node.pubs["/cognitus/utterance"].sent and not node.brain._replies    # nothing said, nothing queued


def test_activated_with_the_wheels_on_the_robot_looks_through_its_camera_and_says_why_a_command_failed(brain_node):
    node, _ = brain_node
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))     # a recording was chosen
    node.send("/cognitus/motion/governor", Message(json.dumps({"enabled": True, "active": False})))
    node.send("/cognitus/console/activate", Message())
    assert node.called["/cognitus/input/select"] == ["camera"]
    node.send("/cognitus/input/active", Message(json.dumps({"input": "camera"})))
    assert not node._ask_on_camera                           # onboarded for the camera already: not asked twice
    node.send("/cognitus/motion/state", Message(json.dumps({"state": "failed", "reason": "I couldn't get there.",
                                                            "command": "go_to", "target": "table#1"})))
    node.send("/cognitus/motion/state", Message(json.dumps({"state": "failed", "reason": "stopped",
                                                            "command": "turn", "target": ""})))
    assert list(node.brain._replies)[-1] == "I couldn't get there."      # said as it is; a stop needs no word


def test_memories_are_filed_under_the_place_and_those_of_a_place_found_to_be_it_move_there(brain_node):
    node, _ = brain_node
    place = lambda state, id, aliases=(): Message(state=state, id=id, name="", explored=False,   # noqa: E731
                                                  aliases=list(aliases))
    assert node._memory_site == "home"                                  # no place manager: the configured site
    node.send("/cognitus/place", place(3, "place-4"))                   # a new place
    assert node._memory_site == node.brain.episodic.site == "place-4"
    node.brain.episodic.record(1.0, "seen", "I saw a mug on the table.", label="mug")
    node.brain.episodic.flush()
    node.send("/cognitus/place", place(4, ""))                          # carried: memories stay where they were
    assert node._memory_site == "place-4"
    node.send("/cognitus/place", place(2, "place-1", aliases=["place-4"]))   # it was place-1 all along
    assert node._memory_site == "place-1"
    assert "mug" in node.store.labels("place-1") and not node.store.labels("place-4")


def test_a_place_it_knows_recognised_while_awake_is_said_with_its_name(brain_node):
    node, _ = brain_node
    place = lambda state, id="place-1", name="": Message(state=state, id=id, name=name, explored=True,   # noqa: E731
                                                       aliases=[])
    node.send("/cognitus/place", place(1, ""))                          # finding out where it is, asleep
    node.send("/cognitus/place", place(2))
    assert not node.brain._replies                                       # asleep: nothing said
    node.send("/cognitus/console/activate", Message())
    node.send("/cognitus/place", place(4, ""))                          # carried, set down, finding out again
    node.send("/cognitus/place", place(1, ""))
    node.send("/cognitus/place", place(2))
    assert list(node.brain._replies)[-1] == "I know this place; I've been here before."
    node.send("/cognitus/place", place(3, "place-5"))                   # taken for a new place ...
    node.send("/cognitus/place", place(2, "place-2", name="the kitchen"))     # ... it was the kitchen
    assert list(node.brain._replies)[-1] == "I know this place: the kitchen."
    replies = len(node.brain._replies)
    node.send("/cognitus/place", place(2, "place-2", name="the kitchen"))     # still there: nothing more
    assert len(node.brain._replies) == replies



class Gemini:
    """The Gemini client, as the node uses it (the key it was given kept to check it goes nowhere else)."""

    def __init__(self, api_key):
        self.model, self.key, self.last_error = "gemini-2.5-flash-lite", api_key, ""

    def ready(self):
        return True

    def warm_up(self, system):
        return None


def cup(oid, y):
    """A cup kept in an object map, at y in the map."""
    import numpy as np
    from cognitus_spatial.object_map import MapObject
    return MapObject(oid, "cup", {"cup": 3.0}, np.array([1.0, y, 0.3]), 0.001, 0.001, 0.05, 1.0, 2.0)


def llm_state(node):
    return json.loads(node.pubs["/cognitus/llm/state"].sent[-1].data)


def test_the_cloud_mode_needs_its_key_never_loads_ollama_never_publishes_the_key_and_switches_back(brain_node,
                                                                                                   monkeypatch):
    from cognitus_cognition import llm_settings
    node, node_module = brain_node
    monkeypatch.setattr(node_module, "GeminiClient", Gemini)
    node.send("/cognitus/input/active", Message(json.dumps({"input": "camera"})))
    assert wait_for(lambda: node._ready and node.llm.model == "qwen3:1.7b")
    Client.calls.clear()
    node.send("/cognitus/settings/llm", Message(json.dumps({"mode": "cloud"})))     # no key kept yet
    assert wait_for(lambda: bool(llm_state(node)["error"])) and not node._ready
    llm_settings.write(node.settings_dir, "cloud", "AQ.test-key-0123456789abcdef")
    node.send("/cognitus/settings/llm", Message(json.dumps({"mode": "cloud"})))     # the key is there now
    assert wait_for(lambda: node._ready and node.llm.model == "gemini-2.5-flash-lite")
    assert node.narrator is node.llm and node.llm.key == "AQ.test-key-0123456789abcdef"
    assert not any(isinstance(c, tuple) for c in Client.calls)                      # Ollama's model never loaded
    assert llm_state(node) == {"mode": "cloud", "model": "gemini-2.5-flash-lite", "ready": True, "error": None}
    assert not any("AQ." in m.data for m in node.pubs["/cognitus/llm/state"].sent)
    node.send("/cognitus/settings/llm", Message(json.dumps({"mode": "local"})))
    assert wait_for(lambda: node._ready and node.llm.model == "qwen3:1.7b")


def test_the_object_map_follows_the_place_and_the_input_merges_places_and_forgets_with_them(brain_node):
    from cognitus_spatial.object_map import ObjectMap
    node, _ = brain_node
    place = lambda state, id, aliases=(): Message(state=state, id=id, name="", explored=False,   # noqa: E731
                                                  aliases=list(aliases))
    known = ObjectMap("place-1")                                     # a place with two objects kept from before
    known.objects, known.next_id, known.dirty = {1: cup(1, 1.0), 2: cup(2, 2.0)}, 3, {1, 2}
    node.object_store.save(known)
    node.send("/cognitus/input/active", Message(json.dumps({"input": "camera"})))
    node.send("/cognitus/place", place(3, "place-4"))                # a new place
    assert node.objects.place == "place-4" and node.brain.objects is node.objects
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))
    assert node.brain.objects is None                                # a recorded scene is not in the robot's map
    node.send("/cognitus/input/active", Message(json.dumps({"input": "camera"})))
    node.objects.objects[1] = cup(1, 5.0)                            # seen in place-4, tracked as track 7
    node.objects.next_id, node.objects.links, node.objects.dirty = 2, {7: 1}, {1}
    node.send("/cognitus/place", place(2, "place-1", aliases=["place-4"]))    # place-4 was place-1 all along
    assert node.objects.place == "place-1" and set(node.objects.objects) == {1, 2, 3}
    assert node.objects.links == {7: 3}                              # the track follows its renumbered record
    assert node.pubs["/cognitus/memory/forgotten"].sent[-1].data == 0
    node.send("/cognitus/place/forgotten", Message())
    assert node.objects is None and node.brain.objects is None and node.object_store.places() == []
    assert node.pubs["/cognitus/memory/forgotten"].sent[-1].data == 1


class Talker(Client):
    """A model that converses with tools: the scripted turns in order."""

    turns: list = []

    def converse(self, system, messages, tools, max_tokens=90, temperature=None, on_sentence=None):
        turn = Talker.turns.pop(0)
        if turn.text and on_sentence is not None:
            on_sentence(turn.text.split(". ")[0].rstrip(".") + ".")
        return turn


def test_brain_v2_answers_a_turn_through_its_tools_and_stop_is_a_reflex(brain_node):
    from cognitus_cognition.capabilities import Call
    from cognitus_cognition.llm_client import ModelTurn
    node, node_module = brain_node
    node._v2 = True
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))
    assert wait_for(lambda: node._ready and node.agent is not None)
    node.agent.client = Talker("http://localhost:11434", "talker")    # the node made its client before this test
    awake(node)
    Talker.turns = [ModelTurn(calls=[Call("describe_view", {}, "c1")]),
                    ModelTurn(text="I don't see anything yet. Show me around?")]
    node.send("/cognitus/heard", Message("Hey Kogi, what do you see?"))
    assert list(node._turns) == ["what do you see?"]
    node._tick()
    assert wait_for(lambda: not node._results.empty())      # the reply (tools were offered: nothing said early)
    node._speaking = False
    node._tick()
    said = [m.text for m in node.pubs["/cognitus/utterance"].sent]
    assert said == ["I don't see anything yet.", "Show me around?"]
    assert node.pubs["/cognitus/asked"].sent[-1].data == "what do you see?"
    node.send("/cognitus/heard", Message("stop right there"))      # the conversation is open: no wake phrase
    assert node.pubs["/cognitus/motion/stop"].sent[-1].data is True and list(node._turns) == ["stop right there"]
    node.send("/cognitus/heard", Message("Hey Kogi"))
    node._turns.clear()
    assert node.brain._replies and node.brain._replies[-1] in node_module.WAKE_REPLIES


def test_a_tap_on_ask_opens_the_conversation_as_the_wake_phrase_does_but_not_asleep_nor_during_onboarding(brain_node):
    node, node_module = brain_node
    node._v2 = True
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))
    assert wait_for(lambda: node._ready and node.agent is not None) and node._asleep
    node.send("/cognitus/console/ask", Message())                    # asleep: the screen shows Activate
    assert node._asleep and not node.brain._replies
    awake(node)
    node.onboarding.phase = "onboarding"                             # its card takes the answer
    node.send("/cognitus/console/ask", Message())
    assert not node.brain._replies
    node.onboarding.phase = "done"
    node.send("/cognitus/console/ask", Message())
    assert list(node.brain._replies)[-1] in node_module.WAKE_REPLIES and node.conversation.is_open(node._now())


def test_a_person_who_cuts_the_robot_short_hears_no_more_of_that_reply(brain_node):
    from cognitus_cognition.agent import Reply
    node, _ = brain_node
    node._v2 = True
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))
    assert wait_for(lambda: node._ready and node.agent is not None)
    awake(node)
    reply = Reply("I don't see anything yet. Show me around?")
    node._say_first("what do you see?", "I don't see anything yet.")
    node.send("/cognitus/speech/stop", Message())                  # "Hey Kogi" or "stop" over the first sentence
    node._finish_turn("what do you see?", reply)
    assert [m.text for m in node.pubs["/cognitus/utterance"].sent] == ["I don't see anything yet."]
    node._turns.append("what is on the table?")                    # the next turn is said in full again
    node._start_turn()
    assert not node._cut_turn


def test_a_cut_reply_is_remembered_as_far_as_it_sounded_and_its_unheard_question_waits_for_no_yes(brain_node):
    from cognitus_cognition.agent import Reply
    from cognitus_cognition.capabilities import Call
    from cognitus_cognition.agent import Exchange
    node, _ = brain_node
    node._v2 = True
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))
    assert wait_for(lambda: node._ready and node.agent is not None)
    awake(node)
    asked = "I see a cup. Shall I go to it?"
    node.agent.history.append(Exchange("what do you see?", asked))   # as the agent wrote it
    node.agent.pending = Call("go_to", {"target": "cup"}, "c1")
    node._finish_turn("what do you see?", Reply(asked, kind="confirm"))
    node.send("/cognitus/speech_audio", Message(text="I see a cup.", kind="answer"))   # the first sentence sounds
    node.send("/cognitus/speech/stop", Message())                  # cut before the question
    assert node.agent.history[-1][:2] == ("what do you see?", "I see a cup.") and node.agent.pending is None
    assert node.brain._history[-1] == "I see a cup."             # the question was never said, nor remembered
    node.send("/cognitus/speech/stop", Message())                  # a second cut-in changes nothing more
    assert [turn[:2] for turn in node.agent.history] == [("what do you see?", "I see a cup.")]


def test_a_cut_in_over_a_fault_sentence_leaves_the_turn_before_it_as_it_was(brain_node):
    from cognitus_cognition.agent import Exchange, Reply
    node, _ = brain_node
    node._v2 = True
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))
    assert wait_for(lambda: node._ready and node.agent is not None)
    awake(node)
    node.agent.history.append(Exchange("what do you see?", "I see a cup."))   # the turn before
    node._finish_turn("and the table?", Reply("Sorry, something went wrong.", kind="failed"))   # never written
    node.send("/cognitus/speech/stop", Message())                  # cut over the fault's sentence
    assert [turn[:2] for turn in node.agent.history] == [("what do you see?", "I see a cup.")]


def test_a_reply_not_said_while_onboarding_asks_is_not_remembered_nor_its_question_waited_on(brain_node):
    from cognitus_cognition.agent import Exchange, Reply
    from cognitus_cognition.capabilities import Call
    node, _ = brain_node
    node._v2 = True
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))
    assert wait_for(lambda: node._ready and node.agent is not None)
    awake(node)
    asked = "Shall I go to the cup?"
    node.agent.history.append(Exchange("go to the cup", asked))
    node.agent.pending = Call("go_to", {"target": "cup"}, "c1")
    node.onboarding.phase = "onboarding"                           # onboarding asks meanwhile: nothing is said
    node._finish_turn("go to the cup", Reply(asked, kind="confirm"))
    assert list(node.agent.history) == [] and node.agent.pending is None


def test_a_conversation_that_ends_in_silence_leaves_nothing_for_the_next_one(brain_node):
    from cognitus_cognition.agent import Exchange
    from cognitus_cognition.capabilities import Call
    node, _ = brain_node
    node._v2 = True
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))
    assert wait_for(lambda: node._ready and node.agent is not None)
    awake(node)
    node.conversation.awake_until = node._now() + 20.0             # in conversation
    node._tick()
    node.agent.history.append(Exchange("go to the cup", "Shall I go to the cup?"))
    node.agent.pending = Call("go_to", {"target": "cup"}, "c1")
    node._turn_running = True                                      # a turn still running: it is not cut off
    node.conversation.awake_until = node._now() - 1.0              # 20 s without anyone speaking
    node._tick()
    assert node.agent.pending is None and len(node.agent.history) == 1
    node._turn_running = False
    node._tick()
    assert list(node.agent.history) == []                          # as after a goodbye or Sleep


def test_a_turns_latency_runs_from_the_end_of_speech_to_its_first_sound(brain_node):
    from cognitus_cognition.llm_client import ModelTurn
    node, _ = brain_node
    node._v2 = True
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))
    assert wait_for(lambda: node._ready and node.agent is not None)
    node.agent.client = Talker("http://localhost:11434", "talker")
    records = []
    node._tracer = type("Tracer", (), {"write": lambda self, record: records.append(record)})()
    awake(node)
    Talker.turns = [ModelTurn(text="I see a table. It has a cup on it.")]
    now = time.time()                                  # speech recognition: ended 1.0 s ago, read 0.2 s ago
    node.send("/cognitus/heard", Message("Hey Kogi, what do you see?"))
    node.send("/cognitus/heard/timing", Message(json.dumps({"text": "Hey Kogi, what do you see?",   # after it: ROS
                                                            "utterance_end": now - 1.0, "text_at": now - 0.2,
                                                            "pause_s": 0.8})))      # does not order two topics
    node._tick()
    assert wait_for(lambda: not node._results.empty())
    node._speaking = False
    node._tick()
    first = node.pubs["/cognitus/utterance"].sent[0].text
    node.send("/cognitus/speech_audio", Message(text="Something else.", kind="answer"))   # not this turn's sound
    assert records == []
    node.send("/cognitus/speech_audio", Message(text=first, kind="answer"))
    latency = records[0]["latency"]
    assert latency["said"] == "what do you see?" and latency["pause_s"] == 0.8
    assert abs(latency["recognition_s"] - 0.8) < 0.01 and 0.2 <= latency["queue_s"] < 1.0
    stages = [v for k, v in latency.items() if k.endswith("_s") and k != "total_s"]
    assert len(stages) == 5 and abs(latency["total_s"] - sum(stages)) < 0.01
    node.send("/cognitus/speech_audio", Message(text=first, kind="answer"))                  # written once
    assert len(records) == 1


def test_a_stop_while_a_v2_turn_decides_to_move_holds_and_nothing_lifts_it(brain_node):
    from cognitus_cognition.capabilities import Call
    from cognitus_cognition.llm_client import ModelTurn
    node, _ = brain_node
    node._v2 = True
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))
    assert wait_for(lambda: node._ready and node.agent is not None)
    awake(node)
    node.brain.motion_ready, node._navigation = True, "ready"        # the wheels are on, Nav2 up
    node._input = "camera"                                           # looking through its own camera

    class Slow(Talker):
        """The model asks to turn; the person says "stop" while it decides."""

        def converse(self, system, messages, tools, max_tokens=90, temperature=None, on_sentence=None):
            node.send("/cognitus/motion/stop", Message(data=True))
            return ModelTurn(calls=[Call("turn", {"angle_deg": 90}, "c1")])
    node.agent.client = Slow("http://localhost:11434", "slow")
    node.send("/cognitus/heard", Message("Hey Kogi, turn left"))
    node._tick()
    assert wait_for(lambda: node._results.qsize() >= 1)
    node._speaking = False
    node._tick()
    assert False not in [m.data for m in node.pubs["/cognitus/motion/stop"].sent]    # the stop was never lifted
    assert not node.pubs["/cognitus/motion/plan"].sent
    assert node.pubs["/cognitus/utterance"].sent[-1].text == "I'm holding still."


def test_while_the_model_is_not_ready_a_turn_is_answered_at_once_and_never_kept(brain_node):
    node, node_module = brain_node
    node._v2, node._ready = True, False
    node._llm_error = "no Google API key: give one in the Console's settings"
    awake(node)
    uttered = node.pubs["/cognitus/utterance"].sent
    node.send("/cognitus/heard", Message("Hey Kogi, what do you see?"))
    node._tick()
    node._tick()                                             # the fixed sentence goes out on the next tick
    assert uttered[-1].text == "My thinking in the cloud isn't set up yet: its key goes into the Console's settings."
    assert not node._turns                                   # dropped: never answered minutes later
    node._speaking = False
    node._llm_error = "ConnectError: no route"               # the network not up yet: the wake reply needs no model
    node.send("/cognitus/heard", Message("Hey Kogi"))
    node._tick()
    node._tick()
    assert uttered[-1].text in node_module.WAKE_REPLIES


def test_a_governor_that_dies_without_its_last_word_leaves_no_motion(brain_node):
    node, _ = brain_node
    node.send("/cognitus/motion/governor", Message(json.dumps({"enabled": True, "active": True})))
    assert node.brain.motion_ready
    node._governor_alive()
    assert node.brain.motion_ready                           # still published
    node.publishers["/cognitus/motion/governor"] = 0         # the motion unit crashed
    node._governor_alive()
    assert not node.brain.motion_ready


def test_a_latched_motion_report_from_before_the_brain_started_is_its_state_not_its_words(brain_node):
    node, _ = brain_node
    old = {"state": "explored", "command": "explore", "said": "I've had a good look around this place.",
           "t": node._started_wall - 60.0}
    node.send("/cognitus/motion/state", Message(json.dumps(old)))
    assert not node.brain._replies
    node.send("/cognitus/motion/state", Message(json.dumps(dict(old, t=node._started_wall + 1.0))))
    assert list(node.brain._replies) == ["I've had a good look around this place."]
    node.send("/cognitus/motion/state", Message(json.dumps({"state": "exploring", "command": "explore",
                                                            "t": node._started_wall + 2.0})))
    assert node._mission is not None
    node.publishers["/cognitus/motion/state"] = 0              # the motion stack stopped
    node._governor_alive()
    assert node._mission is None


def test_a_place_manager_gone_leaves_the_robot_claiming_no_place(brain_node):
    node, node_module = brain_node
    node.send("/cognitus/input/active", Message(json.dumps({"input": "camera"})))
    node.send("/cognitus/place", Message(state=node_module.Place.KNOWN, id="place-4", name="Kitchen", explored=True,
                                         aliases=[]))
    assert node._located and "I am in Kitchen." in node._model_context()
    node.publishers["/cognitus/place"] = 0                    # the motion stack stopped
    node._governor_alive()
    assert not node._located and "I am in" not in node._model_context() and node.brain.objects is None
    assert node._memory_site == "place-4"                     # its memories stay where they were


def test_motion_is_offered_only_once_navigation_is_ready_and_the_context_says_why_not(brain_node):
    node, _ = brain_node
    awake(node)
    node.send("/cognitus/input/active", Message(json.dumps({"input": "camera"})))
    node.send("/cognitus/motion/governor", Message(json.dumps({"enabled": True, "active": True})))
    assert not node._robot.motion_ready() and "navigation is still starting" in node._model_context()
    node.send("/cognitus/navigation/state", Message(json.dumps({"state": "ready"})))
    assert node._robot.motion_ready() and "I can move" in node._model_context()
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))   # a recorded scene: not this room
    assert not node._robot.motion_ready() and "not looking through my own camera" in node._model_context()


def test_a_model_that_stops_answering_is_connected_again_and_turns_meanwhile_hear_so_at_once(brain_node):
    from cognitus_cognition.agent import OFFLINE_LOCAL as OFFLINE        # the tests run the local mode
    node, node_module = brain_node
    node._v2 = True
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))
    assert wait_for(lambda: node._ready and node.agent is not None)
    awake(node)

    class Gone(Talker):
        def converse(self, *args, **kwargs):
            raise ConnectionError("network unreachable")
    node.agent.client = Gone("http://localhost:11434", "gone")
    node.send("/cognitus/heard", Message("Hey Kogi, what do you see?"))
    node._tick()
    assert wait_for(lambda: not node._results.empty())
    states = node.pubs["/cognitus/llm/state"].sent
    before = len(states)
    node._tick()
    uttered = node.pubs["/cognitus/utterance"].sent
    assert " ".join(m.text for m in uttered[-2:]) == OFFLINE    # said, its first sentence apart ...
    assert any(not json.loads(m.data)["ready"] for m in states[before:])     # ... and connecting again
    node._speaking, node._ready, node._llm_error = False, False, node_module.LOST   # while it connects
    node.send("/cognitus/heard", Message("Hey Kogi, are you there?"))
    node._tick()
    node._tick()
    assert uttered[-1].text == OFFLINE and not node._turns     # at once, not kept for later
    agent = node.agent
    agent.pending, agent.question = "held", "Shall I go there?"            # an action waiting for a yes
    node._use(node._llm_generation, node._llm_mode, Talker("http://localhost:11434", "back"), node.narrator)
    assert node.agent is agent and agent.pending == "held"     # connected again: the dialogue goes on
    assert agent.client.model == "back"


def test_the_models_context_says_what_the_robot_is_doing(brain_node):
    node, _ = brain_node
    node.send("/cognitus/motion/state", Message(json.dumps({"state": "running", "command": "go_to",
                                                            "target": "chair#1"})))
    assert "I am carrying out: go to (chair)." in node._model_context()
    node.send("/cognitus/motion/state", Message(json.dumps({"state": "exploring", "command": "explore", "said": ""})))
    assert "I am exploring this place on my own." in node._model_context()
    node.send("/cognitus/motion/state", Message(json.dumps({"state": "done"})))
    assert "carrying out" not in node._model_context() and "exploring" not in node._model_context()


def test_sleep_during_the_onboarding_question_says_no_question_is_open(brain_node):
    node, _ = brain_node
    awake(node)
    ob = node.onboarding
    ob.phase, ob._open, ob._asked = "onboarding", True, True       # the question is being asked
    node._publish_onboarding()
    assert json.loads(node.pubs["/cognitus/onboarding/state"].sent[-1].data)["question"] is not None
    node.send("/cognitus/console/deactivate", Message())
    assert json.loads(node.pubs["/cognitus/onboarding/state"].sent[-1].data)["question"] is None


def test_a_stop_said_while_the_model_is_unreachable_is_answered_stopping(brain_node):
    node, _ = brain_node
    node._v2 = True
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))
    assert wait_for(lambda: node._ready and node.agent is not None)
    awake(node)

    class Gone(Talker):
        def converse(self, *args, **kwargs):
            raise ConnectionError("network unreachable")
    node.agent.client = Gone("http://localhost:11434", "gone")
    node.send("/cognitus/heard", Message("Hey Kogi, stop"))
    assert node.pubs["/cognitus/motion/stop"].sent[-1].data is True       # the reflex, before any model
    node._tick()
    assert wait_for(lambda: not node._results.empty())
    node._tick()
    assert node.pubs["/cognitus/utterance"].sent[-1].text == "Stopping."


def test_a_turn_left_behind_by_a_sleep_acts_in_no_new_world_and_no_second_turn_starts_meanwhile(brain_node):
    node, _ = brain_node
    node._v2 = True
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))
    assert wait_for(lambda: node._ready and node.agent is not None)
    awake(node)
    node._robot.world = node._world
    node.send("/cognitus/console/forget", Message())               # the world moves on under a running turn
    assert node.pubs["/cognitus/memory/forgotten"].sent[-1].data == 1     # no place stays explored
    with pytest.raises(RuntimeError):
        node._robot.dispatch(lambda brain: brain.plan_motion({"command": "turn", "angle_deg": 90}, node._now()))
    node._turn_running = True
    node._turns.append("what do you see?")
    node._tick()
    assert list(node._turns) == ["what do you see?"]             # waits for the old turn's thread


def test_hey_kogi_wakes_a_sleeping_robot_without_the_introduction_and_a_sleep_request_ends_after_its_reply(brain_node):
    node, node_module = brain_node
    node._v2 = True
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))
    assert wait_for(lambda: node._ready and node.agent is not None) and node._asleep
    node.send("/cognitus/heard", Message("what do you see?"))         # not the wake phrase: still asleep
    assert node._asleep
    node.send("/cognitus/heard", Message("Hey Kogi"))
    assert not node._asleep and node.pubs["/cognitus/robot/active"].sent[-1].data is True
    assert list(node.brain._replies)[-1] == node_module.WOKEN and not node.onboarding.active   # no introduction
    assert node.called["/cognitus/input/select"] == ["camera"]       # it looks through its own camera
    node._sleep_after_reply = True                                     # the go_to_sleep tool ran
    node._speaking, node._speaking_since = True, time.monotonic()     # its reply is being said
    node._tick()
    assert not node._asleep
    node._speaking = False
    node._tick()
    assert node._asleep and node.pubs["/cognitus/robot/active"].sent[-1].data is False


def test_perception_taking_no_frame_is_no_view_unless_a_search_holds_it_and_the_robot_says_why(brain_node):
    node, _ = brain_node
    awake(node)
    node.send("/cognitus/input/active", Message(json.dumps({"input": "camera",
                                                            "camera_info_topic": "/camera/color/camera_info"})))
    node.send("/cognitus/perception/ready", b"")                   # a first frame
    node._search_until = time.monotonic() + 5.0                     # a search holds perception's frames ...
    node._frame_at -= 5.0                                            # ... for 5 s
    node.send("/camera/color/camera_info", b"")                     # while the camera kept sending
    node._tick()
    assert node.brain._silent_since is None
    node._search_until = time.monotonic() - 1.0                     # no search: perception hung or gone
    told = []
    silent = node.brain.camera_silent
    node.brain.camera_silent = lambda since, **how: told.append(how) or silent(since, **how)
    node._tick()
    assert node.brain._silent_since is not None and told == [{"camera_on": True}]   # "on, but not taking them in"
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))
    assert not node.subs.get("/camera/color/camera_info")           # not followed without the camera


def test_the_camera_a_voice_wake_turns_on_keeps_the_wakes_reply_and_request(brain_node):
    node, node_module = brain_node
    node._v2 = True
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))
    assert wait_for(lambda: node._ready and node.agent is not None) and node._asleep
    node.send("/cognitus/heard", Message("Hey Kogi"))
    node.send("/cognitus/scene/reset", Message(stamp=300.0, input="camera", scene="", reason="input"))
    assert list(node.brain._replies) == [node_module.WOKEN]          # still to be said in the camera's world
    node._on_deactivate(Message())
    node.send("/cognitus/heard", Message("Hey Kogi, what do you see?"))
    node.send("/cognitus/scene/reset", Message(stamp=400.0, input="camera", scene="", reason="input"))
    assert list(node._turns) == ["what do you see?"]                 # the request it woke with is answered
    node.send("/cognitus/scene/reset", Message(stamp=500.0, input="dataset", scene="kitchen_0010", reason="scene"))
    assert not node._turns                                           # any other new world starts afresh


def test_a_voice_wake_s_request_waits_for_the_camera_s_new_world_and_its_first_frame(brain_node):
    node, _ = brain_node
    node._v2 = True
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))
    assert wait_for(lambda: node._ready and node.agent is not None) and node._asleep
    node.send("/cognitus/heard", Message("Hey Kogi, what do you see?"))
    node._tick()                                                     # the camera chosen, its world not come yet
    assert list(node._turns) == ["what do you see?"] and not node._turn_running
    node.send("/cognitus/scene/reset", Message(stamp=300.0, input="camera", scene="", reason="input"))
    node.send("/cognitus/input/active", Message(json.dumps({"input": "camera"})))
    node._tick()                                                     # its world, no measured frame yet
    assert list(node._turns) == ["what do you see?"] and not node._turn_running
    node.send("/cognitus/perception/ready", b"")                     # the first frame: now it looks and answers
    node._tick()
    assert not node._turns and node._turn_running


def test_a_voice_wake_s_reply_on_its_way_to_the_voice_is_said_in_the_camera_s_world_without_a_second_hello(
        brain_node):
    node, node_module = brain_node
    node._v2 = True
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))
    assert wait_for(lambda: node._ready and node.agent is not None) and node._asleep
    node.send("/cognitus/heard", Message("Hey Kogi"))
    node._tick()                                                     # the reply is on its way (its thread)
    assert wait_for(lambda: not node._results.empty()) and not node.brain._replies
    node.send("/cognitus/scene/reset", Message(stamp=300.0, input="camera", scene="", reason="input"))
    node._tick()
    said = [m.text for m in node.pubs["/cognitus/utterance"].sent]
    assert said[-1:] == [node_module.WOKEN]                          # said all the same
    assert node.brain._greeted                                       # and no "Hello!" after "I'm awake"


def test_the_wheels_stay_on_for_the_brain_of_every_new_world(brain_node):
    node, _ = brain_node
    node.send("/cognitus/motion/governor", Message(json.dumps({"enabled": True, "active": False})))
    assert node.brain.motion_ready
    node.send("/cognitus/scene/reset", Message(stamp=600.0, input="camera", scene="", reason="input"))
    assert node.brain.motion_ready                               # the governor said it once, before this world
    node.send("/cognitus/motion/governor", Message(json.dumps({"enabled": False})))
    node.send("/cognitus/scene/reset", Message(stamp=700.0, input="camera", scene="", reason="input"))
    assert not node.brain.motion_ready
