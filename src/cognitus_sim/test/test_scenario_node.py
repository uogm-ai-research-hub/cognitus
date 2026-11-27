"""The simulated person's questions are synthesised once per voice and wording and kept, and the voice's Piper
process does not idle beside the robot's own, with ROS and Piper replaced by small stand-ins."""

import importlib
import json
import sys
import types

import numpy as np
import pytest

from cognitus_voice.speech import Audio


class Message:
    def __init__(self, data=None, **fields):
        self.data = data
        self.__dict__.update(fields)


class Node:
    overrides: dict = {}

    def __init__(self, name):
        self.params, self.subs = {}, {}

    def declare_parameter(self, name, default):
        self.params[name] = self.overrides.get(name, default)

    def get_parameter(self, name):
        return types.SimpleNamespace(value=self.params[name])

    def create_publisher(self, kind, topic, qos):
        return types.SimpleNamespace(publish=lambda msg: None)

    def create_subscription(self, kind, topic, callback, qos):
        self.subs[topic] = callback

    def create_timer(self, period, callback):
        return None

    def get_logger(self):
        log = lambda text: None  # noqa: E731
        return types.SimpleNamespace(info=log, warning=log, error=log)


class Speaker:
    """Piper: 0.1 s of audio per character; counts what it synthesises and whether its process runs."""

    said: list = []

    def __init__(self, voice_path, effect):
        self.voice_path, self.running = voice_path, False

    def synthesize(self, text):
        self.running = True
        Speaker.said.append(text)
        return Audio(np.zeros(1600 * len(text), np.float32), 16000)

    def close(self):
        self.running = False


@pytest.fixture
def scenario_node(monkeypatch, tmp_path):
    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)

    kind = lambda name: type(name, (Message,), {})  # noqa: E731
    module("rclpy")
    module("rclpy.node", Node=Node)
    module("rclpy.qos", DurabilityPolicy=types.SimpleNamespace(TRANSIENT_LOCAL=1),
           ReliabilityPolicy=types.SimpleNamespace(RELIABLE=1), QoSProfile=lambda **k: k)
    for name in ("std_msgs", "cognitus_msgs"):
        module(name)
    module("std_msgs.msg", Bool=kind("Bool"), String=kind("String"))
    module("cognitus_msgs.msg", Utterance=kind("Utterance"))
    monkeypatch.delitem(sys.modules, "cognitus_sim.scenario_node", raising=False)
    node_module = importlib.import_module("cognitus_sim.scenario_node")
    monkeypatch.setattr(node_module, "Speaker", Speaker)
    Speaker.said = []
    Node.overrides = {"audio_dir": str(tmp_path / "questions"), "voice_model": "/models/piper/amy.onnx"}
    scene = tmp_path / "kitchen.yaml"
    scene.write_text("scene: kitchen\nquestions:\n  - {t: 5, text: \"Is there a kettle?\"}\n"
                     "  - {t: 2, text: \"Where is the cup?\"}\n")
    yield node_module.ScenarioNode, scene
    sys.modules.pop("cognitus_sim.scenario_node", None)


def load(node, scene):
    node.subs["/cognitus/dataset/status"](Message(json.dumps({"scenario": str(scene), "run": 1, "t": 0.0,
                                                             "state": "playing"})))


def test_questions_are_synthesised_once_and_kept_for_the_next_load_and_restart(scenario_node):
    make, scene = scenario_node
    node = make()
    load(node, scene)
    assert Speaker.said == ["Where is the cup?", "Is there a kettle?"]             # in the order they are asked
    assert [q["duration"] for q in node.questions] == [1.7, 1.8]
    assert not node.speaker.running                                                # no idle Piper process
    node.subs["/cognitus/dataset/status"](Message(json.dumps({"scenario": None})))
    load(node, scene)                                                              # the scene again
    again = make()                                                                 # after a restart
    load(again, scene)
    assert len(Speaker.said) == 2 and again.questions == node.questions
