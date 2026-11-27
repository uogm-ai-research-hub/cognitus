"""The recorder node's limits on the robot (Record's free-space floor and time limit, disk errors, deleting
recordings, a dataset run stopped early), with ROS replaced by small stand-ins."""

import importlib
import json
import sys
import types

import numpy as np
import pytest

from cognitus_spatial import SceneFrame


class Message:
    def __init__(self, data=None, **fields):
        self.data = data
        self.__dict__.update(fields)


class ROS:
    """Whether ROS is up (rclpy.ok()): a stop signal shuts it down before the node's clean-up runs."""

    up = True


class Publisher:
    def __init__(self):
        self.sent = []

    def publish(self, msg):
        self.sent.append(msg)


class Node:
    """What the recorder uses of ``rclpy.node.Node``; parameters come from ``Node.overrides``."""

    overrides: dict = {}

    def __init__(self, name):
        self.params, self.subs, self.pubs, self.timers, self.logs = {}, {}, {}, [], []
        self.clock_s = 100.0

    def declare_parameter(self, name, default):
        self.params[name] = self.overrides.get(name, default)

    def get_parameter(self, name):
        return types.SimpleNamespace(value=self.params[name])

    def create_publisher(self, kind, topic, qos):
        return self.pubs.setdefault(topic, Publisher())

    def create_subscription(self, kind, topic, callback, qos):
        self.subs.setdefault(topic, []).append(callback)
        return topic, callback

    def destroy_subscription(self, sub):
        self.subs[sub[0]].remove(sub[1])

    def create_timer(self, period, callback):
        self.timers.append((period, callback))

    def get_clock(self):
        return types.SimpleNamespace(now=lambda: types.SimpleNamespace(nanoseconds=int(self.clock_s * 1e9)))

    def get_logger(self):
        log = lambda text: self.logs.append(text)  # noqa: E731
        return types.SimpleNamespace(info=log, warning=log, error=log, warn=log)

    def send(self, topic, msg):
        for callback in list(self.subs.get(topic, [])):
            callback(msg)


@pytest.fixture
def recorder(monkeypatch, tmp_path):
    """A factory of recorder nodes writing under ``tmp_path`` (sessions/ and live/)."""
    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)

    names = ("CameraInfo", "Image", "Bool", "Empty", "String", "DatasetFrame", "SceneGraph", "SceneReset",
             "SpeechAudio", "Utterance")
    kinds = {n: type(n, (Message,), {}) for n in names}
    ROS.up = True
    module("rclpy", init=lambda **k: None, spin=lambda node: None, try_shutdown=lambda: None, ok=lambda: ROS.up)
    module("rclpy.node", Node=Node)
    module("rclpy.qos", DurabilityPolicy=types.SimpleNamespace(TRANSIENT_LOCAL=1),
           ReliabilityPolicy=types.SimpleNamespace(RELIABLE=1), QoSProfile=lambda **k: k, qos_profile_sensor_data={})
    module("sensor_msgs"), module("std_msgs"), module("cognitus_msgs"), module("cognitus_perception")
    module("sensor_msgs.msg", **{n: kinds[n] for n in ("CameraInfo", "Image")})
    module("std_msgs.msg", **{n: kinds[n] for n in ("Bool", "Empty", "String")})
    module("cognitus_msgs.msg", **{n: kinds[n] for n in ("DatasetFrame", "SceneGraph", "SceneReset", "SpeechAudio",
                                                         "Utterance")})
    module("cognitus_perception.conversions", stamp_to_sec=lambda stamp: float(stamp),
           image_to_bgr=lambda msg: msg.pixels, depth_image_to_array=lambda msg: msg.pixels,
           msg_to_frame=lambda msg: msg.frame)
    monkeypatch.delitem(sys.modules, "cognitus_sim.recorder_node", raising=False)
    node_module = importlib.import_module("cognitus_sim.recorder_node")

    def make(**overrides):
        Node.overrides = dict(sessions_dir=str(tmp_path / "sessions"), live_dir=str(tmp_path / "live"), **overrides)
        node = node_module.RecorderNode()
        node.module = node_module
        return node

    yield make
    sys.modules.pop("cognitus_sim.recorder_node", None)


def state(node):
    return json.loads(node.pubs["/cognitus/recorder/state"].sent[-1].data)


def start_recording(node):
    node.send("/cognitus/input/active", Message(json.dumps({"input": "camera"})))
    node.send("/cognitus/console/record", Message(True))


class Stamp(float):
    """A ROS time that is also its seconds (the stand-in of ``stamp_to_sec`` reads it as a float)."""

    @property
    def sec(self):
        return int(self)

    @property
    def nanosec(self):
        return int(round((self - int(self)) * 1e9))


def picture(node, t):
    """The pair perception processed and the scene graph computed from it."""
    stamp = Stamp(t)
    colour = Message(header=types.SimpleNamespace(stamp=stamp), pixels=np.zeros((48, 64, 3), np.uint8))
    depth = Message(header=types.SimpleNamespace(stamp=stamp), pixels=np.full((48, 64), 1500, np.uint16))
    for topic, msg in (("/cognitus/perception/color", colour), ("/cognitus/perception/depth", depth)):
        node.send(topic, msg)
    node.clock_s = t + 0.2
    node.send("/cognitus/scene_graph", Message(header=types.SimpleNamespace(stamp=stamp),
                                               frame=SceneFrame(t, 64, 48, [], [], {})))


def test_a_recording_does_not_start_below_the_free_space_floor(recorder, monkeypatch):
    node = recorder()
    monkeypatch.setattr(node.module, "free_bytes", lambda path: int(3e9))
    start_recording(node)
    s = state(node)
    assert not s["recording"] and s["stopped"].startswith("less than 5 GB free")
    assert s["space"]["free_bytes"] == int(3e9) and s["space"]["min_free_bytes"] == int(5e9)
    assert not node.tracker.record_wanted                    # the latched toggle will not reopen it


def test_a_recording_stops_cleanly_at_its_time_limit(recorder, monkeypatch):
    node = recorder(record_max_minutes=0.01)                  # 0.6 s
    monkeypatch.setattr(node.module, "free_bytes", lambda path: int(50e9))
    start_recording(node)
    assert state(node)["recording"]
    root = node.recording.root
    for k in range(5):
        picture(node, 100.0 + 0.25 * k)
    s = state(node)
    assert not s["recording"] and s["stopped"] == "the 0.01-minute limit was reached"
    assert node.recording is None and len(list((root / "sequence" / "rgb").iterdir())) >= 2
    assert json.loads((root / "meta.json").read_text())["duration_s"] > 0
    assert s["space"]["recordings"] == 1 and s["space"]["used_bytes"] > 0


def test_a_recording_keeps_the_camera_mount_perception_measures_with(recorder, monkeypatch):
    node = recorder()
    monkeypatch.setattr(node.module, "free_bytes", lambda path: int(50e9))
    mount = {"state": "set", "pitch_deg": -1.4, "roll_deg": -0.5, "height_m": 0.18, "source": "floor",
             "noise": [0.0003, 0.0031], "measured_at": 1.0, "spread": {}, "warning": None}
    node.send("/cognitus/camera/mount", Message(json.dumps(dict(mount, state="measuring"))))   # not in use yet
    start_recording(node)
    root = node.recording.root
    assert json.loads((root / "meta.json").read_text())["camera_mount"] is None
    node.send("/cognitus/camera/mount", Message(json.dumps(mount)))
    assert json.loads((root / "meta.json").read_text())["camera_mount"] == {
        "pitch_deg": -1.4, "roll_deg": -0.5, "height_m": 0.18, "source": "floor", "noise": [0.0003, 0.0031]}


def test_a_disk_error_closes_the_recording_and_the_node_goes_on(recorder, monkeypatch):
    node = recorder()
    monkeypatch.setattr(node.module, "free_bytes", lambda path: int(50e9))
    start_recording(node)
    monkeypatch.setattr(node.module.cv2, "imwrite", lambda *a, **k: False)
    picture(node, 100.0)
    s = state(node)
    assert not s["recording"] and s["stopped"].startswith("disk error")
    picture(node, 100.5)                                      # nothing is recorded, nothing raises


def test_recordings_are_deleted_on_request_except_the_one_in_progress(recorder, monkeypatch, tmp_path):
    node = recorder()
    monkeypatch.setattr(node.module, "free_bytes", lambda path: int(50e9))
    for name in ("live-20261001-100000", "live-20261002-100000"):
        (tmp_path / "sessions" / name).mkdir(parents=True)
        (tmp_path / "sessions" / name / "meta.json").write_text("{}")
    (tmp_path / "sessions" / "kitchen_0010").mkdir()          # a scene's session is not a recording
    start_recording(node)
    current = node.recording.root
    node.send("/cognitus/console/delete_recordings", Message())
    left = sorted(p.name for p in (tmp_path / "sessions").iterdir())
    assert left == sorted(["kitchen_0010", current.name]) and state(node)["space"]["recordings"] == 1


def test_a_dataset_run_stopped_early_does_not_replace_the_scenes_session(recorder, tmp_path):
    node = recorder()
    sessions = tmp_path / "sessions"
    (sessions / "kitchen_0010").mkdir(parents=True)
    (sessions / "kitchen_0010" / "meta.json").write_text(json.dumps({"complete": True}))
    status = {"scene": "kitchen_0010", "run": 1, "state": "playing", "t": 5.0, "duration_s": 60.0}
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))
    node.send("/cognitus/dataset/status", Message(json.dumps(status)))
    assert (sessions / ".kitchen_0010.partial").is_dir()
    node.send("/cognitus/dataset/status", Message(json.dumps(dict(status, state="stopped", t=0.0))))
    assert not (sessions / ".kitchen_0010.partial").exists()
    assert json.loads((sessions / "kitchen_0010" / "meta.json").read_text()) == {"complete": True}


def test_a_finished_run_waiting_for_its_last_sentence_is_kept_when_the_recorder_stops(recorder, tmp_path):
    node = recorder()
    states = node.pubs["/cognitus/recorder/state"].sent
    sessions = tmp_path / "sessions"
    status = {"scene": "kitchen_0010", "run": 1, "state": "playing", "t": 0.5, "duration_s": 60.0}   # from its start
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))
    node.send("/cognitus/dataset/status", Message(json.dumps(status)))
    node.send("/cognitus/sim/frame", Message(stamp=Stamp(100.0), scene="kitchen_0010", frame=0))
    node.send("/cognitus/dataset/status", Message(json.dumps(dict(status, t=59.9))))
    node.send("/cognitus/dataset/status", Message(json.dumps(dict(status, state="stopped", t=59.9))))
    assert (sessions / ".kitchen_0010.partial").is_dir()                # the robot is still speaking
    told = len(states)
    ROS.up = False                                                       # a stop signal: rclpy has shut ROS down
    node.shutdown()
    assert not (sessions / ".kitchen_0010.partial").exists()             # kept all the same ...
    assert json.loads((sessions / "kitchen_0010" / "meta.json").read_text())["complete"] is True
    assert len(states) == told                                           # ... and no one told: no one to tell


def test_the_live_record_keeps_the_brains_view_when_its_facts_change(recorder, tmp_path):
    node = recorder()
    node.send("/cognitus/input/active", Message(json.dumps({"input": "camera"})))
    node.send("/cognitus/robot/active", Message(True))       # woken: the brain latches it
    view = {"objects": [{"name": "cup#1", "label": "cup", "distance_m": 1.1}], "relations": [], "stable": [],
            "pairs": {}, "place": None}
    node.send("/cognitus/scene/view", Message(json.dumps(view)))
    node.clock_s += 2.0
    node.send("/cognitus/scene/view", Message(json.dumps(view)))           # the same facts: nothing new
    [record] = list((tmp_path / "live").iterdir())
    lines = (record / "summary.jsonl").read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["objects"][0]["name"] == "cup#1"


def test_a_dataset_graph_is_recorded_with_the_frame_it_was_computed_from(recorder, tmp_path):
    node = recorder()
    status = {"scene": "kitchen_0010", "run": 1, "state": "playing", "t": 5.0, "duration_s": 60.0}
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))
    node.send("/cognitus/dataset/status", Message(json.dumps(status)))
    for k in range(3):                                                     # frames 0..2 go out before the graph
        node.send("/cognitus/sim/frame", Message(stamp=Stamp(100.0 + 0.1 * k), scene="kitchen_0010", frame=k))
    node.send("/cognitus/scene_graph", Message(header=types.SimpleNamespace(stamp=Stamp(100.1)),
                                               frame=SceneFrame(100.1, 64, 48, [], [], {})))
    graphs = (tmp_path / "sessions" / ".kitchen_0010.partial" / "graphs.jsonl").read_text().splitlines()
    assert json.loads(graphs[0])["frame"] == 1                             # not the last one published (2)


def test_forget_everything_deletes_the_live_records_and_a_live_run_goes_on_in_a_new_one(recorder, tmp_path):
    node = recorder()
    old = tmp_path / "live" / "20261001-100000"
    old.mkdir(parents=True)
    (old / "speech.jsonl").write_text('{"text": "I see a cup."}\n')
    node.send("/cognitus/input/active", Message(json.dumps({"input": "camera"})))
    node.send("/cognitus/robot/active", Message(True))       # woken: the brain latches it
    said = node.live.root / "said-before.jsonl"
    said.write_text('{"text": "It is on the table."}\n')
    node.send("/cognitus/console/forget", Message())
    assert not old.exists() and not said.exists()
    assert node.live is not None and [p.name for p in (tmp_path / "live").iterdir()] == [node.live.root.name]


def test_a_sentence_sounding_in_parts_is_recorded_with_its_question_model_and_request_time(recorder, tmp_path):
    node = recorder()
    status = {"scene": "kitchen_0010", "run": 1, "state": "playing", "t": 5.0, "duration_s": 60.0}
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))
    node.send("/cognitus/dataset/status", Message(json.dumps(status)))
    node.send("/cognitus/sim/frame", Message(stamp=Stamp(100.0), scene="kitchen_0010", frame=0))
    said = "I saw the coffee machine on my left, 1.1 m away, high up."
    node.send("/cognitus/utterance", Message(stamp=Stamp(103.0), kind="answer", text=said, refs=[],
                                             question="is there a coffee machine?", latency_s=1.5,
                                             model="gemini-2.5-flash-lite"))
    for k, part in enumerate(["I saw the coffee machine on my left,", "1.1 m away, high up."]):
        node.send("/cognitus/speech_audio", Message(start=Stamp(103.2 + 2 * k), text=part, utterance=said,
                                                    last=k == 1, kind="answer", refs=[], wav_path="",
                                                    duration_s=1.8))
    lines = (tmp_path / "sessions" / ".kitchen_0010.partial" / "speech.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in lines]
    assert [r["text"] for r in records] == ["I saw the coffee machine on my left,", "1.1 m away, high up."]
    assert all(r["question"] == "is there a coffee machine?" and r["model"] == "gemini-2.5-flash-lite"
               and r["latency_s"] == 1.5 and r["t_request"] == 1.5 for r in records)
    assert said not in node._latency                                      # its last part sounded: nothing kept


def test_sentences_that_never_sound_are_not_kept_for_ever(recorder):
    node = recorder()
    for k in range(node.module.PENDING_UTTERANCES + 5):                    # held back, cut, or no voice running
        node.send("/cognitus/utterance", Message(stamp=Stamp(100.0 + k), kind="narration", text=f"sentence {k}",
                                                 refs=[], question="", latency_s=0.5, model="m"))
    assert len(node._latency) == node.module.PENDING_UTTERANCES
