"""The live Console node: pictures matched by exact stamp (a recorded frame on disk, the camera pair only while a
browser shows it) and the brain's scene view, with ROS replaced by small stand-ins."""

import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from cognitus_spatial import SceneFrame

FIXTURE = Path(__file__).parent / "data" / "kitchen_fixture"


class Message:
    def __init__(self, data=None, **fields):
        self.data = data
        self.__dict__.update(fields)


class Stamp(float):
    @property
    def sec(self):
        return int(self)

    @property
    def nanosec(self):
        return int(round((self - int(self)) * 1e9))


class Node:
    overrides: dict = {}

    def __init__(self, name):
        self.params, self.subs, self.timers, self.publishers = {}, {}, [], {}
        self.clock_s = 100.0

    def declare_parameter(self, name, default):
        self.params[name] = self.overrides.get(name, default)

    def get_parameter(self, name):
        return types.SimpleNamespace(value=self.params[name])

    def create_publisher(self, kind, topic, qos):
        return types.SimpleNamespace(publish=lambda msg: None)

    def create_client(self, kind, name):
        return types.SimpleNamespace(service_is_ready=lambda: False)

    def create_subscription(self, kind, topic, callback, qos):
        self.subs.setdefault(topic, []).append(callback)
        return topic, callback

    def destroy_subscription(self, sub):
        self.subs[sub[0]].remove(sub[1])

    def create_timer(self, period, callback):
        timer = types.SimpleNamespace(cancel=lambda: None, period=period, callback=callback)
        self.timers.append(timer)
        return timer

    def destroy_timer(self, timer):
        self.timers.remove(timer)

    def create_guard_condition(self, callback):
        return types.SimpleNamespace(trigger=callback)        # the ROS thread, at once

    def count_subscribers(self, topic):
        return 1

    def count_publishers(self, topic):
        return self.publishers.get(topic, 1)

    def get_clock(self):
        return types.SimpleNamespace(now=lambda: types.SimpleNamespace(nanoseconds=int(self.clock_s * 1e9)))

    def get_logger(self):
        log = lambda text: None  # noqa: E731
        return types.SimpleNamespace(info=log, warning=log, error=log, warn=log)

    def send(self, topic, msg):
        for callback in list(self.subs.get(topic, [])):
            callback(msg)


@pytest.fixture
def console(monkeypatch):
    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)

    kind = lambda name: type(name, (Message,), {})  # noqa: E731
    module("rclpy", init=lambda **k: None, spin=lambda node: None, try_shutdown=lambda: None)
    module("rclpy.node", Node=Node)
    module("rclpy.qos", DurabilityPolicy=types.SimpleNamespace(TRANSIENT_LOCAL=1),
           ReliabilityPolicy=types.SimpleNamespace(RELIABLE=1), QoSProfile=lambda **k: k, qos_profile_sensor_data={})
    for name in ("sensor_msgs", "std_msgs", "cognitus_msgs", "cognitus_perception"):
        module(name)
    module("sensor_msgs.msg", CameraInfo=kind("CameraInfo"), Image=kind("Image"))
    module("std_msgs.msg", Bool=kind("Bool"), Empty=kind("Empty"), String=kind("String"))
    module("cognitus_msgs.msg", **{n: kind(n) for n in ("DatasetFrame", "SceneGraph", "SceneReset", "SpeechAudio",
                                                        "Utterance")})
    module("cognitus_msgs.srv", DatasetCommand=kind("DatasetCommand"), SelectInput=kind("SelectInput"))
    module("cognitus_perception.conversions", stamp_to_sec=lambda stamp: float(stamp),
           image_to_bgr=lambda msg: msg.pixels, depth_image_to_array=lambda msg: msg.pixels,
           msg_to_frame=lambda msg: msg.frame)
    monkeypatch.delitem(sys.modules, "cognitus_console.live_node", raising=False)
    live_node = importlib.import_module("cognitus_console.live_node")
    Node.overrides = {"host": "127.0.0.1", "port": 0}
    node = live_node.ConsoleNode()
    sent = []
    monkeypatch.setattr(node.hub, "publish", sent.append)
    node.sent = sent
    node.source = live_node.LiveSource(node)
    yield node
    node.shutdown()
    sys.modules.pop("cognitus_console.live_node", None)


def graph(node, t):
    node.send("/cognitus/scene_graph", Message(header=types.SimpleNamespace(stamp=Stamp(t)), engine="srm-v3",
                                               frame=SceneFrame(t, 640, 480, [], [], {})))
    return [m for m in node.sent if m["type"] == "frame"][-1]


def test_a_recorded_scenes_frame_is_read_from_disk_by_its_exact_stamp(console):
    console.send("/cognitus/input/active", Message(json.dumps({"input": "dataset", "camera_info_topic": "/i"})))
    console.send("/cognitus/dataset/status", Message(json.dumps(
        {"scene": "kitchen_fixture", "sequence": str(FIXTURE / "sequence"), "state": "playing", "t": 1.0})))
    for k, t in ((0, 100.0), (208, 100.1), (313, 100.2)):
        console.send("/cognitus/sim/frame", Message(stamp=Stamp(t), scene="kitchen_fixture", frame=k))
    frame = graph(console, 100.1)
    key = int(frame["image"]["rgb"].split("/")[-1].split(".")[0])
    assert console.source.rgb_file(key) == (FIXTURE / "sequence", 208)          # not the last frame sent
    assert console.source.rgb(key).shape[2] == 3 and console.source.depth(key) is not None
    assert "/cognitus/perception/color" not in console.subs                      # no camera pictures taken


def test_camera_pictures_are_taken_only_while_a_browser_shows_them(console):
    console.send("/cognitus/input/active", Message(json.dumps({"input": "camera", "camera_info_topic": "/i"})))
    assert not console.subs.get("/cognitus/perception/color")
    assert graph(console, 100.0)["image"]["rgb"] is None
    console.source.watch(True, False)                                           # a browser opened the panels
    assert len(console.subs["/cognitus/perception/color"]) == 1 and not console.subs.get("/cognitus/perception/depth")
    pixels = np.zeros((480, 640, 3), np.uint8)
    console.send("/cognitus/perception/color", Message(header=types.SimpleNamespace(stamp=Stamp(100.5)),
                                                       pixels=pixels, width=640, height=480))
    frame = graph(console, 100.5)
    key = int(frame["image"]["rgb"].split("/")[-1].split(".")[0])
    assert console.source.rgb(key) is pixels and console.source.rgb_file(key) is None
    assert frame["image"]["depth"] is None
    console.source.watch(False, False)
    assert not console.subs["/cognitus/perception/color"]


def test_the_camera_stream_takes_the_sources_own_rate_only_while_a_browser_keeps_it(console):
    offered = []

    def offer(recorded=None, bgr=None):
        offered.append(recorded if recorded is not None else bgr())

    console.send("/cognitus/input/active", Message(json.dumps({"input": "dataset", "camera_info_topic": "/i",
                                                               "preview_topic": "/cognitus/dataset/preview"})))
    console.send("/cognitus/dataset/status", Message(json.dumps(
        {"scene": "kitchen_fixture", "sequence": str(FIXTURE / "sequence"), "state": "playing", "t": 1.0})))
    assert not console.subs.get("/cognitus/dataset/preview")                   # nobody streams: not taken
    console.source.stream(offer)
    for k, t in ((208, 100.1), (313, 100.2)):                                   # a recorded scene: every played frame
        console.send("/cognitus/dataset/preview", Message(stamp=Stamp(t), scene="kitchen_fixture", frame=k))
    assert offered == [(FIXTURE / "sequence", 208), (FIXTURE / "sequence", 313)]
    console.send("/cognitus/input/active", Message(json.dumps({"input": "camera", "camera_info_topic": "/i",
                                                               "preview_topic": "/camera/color/preview"})))
    assert len(console.subs["/camera/color/preview"]) == 1                     # the camera: its preview
    pixels = np.zeros((480, 640, 3), np.uint8)
    console.send("/camera/color/preview", Message(pixels=pixels))
    assert offered[-1] is pixels
    console.source.stream(None)                                                 # the last browser left
    assert not console.subs["/camera/color/preview"]
    assert console.source.info()["capabilities"]["stream"] is True


def test_the_stable_facts_shown_are_the_brains(console):
    view = {"objects": [], "relations": [["cup#1", "on", "table#1"]], "pairs": {"cup#1|table#1": "on"},
            "stable": [{"a": "cup", "a_name": "cup#1", "label": "on", "b": "table", "b_name": "table#1",
                        "value_m": 0.01, "depth": True}],
            "place": {"label": "kitchen", "certainty": 0.8, "alternatives": [], "generic": False}}
    console.send("/cognitus/scene/view", Message(json.dumps(view)))
    frame = graph(console, 100.0)
    assert frame["stable"] == view["stable"] and frame["pairs"] == view["pairs"] and frame["place"] == view["place"]


def test_the_camera_mount_and_checks_reach_the_system_view_and_commands_reach_perception(console):
    # the input announced first (it clears the input's intrinsics), the latched mount after it: the order on start-up
    # that once crashed the Console in a loop (the two shared one attribute)
    console.send("/cognitus/input/active", Message(json.dumps({"input": "dataset", "camera_info_topic": "/i"})))
    console.send("/cognitus/camera/mount", Message(json.dumps({"state": "set", "source": "floor", "pitch_deg": 3.1})))
    console.send("/cognitus/camera/check", Message(json.dumps({"errors": [], "warnings": ["off"]})))
    camera = [m for m in console.sent if m["type"] == "camera"][-1]
    assert camera["mount"]["pitch_deg"] == 3.1 and camera["check"]["warnings"] == ["off"]
    published = []
    console.mount_pub = types.SimpleNamespace(publish=published.append)
    assert console.source.mount({"action": "measure"}) is None
    assert json.loads(published[0].data) == {"action": "measure"}


def test_a_robot_put_to_sleep_by_any_path_stops_a_playing_scene_as_the_sleep_button_does(console, monkeypatch):
    stopped = []
    monkeypatch.setattr(console, "scene", lambda action, item, on: stopped.append(action))
    console.send("/cognitus/robot/active", Message(False))                   # asleep from the start: nothing
    console.send("/cognitus/robot/active", Message(True))
    assert stopped == []
    console.send("/cognitus/robot/active", Message(False))                   # "go to sleep", said to the robot
    assert stopped == ["stop"]


def test_the_stop_button_shows_with_the_motion_governor_and_latches_its_stop(console):
    assert console.info()["capabilities"]["stop"] is False
    sent = []
    console.stop_pub = types.SimpleNamespace(publish=sent.append)
    assert console.source.stop_robot() == "no motion is running" and sent[-1].data is True   # sent anyway
    console.send("/cognitus/motion/governor", Message(json.dumps({"enabled": True, "reason": "idle"})))
    assert console.info()["capabilities"]["stop"] is True
    assert console.source.stop_robot() is None and sent[-1].data is True


def test_the_stop_button_goes_with_a_governor_that_stopped_or_died(console):
    governor = "/cognitus/motion/governor"
    console.send(governor, Message(json.dumps({"enabled": True, "active": True, "reason": "ready"})))
    assert console.source.info()["capabilities"]["stop"]
    console.send(governor, Message(json.dumps({"enabled": False, "active": False, "reason": "the governor stopped"})))
    assert not console.source.info()["capabilities"]["stop"]                  # its last word
    console.send(governor, Message(json.dumps({"enabled": True, "active": True, "reason": "moving",
                                               "linear": 0.2, "angular": 0.0})))
    assert console.sent[-1] == {"type": "motion", "t": console.sent[-1]["t"], "moving": True}
    console.publishers[governor] = 0                                           # gone without it, mid-move
    console._governor_alive()
    assert not console.source.info()["capabilities"]["stop"]
    assert console.sent[-1]["type"] == "motion" and console.sent[-1]["moving"] is False     # nothing moves any more


def test_a_tap_on_ask_opens_the_conversation_cuts_the_robot_s_sentence_and_waits_while_it_introduces_itself(console):
    asked, cut = [], []
    console.ask_pub = types.SimpleNamespace(publish=asked.append)
    console.cut_pub = types.SimpleNamespace(publish=cut.append)
    assert console.source.ask() is None and len(asked) == 1 and cut == []          # quiet: the conversation opens
    console.send("/cognitus/speaking", Message(True))
    assert console.source.ask() is None and len(asked) == 2 and len(cut) == 1      # over its voice: cut first
    console.send("/cognitus/onboarding/state", Message(json.dumps({"phase": "introducing"})))
    assert "introducing myself" in console.source.ask() and len(asked) == 2 and len(cut) == 1   # nothing cut
    console.send("/cognitus/onboarding/state", Message(json.dumps({"phase": "done"})))
    assert console.source.ask() is None and len(asked) == 3
