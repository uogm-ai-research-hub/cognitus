"""The registration node registers on demand: the newest pair once perception has finished the previous one, at
most at perception's rate; the preview follows the camera while someone watches; ROS replaced by small stand-ins."""

import importlib
import json
import sys
import types

import numpy as np
import pytest


class Message:
    def __init__(self, **fields):
        self.header = types.SimpleNamespace(stamp=stamp(0.0))
        self.__dict__.update(fields)


def stamp(t):
    return types.SimpleNamespace(sec=int(t), nanosec=int(round((t - int(t)) * 1e9)))


class Publisher:
    def __init__(self):
        self.sent = []
        self.subscribers = 0

    def publish(self, msg):
        self.sent.append(msg)

    def get_subscription_count(self):
        return self.subscribers


class Node:
    overrides: dict = {}

    def __init__(self, name):
        self.params, self.subs, self.pubs = {}, {}, {}

    def declare_parameter(self, name, default):
        self.params[name] = self.overrides.get(name, default)

    def get_parameter(self, name):
        return types.SimpleNamespace(value=self.params[name])

    def create_subscription(self, kind, topic, callback, qos, raw=False):
        self.subs[topic] = callback

    def create_publisher(self, kind, topic, qos):
        return self.pubs.setdefault(topic, Publisher())

    def create_timer(self, period, callback):
        return None

    def get_logger(self):
        log = lambda text: None  # noqa: E731
        return types.SimpleNamespace(info=log, warning=log, error=log)


class Synchronizer:
    def __init__(self, subscribers, queue_size, slop):
        self.callback = None

    def registerCallback(self, callback):
        self.callback = callback


@pytest.fixture
def node(monkeypatch):
    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)

    for name in ("rclpy", "sensor_msgs", "orbbec_camera_msgs", "cognitus_msgs", "builtin_interfaces",
                 "geometry_msgs", "std_msgs"):
        module(name)
    module("std_msgs.msg", String=Message, Empty=Message)
    module("builtin_interfaces.msg", Time=Message)
    module("geometry_msgs.msg", Point=Message)
    module("rclpy.node", Node=Node)
    module("rclpy.qos", DurabilityPolicy=types.SimpleNamespace(TRANSIENT_LOCAL=1),
           ReliabilityPolicy=types.SimpleNamespace(RELIABLE=1), QoSProfile=lambda **k: k, qos_profile_sensor_data={})
    module("message_filters", ApproximateTimeSynchronizer=Synchronizer, Subscriber=lambda *a, **k: None)
    module("sensor_msgs.msg", CameraInfo=Message, Image=Message)
    module("orbbec_camera_msgs.msg", Extrinsics=Message)
    module("cognitus_msgs.msg", **{n: Message for n in ("ContextTag", "ObjectObservation", "SceneGraph",
                                                       "SpatialRelation", "SupportEdge")})
    for name in ("cognitus_perception.registration_node", "cognitus_perception.conversions"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    node_module = importlib.import_module("cognitus_perception.registration_node")
    clock = types.SimpleNamespace(t=100.0)
    monkeypatch.setattr(node_module.time, "monotonic", lambda: clock.t)
    Node.overrides = {"max_rate_hz": 2.0}

    def make(rotation=np.eye(3)):
        n = node_module.RegistrationNode()
        k = [48.0, 0.0, 31.5, 0.0, 48.0, 19.5, 0.0, 0.0, 1.0]
        n.subs["/dabai/color/camera_info"](Message(k=k, d=[0.0] * 5, width=64, height=40,
                                                   distortion_model="plumb_bob"))
        n.subs["/dabai/depth/camera_info"](Message(k=k, d=[0.0] * 5, width=64, height=40))
        n.subs["/dabai/depth_to_color"](Message(rotation=list(np.ravel(rotation)), translation=[-0.025, 0.0, 0.0]))
        n.clock = clock
        return n
    n = make()
    n.make = make
    yield n
    for name in ("cognitus_perception.registration_node", "cognitus_perception.conversions"):
        sys.modules.pop(name, None)


def pair(n, t, depth_late_s=0.012):
    """A colour/depth pair from the camera at time ``t`` (the depth image taken ``depth_late_s`` earlier)."""
    n.clock.t = t
    depth = np.full((40, 64), 1500, np.uint16)
    colour = np.zeros((40, 64, 3), np.uint8)
    n.sync.callback(Message(encoding="rgb8", data=colour.tobytes(), height=40, width=64, step=192, stamp=t,
                            header=types.SimpleNamespace(stamp=stamp(t))),
                    Message(encoding="16UC1", is_bigendian=0, data=depth.tobytes(), height=40, width=64, step=128,
                            header=types.SimpleNamespace(stamp=stamp(t - depth_late_s))))


def check(n):
    return json.loads(n.pubs["/cognitus/camera/check"].sent[-1].data)


def published(n):
    return [m.stamp for m in n.pubs["/camera/color/image_raw"].sent]


def test_only_pairs_perception_will_process_are_registered(node):
    pair(node, 100.0)
    assert published(node) == [100.0]                                    # nothing to wait for: at once
    assert node.pubs["/camera/depth/image_raw"].sent[0].encoding == "16UC1"
    pair(node, 100.07)
    node.subs["/cognitus/perception/ready"](None)                        # perception finished, but too soon
    pair(node, 100.33)
    assert published(node) == [100.0]
    pair(node, 100.53)                                                   # a period later: the newest pair
    assert published(node) == [100.0, 100.53]
    pair(node, 101.1)                                                    # perception is still on the last one
    assert published(node) == [100.0, 100.53]
    node.clock.t = 101.2
    node.subs["/cognitus/perception/ready"](None)                        # done: the waiting pair goes at once
    assert published(node) == [100.0, 100.53, 101.1]


def test_the_preview_follows_the_camera_only_while_someone_watches(node):
    Node.overrides = {"max_rate_hz": 2.0, "output.preview_topic": "/camera/color/preview", "preview_hz": 15.0}
    n = node.make()
    preview = n.pubs["/camera/color/preview"]
    pair(n, 100.0)
    assert preview.sent == []                                            # nobody watches: nothing is made
    preview.subscribers = 1
    for k in range(1, 16):
        pair(n, 100.0 + k / 15 + (0.004 if k % 2 else -0.004))          # the camera at 15 fps, a little jitter
    pair(n, 101.03)                                                      # too soon after the last picture
    seen = [m.header.stamp.sec + m.header.stamp.nanosec * 1e-9 for m in preview.sent]
    assert len(seen) == 15 and seen[-1] == pytest.approx(101.004)        # every picture, none twice as fast
    assert len(published(n)) <= 3                                        # the pairs keep perception's rate
    preview.sent.clear()
    for k in range(30):
        pair(n, 103.0 + k / 30)                                          # a camera at 30 fps: thinned to 15
    assert len(preview.sent) == 15


def test_a_silent_consumer_does_not_stop_the_camera(node):
    pair(node, 100.0)
    pair(node, 100.6)
    assert published(node) == [100.0]                                    # no graph yet
    pair(node, 101.0)                                                    # a second without one: published anyway
    assert published(node) == [100.0, 101.0]


def test_the_calibration_and_the_pairs_are_checked_for_the_console(node):
    assert check(node)["errors"] == [] and check(node)["baseline_mm"] == 25.0
    pair(node, 100.0)                                                    # the first pair is checked at once
    report = check(node)
    assert report["time_offset_ms"]["p50"] == pytest.approx(12.0, abs=0.1) and report["warnings"] == []
    assert set(report["alignment_px"]) == {"top left", "top right", "bottom left", "bottom right"}


def test_a_rotation_that_is_no_rotation_stops_registration(node):
    broken = node.make(rotation=np.diag([1.0, 1.0, 2.0]))
    assert broken.registration is None and check(broken)["errors"]
    pair(broken, 100.0)
    assert published(broken) == []
