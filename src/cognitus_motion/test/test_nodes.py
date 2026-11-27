"""The governor, mission manager and place manager nodes with ROS replaced by small stand-ins (nothing reaches a real
topic): the governor's activation, stop latch and watchdogs; the mission manager exploring by itself once the drop
check runs, a command going first, a stop ending both, an Activate starting afresh, a command that cannot start given
up with its reason, a goal reported reached counted only where the robot is, a look around as turns on the spot, an
approach's crawl, a recognised place ending a command and exploring going on afresh or ending; the place manager
following RTAB-Map's maps, holding the wheels while the robot is carried, and renaming a place; the drop detector
saying whether its check runs; no node polling QoS event handlers."""

import importlib
import json
import math
import sys
import types

from pathlib import Path

import pytest

PROFILE = str(Path(__file__).parent / "data" / "test_bot.yaml")      # a made-up robot: no robot model in the code


class Message:
    def __init__(self, data=None, **fields):
        self.data = data
        self.__dict__.update(fields)


def vector():
    return types.SimpleNamespace(x=0.0, y=0.0, z=0.0)


class Twist:
    def __init__(self):
        self.linear, self.angular = vector(), vector()


class Node:
    """rclpy's Node as far as the nodes use it (its read-only ``clients`` included, which a node must not shadow)."""

    overrides: dict = {}
    clients = property(lambda self: [])
    defaults = {"robot": PROFILE}

    ready_services = {"/cognitus/input/select", "/rtabmap/rtabmap/trigger_new_map", "/rtabmap/rtabmap/reset"}

    def __init__(self, name):
        self.params, self.subs, self.timers, self.published = {}, {}, [], {}
        self.clock_s = 100.0
        self.logged = []
        self.called = {}                    # service name -> requests
        self.services = {}                  # service name -> callback
        self.events = []                    # the QoS event callbacks of every publisher and subscription

    def declare_parameter(self, name, default):
        self.params[name] = self.overrides.get(name, self.defaults.get(name, default))

    def get_parameter(self, name):
        return types.SimpleNamespace(value=self.params[name])

    def create_publisher(self, kind, topic, qos, event_callbacks=None):
        self.events.append(event_callbacks)
        out = self.published.setdefault(topic, [])
        return types.SimpleNamespace(publish=out.append)

    def create_subscription(self, kind, topic, callback, qos, raw=False, event_callbacks=None):
        self.events.append(event_callbacks)
        self.subs.setdefault(topic, []).append(callback)

    def create_timer(self, period, callback):
        self.timers.append(callback)

    def create_client(self, kind, name):
        calls = self.called.setdefault(name, [])
        return types.SimpleNamespace(service_is_ready=lambda: name in self.ready_services, call_async=calls.append)

    def create_service(self, kind, name, callback):
        self.services[name] = callback

    def get_clock(self):
        return types.SimpleNamespace(now=lambda: types.SimpleNamespace(nanoseconds=int(self.clock_s * 1e9),
                                                                       to_msg=lambda: None))

    def get_logger(self):
        log = self.logged.append
        return types.SimpleNamespace(info=log, warning=log, error=log)

    def send(self, topic, msg):
        for callback in list(self.subs.get(topic, [])):
            callback(msg)

    def tick(self, seconds=0.05):
        self.clock_s += seconds
        for timer in self.timers:
            timer()


class GridMessage(Message):
    """nav_msgs/OccupancyGrid as the drop detector fills it."""

    def __init__(self, **fields):
        super().__init__(header=types.SimpleNamespace(), info=types.SimpleNamespace(
            origin=types.SimpleNamespace(position=types.SimpleNamespace(), orientation=types.SimpleNamespace())))
        self.__dict__.update(fields)


class PlaceMessage(Message):
    """cognitus_msgs/Place as the nodes use it."""

    RECOGNISING, KNOWN, NEW, MOVED = 1, 2, 3, 4

    def __init__(self, **fields):
        super().__init__(header=types.SimpleNamespace(), state=0, id="", name="", explored=False, aliases=[])
        self.__dict__.update(fields)


class TfBuffer:
    """The robot's pose in every frame asked for, as the test sets it: ``frames`` places a frame on its own (keyed by
    the frame, or by ``(target, source)`` for one transform only),
    ``missing`` frames have no transform, one asked for at a time before ``kept_from`` is no longer kept; every
    transform is stamped by ``clock`` (the node's, as the test runs it)."""

    pose = (0.0, 0.0, 0.0)
    frames: dict = {}
    missing: set = set()
    kept_from = 0.0
    clock = staticmethod(lambda: 0.0)

    def lookup_transform(self, target, source, when):
        stamp = getattr(when, "nanoseconds", 0) * 1e-9
        if source in TfBuffer.missing or 0.0 < stamp < TfBuffer.kept_from:
            raise LookupError(f"no transform {target} -> {source}")
        x, y, yaw = TfBuffer.frames.get((target, source), TfBuffer.frames.get(source, TfBuffer.pose))
        now = TfBuffer.clock()
        return types.SimpleNamespace(header=types.SimpleNamespace(stamp=types.SimpleNamespace(
            sec=int(now), nanosec=int(round((now % 1) * 1e9)))), transform=types.SimpleNamespace(
            translation=types.SimpleNamespace(x=x, y=y),
            rotation=types.SimpleNamespace(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))))


class Goal:
    """A Nav2 goal as the action server would handle it: accepted, then finished when the test says so."""

    def __init__(self, kind, msg):
        self.kind, self.msg, self.cancelled = kind, msg, False
        self.accepted = True
        self._accepted, self._result = [], []

    # the client side the node sees
    def add_done_callback(self, callback):
        self._accepted.append(callback)

    def result(self):
        return self

    def cancel_goal_async(self):
        self.cancelled = True

    def get_result_async(self):
        return types.SimpleNamespace(add_done_callback=self._result.append)

    # the server side the test drives
    def accept(self):
        for callback in self._accepted:
            callback(self)

    def finish(self, status=4, arrived=True):
        """The action ends with ``status``; a navigation that succeeded leaves the robot at its goal, unless the test
        has it report a goal reached without moving (``arrived=False``)."""
        if status == 4 and arrived and self.kind == "navigate_to_pose":
            p, q = self.msg.pose.pose.position, self.msg.pose.pose.orientation
            TfBuffer.pose = (p.x, p.y, 2 * math.atan2(q.z, q.w))
        for callback in self._result:
            callback(types.SimpleNamespace(result=lambda: types.SimpleNamespace(status=status)))


class ActionClient:
    goals: list = []

    def __init__(self, node, kind, name):
        self.name = name

    def server_is_ready(self):
        return True

    def send_goal_async(self, msg):
        ActionClient.goals.append(Goal(self.name, msg))
        return ActionClient.goals[-1]


@pytest.fixture
def ros(monkeypatch):
    ActionClient.goals = []
    TfBuffer.pose, TfBuffer.frames, TfBuffer.missing, TfBuffer.kept_from = (0.0, 0.0, 0.0), {}, set(), 0.0
    TfBuffer.clock = staticmethod(lambda: 0.0)
    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)

    kind = lambda name: type(name, (Message,), {})  # noqa: E731
    module("rclpy", init=lambda **k: None, spin=lambda node: None, ok=lambda: False, shutdown=lambda: None)
    module("rclpy.node", Node=Node)
    module("rclpy.qos", DurabilityPolicy=types.SimpleNamespace(TRANSIENT_LOCAL=1),
           ReliabilityPolicy=types.SimpleNamespace(RELIABLE=1, BEST_EFFORT=2), QoSProfile=lambda **k: k,
           qos_profile_sensor_data={})
    module("rclpy.qos_event", PublisherEventCallbacks=lambda **k: k, SubscriptionEventCallbacks=lambda **k: k)
    for name in ("geometry_msgs", "nav_msgs", "sensor_msgs", "std_msgs", "cognitus_msgs"):
        module(name)
    module("geometry_msgs.msg", Twist=Twist, PolygonStamped=kind("PolygonStamped"))
    module("nav_msgs.msg", Odometry=kind("Odometry"), OccupancyGrid=GridMessage)
    module("sensor_msgs.msg", CameraInfo=kind("CameraInfo"), Image=kind("Image"), LaserScan=kind("LaserScan"),
           PointCloud2=kind("PointCloud2"), Imu=kind("Imu"))
    module("std_msgs.msg", Bool=kind("Bool"), Empty=kind("Empty"), String=kind("String"), UInt32=kind("UInt32"))
    module("cognitus_msgs.msg", SceneGraph=kind("SceneGraph"), Place=PlaceMessage)
    module("cognitus_msgs.srv", SelectInput=types.SimpleNamespace(Request=lambda source: source),
           PlaceCommand=types.SimpleNamespace(Request=type("Request", (), {"RENAME": "rename",
                                                                           "FORGET_ALL": "forget_all"})))
    module("rtabmap_msgs")
    module("rtabmap_msgs.msg", MapData=kind("MapData"))
    module("std_srvs")
    module("std_srvs.srv", Empty=types.SimpleNamespace(Request=lambda: "empty"),
           Trigger=types.SimpleNamespace(Request=lambda: "trigger"))
    # the mission and place managers': transforms, Nav2's actions, RTAB-Map's services
    module("tf2_ros", Buffer=TfBuffer, TransformListener=lambda buffer, node: None)
    module("rclpy.time", Time=lambda **when: types.SimpleNamespace(nanoseconds=when.get("nanoseconds", 0)))
    module("rclpy.action", ActionClient=ActionClient)
    goal = lambda **fields: (lambda: types.SimpleNamespace(**{k: v() for k, v in fields.items()}))   # noqa: E731
    pose = lambda: types.SimpleNamespace(header=types.SimpleNamespace(), pose=types.SimpleNamespace(   # noqa: E731
        position=types.SimpleNamespace(), orientation=types.SimpleNamespace()))
    module("nav2_msgs")
    module("nav2_msgs.msg", CostmapFilterInfo=lambda **k: types.SimpleNamespace(header=types.SimpleNamespace(), **k))
    module("sensor_msgs_py", point_cloud2=types.SimpleNamespace(create_cloud_xyz32=lambda header, points: points))
    module("nav2_msgs.action", NavigateToPose=types.SimpleNamespace(Goal=goal(pose=pose)),
           BackUp=types.SimpleNamespace(Goal=goal(target=types.SimpleNamespace, speed=float,
                                                  time_allowance=object)))
    module("builtin_interfaces")
    module("builtin_interfaces.msg", Duration=lambda sec: sec)
    for name in ("cognitus_motion.ros", "cognitus_motion.governor_node", "cognitus_motion.mission_node",
                 "cognitus_motion.place_node", "cognitus_motion.drop_node", "cognitus_motion.nav_supervisor"):
        sys.modules.pop(name, None)
    return types.SimpleNamespace(governor=importlib.import_module("cognitus_motion.governor_node"),
                                 missions=importlib.import_module("cognitus_motion.mission_node"),
                                 places=importlib.import_module("cognitus_motion.place_node"),
                                 drops=importlib.import_module("cognitus_motion.drop_node"),
                                 supervisor=importlib.import_module("cognitus_motion.nav_supervisor"))


def feed(node, linear=0.0, angular=0.0, skip=""):
    """Every input of the governor, fresh (``skip``: a topic left out), and a request (the robot activated)."""
    node.send("/cognitus/robot/active", Message(True))
    node.send("/cognitus/base/state", Message(json.dumps({"drive": "differential", "commanded": True})))
    for topic in ("/odom", "/odometry/filtered", "/scan_filtered", "/cognitus/depth/points",
                  "/cognitus/drop/points"):
        if topic != skip:
            node.send(topic, scene(node.now()))             # watched by the stamps of their data (raw)
    t = Twist()
    t.linear.x, t.angular.z = linear, angular
    node.send("/cognitus/motion/request", t)


def governor(ros):
    """The governor as it starts beside a running brain: the first activation sample is the brain's latched state."""
    node = ros.governor.GovernorNode()
    node.send("/cognitus/robot/active", Message(False))
    return node


def sent(node):
    return [(m.linear.x, m.angular.z) for m in node.published["/cognitus/base/cmd_vel"]]


def test_the_motion_nodes_have_no_qos_event_handler_to_poll(ros):
    for node in (ros.governor.GovernorNode(), ros.missions.MissionNode(), ros.places.PlaceNode()):
        assert node.events and all(e == {"use_default_callbacks": False} for e in node.events)


def test_the_drop_detector_says_when_its_check_runs_and_when_it_has_stopped(ros, monkeypatch):
    node = ros.drops.DropNode(TfBuffer())
    checking = lambda: [m.data for m in node.published["/cognitus/drop/checking"]]     # noqa: E731
    assert checking() == [False]
    node.send("/cognitus/depth/small/camera_info", Message(k=[100.0, 0, 80.0, 0, 100.0, 60.0, 0, 0, 1]))
    node.send("/cognitus/camera/mount", Message(json.dumps({"state": "set", "source": "floor", "pitch_deg": 30.0,
                                                            "roll_deg": 0.0, "height_m": 0.2})))
    stamp = lambda t: types.SimpleNamespace(sec=int(t), nanosec=int(round((t % 1) * 1e9)))   # noqa: E731
    image = Message(encoding="16UC1", is_bigendian=False, height=120, width=160, step=320, data=bytes(320 * 120),
                    header=types.SimpleNamespace(stamp=stamp(node.clock_s)))   # nothing measured: no edge, checked
    node.send("/cognitus/depth/small/image_raw", image)
    assert node.published["/cognitus/drop/points"] == [[]] and checking() == [False, True]
    node.tick(0.8)
    assert checking() == [False, True]                                   # sent on a change only
    node.tick(0.5)
    assert checking() == [False, True, False]                            # no image checked taken within a second
    image.header.stamp = stamp(node.clock_s - 2.0)                       # one taken two seconds ago, come late
    node.send("/cognitus/depth/small/image_raw", image)
    assert checking() == [False, True, False]                            # an old image is no check now


def test_the_drop_check_stops_while_the_floor_contradicts_the_camera_mount_or_it_is_not_measured(ros):
    node = ros.drops.DropNode(TfBuffer())
    node.send("/cognitus/depth/small/camera_info", Message(k=[100.0, 0, 80.0, 0, 100.0, 60.0, 0, 0, 1]))
    stamp = types.SimpleNamespace(sec=int(node.clock_s), nanosec=0)
    image = Message(encoding="16UC1", is_bigendian=False, height=120, width=160, step=320, data=bytes(320 * 120),
                    header=types.SimpleNamespace(stamp=stamp))
    mount = {"pitch_deg": 30.0, "roll_deg": 0.0, "height_m": 0.2}
    checked = lambda: len(node.published.get("/cognitus/drop/points", []))      # noqa: E731
    for state, source, contradicted, checks in (("measuring", "profile", False, False), ("set", "floor", False, True),
                                                ("measuring", "floor", True, False),    # again, after a drift
                                                ("contradicted", "floor", True, False),
                                                ("set", "floor", False, True), ("set", "manual", False, True)):
        node.send("/cognitus/camera/mount", Message(json.dumps(dict(mount, state=state, source=source,
                                                                    contradicted=contradicted))))
        before = checked()
        node.send("/cognitus/depth/small/image_raw", image)
        assert (checked() > before) == checks, (state, source)
    node.send("/cognitus/camera/mount", Message(json.dumps({"state": "none"})))   # the camera is not the input
    node.send("/cognitus/depth/small/image_raw", image)
    assert node.up is not None                                                   # the last mount stays


def test_the_governor_node_sends_zero_unless_enabled(ros):
    node = governor(ros)
    for _ in range(10):
        feed(node, 0.2)
        node.tick()
    assert set(sent(node)) == {(0.0, 0.0)}
    assert json.loads(node.published["/cognitus/motion/governor"][-1].data)["reason"] == "disabled"


def test_the_governor_node_holds_the_robot_until_it_is_activated_and_sleep_stops_it(ros, monkeypatch):
    monkeypatch.setattr(Node, "overrides", {"enabled": True})
    node = governor(ros)
    for _ in range(20):
        feed(node, 0.2)
        node.send("/cognitus/robot/active", Message(False))      # nobody pressed Activate
        node.tick()
    assert set(sent(node)) == {(0.0, 0.0)}
    assert json.loads(node.published["/cognitus/motion/governor"][-1].data)["reason"] == "not activated"
    for _ in range(20):
        feed(node, 0.2)
        node.tick()
    assert sent(node)[-1][0] > 0.1
    node.send("/cognitus/robot/active", Message(False))           # Sleep
    assert sent(node)[-1] == (0.0, 0.0)


def test_the_governor_node_drives_when_enabled_and_the_stop_latch_holds(ros, monkeypatch):
    monkeypatch.setattr(Node, "overrides", {"enabled": True})
    node = governor(ros)
    for _ in range(20):
        feed(node, 0.2)
        node.tick()
    assert sent(node)[-1][0] == pytest.approx(0.2)
    node.send("/cognitus/motion/stop", Message(True))
    assert sent(node)[-1] == (0.0, 0.0)                      # at once, before the next tick
    for _ in range(5):
        feed(node, 0.2)
        node.tick()
    assert sent(node)[-1] == (0.0, 0.0) and "stop was asked" in json.loads(
        node.published["/cognitus/motion/governor"][-1].data)["reason"]
    node.send("/cognitus/motion/plan", plan_msg(node, "turn", angle_deg=90))   # a person asked after the stop
    for _ in range(20):
        feed(node, 0.2)
        node.tick()
    assert sent(node)[-1][0] > 0.1
    n = len(sent(node))
    node.halt()
    assert sent(node)[n:] == [(0.0, 0.0)] * 5
    last = json.loads(node.published["/cognitus/motion/governor"][-1].data)   # its last word: no governor
    assert not last["enabled"] and not last["active"] and last["reason"] == "the governor stopped"
    node.send("/cognitus/motion/stop", Message(True))
    node.send("/cognitus/robot/active", Message(False))       # Sleep, then Activate: a fresh start
    for _ in range(20):
        feed(node, 0.2)
        node.tick()
    assert sent(node)[-1][0] > 0.1


def odom(x, y, yaw, t):
    q = types.SimpleNamespace(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))
    stamp = types.SimpleNamespace(sec=int(t), nanosec=int(round((t - int(t)) * 1e9)))
    return Message(header=types.SimpleNamespace(stamp=stamp),
                   pose=types.SimpleNamespace(pose=types.SimpleNamespace(position=types.SimpleNamespace(x=x, y=y),
                                                                         orientation=q)))


@pytest.mark.parametrize("silent, reason", [("/cognitus/depth/points", "no depth camera"),
                                            ("/cognitus/drop/points", "no drop check")])
def test_the_governor_node_stops_forward_motion_when_the_depth_cloud_or_the_drop_check_falls_silent(
        ros, monkeypatch, silent, reason):
    monkeypatch.setattr(Node, "overrides", {"enabled": True})
    node = governor(ros)
    for _ in range(20):
        feed(node, 0.2)
        node.tick()
    assert sent(node)[-1][0] > 0.1
    for _ in range(20):                                      # one source stops; everything else goes on
        node.send("/cognitus/base/state", Message(json.dumps({"drive": "differential", "commanded": True})))
        for topic in ("/odom", "/odometry/filtered", "/scan_filtered", "/cognitus/depth/points",
                      "/cognitus/drop/points"):
            if topic != silent:
                node.send(topic, scene(node.now()))
        t = Twist()
        t.linear.x = 0.2
        node.send("/cognitus/motion/request", t)
        node.tick()
    assert sent(node)[-1] == (0.0, 0.0)
    assert json.loads(node.published["/cognitus/motion/governor"][-1].data)["reason"] == reason


def test_the_governor_node_watches_the_base_status_at_the_profile_s_rate(ros, monkeypatch):
    monkeypatch.setattr(Node, "overrides", {"enabled": True})
    node = governor(ros)
    assert node.governor.config.status_timeout == pytest.approx(3 * 0.5)    # three periods of a 2 Hz status


def grid_with_a_doorway(ros):
    """A free room with a doorway onto the unknown (cf. test_frontiers), as RTAB-Map's map message."""
    import numpy as np
    d = np.full((30, 30), -1, dtype=np.int16)
    d[5:25, 5:25] = 0
    d[5, 5:25] = d[24, 5:25] = d[5:25, 5] = d[5:25, 24] = 100
    d[11:19, 24] = 0
    info = types.SimpleNamespace(width=30, height=30, resolution=0.05,
                                 origin=types.SimpleNamespace(position=types.SimpleNamespace(x=-0.75, y=-0.75)))
    return Message(info=info, data=d.ravel().tolist())


def place(state, id="place-1", explored=False):
    """The place manager's message (cognitus_msgs/Place): 2 known, 3 new, 1 finding out, 4 carried."""
    return Message(state=state, id=id, name="", explored=explored, aliases=[])


class Inline:
    """The mission manager's thread pool for its choice of the next view, running what it is given at once."""

    def submit(self, fn, *args):
        from concurrent.futures import Future
        future = Future()
        try:
            future.set_result(fn(*args))
        except Exception as e:                    # noqa: BLE001 - the future carries it, as the pool's would
            future.set_exception(e)
        return future

    def shutdown(self, **_):
        pass


class Held(Inline):
    """A pool whose jobs wait until the test lets the oldest run (a choice still being made)."""

    def __init__(self):
        self.jobs = []

    def submit(self, fn, *args):
        from concurrent.futures import Future
        self.jobs.append((Future(), fn, args))
        return self.jobs[-1][0]

    def release(self):
        future, fn, args = self.jobs.pop(0)
        future.set_result(fn(*args))


def missions(ros, tmp_path, monkeypatch, mapped=False):
    """The mission manager ready to move: navigation up, the camera the input, the drop check running, in a place
    (``mapped``: one explored to its end, else a new one); its next view chosen as it is asked."""
    node = ros.missions.MissionNode()
    node._planning = Inline()
    TfBuffer.clock = staticmethod(lambda: node.clock_s)               # transforms stamped as they are read
    node.send("/cognitus/robot/active", Message(False))            # the brain's latched state, before any Activate
    node.send("/cognitus/navigation/state", Message(json.dumps({"drive": "differential", "state": "ready"})))
    node.send("/cognitus/base/state", Message(json.dumps({"drive": "differential", "commanded": True})))
    node.send("/cognitus/input/active", Message(json.dumps({"input": "camera", "max_turn_rate": 0.3})))
    node.send("/map", grid_with_a_doorway(ros))
    node.send("/cognitus/drop/checking", Message(True))       # the drop check runs
    node.send("/cognitus/motion/governor", Message(json.dumps({"enabled": True})))   # the wheels can turn
    node.send("/cognitus/place", place(2, "place-1", explored=True) if mapped else place(3, "place-2"))
    return node


def activate(node):
    """The screen's Activate: the Console's event, then the brain's latched state."""
    node.send("/cognitus/console/activate", Message())
    node.send("/cognitus/robot/active", Message(True))


def state(node, outcome=False):
    """The mission manager's last message (``outcome``: the last one that is not a plain state), its time left out."""
    sent = [json.loads(m.data) for m in node.published["/cognitus/motion/state"]]
    if outcome:
        sent = [m for m in sent if m["state"] not in ("idle", "exploring") or m.get("said")]
    return {k: v for k, v in sent[-1].items() if k != "t"}


def yaw(goal):
    """The heading of a NavigateToPose goal."""
    q = goal.msg.pose.pose.orientation
    return 2 * math.atan2(q.z, q.w)


def test_with_the_wheels_off_nothing_starts_nor_is_announced_and_a_place_is_explored_only_after_real_motion(
        ros, tmp_path, monkeypatch):
    node = missions(ros, tmp_path, monkeypatch)
    node.send("/cognitus/motion/governor", Message(json.dumps({"enabled": False})))     # the governor holds them
    activate(node)
    node.tick()
    assert "/cognitus/motion/state" not in node.published or state(node)["state"] != "exploring"
    assert ActionClient.goals == []
    node.send("/cognitus/motion/governor", Message(json.dumps({"enabled": True})))      # switched on: now
    assert state(node)["state"] == "exploring"
    node._driven, node._turned = 0.2, 0.5                         # it drove 0.2 m and turned 0.5 rad, no more
    node._explored()
    assert state(node)["state"] == "failed" and "haven't looked around" in state(node)["reason"]


def test_activated_in_a_new_place_the_robot_explores_it_and_says_so(ros, tmp_path, monkeypatch):
    from cognitus_motion.commands import Command, plan_to_json, validate
    node = missions(ros, tmp_path, monkeypatch)
    node.send("/cognitus/motion/plan", Message(plan_to_json(validate(Command("turn", angle_deg=90), []))))
    node.tick()
    assert ActionClient.goals == [] and not node.published["/cognitus/motion/cmd"]   # not activated: nothing
    activate(node)
    assert state(node)["state"] == "exploring" and "look around" in state(node)["said"]
    node.tick()
    assert [g.kind for g in ActionClient.goals] == ["navigate_to_pose"]  # the next-best view: one it can reach
    view = ActionClient.goals[0]                                         # and turn in
    p, grid = view.msg.pose.pose.position, node.grid
    assert node.explorer.reach(grid, (0.0, 0.0)).views[int((p.y - grid.origin[1]) / 0.05),
                                                       int((p.x - grid.origin[0]) / 0.05)]
    assert [a.kind for a in node.run.actions] == ["navigate", "look", "rotate", "look"]  # nothing seen yet: one
    assert node.run.actions[2].rate == pytest.approx(0.8 * 0.3)          # sweep, slower than perception's turn limit,
    view.accept()                                                        # and a look at its end
    view.finish()
    node.send("/cognitus/scene_graph", scene(node.clock_s + 0.5))        # a frame taken standing still there
    for _ in range(10):                                                  # Nav2's velocity smoother sends its zeros
        node.tick(0.05)                                                  # for a second after a goal: no turn yet
    assert not node.published["/cognitus/motion/cmd"]
    node.tick(0.6)
    assert node.published["/cognitus/motion/cmd"][-1].angular.z == pytest.approx(0.8 * 0.3)
    mapped = missions(ros, tmp_path / "other", monkeypatch, mapped=True)
    activate(mapped)
    mapped.tick()
    assert len(ActionClient.goals) == 1                                  # a place explored: no exploring by itself


def test_exploring_waits_for_the_drop_check_and_gives_up_without_it(ros, tmp_path, monkeypatch):
    node = missions(ros, tmp_path, monkeypatch)
    node.send("/cognitus/drop/checking", Message(False))                 # the drop check has stopped
    activate(node)
    for _ in range(50):
        node.tick(0.1)
    assert ActionClient.goals == [] and state(node)["state"] == "exploring"
    for _ in range(60):
        node.tick(0.1)
    assert ActionClient.goals == [] and not node.arbiter.exploring
    assert state(node)["state"] == "failed" and "floor" in state(node)["reason"]


def test_exploring_waits_while_the_camera_mount_is_measured_again(ros, tmp_path, monkeypatch):
    node = missions(ros, tmp_path, monkeypatch)
    node.send("/cognitus/drop/checking", Message(False))                 # stopped for the measurement
    node.send("/cognitus/camera/mount", Message(json.dumps({"state": "measuring"})))
    activate(node)
    for _ in range(300):                                                 # longer than a wait for the drop check
        node.tick(0.1)
    assert ActionClient.goals == [] and node.arbiter.exploring and state(node)["state"] == "exploring"
    node.send("/cognitus/camera/mount", Message(json.dumps({"state": "set"})))
    node.send("/cognitus/drop/checking", Message(True))
    node.tick()
    assert ActionClient.goals and ActionClient.goals[-1].kind == "navigate_to_pose"     # goes on after it


def test_a_command_goes_before_exploring_which_goes_on_after_it_and_stop_ends_both(ros, tmp_path, monkeypatch):
    from cognitus_motion.commands import Command, plan_to_json, validate
    node = missions(ros, tmp_path, monkeypatch)
    activate(node)
    node.tick()
    exploring = ActionClient.goals[-1]
    exploring.accept()
    TfBuffer.pose = (0.5, 0.0, 0.0)
    node.send("/cognitus/motion/plan", Message(plan_to_json(validate(Command("return_home"), []))))
    node.tick()
    node.tick()
    assert exploring.cancelled and ActionClient.goals[-1].kind == "navigate_to_pose"
    home = ActionClient.goals[-1]
    assert (home.msg.pose.pose.position.x, home.msg.pose.pose.position.y) == (0.0, 0.0)   # where the map began
    home.accept()
    home.finish()
    assert state(node) == {"state": "done", "command": "go_home", "target": ""}
    node.tick()
    assert ActionClient.goals[-1].kind == "navigate_to_pose"             # exploring goes on
    ActionClient.goals[-1].accept()
    node.send("/cognitus/motion/stop", Message(True))
    assert ActionClient.goals[-1].cancelled
    node.tick()
    node.tick()
    assert ActionClient.goals[-1].cancelled and not node.arbiter.exploring       # paused until asked again


def test_an_approach_ends_with_a_crawl_of_the_distance_measured_or_where_the_collision_monitor_stops_it(
        ros, tmp_path, monkeypatch):
    from cognitus_motion.commands import Command, Target, plan_to_json, validate
    node = missions(ros, tmp_path, monkeypatch, mapped=True)
    activate(node)
    box = Target("box#1", "box", True, 0.0, 0.40, 0.0, world=(0.40, 0.0))     # already inside the camera's gap
    node.send("/cognitus/motion/plan", Message(plan_to_json(validate(Command("approach", "box", distance_m=0.02),
                                                                     [box], pose=(0.0, 0.0, 0.0)))))
    for _ in range(5):
        node.tick()
    crawl = [m.linear.x for m in node.published["/cognitus/motion/cmd"]]
    assert ActionClient.goals == [] and crawl and all(v == pytest.approx(0.03) for v in crawl)
    for k in range(30):                                                  # the monitor holds it: no progress
        node.tick()
    assert node.published["/cognitus/motion/cmd"][-1].linear.x == 0.0
    assert state(node) == {"state": "done", "command": "approach", "target": "box#1"}
    node.send("/cognitus/motion/plan", Message(plan_to_json(validate(Command("approach", "box", distance_m=0.02),
                                                                     [box], pose=(0.0, 0.0, 0.0)))))
    node.tick()
    for k in range(1, 40):                                               # nothing in the monitor's way: it goes
        TfBuffer.pose = (0.01 * k, 0.0, 0.0)                             # on until the gap measured
        node.tick()
        if state(node)["state"] == "done":
            break
    assert 0.01 * k == pytest.approx(0.40 - 0.02, abs=0.011)                    # odometry steps of 1 cm
    assert node.published["/cognitus/motion/cmd"][-1].linear.x == 0.0


def test_an_approach_s_crawl_starts_from_where_navigation_stopped_and_faces_the_object_first(
        ros, tmp_path, monkeypatch):
    from cognitus_motion.commands import Command, Target, plan_to_json, validate
    node = missions(ros, tmp_path, monkeypatch, mapped=True)
    activate(node)
    box = Target("box#1", "box", True, 0.0, 1.20, 0.0, world=(1.20, 0.0))     # straight ahead, 1.2 m
    plan = validate(Command("approach", "box", distance_m=0.02), [box], pose=(0.0, 0.0, 0.0))
    node.send("/cognitus/motion/plan", Message(plan_to_json(plan)))
    node.tick()
    goal = ActionClient.goals[-1]
    assert goal.kind == "navigate_to_pose" and plan.steps[0].limit == pytest.approx(0.43)
    goal.accept()
    TfBuffer.pose = (0.69, 0.0, 0.0)                     # navigation stopped 6 cm short of its goal, within tolerance
    goal.finish(arrived=False)
    for k in range(1, 80):                               # the crawl: odometry steps of 1 cm
        node.tick()
        if state(node)["state"] == "done":
            break
        if node.published["/cognitus/motion/cmd"] and node.published["/cognitus/motion/cmd"][-1].linear.x > 0:
            TfBuffer.pose = (TfBuffer.pose[0] + 0.01, 0.0, 0.0)
    assert TfBuffer.pose[0] == pytest.approx(1.20 - 0.02, abs=0.011)     # the gap asked, not 6 cm more
    node.send("/cognitus/motion/plan", Message(plan_to_json(validate(Command("approach", "box", distance_m=0.02),
                                                                     [box], pose=(0.0, 0.0, 0.0)))))
    TfBuffer.pose = (0.0, 0.0, 0.0)
    node.tick()
    goal = ActionClient.goals[-1]
    goal.accept()
    TfBuffer.pose = (0.75, 0.0, 0.2)                     # at the goal, turned 11 degrees off the box
    goal.finish(arrived=False)
    for _ in range(30):
        node.tick()
    turn = [m for m in node.published["/cognitus/motion/cmd"] if m.angular.z != 0.0]
    assert turn and turn[-1].angular.z < 0.0 and turn[-1].linear.x == 0.0   # it turns back to face the box



def test_an_approach_left_off_its_line_too_close_to_something_to_turn_crawls_as_it_stands(
        ros, tmp_path, monkeypatch):
    from cognitus_motion.commands import Command, Target, plan_to_json, validate
    node = missions(ros, tmp_path, monkeypatch, mapped=True)
    activate(node)
    box = Target("box#1", "box", True, 0.0, 1.20, 0.0, world=(1.20, 0.0))
    node.send("/cognitus/motion/plan", Message(plan_to_json(validate(Command("approach", "box", distance_m=0.02),
                                                                     [box], pose=(0.0, 0.0, 0.0)))))
    node.tick()
    goal = ActionClient.goals[-1]
    goal.accept()
    TfBuffer.pose = (0.75, 0.0, 0.2)                     # 11 degrees off the box ...
    monkeypatch.setattr(node, "_turn_refused", lambda: "There's something too close to me to turn here.")
    goal.finish(arrived=False)                           # ... and too close to something to turn
    for _ in range(30):
        node.tick()
    sent = node.published["/cognitus/motion/cmd"]
    assert sent and all(m.angular.z == 0.0 for m in sent) and any(m.linear.x > 0.0 for m in sent)   # as before

def test_an_activate_lifts_a_stop_and_a_command_that_cannot_start_is_given_up_with_its_reason(
        ros, tmp_path, monkeypatch):
    from cognitus_motion.commands import Command, plan_to_json, validate
    node = missions(ros, tmp_path, monkeypatch, mapped=True)
    activate(node)
    node.send("/cognitus/motion/stop", Message(True))
    node.send("/cognitus/robot/active", Message(False))                  # Sleep ...
    activate(node)  # ... and Activate: a fresh start
    TfBuffer.pose = (0.5, 0.0, 0.0)
    node.send("/cognitus/motion/plan", Message(plan_to_json(validate(Command("return_home"), []))))
    node.tick()
    assert ActionClient.goals[-1].kind == "navigate_to_pose"
    ActionClient.goals[-1].accept()
    ActionClient.goals[-1].finish()
    TfBuffer.pose = (0.5, 0.0, 0.0)
    node.send("/cognitus/motion/plan", Message(plan_to_json(validate(Command("return_home"), []))))
    node.tick()
    assert len(ActionClient.goals) == 2 and node.run is not None
    ActionClient.goals[-1].accept()
    node.send("/cognitus/input/active", Message(json.dumps({"input": "dataset"})))    # a recorded scene plays
    assert ActionClient.goals[-1].cancelled and node.run is None and node.arbiter.command is None   # given up
    assert state(node)["state"] == "failed" and "ask me again" in state(node)["reason"]
    node.send("/cognitus/motion/plan", Message(plan_to_json(validate(Command("return_home"), []))))
    assert state(node)["state"] == "failed" and "camera" in state(node)["reason"]   # planned on no camera: refused
    for _ in range(60):
        node.tick(0.1)
    assert node.arbiter.command is None and len(ActionClient.goals) == 2


def test_going_back_to_where_it_started_survives_a_recognised_place_but_not_being_carried(
        ros, tmp_path, monkeypatch):
    from cognitus_motion.commands import Command, plan_to_json, validate
    node = missions(ros, tmp_path, monkeypatch, mapped=True)
    TfBuffer.pose = (1.0, 0.5, 0.0)
    activate(node)                                                       # activated here
    TfBuffer.pose = (2.0, 0.5, 0.0)                                      # driven a metre ...
    TfBuffer.frames[("map", "base_link")] = (5.0, 3.0, math.pi / 2)      # ... and the place recognised: the map's
    node.send("/cognitus/motion/plan", Message(plan_to_json(validate(Command("return_home"), []))))   # frame moved
    node.tick()
    goal = ActionClient.goals[-1].msg.pose.pose
    assert (goal.position.x, goal.position.y) == (pytest.approx(5.0), pytest.approx(2.0))   # where it was activated
    assert yaw(ActionClient.goals[-1]) == pytest.approx(math.pi / 2)
    ActionClient.goals[-1].accept()
    node.send("/cognitus/place", place(4, ""))                           # lifted and carried
    node.send("/cognitus/place", place(2, "place-1", explored=True))
    node.send("/cognitus/motion/plan", Message(plan_to_json(validate(Command("return_home"), []))))
    node.tick()
    assert state(node)["state"] == "failed" and "where I started" in state(node)["reason"]


def test_a_goal_nav2_reports_reached_counts_only_where_the_robot_really_is(ros, tmp_path, monkeypatch):
    from cognitus_motion.commands import Command, plan_to_json, validate
    node = missions(ros, tmp_path, monkeypatch, mapped=True)
    activate(node)
    TfBuffer.pose = (0.5, 0.0, 0.0)
    node.send("/cognitus/motion/plan", Message(plan_to_json(validate(Command("return_home"), []))))
    node.tick()
    goal = ActionClient.goals[-1]
    goal.accept()
    goal.finish(arrived=False)                  # Nav2 Humble with a goal it could not transform: "reached" at once
    assert state(node) == {"state": "failed", "reason": "I couldn't get there.", "command": "go_home", "target": ""}
    assert any("reported reaching" in str(m) for m in node.logged)


def scene(stamp):
    """Perception's scene graph as the mission manager reads it: raw CDR bytes, its header's stamp first."""
    import struct
    return b"\x00\x01\x00\x00" + struct.pack("<iI", int(stamp), int(round((stamp % 1) * 1e9))) + b"\x00" * 8


def test_a_look_around_looks_where_it_stands_then_turns_once_all_round_slower_than_perception_s_limit(
        ros, tmp_path, monkeypatch):
    from cognitus_motion.commands import Command, plan_to_json, validate
    node = missions(ros, tmp_path, monkeypatch, mapped=True)
    activate(node)
    TfBuffer.pose = (0.0, 0.0, 0.0)
    node.send("/cognitus/motion/plan", Message(plan_to_json(validate(Command("look_around"), []))))
    node.tick()
    node.send("/cognitus/scene_graph", scene(node.clock_s))              # a frame taken before it stood still
    for _ in range(8):
        node.tick()
    assert not node.published["/cognitus/motion/cmd"]                    # still looking where it stands ...
    node.send("/cognitus/scene_graph", scene(node.clock_s))              # ... one taken still: the turn starts
    node.tick()
    for k in range(1, 400):
        TfBuffer.pose = (0.0, 0.0, 0.02 * k)                             # the base turns 0.02 rad a tick
        node.tick()
        if node.run.index == 2:
            break
    turned = [m.angular.z for m in node.published["/cognitus/motion/cmd"]]
    assert ActionClient.goals == [] and max(turned) == pytest.approx(0.8 * 0.3) and turned[-1] == 0.0
    assert 0.02 * k == pytest.approx(2 * math.pi, abs=0.08)              # once all round, no Nav2 goal per heading
    node.send("/cognitus/scene_graph", scene(node.clock_s + 0.5))        # a look at its end: its last frames
    node.tick(0.6)
    assert state(node)["state"] == "done"


def test_nothing_runs_while_the_robot_finds_its_place_or_is_carried_and_a_recognised_place_ends_a_command(
        ros, tmp_path, monkeypatch):
    from cognitus_motion.commands import Command, plan_to_json, validate
    home = lambda: Message(plan_to_json(validate(Command("return_home"), [])))            # noqa: E731
    TfBuffer.pose = (0.3, 0.0, 0.0)                                      # away from where the map began
    reported = lambda: [json.loads(m.data) for m in node.published["/cognitus/motion/state"]]   # noqa: E731
    node = missions(ros, tmp_path, monkeypatch, mapped=True)
    node.send("/cognitus/place", place(1, ""))                            # finding out where it is
    activate(node)
    node.send("/cognitus/motion/plan", home())
    node.tick()
    assert ActionClient.goals == []
    node.send("/cognitus/place", place(3, "place-7"))                     # not recognised: a new place
    assert state(node)["state"] == "exploring" and "don't know this place" in state(node)["said"]
    node.tick()
    first = ActionClient.goals[-1]                                       # the command first
    first.accept()
    node.send("/cognitus/place", place(2, "place-1", explored=False))    # recognised: the frame moved
    assert first.cancelled and node.arbiter.command is None
    assert reported()[-1]["state"] == "failed" and "ask me again" in reported()[-1]["reason"]
    node.tick()
    exploring = ActionClient.goals[-1]                                   # not explored to its end: it goes on,
    assert exploring is not first and exploring.kind == "navigate_to_pose"      # afresh in the new frame
    exploring.accept()
    node.send("/cognitus/place", place(4, ""))                            # lifted and carried
    node.tick()
    assert exploring.cancelled and node.run is None
    node.send("/cognitus/place", place(1, ""))                            # set down: finding out again
    node.send("/cognitus/motion/plan", home())                           # asked meanwhile: it waits ...
    node.tick()
    node.send("/cognitus/place", place(2, "place-1", explored=True))     # ... and its frame is gone
    assert node.arbiter.command is None and not node.arbiter.exploring
    assert [r["state"] for r in reported()[-2:]] == ["failed", "explored"]
    assert "seen all of it before" in reported()[-1]["said"]             # explored before: exploring ends
    goals = len(ActionClient.goals)
    node.tick()
    assert len(ActionClient.goals) == goals                              # nothing runs


def test_the_place_manager_follows_rtabmap_holds_the_wheels_while_carried_renames_and_forgets(ros, tmp_path,
                                                                                               monkeypatch):
    monkeypatch.setattr(Node, "overrides", {"data_dir": str(tmp_path), "recognise_s": 5.0})
    node = ros.places.PlaceNode()
    sent = node.published["/cognitus/place"]

    def graph(map_id, ids, new):
        node.send("/rtabmap/mapData", Message(nodes=[types.SimpleNamespace(id=i, map_id=map_id) for i in new],
                                              graph=types.SimpleNamespace(poses_id=ids)))

    def imu(seconds, z, x=0.0):
        for _ in range(int(seconds / 0.01)):
            node.clock_s += 0.01
            node.send("/imu", Message(header=types.SimpleNamespace(frame_id="imu_link"),
                                      linear_acceleration=types.SimpleNamespace(x=x, y=0.0, z=z),
                                      angular_velocity=types.SimpleNamespace(x=0.0, y=0.0, z=0.0)))

    graph(0, [1], [1])
    assert sent[-1].state == PlaceMessage.RECOGNISING and sent[-1].id == ""
    for _ in range(6):
        node.tick(1.0)
    assert sent[-1].state == PlaceMessage.NEW and sent[-1].id == "place-1"          # nothing recognised: new
    node.send("/cognitus/motion/state", Message(json.dumps({"state": "explored", "command": "explore",
                                                            "complete": False})))
    assert not sent[-1].explored                                                    # its time ran out: not to its end
    node.send("/cognitus/motion/state", Message(json.dumps({"state": "explored", "command": "explore",
                                                            "complete": True})))
    assert sent[-1].explored
    node.send("/cognitus/memory/forgotten", Message(0))                            # the brain never forgot
    assert sent[-1].explored
    node.send("/cognitus/memory/forgotten", Message(1))                            # forget everything
    assert not sent[-1].explored and sent[-1].id == "place-1"
    node.send("/cognitus/motion/state", Message(json.dumps({"state": "explored", "command": "explore",
                                                            "complete": True})))
    assert sent[-1].explored
    imu(1.0, z=8.0, x=5.6)                                                          # picked up: tilted 35 degrees
    assert node.published["/cognitus/motion/stop"][-1].data is True and sent[-1].state == PlaceMessage.MOVED
    imu(2.5, z=9.81)                                                                # set down, still
    assert node.called["/rtabmap/rtabmap/trigger_new_map"] and sent[-1].state == PlaceMessage.RECOGNISING
    graph(1, [5], [5])
    graph(1, [1, 5], [6])                                                           # recognised again
    assert sent[-1].state == PlaceMessage.KNOWN and sent[-1].id == "place-1" and sent[-1].explored
    request = types.SimpleNamespace(command="rename", id="place-1", name="Living room")
    response = node.services["/cognitus/place/command"](request, types.SimpleNamespace(ok=False, message=""))
    assert response.ok and sent[-1].name == "Living room"
    node.close()
    assert json.loads((tmp_path / "cognitus" / "places.json").read_text())["places"][0]["name"] == "Living room"
    request = types.SimpleNamespace(command="forget_all", id="", name="")
    assert node.services["/cognitus/place/command"](request, types.SimpleNamespace(ok=False, message="")).ok
    assert node.called["/rtabmap/rtabmap/reset"] and len(node.published["/cognitus/place/forgotten"]) == 1
    graph(2, [9], [9])
    for _ in range(6):
        node.tick(1.0)
    assert sent[-1].state == PlaceMessage.NEW and sent[-1].id == "place-2"          # a forgotten id never returns


def test_a_motion_process_started_into_an_activation_holds_still_until_a_person_asks(ros, tmp_path, monkeypatch):
    from cognitus_motion.commands import Command, plan_to_json, validate
    monkeypatch.setattr(Node, "overrides", {"enabled": True})
    node = ros.governor.GovernorNode()                      # a respawn: the brain's latched state is "activated"
    for _ in range(20):
        feed(node, 0.2)
        node.tick()
    assert set(sent(node)) == {(0.0, 0.0)} and "waiting for a person" in json.loads(
        node.published["/cognitus/motion/governor"][-1].data)["reason"]
    node.send("/cognitus/motion/plan", plan_msg(node, "turn", angle_deg=90))   # a person asked for motion
    for _ in range(20):
        feed(node, 0.2)
        node.tick()
    assert sent(node)[-1][0] == pytest.approx(0.2)
    monkeypatch.setattr(Node, "overrides", {})
    respawned = ros.missions.MissionNode()
    respawned.send("/cognitus/robot/active", Message(True))
    for topic, msg in (("/cognitus/navigation/state", Message(json.dumps({"drive": "differential", "state": "ready"}))),
                       ("/cognitus/input/active", Message(json.dumps({"input": "camera"}))),
                       ("/map", grid_with_a_doorway(ros)), ("/cognitus/drop/checking", Message(True)),
                       ("/cognitus/motion/governor", Message(json.dumps({"enabled": True}))),
                       ("/cognitus/place", place(3, "place-2"))):
        respawned.send(topic, msg)
    respawned.tick()
    assert ActionClient.goals == []                         # a new place, yet no exploring decided on its own
    TfBuffer.pose = (0.3, 0.0, 0.0)
    respawned.send("/cognitus/motion/plan", plan_msg(respawned, "return_home"))   # asked: the latch lifts, but ...
    respawned.tick()
    assert ActionClient.goals == [] and "where I started" in state(respawned)["reason"]   # ... a restart's own place
    respawned.send("/cognitus/motion/plan", plan_msg(respawned, "back_off"))      # is not where it started
    respawned.tick()
    assert [g.kind for g in ActionClient.goals] == ["backup"]


def test_a_voice_wake_lets_a_person_command_but_explores_nothing_of_its_own(ros, tmp_path, monkeypatch):
    from cognitus_motion.commands import Command, plan_to_json, validate
    node = missions(ros, tmp_path, monkeypatch)                          # a new place, everything ready
    node.send("/cognitus/robot/active", Message(True))                   # "Hey Kogi": awake, no screen Activate
    node.tick()
    assert ActionClient.goals == [] and node.arbiter.active
    TfBuffer.pose = (0.3, 0.0, 0.0)
    node.send("/cognitus/motion/plan", Message(plan_to_json(validate(Command("return_home"), []))))
    node.tick()
    assert [g.kind for g in ActionClient.goals] == ["navigate_to_pose"]   # what a person asks still runs
    node.send("/cognitus/console/activate", Message())                   # the screen's Activate: now it explores
    assert state(node)["state"] in ("exploring", "command") and node.arbiter.exploring


def test_a_turn_is_a_rotation_on_the_spot_closed_on_the_odometry_and_fails_where_the_monitor_holds_it(
        ros, tmp_path, monkeypatch):
    from cognitus_motion.commands import Command, plan_to_json, validate
    node = missions(ros, tmp_path, monkeypatch, mapped=True)
    activate(node)
    TfBuffer.pose = (0.0, 0.0, 0.0)
    node.send("/cognitus/motion/plan", Message(plan_to_json(validate(Command("turn", angle_deg=90), []))))
    node.tick()
    for k in range(1, 40):                                     # the base turns 3 degrees a tick, left
        TfBuffer.pose = (0.0, 0.0, math.radians(3 * k))
        node.tick()
        if state(node)["state"] == "done":
            break
    turned = [m.angular.z for m in node.published["/cognitus/motion/cmd"]]
    assert ActionClient.goals == [] and all(t >= 0.0 for t in turned) and max(turned) > 0.2   # no Nav2 goal: a turn
    assert 3 * k == pytest.approx(90, abs=3) and turned[-1] == 0.0
    node.send("/cognitus/motion/plan", Message(plan_to_json(validate(Command("turn", angle_deg=-90), []))))
    node.tick()
    for _ in range(25):                                        # held by the collision monitor: no progress
        node.tick(0.1)
    assert state(node) == {"state": "failed", "reason": "Something was in my way.", "command": "turn", "target": ""}
    assert node.published["/cognitus/motion/cmd"][-1].angular.z == 0.0 and node.run is None


def turn(node, degrees):
    node.send("/cognitus/motion/plan", plan_msg(node, "turn", angle_deg=degrees))
    node.tick()


def plan_msg(node, kind, asked_at=None, **fields):
    """The brain's plan of ``kind``, asked now (or at ``asked_at``), as the mission manager and the governor read it."""
    from dataclasses import replace
    from cognitus_motion.commands import Command, plan_to_json, validate
    plan = validate(Command(kind, **fields), [])
    return Message(plan_to_json(replace(plan, asked_at=node.now() if asked_at is None else asked_at)))


def test_a_turn_held_part_of_the_way_is_given_up_not_done_in_full_again(ros, tmp_path, monkeypatch):
    node = missions(ros, tmp_path, monkeypatch, mapped=True)
    activate(node)
    turn(node, 90)
    for k in range(1, 4):
        TfBuffer.pose = (0.0, 0.0, math.radians(3 * k))
        node.tick()
    node.send("/cognitus/navigation/state", Message(json.dumps({"drive": "differential", "state": "starting"})))
    node.tick()                                                          # navigation restarts: the turn is held
    assert node.run is None and node.arbiter.command is None
    assert state(node) == {"state": "failed", "reason": "I had to stop part of the way. Please ask me again.",
                           "command": "turn", "target": ""}
    node.send("/cognitus/navigation/state", Message(json.dumps({"drive": "differential", "state": "ready"})))
    node.tick()
    assert node.run is None                                              # nothing starts again by itself


def test_a_stop_or_sleep_during_a_turn_tells_the_wheels_to_stop_and_ends_it(ros, tmp_path, monkeypatch):
    node = missions(ros, tmp_path, monkeypatch, mapped=True)
    activate(node)
    turn(node, 90)
    for k in range(1, 4):
        TfBuffer.pose = (0.0, 0.0, math.radians(3 * k))
        node.tick()
    assert node.published["/cognitus/motion/cmd"][-1].angular.z > 0.2
    node.send("/cognitus/motion/stop", Message(True))                    # "stop"
    assert node.published["/cognitus/motion/cmd"][-1].angular.z == 0.0 and node.run is None
    assert state(node, outcome=True)["state"] == "failed" and state(node, outcome=True)["reason"] == "stopped"
    assert state(node) == {"state": "idle"}                              # the latched state: holding still
    node.tick()
    turn(node, 90)                                                       # asked after the stop: it lifts it
    for k in range(4, 7):
        TfBuffer.pose = (0.0, 0.0, math.radians(3 * k))
        node.tick()
    assert node.published["/cognitus/motion/cmd"][-1].angular.z > 0.2
    node.send("/cognitus/robot/active", Message(False))                  # put to sleep
    assert node.published["/cognitus/motion/cmd"][-1].angular.z == 0.0 and node.run is None
    assert state(node) == {"state": "idle"}


def test_a_turn_fails_when_the_odometry_jumps_or_its_heading_is_lost(ros, tmp_path, monkeypatch):
    node = missions(ros, tmp_path, monkeypatch, mapped=True)
    activate(node)
    turn(node, 90)
    for k in range(1, 3):
        TfBuffer.pose = (0.0, 0.0, math.radians(3 * k))
        node.tick()
    TfBuffer.pose = (0.0, 0.0, math.radians(80))                         # faster than the base can turn: a reset
    node.tick()
    assert state(node)["state"] == "failed" and "lost track" in state(node)["reason"]
    assert node.published["/cognitus/motion/cmd"][-1].angular.z == 0.0 and node.run is None
    turn(node, 90)
    node.tick()
    TfBuffer.missing = {"base_link"}                                     # no heading at all
    for _ in range(5):
        node.tick(0.1)
    assert node.run is not None and node.published["/cognitus/motion/cmd"][-1].angular.z == 0.0   # held still ...
    for _ in range(10):
        node.tick(0.1)
    assert state(node)["state"] == "failed" and "lost track" in state(node)["reason"] and node.run is None


def test_no_turn_starts_where_the_map_has_something_inside_the_circle_the_outline_sweeps(ros, tmp_path, monkeypatch):
    node = missions(ros, tmp_path, monkeypatch, mapped=True)
    activate(node)
    grid = grid_with_a_doorway(ros)
    grid.data[15 * 30 + 12] = 100                                        # 0.13 m behind the robot's centre
    node.send("/map", grid)
    turn(node, 180)
    assert state(node)["state"] == "failed" and "too close to me to turn" in state(node)["reason"]
    assert not node.published["/cognitus/motion/cmd"]


def closed_room(ros, cells=60):
    """A closed 3 x 3 m room around the map's origin, its walls on its edge, as RTAB-Map's map message."""
    import numpy as np
    d = np.zeros((cells, cells), dtype=np.int16)
    d[0, :] = d[-1, :] = d[:, 0] = d[:, -1] = 100
    half = cells * 0.05 / 2
    info = types.SimpleNamespace(width=cells, height=cells, resolution=0.05,
                                 origin=types.SimpleNamespace(position=types.SimpleNamespace(x=-half, y=-half)))
    return Message(info=info, data=d.ravel().tolist())


def seen_all(node, but=()):
    """The camera has seen every observable cell of the map (``but``: slices of the grid it has not)."""
    from cognitus_motion.coverage import observable
    node.seen.fit(node.grid)
    node.seen.seen[:] = observable(node.grid)
    node.seen.looked[:] = node.grid.data < 0
    for rows, cols in but:
        node.seen.seen[rows, cols] = False


def test_exploring_ends_when_the_camera_has_seen_the_place_and_no_frontier_is_left(ros, tmp_path, monkeypatch):
    node = missions(ros, tmp_path, monkeypatch)
    node.send("/map", closed_room(ros))
    seen_all(node)
    activate(node)
    node.tick()
    assert ActionClient.goals == [] and state(node)["state"] == "explored"
    assert state(node)["said"] == "I've had a good look around this place."


def test_where_the_robot_stands_is_the_best_view_it_turns_on_the_spot_without_a_nav2_goal(
        ros, tmp_path, monkeypatch):
    node = missions(ros, tmp_path, monkeypatch)
    node.send("/map", closed_room(ros))
    seen_all(node, but=[(slice(15, 45), slice(2, 10))])                  # unseen by the west wall, behind it
    TfBuffer.pose = (0.025, 0.025, 0.0)                                  # a cell's centre, facing east
    activate(node)
    node.tick()
    assert ActionClient.goals == [] and [a.kind for a in node.run.actions][:2] == ["rotate", "look"]
    assert abs(abs(node.run.actions[0].value) - math.pi) < 0.4           # turned round to face it


def test_the_seen_map_takes_each_measured_frame_from_the_camera_s_pose_at_its_time(ros, tmp_path, monkeypatch):
    node = missions(ros, tmp_path, monkeypatch)
    TfBuffer.frames = {"dabai_link": (-0.4, 0.0, 0.0)}                   # the camera by the west wall, facing east
    node.send("/cognitus/scene_graph", scene(node.clock_s))
    seen, looked = node.seen.seen, node.seen.looked
    assert seen[15, 20] and not seen[15, 10] and looked[15, 27]          # in its range; nearer; past the doorway
    TfBuffer.frames = {"dabai_link": (0.4, 0.0, math.pi)}                # a frame whose moment is no longer kept
    TfBuffer.kept_from = node.clock_s + 1.0
    node.send("/cognitus/scene_graph", scene(node.clock_s))
    node.send("/cognitus/scene_graph", scene(node.clock_s + 0.5))
    assert not seen[15, 9] and len([m for m in node.logged if "camera pose" in m]) == 1   # left out, said once


def test_lethal_cells_of_nav2_s_costmap_are_laid_on_the_map_s_cells(ros, tmp_path, monkeypatch):
    node = missions(ros, tmp_path, monkeypatch)
    info = types.SimpleNamespace(width=15, height=15, resolution=0.1,
                                 origin=types.SimpleNamespace(position=types.SimpleNamespace(x=-0.75, y=-0.75)))
    data = [0] * 225
    data[7 * 15 + 7] = 100                                                # lethal: one 10 cm cell at the origin
    data[7 * 15 + 8] = 99                                                 # inscribed: not an obstacle itself
    node.send("/global_costmap/costmap", Message(info=info, data=data))
    blocked = node._blocked()
    assert blocked.shape == (30, 30) and blocked[14:16, 14:16].all() and blocked.sum() == 4


def test_exploring_ends_after_its_time_counting_only_the_time_it_explored(ros, tmp_path, monkeypatch):
    from cognitus_motion.commands import Command, plan_to_json, validate
    node = missions(ros, tmp_path, monkeypatch)
    activate(node)
    node.tick()
    first = ActionClient.goals[-1]
    first.accept()
    TfBuffer.pose = (0.3, 0.0, 0.0)
    node.send("/cognitus/motion/plan", Message(plan_to_json(validate(Command("return_home"), []))))
    node.tick()                                                          # a command preempts exploring ...
    home = ActionClient.goals[-1]
    home.accept()
    node.tick(ros.missions.EXPLORE_BOUND_S + 1.0)                         # ... for longer than exploring's time
    home.finish()
    node.tick()
    assert node.run.what == "explore" and node.run.step.kind == "navigate"    # that time was not exploring's
    view = ActionClient.goals[-1]
    view.accept()
    TfBuffer.pose = (-0.4, 0.35, 0.0)                                    # it drove there for its view, and ...
    node.tick(ros.missions.EXPLORE_BOUND_S + 1.0)
    view.finish(status=6)                                                # ... was given up on the way
    node.tick()
    back = ActionClient.goals[-1]                                        # its time is up: back where the map began
    assert back.msg.pose.pose.position.x == 0.0 and back.msg.pose.pose.position.y == 0.0
    back.accept()
    back.finish()
    node.tick()
    assert state(node)["state"] == "explored" and "as long as I give a place" in state(node)["said"]
    assert state(node)["complete"] is False                              # explored again after the next Activate


def test_a_base_steered_like_a_car_explores_without_sweeps(ros, tmp_path, monkeypatch):
    node = missions(ros, tmp_path, monkeypatch)
    node.send("/cognitus/navigation/state", Message(json.dumps({"drive": "ackermann", "state": "ready"})))
    node.send("/cognitus/base/state", Message(json.dumps({"drive": "ackermann", "commanded": True})))
    activate(node)
    node.tick()
    assert [g.kind for g in ActionClient.goals] == ["navigate_to_pose"]
    assert [a.kind for a in node.run.actions] == ["navigate", "look"]


def test_a_robot_without_a_depth_camera_explores_by_the_lidar_s_frontiers(ros, tmp_path, monkeypatch):
    node = missions(ros, tmp_path, monkeypatch)
    node.camera = None                                                    # a profile without one
    activate(node)
    node.tick()
    view = ActionClient.goals[-1]
    assert node.planner is None and [a.kind for a in node.run.actions] == ["navigate"]
    assert 0.1 < view.msg.pose.pose.position.x < 0.3 and abs(yaw(view)) < 0.3    # facing the doorway


def test_the_next_view_is_chosen_off_the_executor_and_one_chosen_for_a_pose_left_since_is_chosen_again(
        ros, tmp_path, monkeypatch):
    node = missions(ros, tmp_path, monkeypatch)
    node._planning = held = Held()
    activate(node)
    node.tick()
    node.tick()
    assert ActionClient.goals == [] and len(held.jobs) == 1               # being chosen: the node goes on, asks once
    TfBuffer.pose = (0.2, 0.1, 0.0)                                      # moved meanwhile
    held.release()
    node.tick()
    assert ActionClient.goals == [] and len(held.jobs) == 1               # void: chosen again from where it is
    held.release()
    node.tick()
    assert [g.kind for g in ActionClient.goals] == ["navigate_to_pose"]


def test_a_fault_in_choosing_the_next_view_ends_exploring_with_a_sentence(ros, tmp_path, monkeypatch):
    node = missions(ros, tmp_path, monkeypatch)
    monkeypatch.setattr(node, "_choose", lambda *args: 1 / 0)
    activate(node)
    node.tick()
    assert ActionClient.goals == [] and state(node)["state"] == "failed"
    assert "where to look next" in state(node)["reason"] and any("ZeroDivisionError" in m for m in node.logged)


def test_nav2_reporting_two_goals_in_a_row_reached_where_the_robot_is_not_is_reported_as_a_fault(
        ros, tmp_path, monkeypatch):
    from cognitus_motion.commands import Command, plan_to_json, validate
    node = missions(ros, tmp_path, monkeypatch, mapped=True)
    activate(node)
    faults = node.published.setdefault("/cognitus/navigation/fault", [])

    def home(arrived):
        TfBuffer.pose = (0.5, 0.0, 0.0)
        node.send("/cognitus/motion/plan", Message(plan_to_json(validate(Command("return_home"), []))))
        node.tick()
        goal = ActionClient.goals[-1]
        goal.accept()
        goal.finish(arrived=arrived)

    home(arrived=False)
    assert not faults and state(node)["state"] == "failed"               # once: a map correction may do that
    home(arrived=False)
    assert len(faults) == 1 and "twice in a row" in json.loads(faults[0].data)["reason"]
    home(arrived=False)
    assert len(faults) == 2                                              # each one after: a stall that goes on
    home(arrived=True)
    home(arrived=False)
    assert len(faults) == 2                                              # a real arrival in between: counted afresh


def test_the_navigation_supervisor_restarts_nav2_on_a_fault_at_most_once_a_minute(ros, tmp_path, monkeypatch):
    monkeypatch.setattr(Node, "overrides", {"data_dir": str(tmp_path)})
    node = ros.supervisor.NavSupervisor(tf_buffer=TfBuffer())
    stops = []
    monkeypatch.setattr(node, "_stop", lambda state, detail: stops.append(detail))
    clock = [1000.0]
    monkeypatch.setattr(node, "now", lambda: clock[0])
    fault = Message(json.dumps({"reason": "goals reported reached twice in a row where the robot is not"}))
    node.send("/cognitus/navigation/fault", fault)
    assert stops == []                                                   # not up: nothing to restart
    node.state = "ready"
    node.send("/cognitus/navigation/fault", fault)
    assert len(stops) == 1 and any("fault reported" in m for m in node.logged)
    clock[0] += 30.0
    node.send("/cognitus/navigation/fault", fault)
    assert len(stops) == 1                                               # restarted half a minute ago ...
    node.state = "ready"
    node._tick()
    assert len(stops) == 1
    clock[0] += 31.0
    node._tick()
    assert len(stops) == 2                                               # ... kept, and acted on once it is due
    clock[0] += 61.0
    node._tick()
    assert len(stops) == 2                                               # once


def test_a_turn_slowed_by_the_collision_monitor_and_the_base_s_lag_completes_and_is_not_taken_for_held(
        ros, tmp_path, monkeypatch):
    node = missions(ros, tmp_path, monkeypatch, mapped=True)
    activate(node)
    TfBuffer.pose = (0.0, 0.0, 0.0)
    node.send("/cognitus/motion/plan", Message(plan_to_json_turn(90)))
    node.tick(0.1)
    asked, heading = [], 0.0
    for _ in range(200):                                 # the base follows a third of a tick late, at the slowed
        node.tick(0.1)                                   # rate: the look's rate, halved by the slowdown zone, 84 %
        asked.append(node.published["/cognitus/motion/cmd"][-1].angular.z)
        if len(asked) > 3:
            heading += 0.1 * min(asked[-4], 0.8 * 0.3) * 0.5 * 0.84
        TfBuffer.pose = (0.0, 0.0, heading)
        if state(node)["state"] in ("done", "failed"):
            break
    assert state(node)["state"] == "done" and heading == pytest.approx(math.pi / 2, abs=0.1)


def plan_to_json_turn(degrees):
    from cognitus_motion.commands import Command, plan_to_json, validate
    return plan_to_json(validate(Command("turn", angle_deg=degrees), []))


def test_a_turn_after_a_cancelled_nav2_goal_waits_for_its_end_and_the_smoother_s_zeros(ros, tmp_path, monkeypatch):
    node = missions(ros, tmp_path, monkeypatch)
    activate(node)
    node.tick()
    view = ActionClient.goals[-1]                        # exploring drives to a view ...
    view.accept()
    node.send("/cognitus/motion/plan", Message(plan_to_json_turn(90)))
    node.tick()                                          # ... a turn asked for preempts it
    assert view.cancelled and node.run.what == "command"
    for _ in range(10):
        node.tick(0.1)
    assert not node.published["/cognitus/motion/cmd"][1:]    # Nav2 still handles the cancel: nothing sent yet
    view.finish(status=5)                                # cancelled: its controller stops, the smoother's zeros
    for _ in range(9):
        node.tick(0.1)
    assert all(m.angular.z == 0.0 for m in node.published["/cognitus/motion/cmd"])
    node.tick(0.2)
    assert node.published["/cognitus/motion/cmd"][-1].angular.z > 0.2  # quiet: the turn goes


def test_a_choice_made_before_the_map_s_frame_moved_is_void(ros, tmp_path, monkeypatch):
    node = missions(ros, tmp_path, monkeypatch)
    node._planning = held = Held()
    activate(node)
    node.tick()
    assert len(held.jobs) == 1
    node.send("/cognitus/place", place(2, "place-1", explored=False))    # recognised: the map's frame moved
    held.release()
    node.tick()
    assert ActionClient.goals == [] and len(held.jobs) == 1               # chosen again, in the new frame


def test_exploring_counts_the_drive_to_a_view_before_the_sweep_there(ros, tmp_path, monkeypatch):
    node = missions(ros, tmp_path, monkeypatch)
    activate(node)
    node.tick()
    view = ActionClient.goals[-1]
    view.accept()
    view.finish()                                        # it drove there
    p = view.msg.pose.pose.position
    node.send("/cognitus/scene_graph", scene(node.clock_s + 0.5))
    for _ in range(30):                                  # the look, then Nav2's quiet, then the sweep starts
        node.tick(0.1)
        if node.run.actions[node.run.index].kind == "rotate" and node.run.moving:
            break
    assert node._driven == pytest.approx(math.hypot(p.x, p.y), abs=1e-6)


@pytest.mark.parametrize("late, reason", [("/cognitus/depth/points", "no depth camera"),
                                          ("/odometry/filtered", "no fused odometry"),
                                          ("/scan_filtered", "no lidar scan")])
def test_the_governor_node_takes_data_that_comes_late_for_none(ros, monkeypatch, late, reason):
    monkeypatch.setattr(Node, "overrides", {"enabled": True})
    node = governor(ros)
    for _ in range(20):
        feed(node, 0.2)
        node.tick()
    assert sent(node)[-1][0] > 0.1
    for _ in range(20):                                      # it keeps coming, but taken a second ago
        feed(node, 0.2, skip=late)
        node.send(late, scene(node.now() - 1.0))
        node.tick()
    assert sent(node)[-1] == (0.0, 0.0)
    assert json.loads(node.published["/cognitus/motion/governor"][-1].data)["reason"] == reason


def test_the_governor_s_watches_are_shorter_than_the_collision_monitor_s(ros):
    from cognitus_motion.navigation import monitor_tolerances
    node = ros.governor.GovernorNode()
    tolerance, source_timeout = monitor_tolerances()
    cfg = node.governor.config
    assert cfg.fused_timeout == tolerance and max(cfg.scan_timeout, cfg.depth_timeout) < source_timeout


def test_remembered_drops_stay_when_the_robot_recognises_its_place_and_go_when_it_is_carried(ros, monkeypatch):
    import numpy as np
    clock = [100.0]
    monkeypatch.setattr(ros.drops.time, "monotonic", lambda: clock[0])
    node = ros.drops.DropNode(TfBuffer())
    TfBuffer.pose, TfBuffer.frames = (0.0, 0.0, 0.0), {"odom": (0.0, 0.0, 0.0)}   # odom <- base, map <- odom
    edge = np.array([[1.0, 0.0], [1.0, 0.05]])
    for _ in range(3):                                                   # seen in three images: remembered
        node._remember(edge, None)
    clock[0] += 1.0
    node.tick()

    def edge_x():
        grid = node.published["/cognitus/drop/keepout"][-1]
        cols = [k % grid.info.width for k, v in enumerate(grid.data) if v == 100]
        return grid.info.origin.position.x + (np.mean(cols) + 0.5) * grid.info.resolution

    assert edge_x() == pytest.approx(1.0, abs=0.05)
    node.send("/cognitus/place", place(2, "place-7"))                    # recognised: the map's frame jumps ...
    TfBuffer.frames = {"odom": (5.0, 0.0, 0.0)}
    clock[0] += 1.0
    node.tick()
    assert edge_x() == pytest.approx(6.0, abs=0.05)                      # ... and the edge goes with it, kept
    sent = len(node.published["/cognitus/drop/keepout"])
    clock[0] += 1.0
    node.tick()
    assert len(node.published["/cognitus/drop/keepout"]) == sent         # nothing moved: not sent again
    node.send("/cognitus/place", place(4, ""))                            # carried: where it stood is gone
    assert not node.memory.hits and set(node.published["/cognitus/drop/keepout"][-1].data) == {-1}


def test_the_navigation_supervisor_starts_nav2_only_once_the_map_s_transform_flows(ros, tmp_path, monkeypatch):
    monkeypatch.setattr(Node, "overrides", {"data_dir": str(tmp_path)})
    node = ros.supervisor.NavSupervisor(tf_buffer=TfBuffer())
    started = []
    monkeypatch.setattr(node, "_start", started.append)
    clock = [1000.0]
    monkeypatch.setattr(node, "now", lambda: clock[0])
    node.send("/cognitus/base/state", Message(json.dumps({"drive": "differential", "commanded": True})))
    TfBuffer.missing = {"base_link"}                                     # no map -> base_link yet
    clock[0] += 2.0
    node._tick()
    assert started == [] and json.loads(node.published["/cognitus/navigation/state"][-1].data)["detail"] == \
        "waiting for the map"
    TfBuffer.missing = set()                                             # RTAB-Map has its first data
    node._tick()
    assert started == ["differential"]


def test_a_plan_decided_before_a_stop_lifts_it_nowhere(ros, tmp_path, monkeypatch):
    node = missions(ros, tmp_path, monkeypatch, mapped=True)
    activate(node)
    asked = node.now()                                                   # the person asked; the model decides ...
    node.tick(0.5)
    node.send("/cognitus/motion/stop", Message(True))                    # ... the Console's STOP meanwhile ...
    node.tick(0.5)
    node.send("/cognitus/motion/plan", plan_msg(node, "turn", asked_at=asked, angle_deg=90))   # ... then its plan
    node.tick()
    assert node.arbiter.latched and not node.published["/cognitus/motion/cmd"][1:]    # the stop holds
    monkeypatch.setattr(Node, "overrides", {"enabled": True})
    governor = ros.governor.GovernorNode()
    governor.send("/cognitus/robot/active", Message(False))
    governor.send("/cognitus/robot/active", Message(True))
    governor.send("/cognitus/motion/stop", Message(True))
    governor.send("/cognitus/motion/plan", plan_msg(governor, "turn", asked_at=governor.now() - 1.0, angle_deg=90))
    assert governor.governor.latched                                     # there too
    governor.tick(0.1)
    governor.send("/cognitus/motion/plan", plan_msg(governor, "turn", angle_deg=90))   # asked after it: lifted
    assert not governor.governor.latched


def test_a_newer_request_cuts_the_running_command_short_and_one_request_s_steps_run_in_order(
        ros, tmp_path, monkeypatch):
    node = missions(ros, tmp_path, monkeypatch, mapped=True)
    activate(node)
    TfBuffer.pose = (0.0, 0.2, 0.0)                                      # room to turn there
    node.send("/cognitus/motion/plan", plan_msg(node, "return_home"))
    node.tick()
    home = ActionClient.goals[-1]
    home.accept()
    node.tick(0.5)
    node.send("/cognitus/motion/plan", plan_msg(node, "turn", angle_deg=90))   # "no, turn left"
    assert home.cancelled and node.arbiter.command.kind == "turn"           # the drive home gives way
    node.tick()
    assert node.run is not None and node.run.step.kind == "turn"
    asked = node.now()
    node.send("/cognitus/motion/plan", plan_msg(node, "turn", asked_at=asked, angle_deg=-90))  # a new request ...
    node.send("/cognitus/motion/plan", plan_msg(node, "return_home", asked_at=asked))          # ... of two steps
    assert [s.kind for s in node.arbiter.commands] == ["turn", "go_home"] and node.run is None

