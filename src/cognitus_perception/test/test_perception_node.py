"""The perception node: a colour/depth pair with the camera's intrinsics is measured and its scene graph published;
frames taken while the robot turns faster than the announced rate, frames of the previous world and pairs of two
sizes are not; the input switches at run time and is kept for a perception its launch starts again; a search answers
from the kept views.  ROS, the detector, the relation engine, the tracker and the name matching are replaced by small
stand-ins."""

import importlib
import json
import math
import sys
import types

import numpy as np
import pytest

from cognitus_spatial import Detection, DepthFeatures, QualityFlag, RelationEdge, SceneFrame, SceneObject
from cognitus_spatial.pipeline import SpatialPipeline
from cognitus_spatial.profiles import PROFILES

H, W = 40, 64                                    # the size of every test image
K = [48.0, 0.0, 31.5, 0.0, 48.0, 19.5, 0.0, 0.0, 1.0]
CAMERA = ("/camera/color/image_raw", "/camera/depth/image_raw", "/camera/color/camera_info")
DATASET = ("/cognitus/dataset/color/image_raw", "/cognitus/dataset/depth/image_raw",
           "/cognitus/dataset/color/camera_info")


class Message:
    def __init__(self, **fields):
        self.__dict__.update(fields)


class SceneGraph(Message):
    def __init__(self, **fields):
        self.relations, self.support = [], []
        super().__init__(**fields)


def stamp(t):
    return types.SimpleNamespace(sec=int(t), nanosec=int(round((t - int(t)) * 1e9)))


def seconds(s):
    return s.sec + s.nanosec * 1e-9


class Publisher:
    def __init__(self, topic, log):
        self.topic, self.log, self.sent, self.subscribers = topic, log, [], 0

    def publish(self, msg):
        self.sent.append(msg)
        self.log.append(self.topic)

    def get_subscription_count(self):
        return self.subscribers


class Node:
    overrides: dict = {}

    def __init__(self, name):
        self.params, self.pubs, self.subs, self.services = {}, {}, {}, {}
        self.log, self.logged = [], []           # topics in the order they were published; what was said
        self.sites: dict = {}                    # the severity each logging call site used
        self.clock_s = 100.0

    def declare_parameter(self, name, default):
        self.params[name] = self.overrides.get(name, default)

    def get_parameter(self, name):
        return types.SimpleNamespace(value=self.params[name])

    def create_publisher(self, kind, topic, qos):
        return self.pubs.setdefault(topic, Publisher(topic, self.log))

    def create_subscription(self, kind, topic, callback, qos):
        handle = (topic, callback)
        self.subs.setdefault(topic, []).append(handle)
        return handle

    def destroy_subscription(self, handle):
        self.subs[handle[0]].remove(handle)

    def create_service(self, kind, name, callback):
        self.services[name] = callback

    def create_timer(self, period, callback):
        return None

    def get_clock(self):
        t = self.clock_s
        return types.SimpleNamespace(now=lambda: types.SimpleNamespace(nanoseconds=int(round(t * 1e9)),
                                                                       to_msg=lambda: stamp(t)))

    def get_logger(self):
        def level(name):
            def log(text):
                caller = sys._getframe(1)        # rclpy keeps one severity per call site and raises on a change
                site = (caller.f_code.co_filename, caller.f_lineno)
                if self.sites.setdefault(site, name) != name:
                    raise ValueError("Logger severity cannot be changed between calls.")
                self.logged.append((name, text))
            return log
        return types.SimpleNamespace(info=level("info"), warning=level("warning"), error=level("error"))

    def send(self, topic, msg):
        for _, callback in list(self.subs.get(topic, [])):
            if callback is not None:             # a synchronised subscription: its pairs come through node.sync
                callback(msg)


class Synchronizer:
    def __init__(self, subscribers, queue_size, slop):
        self.callback = None

    def registerCallback(self, callback):
        self.callback = callback


def subscriber(node, kind, topic, qos_profile=None):
    return types.SimpleNamespace(sub=node.create_subscription(kind, topic, None, qos_profile))


class Detector:
    labels = ["cup", "table", "chair"]

    def __init__(self, model, vocabulary, confidence, image_size, device):
        self.model_path, self.engine_path, self.backend = model, None, "stand-in"

    def __call__(self, bgr):
        return []


class Pipeline:
    """The relation engine's chain: records the frames it measures; each frame shows what the test put in view."""

    def __init__(self, profile, detector):
        self.profile, self.config = profile, PROFILES[profile]
        self.physical = types.SimpleNamespace(mount_up=None, camera_height_min=0.15,    # no camera mount measured
                                              depth_range=(self.config.d_min, self.config.d_max))
        self.K = None
        self.measured = []                       # the stamps of the frames measured
        self.objects, self.relations = [], []    # what the next frames show

    def set_intrinsics(self, k):
        self.K = np.array(k, float).reshape(3, 3)

    def camera_matrix(self, shape):
        return self.K

    def trusted_range(self):
        return self.physical.depth_range

    def name_colours(self, frame, bgr, every=False):
        """No colour-name table here: no object gets colour names."""

    def process(self, bgr, depth_m, stamp=0.0):
        self.measured.append(stamp)
        return SceneFrame(stamp, bgr.shape[1], bgr.shape[0], objects=list(self.objects),
                          relations=list(self.relations),
                          detections=[Detection(o.label, o.confidence, o.bbox, np.ones(bgr.shape[:2], bool))
                                      for o in self.objects])

    def appearance(self, frame, bgr):
        pass

    def outline(self, frame):
        pass

    finish = SpatialPipeline.finish              # the real finishing step, over the stand-in's measurements


class Engine:
    name, title, relations = "stand-in", "the relation engine replaced by a recorder", ("on",)

    def pipeline(self, profile, detector):
        return Pipeline(profile, detector)


class Tracker:
    """The tracker: records the stamps of the frames it is given."""

    def __init__(self, config):
        self.config, self.updates = config, []

    def update(self, frame, shift):
        self.updates.append(frame.stamp)


class TextEncoder:
    def __init__(self, path):
        self.key, self.loaded = "stand-in", False

    def encode(self, texts):
        raise AssertionError("the stand-in matcher needs no embedding")

    def preload(self):
        self.loaded = True

    def release(self):
        self.loaded = False


class NameMatcher:
    """Matches a phrase to the detector's labels: by a fixed meaning, or the label itself."""

    MEANINGS = {"mug": "cup"}

    def __init__(self, encode, references, cache_dir, cache_key):
        self.names, self.labels = [], []

    def prepare(self):
        pass

    def set_labels(self, labels):
        self.labels = [label.lower() for label in labels]

    def match_all(self, phrase):
        label = self.MEANINGS.get(phrase, phrase)
        return [label] if label in self.labels else []


@pytest.fixture
def perception(monkeypatch):
    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)

    kind = lambda name: type(name, (Message,), {})  # noqa: E731
    for name in ("rclpy", "builtin_interfaces", "geometry_msgs", "sensor_msgs", "std_msgs", "nav_msgs",
                 "cognitus_msgs"):
        module(name)
    module("rclpy.node", Node=Node)
    module("rclpy.qos", DurabilityPolicy=types.SimpleNamespace(TRANSIENT_LOCAL=1),
           HistoryPolicy=types.SimpleNamespace(KEEP_LAST=1),
           ReliabilityPolicy=types.SimpleNamespace(RELIABLE=1, BEST_EFFORT=2), QoSProfile=lambda **k: k,
           qos_profile_sensor_data={})
    module("message_filters", ApproximateTimeSynchronizer=Synchronizer, Subscriber=subscriber)
    module("builtin_interfaces.msg", Time=kind("Time"))
    module("geometry_msgs.msg", Point=kind("Point"))
    module("sensor_msgs.msg", CameraInfo=kind("CameraInfo"), Image=kind("Image"), Imu=kind("Imu"))
    module("std_msgs.msg", Empty=kind("Empty"), String=kind("String"))
    module("nav_msgs.msg", Odometry=kind("Odometry"))
    module("cognitus_msgs.msg", SceneGraph=SceneGraph,
           **{n: kind(n) for n in ("ContextTag", "FoundObject", "MatchedName", "ObjectObservation", "SceneReset",
                                   "SpatialRelation", "SupportEdge")})
    module("cognitus_msgs.srv", FindObjects=kind("FindObjects"), SelectInput=kind("SelectInput"))
    for name in ("cognitus_perception.perception_node", "cognitus_perception.conversions"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    node_module = importlib.import_module("cognitus_perception.perception_node")
    for name, stand_in in (("warm_up", lambda name: None), ("Detector", Detector), ("engine", lambda name: Engine()),
                           ("ObjectTracker", Tracker), ("TextEncoder", TextEncoder), ("NameMatcher", NameMatcher),
                           ("reference_categories", lambda: [])):
        monkeypatch.setattr(node_module, name, stand_in)

    def make(**overrides):
        Node.overrides = {"world_frame": "", **overrides}         # no TF: the motion stack is not running
        return node_module.PerceptionNode()
    yield types.SimpleNamespace(make=make, SceneReset=sys.modules["cognitus_msgs.msg"].SceneReset)
    for name in ("cognitus_perception.perception_node", "cognitus_perception.conversions"):
        sys.modules.pop(name, None)


def info(node, topic=CAMERA[2]):
    node.send(topic, Message(k=list(K), width=W, height=H))


def pair(node, t, depth_size=(H, W)):
    """A colour/depth pair stamped ``t``, as the synchroniser hands it over."""
    def header():
        return types.SimpleNamespace(stamp=stamp(t), frame_id="camera_color_optical_frame")
    h, w = depth_size
    colour = Message(header=header(), encoding="bgr8", height=H, width=W, step=W * 3,
                     data=np.zeros((H, W, 3), np.uint8).tobytes())
    depth = Message(header=header(), encoding="16UC1", is_bigendian=0, height=h, width=w, step=w * 2,
                    data=np.full((h, w), 1500, np.uint16).tobytes())
    node.sync.callback(colour, depth)
    return colour, depth


def odometry(node, t, rate):
    """The fused odometry at ``t``: the base turning at ``rate`` rad/s (+ left)."""
    yaw = 0.1 * rate
    node.send("/odometry/filtered", Message(
        header=types.SimpleNamespace(stamp=stamp(t)),
        pose=types.SimpleNamespace(pose=types.SimpleNamespace(orientation=types.SimpleNamespace(
            x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2)))),
        twist=types.SimpleNamespace(twist=types.SimpleNamespace(angular=types.SimpleNamespace(z=rate),
                                                                linear=types.SimpleNamespace(x=0.0, y=0.0)))))


def select(node, source):
    return node.services["/cognitus/input/select"](types.SimpleNamespace(source=source), types.SimpleNamespace())


def graphs(node):
    return [seconds(g.header.stamp) for g in node.pubs["/cognitus/scene_graph"].sent]


def announced(node):
    return json.loads(node.pubs["/cognitus/input/active"].sent[-1].data)


def listened(node):
    return {topic for topic, handles in node.subs.items() if handles}


def ready(node):
    return len(node.pubs["/cognitus/perception/ready"].sent)


def seen(label, name, range_m, high_m, bbox, track=1):
    """A confirmed object as the tracker names it (track ``track``), measured at ``range_m``."""
    features = DepthFeatures(range_m - 0.05, range_m, range_m + 0.05, 0.05, 0.8, np.array([0.0, 0.0, range_m]),
                             QualityFlag.KNOWN, 400)
    return SceneObject(label, 0.8, bbox, features, track_id=track, name=name, confirmed=True, bearing_deg=0.0,
                       range_m=range_m, low_m=high_m - 0.1, high_m=high_m)


def test_a_pair_with_the_camera_intrinsics_is_measured_and_republished_with_its_graph_only_while_someone_listens(
        perception):
    node = perception.make()
    pair(node, 100.1)                                       # no camera info yet: nothing to measure with
    assert node.pipeline.measured == [] and graphs(node) == []
    info(node)
    pair(node, 100.2)
    assert node.pipeline.measured == pytest.approx([100.2]) and graphs(node) == pytest.approx([100.2])
    graph = node.pubs["/cognitus/scene_graph"].sent[-1]
    assert graph.engine == "stand-in" and graph.intrinsics == [48.0, 48.0, 31.5, 19.5]
    colour_pub, depth_pub = node.pubs["/cognitus/perception/color"], node.pubs["/cognitus/perception/depth"]
    assert colour_pub.sent == [] and depth_pub.sent == []   # nobody watches: the pair is not sent again
    colour_pub.subscribers = depth_pub.subscribers = 1
    node.log.clear()
    colour, depth = pair(node, 100.3)
    assert colour_pub.sent == [colour] and depth_pub.sent == [depth]
    assert node.log.index("/cognitus/perception/depth") < node.log.index("/cognitus/scene_graph")   # just before
    assert ready(node) == 3                                 # measured or not: the registration may send the next


def test_frames_taken_while_the_robot_turns_faster_than_the_announced_rate_are_not_measured(perception):
    node = perception.make(max_turn_rate=0.45)
    limit = announced(node)["max_turn_rate"]
    assert limit == 0.45
    info(node)
    odometry(node, 100.0, -1.5 * limit)                     # turning right, too fast
    pair(node, 100.05)
    assert node.pipeline.measured == [] and graphs(node) == [] and ready(node) == 1
    odometry(node, 101.0, 0.8 * limit)                      # turning left, slowly enough
    pair(node, 101.05)
    assert node.pipeline.measured == pytest.approx([101.05])
    pair(node, 103.0)                                       # no odometry near the frame: nothing tells a turn
    assert node.pipeline.measured == pytest.approx([101.05, 103.0])


def test_a_scene_reset_starts_a_new_world_and_drops_the_frames_of_the_previous_one_still_in_flight(perception):
    node = perception.make()
    reset = perception.SceneReset
    info(node)
    pair(node, 100.5)
    before = node.tracker
    node.send("/cognitus/scene/reset", reset(stamp=stamp(110.0), input="dataset", reason="another input's world"))
    pair(node, 101.0)
    assert node.tracker is before and node.pipeline.measured == pytest.approx([100.5, 101.0])
    assert len(node.keyframes.frames) == 1
    node.send("/cognitus/scene/reset", reset(stamp=stamp(105.0), input="camera", reason="a new scene"))
    assert node.tracker is not before and len(node.keyframes.frames) == 0     # tracks and kept views anew
    pair(node, 104.9)                                       # taken before the reset
    assert node.pipeline.measured == pytest.approx([100.5, 101.0])
    pair(node, 105.1)
    assert graphs(node) == pytest.approx([100.5, 101.0, 105.1]) and node.tracker.updates == pytest.approx([105.1])
    tracker = node.tracker
    node.send("/cognitus/scene/reset", reset(stamp=stamp(103.0), input="camera", reason="an older one"))
    assert node.tracker is tracker                          # a reset already overtaken changes nothing


def test_a_depth_image_of_another_size_than_the_colour_is_dropped_and_said_once(perception):
    node = perception.make()
    info(node)
    pair(node, 100.5, depth_size=(30, 48))
    pair(node, 101.0, depth_size=(30, 48))
    assert node.pipeline.measured == [] and graphs(node) == [] and ready(node) == 2
    assert [level for level, _ in node.logged].count("error") == 1
    pair(node, 101.5)                                       # registered again: measured
    assert node.pipeline.measured == pytest.approx([101.5])


def test_selecting_the_other_input_moves_the_subscriptions_starts_a_new_world_and_latches_the_input(perception):
    node = perception.make(max_turn_rate=0.45)
    assert set(CAMERA) <= listened(node) and not set(DATASET) & listened(node)
    assert announced(node)["input"] == "camera" and announced(node)["spatial_profile"] == "limo_dabai"
    info(node)
    pair(node, 100.5)
    camera_pipeline = node.pipeline
    node.clock_s = 102.0
    response = select(node, "dataset")
    assert response.ok and response.active == "dataset"
    assert set(DATASET) <= listened(node) and not set(CAMERA) & listened(node)
    sent = node.pubs["/cognitus/scene/reset"].sent
    assert len(sent) == 1 and sent[0].input == "dataset" and seconds(sent[0].stamp) == pytest.approx(102.0)
    assert announced(node) == {"input": "dataset", "color_topic": DATASET[0], "depth_topic": DATASET[1],
                               "camera_info_topic": DATASET[2], "spatial_profile": "nyu_kinect",
                               "preview_topic": "/cognitus/dataset/preview", "depth_range_m": [0.5, 5.0],
                               "max_turn_rate": 0.45}
    pair(node, 102.5)                                       # the recorded scene's intrinsics have not come yet
    info(node, CAMERA[2])                                   # the camera's are no longer read
    pair(node, 102.6)
    assert node.pipeline is not camera_pipeline and node.pipeline.measured == []
    info(node, DATASET[2])
    pair(node, 101.9)                                       # stamped before the switch
    pair(node, 102.7)
    assert node.pipeline.profile == "nyu_kinect" and node.pipeline.measured == pytest.approx([102.7])
    assert camera_pipeline.measured == pytest.approx([100.5])


def test_asking_for_an_unknown_input_or_the_one_in_use_changes_nothing(perception):
    node = perception.make()
    pipeline, topics = node.pipeline, listened(node)
    refused = select(node, "lidar")
    assert not refused.ok and "lidar" in refused.message and refused.active == "camera"
    same = select(node, "camera")
    assert same.ok and same.active == "camera"
    assert node.pipeline is pipeline and listened(node) == topics and node.pubs["/cognitus/scene/reset"].sent == []


def test_an_idle_recorded_scene_and_then_a_camera_still_waiting_are_each_said_once(perception):
    node = perception.make()
    select(node, "dataset")
    node._log_stats()
    node._log_stats()
    select(node, "camera")                                  # woken by voice: its first pair has not come yet
    node._log_stats()
    said = [(level, text) for level, text in node.logged if "Hz" in text or "idle" in text]
    assert said == [("info", "idle: no recorded scene is playing"), ("warning", "0.0 Hz: waiting for camera info")]


def test_the_input_chosen_at_run_time_is_read_again_by_a_perception_of_the_same_launch_only(perception, tmp_path):
    kept = str(tmp_path / "cognitus" / "perception_input.json")
    first = perception.make(input_file=kept, launch_id="launch-1")
    select(first, "dataset")
    again = perception.make(input_file=kept, launch_id="launch-1")     # respawned by its launch
    assert announced(again)["input"] == "dataset" and set(DATASET) <= listened(again)
    assert again.pubs["/cognitus/scene/reset"].sent == []   # its new world is announced with its first graph
    info(again, DATASET[2])
    pair(again, 100.5)
    pair(again, 101.0)
    sent = again.pubs["/cognitus/scene/reset"].sent
    assert len(sent) == 1 and sent[0].input == "dataset" and sent[0].reason == "perception restarted"
    assert again.log.index("/cognitus/scene/reset") < again.log.index("/cognitus/scene_graph")
    other = perception.make(input_file=kept, launch_id="launch-2")     # a boot or a restart of the stack
    assert announced(other)["input"] == "camera" and set(CAMERA) <= listened(other)
    info(other)
    pair(other, 100.5)
    assert graphs(other) == pytest.approx([100.5]) and other.pubs["/cognitus/scene/reset"].sent == []


def test_a_search_answers_from_the_newest_kept_view_that_shows_the_asked_name_and_releases_the_encoder(perception):
    node = perception.make()
    info(node)
    cup = seen("cup", "cup 1", 1.2, -0.2, (10.0, 8.0, 20.0, 18.0))
    table = seen("table", "table 1", 1.4, -0.45, (2.0, 15.0, 60.0, 38.0), track=2)
    node.pipeline.objects, node.pipeline.relations = [cup, table], [RelationEdge(0, 1, "on", {"state": "true",
                                                                                               "value": 0.01})]
    pair(node, 100.2)
    node.pipeline.objects, node.pipeline.relations = [table], []      # the robot looked away from the cup
    pair(node, 101.0)
    node.send("/cognitus/names/preload", Message())                   # the brain asks what a question is about
    assert node.encoder.loaded
    node.clock_s = 104.0
    response = node.services["/cognitus/find_objects"](types.SimpleNamespace(queries=["Mug ", "sofa"]),
                                                      types.SimpleNamespace())
    assert [m.labels for m in response.matched] == [["cup"], []] and response.frames_searched == 2
    (found,) = response.found
    assert found.query == "mug" and found.observation.label == "cup" and found.age_s == pytest.approx(3.8)
    assert found.observation.range_m == pytest.approx(1.2)
    assert found.relation_labels == ["on"] and found.relation_tracks == [2]
    assert [s.observation.label for s in response.similar] == ["table"]     # what the newest view did show
    assert not node.encoder.loaded
    record = json.loads(node.pubs["/cognitus/searches"].sent[-1].data)
    assert record["queries"] == ["mug", "sofa"] and [f["label"] for f in record["found"]] == ["cup"]


def test_the_base_imu_gives_the_base_up_only_while_it_stands_still(perception):
    node = perception.make()
    reading = lambda t, ax, wz: types.SimpleNamespace(                   # noqa: E731
        header=types.SimpleNamespace(stamp=types.SimpleNamespace(sec=100 + int(t), nanosec=int(t % 1 * 1e9))),
        linear_acceleration=types.SimpleNamespace(x=ax, y=0.0, z=9.8),
        angular_velocity=types.SimpleNamespace(x=0.0, y=0.0, z=wz))
    assert node._base_up(100.5) is None                                   # no IMU
    for k in range(20):
        node._on_imu(reading(0.3 + 0.01 * k, -0.34, 0.004))               # nose down 2 degrees, still
    up = node._base_up(100.5)                                             # a frame of then, processed any time later
    assert abs(math.asin(-up[0]) - math.atan2(0.34, 9.8)) < 1e-9 and abs(up[1]) < 1e-12
    assert node._base_up(101.5) is None                                   # no readings before a later frame
    node._on_imu(reading(0.495, -0.34, 0.2))                              # it turns
    assert node._base_up(100.5) is None

