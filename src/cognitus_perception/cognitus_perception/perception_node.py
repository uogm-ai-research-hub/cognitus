"""Perception node: RGB-D frames in, typed scene graphs out.

Subscribes to an aligned colour + depth pair and the colour camera's
``CameraInfo`` of its input, runs the ``cognitus_spatial`` chain on the newest
pair and publishes ``cognitus_msgs/SceneGraph``.  Two inputs
(:mod:`cognitus_perception.inputs`): ``camera``, the topics an ORBBEC Dabai
driver publishes, and ``dataset``, the recorded scenes of ``cognitus_sim``'s
dataset player, each with the sensor profile its depth is measured with.
``/cognitus/input/select`` switches between them at run time, without a
restart: the subscriptions move to the other topics, and the new world is
announced on ``/cognitus/scene/reset`` (tracks, keyframes and the brain's
memory start again).  The input in use is latched on ``/cognitus/input/active``
(``std_msgs/String`` JSON: input, topics, sensor profile, trusted depth range, and the turn rate above which no
frame is measured: the motion layer's looks turn slower).  The input chosen at run time is kept in ``input_file``
under the launch's ``launch_id``: a perception its launch starts again after it died (respawn) reads the same input,
not the launch's ``input`` (the live robot keeps its camera), and, its tracks having started again, announces a new
world with its first scene graph (reason "perception restarted").
The camera's sensor profile is ``camera.spatial_profile`` when set, else the
one hardware discovery chose (``/cognitus/platform``, latched by
``cognitus_platform``), else ``limo_dabai``; a report that changes it while the
camera is in use starts a new world with the new profile.

The robot's camera mount (pitch, roll, height above the floor) and its depth
noise law are measured from the floor while the robot stands still
(:mod:`cognitus_spatial.mount`): at once when none is stored in
``camera.mount_file``, again when the floor drifts away from it, and on the
Console's request (``/cognitus/console/mount``: ``{"action": "measure"}``, or
``{"action": "set", "pitch_deg", "roll_deg", "height_m"}`` for a mount typed in
by hand).  While the motion stack runs, the base's IMU (``imu_topic``) tells the base's tilt (a
rug under two wheels) from a change of the mount, and the mount in use follows that tilt.  The physical
engines (srm-v3, srm-v4) reason with that mount, the tracker with that noise law;
the state is latched on ``/cognitus/camera/mount`` (``std_msgs/String`` JSON).
Whether the robot stands still, how fast it turns (frames taken while it turns faster than ``max_turn_rate`` are not
measured) and how far it turned between two frames (the tracker's image shift) are read from the motion layer's fused
odometry (``odometry_topic``: the wheels for the drive, the IMU's gyro for the turn; the LIMO's wheels report about
half the turn, its odometry's yaw drops slow turns) while it is fresh (stage 3), else from the image (a camera that
turns shifts it; a view the image cannot judge is not taken for still).

The colour and depth subscriptions keep only the newest message, so frames
that arrive while a frame is being processed are dropped rather than queued
and the graph always describes the most recent view.  The pair a scene graph
was computed from is published, stamped alike and just before the graph, on
``/cognitus/perception/color`` and ``/cognitus/perception/depth``, only while
something listens (the Console's camera panel, a recording): one pair per
graph, with no matching by time.

Continuous perception runs the prompt-free detector (instance masks for
thousands of built-in names; its TensorRT engine on the robot) and the
configured relation engine (srm-v4 by default).  Each confirmed object's basic
colour terms are read over its mask in every lit frame, and every detection's
in a keyframe (``SpatialPipeline.name_colours``); the detector's labels are
published once, latched, on ``/cognitus/perception/labels``.

The node also answers ``/cognitus/find_objects``: it keeps a short buffer of
keyframes (each the scene frame of that view) and searches their detections,
newest first, for the asked names, each matched by meaning to the detector's
labels, reading what it finds from that view's relation engine results (with
its track, the name said for it, its colour terms and its relations to the
confirmed objects of the view, by track); the answer gives the labels each
name was matched to, so the brain checks the same kind in its memory.
Matching a name needs YOLOE's MobileCLIP text encoder only for a phrase that
is neither a label, a reference name nor embedded before; the encoder is
loaded in the background when the brain asks the language model what a
question is about (``/cognitus/names/preload``), and released after the
search.  Searches run on the same executor as frame processing, so the two
never run at once.
"""

from __future__ import annotations

import json
import math
import os
import signal
import time
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Deque, Optional, Tuple

import cv2
import numpy as np
import rclpy
from message_filters import ApproximateTimeSynchronizer, Subscriber
from builtin_interfaces.msg import Time
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from std_msgs.msg import Empty, String

from cognitus_msgs.msg import FoundObject, MatchedName, SceneGraph, SceneReset
from cognitus_msgs.srv import FindObjects, SelectInput
from cognitus_spatial import (INDOOR_VOCABULARY, Detector, KeyframeBuffer, ObjectFinder, ObjectTracker,
                              search_record)
from cognitus_spatial.colour_names import ColourNames
from cognitus_spatial.ego_motion import ImageShift, OdometryTurn
from cognitus_spatial.mount import MountCalibration, load_mount, profile_mount, save_mount
from cognitus_spatial.object_map import quaternion_matrix
from cognitus_spatial.naming import NameMatcher, TextEncoder, reference_categories
from cognitus_spatial.pipeline import SceneObject, received_depth
from cognitus_spatial.engines import LATEST, engine
from cognitus_spatial.profiles import PROFILES, tracking
from cognitus_spatial.tracking import LATEST_NAMING, naming_engine
from cognitus_spatial.warmup import warm_up

from .conversions import (bgr_to_image, depth_image_to_array, frame_to_msg, image_to_bgr, object_to_msg,
                          stamp_to_sec)
from .inputs import INPUTS, Input, camera_profile, keep_input, kept_input, select_input

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
PAIR = QoSProfile(depth=2, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.RELIABLE)
# share of max_rate_hz's period that must pass between processed frames: a source paced to the same rate (the
# camera's registration, the dataset player) is not skipped for a pair that arrives a few milliseconds early
GATE_SLACK = 0.9
STILL_PX = 1.5           # image shift between processed frames below which the camera stands still
ODOM_FRESH_S = 0.5       # odometry this close to a frame tells whether the robot moved (the fused odometry comes at
                         # the EKF's 30 Hz)
IMU_WINDOW_S = 0.5       # the base IMU's gravity is averaged over this much of the readings before a frame ...
IMU_MIN_READINGS = 10
IMU_STILL_RAD_S = 0.03   # ... when none of them turned faster (the LIMO's gyro reads about 0.005 rad/s at rest)
IMU_KEPT = 200           # readings kept and queued
DEFAULT_INPUTS = {
    "camera": Input("camera", "/camera/color/image_raw", "/camera/depth/image_raw", "/camera/color/camera_info",
                    "",                  # empty: the profile hardware discovery chose
                    "/camera/color/preview"),   # the registration's colour at the camera's rate
    "dataset": Input("dataset", "/cognitus/dataset/color/image_raw", "/cognitus/dataset/depth/image_raw",
                     "/cognitus/dataset/color/camera_info", "nyu_kinect",
                     "/cognitus/dataset/preview"),      # the player's every frame as it plays (DatasetFrame)
}


class PerceptionNode(Node):
    def __init__(self):
        super().__init__("perception")
        p = self.declare_parameter
        p("input", "camera")                 # what perception reads at start: camera | dataset
        p("input_file", "")                  # where the input in use is kept for a perception started again by its
        p("launch_id", "")                   # launch (this one's id); either empty: never kept
        for name in INPUTS:
            d = DEFAULT_INPUTS[name]
            p(f"{name}.color_topic", d.color_topic)
            p(f"{name}.depth_topic", d.depth_topic)
            p(f"{name}.camera_info_topic", d.camera_info_topic)
            p(f"{name}.spatial_profile", d.spatial_profile)     # calibrated thresholds + the sensor's depth range
            p(f"{name}.preview_topic", d.preview_topic)         # announced for the Console's camera view
        p("depth_scale", 0.001)
        p("detector.model", "/models/yolo/yoloe-26s-seg-pf.pt")   # prompt-free: no word list; its TensorRT engine
                                                                   # (<stem>_fp16.engine) is used when it exists
        p("detector.vocabulary", [""])           # word list for a text-prompt model (srm-v1/v2 baselines)
        p("search.text_encoder", "/models/yolo/mobileclip_blt.ts")   # matches asked names to the detector's labels
        p("search.name_index", "/models/yolo/name_index")              # its cached embeddings (scripts/install.sh)
        p("search.encoder_idle_s", 30.0)       # the encoder, preloaded for a question, is released after this idle time
        p("detector.confidence", 0.25)
        p("detector.image_size", 640)
        p("detector.device", "auto")
        p("colour_names", "/models/colour_names/w2c.txt")   # the colour-name table; missing: colours never read
        p("relation_engine", LATEST)          # versioned spatial relationship modelling engine
        p("naming_engine", LATEST_NAMING)     # versioned object naming engine (tracking.NAMING_ENGINES)
        p("tracker.min_hits", 3)
        p("tracker.max_age_s", 2.0)
        p("search.buffer_s", 20.0)
        p("search.every_s", 0.7)
        p("sync_slop_s", 0.04)               # max stamp difference of a colour/depth pair
        p("odometry_topic", "/odometry/filtered")   # the motion layer's fused odometry (robot_localization's EKF)
        p("imu_topic", "/imu")               # the base's IMU (its gravity: the base's tilt, for the camera mount)
        p("cpu_threads", 0)                  # PyTorch CPU threads; 0 = library default. Leave cores to the LLM.
        p("max_rate_hz", 0.0)                # cap on processed frames per second; 0 = as fast as possible
        p("publish_debug_image", False)
        p("camera.mount_file", "")           # the measured camera mount (JSON); empty: measured anew at every start
        p("max_turn_rate", 0.3)              # rad/s: frames taken while the base turns faster are not measured (stage 3)
        p("world_frame", "map")              # stage 3: objects get a place in this frame when TF has the camera's
                                             # pose in it (the motion stack); empty: never looked up

        g = lambda name: self.get_parameter(name).value  # noqa: E731
        self.world_frame = g("world_frame")
        self.max_turn_rate = float(g("max_turn_rate"))
        self.turn = OdometryTurn()               # the base's yaw from the fused odometry (while the motion stack runs)
        self._odom_speed = None                  # (stamp, |linear| m/s, |angular| rad/s), the newest odometry
        self._still_at = None                    # the last frame's stamp, for the interval the stillness is judged on
        self._turn_skips = 0
        try:
            from nav_msgs.msg import Odometry
            self.create_subscription(Odometry, g("odometry_topic"), self._on_odom, 20)
        except ImportError:
            self.get_logger().warning("nav_msgs is not installed: no odometry for tracking while turning")
        # (stamp, ax, ay, az, |gyro|): two seconds of the LIMO's 100 Hz, and as many queued while a frame is processed
        # (up to a second on the board: a sensor queue of 5 kept too few for a window and the mount lost the base's up)
        self._imu: Deque[Tuple[float, float, float, float, float]] = deque(maxlen=IMU_KEPT)
        if g("imu_topic"):
            from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
            from sensor_msgs.msg import Imu
            self.create_subscription(Imu, g("imu_topic"), self._on_imu, QoSProfile(
                history=HistoryPolicy.KEEP_LAST, depth=IMU_KEPT, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.tf_buffer = None
        if self.world_frame:
            try:                                 # TF is read only while something publishes it (the motion stack)
                from tf2_ros import Buffer, TransformListener
                self.tf_buffer = Buffer()
                self._tf_listener = TransformListener(self.tf_buffer, self)
            except ImportError:
                self.get_logger().warning("tf2_ros is not installed: objects get no place in the map")
        if g("cpu_threads") > 0:
            import torch
            torch.set_num_threads(g("cpu_threads"))
        vocabulary = [v for v in g("detector.vocabulary") if v] or list(INDOOR_VOCABULARY)
        started = time.monotonic()
        warm_up(g("relation_engine"))   # numba kernels first: on aarch64 they must link before CUDA maps its memory
        self.get_logger().info(f"relation engine compiled in {time.monotonic() - started:.1f} s")
        detector = Detector(g("detector.model"), vocabulary=vocabulary,
                            confidence=g("detector.confidence"), image_size=g("detector.image_size"),
                            device=g("detector.device"))
        self.inputs = {name: Input(name, g(f"{name}.color_topic"), g(f"{name}.depth_topic"),
                                   g(f"{name}.camera_info_topic"), g(f"{name}.spatial_profile"),
                                   g(f"{name}.preview_topic")) for name in INPUTS}
        self._camera_configured = self.inputs["camera"].spatial_profile
        self._camera_profile(None)
        self.engine = engine(g("relation_engine"))
        self.detector = detector
        self.colour_names = None
        if os.path.exists(g("colour_names")):
            self.colour_names = ColourNames.read(Path(g("colour_names")))
        else:
            self.get_logger().warning(f"no colour-name table at {g('colour_names')}: object colours are not read")
        self.get_logger().info(f"{self.engine.name}: {self.engine.title}, {len(self.engine.relations)} relations")
        self.depth_scale = g("depth_scale")
        self.min_period = 1.0 / g("max_rate_hz") if g("max_rate_hz") > 0 else 0.0
        self.sync_slop_s = g("sync_slop_s")
        naming = naming_engine(g("naming_engine"))       # an unknown one fails here, at start
        self.get_logger().info(f"{naming.name}: {naming.title}")
        self._tracking = {"min_hits": g("tracker.min_hits"), "max_age_s": g("tracker.max_age_s"),
                          "naming_engine": naming.name}
        self._search_buffer = (g("search.buffer_s"), g("search.every_s"))
        self._last_start = 0.0
        self.encoder = TextEncoder(g("search.text_encoder"))
        self.matcher = NameMatcher(self.encoder.encode, reference_categories(), cache_dir=g("search.name_index"),
                                   cache_key=self.encoder.key)
        self.finder = ObjectFinder(self.matcher.match_all, None, self._release_encoder)
        self._encoder_idle_s = g("search.encoder_idle_s")
        self._encoder_since = 0.0
        self.input: Optional[Input] = None
        self._input_subscriptions = []
        self._input_file, self._launch_id = g("input_file"), g("launch_id")
        self._restarted: Optional[SceneReset] = None    # announced with the first scene graph after a respawn

        self.get_logger().info(f"loading detector {detector.engine_path or detector.model_path} ...")
        started = time.monotonic()
        detector(np.zeros((480, 640, 3), np.uint8))  # warm-up so the first real frame is not slow
        self.get_logger().info(f"detector ready in {time.monotonic() - started:.1f} s: {len(detector.labels)} names "
                               f"({detector.backend})")
        started = time.monotonic()
        self.matcher.prepare()                        # cached by the installer: no encoder at start
        self.matcher.set_labels(detector.labels)
        self.encoder.release()                        # in case the cache was missing and it had to embed
        self.get_logger().info(f"name matching ready in {time.monotonic() - started:.1f} s "
                               f"({len(self.matcher.names)} reference names, {len(detector.labels)} labels)")

        self.graph_pub = self.create_publisher(SceneGraph, "/cognitus/scene_graph", 10)
        self.ready_pub = self.create_publisher(Empty, "/cognitus/perception/ready", 10)   # registration: send the next
        self.pair_pubs = (self.create_publisher(Image, "/cognitus/perception/color", PAIR),
                          self.create_publisher(Image, "/cognitus/perception/depth", PAIR))
        self.debug_pub = (self.create_publisher(Image, "/cognitus/perception/debug_image", 2)
                          if g("publish_debug_image") else None)
        self.search_pub = self.create_publisher(String, "/cognitus/searches", 10)
        # the detector's labels (JSON list), for the brain's matching of a question's words to them
        self.create_publisher(String, "/cognitus/perception/labels", LATCHED).publish(
            String(data=json.dumps(list(detector.labels))))
        self.active_pub = self.create_publisher(String, "/cognitus/input/active", LATCHED)
        self.reset_pub = self.create_publisher(SceneReset, "/cognitus/scene/reset", 10)
        self.create_service(FindObjects, "/cognitus/find_objects", self._on_find)
        self.create_service(SelectInput, "/cognitus/input/select", self._on_select)
        self.create_subscription(SceneReset, "/cognitus/scene/reset", self._on_reset, 10)
        self.create_subscription(String, "/cognitus/platform", self._on_platform, LATCHED)
        self.mount_file = g("camera.mount_file")
        self.mount: Optional[MountCalibration] = None
        self.mount_pub = self.create_publisher(String, "/cognitus/camera/mount", LATCHED)
        self.create_subscription(String, "/cognitus/console/mount", self._on_mount_command, 10)
        # the brain asks the language model what a question is about: a search may follow, load the text encoder
        self.create_subscription(Empty, "/cognitus/names/preload", self._on_preload, 10)
        self.create_timer(5.0, self._idle_encoder)

        self._have_info = False
        self._shape_reported = False
        self._frames = 0
        self._failures = 0
        self._last_frame = None
        self._t_stats = time.monotonic()
        self._waiting = ""                       # what perception was last said to wait for ("": it measures)
        self.create_timer(10.0, self._log_stats)
        kept = kept_input(self._input_file, self._launch_id) if self._input_file and self._launch_id else None
        first = kept or g("input")
        selection = select_input(self.inputs, None, first)
        if not selection.ok:
            raise SystemExit(f"perception: {selection.message}")
        self._use(self.inputs[first])
        if kept:
            self.get_logger().info(f"started again by its launch: input {kept} as before, its tracks anew")
            self._restarted = SceneReset(stamp=self._reset_stamp, input=kept, reason="perception restarted")

    # -- input
    def _use(self, source: Input) -> None:
        """Read ``source`` from now on: its topics, its sensor profile, a fresh world."""
        for sub in self._input_subscriptions:
            self.destroy_subscription(sub)
        self.input = source
        self._restarted = None                  # a change announces its own new world
        self.pipeline = self.engine.pipeline(source.spatial_profile, self.detector)
        self.pipeline.colour_names = self.colour_names
        self.finder.pipeline = self.pipeline                # searches measure with the same chain
        self._tracker_config = tracking(source.spatial_profile, **self._tracking)
        self._have_info = False
        self._clear(self.get_clock().now().to_msg())
        self.mount = None
        physical = self.pipeline.physical
        if source.name == "camera" and physical is not None and physical.mount_up is not None:
            stored, why = load_mount(self.mount_file)
            if why:
                self.get_logger().info(f"camera mount: {why}; measuring it from the floor")
            self.mount = MountCalibration(profile_mount(physical.mount_up, physical.camera_height_min), stored,
                                          physical.depth_range or (self.pipeline.config.d_min,
                                                                   self.pipeline.config.d_max))
            self._apply_mount()
        else:
            self._publish_mount()               # no camera mount while recorded scenes play
        newest = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.BEST_EFFORT)
        color = Subscriber(self, Image, source.color_topic, qos_profile=newest)
        depth = Subscriber(self, Image, source.depth_topic, qos_profile=newest)
        self.sync = ApproximateTimeSynchronizer([color, depth], queue_size=2, slop=self.sync_slop_s)
        self.sync.registerCallback(self._on_rgbd)
        info = self.create_subscription(CameraInfo, source.camera_info_topic, self._on_info, qos_profile_sensor_data)
        self._input_subscriptions = [color.sub, depth.sub, info]
        config, physical = self.pipeline.config, self.pipeline.physical
        self.active_pub.publish(String(data=json.dumps(source.announcement((config.d_min, config.d_max),
                                                                            self.max_turn_rate))))
        if self._input_file and self._launch_id:
            try:
                keep_input(self._input_file, self._launch_id, source.name)
            except OSError as exc:
                self.get_logger().warning(f"input not kept for a restart ({exc}): one would start on "
                                          f"{self.get_parameter('input').value}")
        reasoned = ""
        if physical is not None:                # srm-v3 has its own range: the profile's is for display
            reasoned = (f"; relations from {physical.depth_range[0]}-{physical.depth_range[1]} m"
                        if physical.depth_range else "; relations from all valid depth")
        self.get_logger().info(f"input {source.name}: {source.color_topic} + {source.depth_topic}; sensor profile "
                               f"{source.spatial_profile} (depth shown {config.d_min}-{config.d_max} m{reasoned})")

    def _clear(self, stamp: Time) -> None:
        """Forget the scene: tracks and keyframes start again; frames stamped before ``stamp`` are ignored."""
        self.tracker = ObjectTracker(self._tracker_config)
        self.ego = ImageShift()                 # the camera's own image motion (recorded scenes)
        self._tracked_at = None                 # the stamp of the last tracked frame (the odometry's turn since)
        self.keyframes = KeyframeBuffer(*self._search_buffer)
        self._last_frame = None
        self._reset_stamp = stamp
        self._reset_at = stamp_to_sec(stamp)

    def _camera_profile(self, report: Optional[dict]) -> bool:
        """Set the camera input's sensor profile from the parameter or the discovery report; True if it changed."""
        name, why = camera_profile(self._camera_configured, report, PROFILES)
        if name == self.inputs["camera"].spatial_profile:
            return False
        self.inputs["camera"] = replace(self.inputs["camera"], spatial_profile=name)
        self.get_logger().info(f"camera sensor profile {name} ({why})")
        return True

    def _on_platform(self, msg: String) -> None:
        try:
            report = json.loads(msg.data)
        except ValueError:
            self.get_logger().warning("unreadable hardware report on /cognitus/platform")
            return
        if self._camera_profile(report) and self.input is not None and self.input.name == "camera":
            self._use(self.inputs["camera"])
            self.reset_pub.publish(SceneReset(stamp=self._reset_stamp, input="camera", reason="camera profile"))

    def _on_select(self, request, response):
        selection = select_input(self.inputs, self.input.name, request.source)
        response.ok, response.message = selection.ok, selection.message
        if selection.change:
            self._use(self.inputs[request.source])
            self.reset_pub.publish(SceneReset(stamp=self._reset_stamp, input=request.source,
                                              reason=f"input {request.source}"))
        elif not selection.ok:
            self.get_logger().warning(f"input not changed: {selection.message}")
        response.active = self.input.name
        return response

    def _on_reset(self, msg: SceneReset) -> None:
        if msg.input != self.input.name or stamp_to_sec(msg.stamp) <= self._reset_at:
            return                     # another input's world, or a reset this node has already applied
        self._clear(msg.stamp)
        self.get_logger().info(f"new world: {msg.reason}")

    def _on_info(self, msg: CameraInfo) -> None:
        self.pipeline.set_intrinsics(msg.k)                 # searches measure with the same pipeline
        if not self._have_info:
            self._have_info = True
            self.get_logger().info(f"camera intrinsics fx={msg.k[0]:.1f} fy={msg.k[4]:.1f} "
                                   f"cx={msg.k[2]:.1f} cy={msg.k[5]:.1f}")

    def _on_rgbd(self, color: Image, depth: Image) -> None:
        try:
            self._frame(color, depth)
        finally:                                 # processed, skipped or failed: the registration may send the next
            self.ready_pub.publish(Empty())

    def _frame(self, color: Image, depth: Image) -> None:
        if not self._have_info or time.monotonic() - self._last_start < GATE_SLACK * self.min_period:
            return
        if stamp_to_sec(color.header.stamp) < self._reset_at:
            return                                          # a frame of the previous world, still in flight
        self._last_start = time.monotonic()
        bgr = image_to_bgr(color)
        raw = depth_image_to_array(depth)
        if raw.shape != bgr.shape[:2]:
            self._failures += 1                 # counted in the 10-s statistics; said once
            if not self._shape_reported:
                self._shape_reported = True
                self.get_logger().error(f"depth {raw.shape[1]}x{raw.shape[0]} does not match colour "
                                        f"{bgr.shape[1]}x{bgr.shape[0]}: frames dropped (the depth must be "
                                        f"registered to the colour camera)")
            return
        stamp = stamp_to_sec(color.header.stamp)
        rate = self.turn.rate(stamp) if self.input.name == "camera" else None
        if rate is not None and abs(rate) > self.max_turn_rate:
            self._turn_skips += 1                # turning too fast: colour and depth no longer show one moment
            return
        depth_m = received_depth(raw, self.depth_scale)
        try:
            frame = self.pipeline.process(bgr, depth_m, stamp=stamp)
        except Exception as exc:  # one bad frame must not take perception down
            self._failures += 1
            self.get_logger().error(f"frame dropped: {exc}")
            return
        # a hand-held recorded camera turns between frames: its image motion keeps the tracks; the robot's turns come
        # from its odometry (stage 3); a still robot needs neither
        shift = self.ego.update(bgr)
        pose = self._camera_pose(color.header)
        if self.mount is not None:
            fx = float(self.pipeline.camera_matrix(depth_m.shape[:2])[0, 0])
            self._observe_mount(depth_m, self._standing_still(stamp, shift, fx), stamp, pose)
        if self.input.name == "dataset":
            track_shift = shift
        else:
            fx = float(self.pipeline.camera_matrix(depth_m.shape[:2])[0, 0])
            track_shift = None if self._tracked_at is None else self.turn.shift(self._tracked_at, stamp, fx)
        self._tracked_at = stamp
        self.tracker.update(frame, track_shift)
        # a keyframe's every detection gets its colour names: a search may find it there
        self.pipeline.finish(frame, bgr, depth_m, pose, keyframe=self.keyframes.wants(frame.stamp))
        # srm-v3 searches read the stored frame; the box engines measure a found box on the depth
        self.keyframes.offer(frame.stamp, frame, raw if self.pipeline.physical is None else None, self.depth_scale)
        for pub, image in zip(self.pair_pubs, (color, depth)):
            if pub.get_subscription_count():
                pub.publish(image)              # the pair this graph describes, for the screen and a recording
        if self._restarted is not None:         # after the tracks of the perception that died, before the new ones
            self.reset_pub.publish(self._restarted)  # (published now, the subscribers have long been matched)
            self._restarted = None
        self.graph_pub.publish(frame_to_msg(frame, color.header, self.engine.name))
        if self.debug_pub is not None:
            self.debug_pub.publish(bgr_to_image(_draw(bgr, frame), color.header))
        self._frames += 1
        self._last_frame = frame

    # -- stage 3: the base's turns and where the objects are in the map
    def _on_odom(self, msg) -> None:
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        stamp, rate = stamp_to_sec(msg.header.stamp), float(msg.twist.twist.angular.z)
        self.turn.add(stamp, yaw, rate)
        t = msg.twist.twist.linear
        self._odom_speed = (stamp, math.hypot(t.x, t.y), abs(rate))

    def _standing_still(self, stamp: float, shift, fx: float) -> bool:
        """Whether the camera stood still since the last frame (for the mount's measurement): from the base's
        odometry while it is fresh, where its turn and its drive over the frame interval would move the image by less
        than ``STILL_PX`` (the turn at the focal length; the drive for a point at the sensor's near limit, the most a
        drive moves the image); else from the image, whose "cannot tell" (no texture, a weak correlation) is not
        taken for still."""
        dt, self._still_at = (stamp - self._still_at if self._still_at is not None else None), stamp
        odom = self._odom_speed
        if odom is not None and abs(stamp - odom[0]) < ODOM_FRESH_S:
            if dt is None:
                return False                    # no interval yet
            near = max(float(self.pipeline.config.d_min), 0.1)
            return fx * odom[2] * dt < STILL_PX and fx * odom[1] * dt / near < STILL_PX
        return self.ego.known and math.hypot(*shift) < STILL_PX

    def _camera_pose(self, header) -> Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]]:
        """Where the camera is in the map when the motion stack knows it (TF from ``world_frame`` to the image's
        frame at its time): translation and quaternion, which give every object of the live camera its place in the
        map and the mount check the floor's place; None without it, and for a recorded scene (which is not in the
        robot's map)."""
        if self.tf_buffer is None or not header.frame_id or self.input.name != "camera":
            return None
        try:
            tf = self.tf_buffer.lookup_transform(self.world_frame, header.frame_id, header.stamp)
        except Exception:                                    # no map, no pose at that time: an ordinary case
            return None
        t, q = tf.transform.translation, tf.transform.rotation
        return (t.x, t.y, t.z), (q.x, q.y, q.z, q.w)

    # -- the camera mount
    def _observe_mount(self, depth_m: np.ndarray, still: bool, stamp: float, pose) -> None:
        was_measuring = self.mount.measuring
        place = None if pose is None else (quaternion_matrix(*pose[1]), np.asarray(pose[0], float))
        event = self.mount.observe(depth_m, self.pipeline.camera_matrix(depth_m.shape), still, time.time(),
                                   self._base_up(stamp), place)
        if event == "measured":
            m = self.mount.mount
            save_mount(self.mount_file, m)
            self._apply_mount()
            self.get_logger().info(f"camera mount measured from the floor: pitch {m.pitch_deg:.2f} deg, roll "
                                   f"{m.roll_deg:.2f} deg, height {m.height_m:.3f} m; depth noise {m.noise}")
        elif event in ("failed", "drift"):
            self.get_logger().warning(f"camera mount: {self.mount.warning}")
        elif event == "local":
            self.get_logger().info(f"camera mount: {self.mount.warning}")
        elif event == "tilted":
            self._apply_mount()
        if event or self.mount.measuring or was_measuring:
            self._publish_mount()

    def _on_imu(self, msg) -> None:
        a, w = msg.linear_acceleration, msg.angular_velocity
        self._imu.append((stamp_to_sec(msg.header.stamp), a.x, a.y, a.z,
                          math.sqrt(w.x * w.x + w.y * w.y + w.z * w.z)))

    def _base_up(self, at: float) -> Optional[np.ndarray]:
        """The base's up in its own axes from its IMU at the frame's time ``at`` (the mean specific force of the
        readings over ``IMU_WINDOW_S`` before it, which at rest is gravity's reaction; by the readings' own stamps,
        as a frame is processed long after its readings arrived), or None without them or while any of them turned."""
        recent = [r for r in self._imu if at - IMU_WINDOW_S < r[0] <= at]
        if len(recent) < IMU_MIN_READINGS or max(r[4] for r in recent) > IMU_STILL_RAD_S:
            return None
        mean = np.mean([r[1:4] for r in recent], axis=0)
        norm = float(np.linalg.norm(mean))
        return mean / norm if 0.8 * 9.81 < norm < 1.2 * 9.81 else None

    def _apply_mount(self) -> None:
        """The physical engines reason with the mount in use (on the floor the base stands on now) and the tracker
        with its noise law."""
        m = self.mount.mount
        self.pipeline.physical = replace(self.pipeline.physical, mount_up=tuple(float(v) for v in self.mount.up),
                                         camera_height_min=m.camera_height_min)
        self._tracker_config = replace(self._tracker_config, depth_noise=tuple(m.noise))
        self.tracker.config = self._tracker_config
        self._publish_mount()

    def _publish_mount(self) -> None:
        self.mount_pub.publish(String(data=json.dumps(self.mount.status() if self.mount else {"state": "none"})))

    def _on_mount_command(self, msg: String) -> None:
        if self.mount is None:
            self.get_logger().warning("camera mount: the camera is not the input")
            return
        try:
            command = json.loads(msg.data)
        except ValueError:
            return
        if command.get("action") == "measure":
            self.mount.measure()
            self.get_logger().info("camera mount: measuring from the floor (the robot must stand still)")
            self._publish_mount()
        elif command.get("action") == "set":
            problem = self.mount.set_manual(command, time.time())
            if problem:
                self.mount.warning = f"mount not set: {problem}"
                self._publish_mount()
                return
            save_mount(self.mount_file, self.mount.mount)
            self._apply_mount()
            m = self.mount.mount
            self.get_logger().info(f"camera mount set by hand: pitch {m.pitch_deg} deg, roll {m.roll_deg} deg, "
                                   f"height {m.height_m} m")

    def _on_preload(self, _msg: Empty) -> None:
        self.encoder.preload()
        self._encoder_since = time.monotonic()

    def _release_encoder(self) -> None:
        self.encoder.release()
        self._encoder_since = 0.0

    def _idle_encoder(self) -> None:
        """Release the encoder a question loaded when no search followed."""
        if self._encoder_since and time.monotonic() - self._encoder_since > self._encoder_idle_s:
            self._release_encoder()

    def _on_find(self, request, response):
        started = time.perf_counter()
        try:
            result = self.finder.search(list(request.queries), self.keyframes.frames)
        except Exception as exc:  # a failed search must not take perception down
            self.get_logger().error(f"search for {list(request.queries)} failed: {exc}")
            return response
        result.elapsed_s = time.perf_counter() - started
        now = self.get_clock().now().nanoseconds * 1e-9
        self.get_logger().info(f"searched {result.frames_searched} views for {result.queries} in "
                               f"{result.elapsed_s:.1f} s: found {[f.query for f in result.found]}")
        self.search_pub.publish(String(data=json.dumps(search_record(now, result))))
        response.found = [self._found_msg(f, now) for f in result.found]
        response.similar = [self._found_msg(f, now) for f in result.similar]
        response.matched = [MatchedName(query=q, labels=list(result.matched.get(q, ()))) for q in result.queries]
        response.frames_searched = result.frames_searched
        response.elapsed_s = float(result.elapsed_s)
        return response

    @staticmethod
    def _found_msg(f, now: float) -> FoundObject:
        obj = SceneObject(f.label, f.confidence, f.bbox, f.features, f.track_id, f.name, bearing_deg=f.bearing_deg,
                          range_m=f.range_m, low_m=f.low_m, high_m=f.high_m, extent_m=f.extent_m,
                          extent_whole=f.extent_whole, colour_names=f.colour_names)
        return FoundObject(query=f.query, age_s=float(now - f.stamp), observation=object_to_msg(obj),
                           relation_labels=[r[0] for r in f.relations],
                           relation_tracks=[int(r[1]) for r in f.relations])

    def _log_stats(self) -> None:
        now = time.monotonic()
        rate = self._frames / (now - self._t_stats)
        frame = self._last_frame
        if frame is None or rate == 0.0:          # said once when it starts waiting, not every ten seconds
            idle = self.input.name == "dataset" and not self._have_info
            waiting = ("idle: no recorded scene is playing" if idle else "0.0 Hz: waiting for " +
                       ("camera info" if not self._have_info else "a colour/depth pair within sync_slop_s"))
            if waiting != self._waiting:         # one severity per call site: rclpy refuses a change of it
                if idle:
                    self.get_logger().info(waiting)
                else:
                    self.get_logger().warning(waiting)
            self._waiting = waiting
        else:
            self._waiting = ""
            t = frame.timing_ms
            self.get_logger().info(f"{rate:.1f} Hz | detect {t['detect']:.0f} ms, depth {t['depth']:.1f} ms, "
                                   f"relations {t['relations']:.1f} ms, track {t.get('track', 0.0):.1f} ms | "
                                   f"{len(frame.objects)} objects, "
                                   f"{len(frame.relations)} relations"
                                   + (f" | {self._failures} frames failed" if self._failures else "")
                                   + (f" | {self._turn_skips} skipped while turning" if self._turn_skips else ""))
        self._frames, self._failures, self._turn_skips, self._t_stats = 0, 0, 0, now


def _draw(bgr: np.ndarray, frame) -> np.ndarray:
    img = bgr.copy()
    for obj in frame.objects:
        if not obj.confirmed:
            continue
        x0, y0, x1, y1 = (int(v) for v in obj.bbox)
        colour = (0, 220, 255) if obj.has_depth else (160, 160, 160)
        cv2.rectangle(img, (x0, y0), (x1, y1), colour, 2)
        text = f"{obj.name} {obj.distance:.1f}m" if obj.has_depth else obj.name
        cv2.putText(img, text, (x0 + 3, y0 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
    return img


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:                                    # raised by a callback the stop overtook (it published
        if rclpy.ok():                                   # after the context was shut down): the stop's, no fault
            raise
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)    # the stop is under way: a repeated signal (a launch
        signal.signal(signal.SIGTERM, signal.SIG_IGN)   # passes on one its group already had) must not cut it
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
