"""ROS 2 node ``console``: the Console following the running stack.

It subscribes to what the stack publishes (scene graphs, the brain's scene view, utterances, speech, questions,
searches) and feeds the Console server, which runs on an asyncio loop in a second thread.  Each scene graph is shown
on the picture it was computed from, matched by its exact stamp: a recorded scene's frame is read from disk (the
dataset player stamps every frame number on ``/cognitus/sim/frame``), the live camera's pair is the one perception
republishes for each graph (``/cognitus/perception/color``, ``/depth``), taken only while a browser shows a camera
panel (browsers say so with ``watch``).  Pictures are encoded only when a browser asks for them.  The camera view
also streams the picture at the source's own rate while a browser keeps the stream open (``stream``): a recorded
scene's every played frame (its boosted copy on disk), or the camera's preview (the input's ``preview_topic``, which
the depth registration publishes only while it has a subscriber).  The stable
relations and the place shown come from the brain's own scene memory (``/cognitus/scene/view``), so the screen shows
what the robot will say.

Topics out: ``/cognitus/console/activate`` (``std_msgs/Empty``, the start screen's Activate button: the brain's
self-introduction and onboarding), ``/cognitus/console/ask`` (``std_msgs/Empty``, the Ask button's tap to talk: the
brain opens the conversation as "Hey Kogi" alone does; a tap while the robot speaks first cuts its sentence on
``/cognitus/speech/stop``, as the wake phrase over its voice does), ``/cognitus/onboarding/answer`` (``std_msgs/String``, JSON ``{"step", "value"}``: an answer
given on the question card), ``/cognitus/console/record`` (``std_msgs/Bool``, latched: the Record toggle, a full
session with images while the camera is the input; cleared when the recorder reports that a recording ended by
itself, so it never reopens one), ``/cognitus/console/delete_recordings`` (``std_msgs/Empty``: the recorder deletes
the recordings), ``/cognitus/console/forget`` (``std_msgs/Empty``: the brain deletes every episodic memory and turn trace, the
recorder every live record) and
``/cognitus/console/mount`` (``std_msgs/String`` JSON: perception measures the camera mount from the floor, or takes
one typed in by hand).

Activation follows the robot: the brain latches whether it is active on ``/cognitus/robot/active`` (Activate ..
Sleep), and the start screen shows whenever it is not, whoever activated it and whichever restarted (a Console
started while the robot is active shows the robot; a brain started again asks to be activated).

The System view: the hardware report of ``cognitus_platform`` (``/cognitus/platform``, latched JSON)
is forwarded as ``platform``, the brain's onboarding state (``/cognitus/onboarding/state``, latched JSON) as
``onboarding``, the recorder's state (``/cognitus/recorder/state``, latched JSON) as ``recording``, and the brain's
conversation state (``/cognitus/conversation``, latched JSON: awake after the wake phrase) as ``conversation``, and
the camera's mount and checks (``/cognitus/camera/mount`` from perception, ``/cognitus/camera/check`` from the depth
registration, both latched JSON) as ``camera``; all outlive a new epoch.

The source selector of the robot screen: the node follows perception's input (``/cognitus/input/active``; the
images it shows come from that input's topics), the dataset player (``/cognitus/dataset/library``, ``/status``) and
the robot's camera (the camera supervisor's ``/cognitus/camera/state``, latched JSON; without a supervisor, its
camera info arriving on ``camera_info_topic``), forwards them as ``library`` and
``player`` messages, and turns a browser's ``source`` / ``scene`` message into calls of ``/cognitus/input/select``
and ``/cognitus/dataset/command`` (made in order from the ROS thread).  ``/cognitus/scene/reset`` (a new scene or
input) starts the Console's own scene memory and robot state again and clears the screens (a new epoch).
"""

from __future__ import annotations

import asyncio
import json
import math
import queue
import signal
import subprocess
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from aiohttp import web
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool, Empty, String

from cognitus_msgs.msg import DatasetFrame, SceneGraph, SceneReset, SpeechAudio, Utterance
from cognitus_msgs.srv import DatasetCommand, SelectInput
from cognitus_cognition import llm_settings
from cognitus_perception.conversions import depth_image_to_array, image_to_bgr, msg_to_frame, stamp_to_sec

from .server import HUB, find_root, find_web_dir, make_app
from .state import (FrameBuilder, LiveSelector, LiveState, camera_info, camera_message, conversation_message,
                    llm_message, onboarding_message, platform_message, recording_message)

KIOSK_UNIT = Path("/etc/systemd/system/cognitus-kiosk.service")   # installed by scripts/install.sh
IMAGE_KEYS = 4            # graphs whose pictures a browser can still ask for (it asks within about 100 ms)
PAIRS_KEPT = 4            # processed pairs waiting for their scene graph (it follows them at once)
DATASET_FRAMES = 64       # the dataset player's latest frame stamps
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
PAIR = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)


class LiveSource:
    """The server's view of the node (see :mod:`cognitus_console.server`)."""

    mode = "live"
    speed = 1.0
    cacheable = False

    def __init__(self, node: "ConsoleNode"):
        self.node = node

    def info(self) -> dict:
        return self.node.info()

    def clock(self) -> float:
        return self.node.now()

    async def start(self, hub) -> None:
        return None              # a person activates the robot: the brain's latched /cognitus/robot/active says whether

    async def stop(self) -> None:
        return None

    confirms_activation = False                  # the brain's /cognitus/robot/active wakes the screens, not a press

    def activate(self) -> Optional[str]:
        return self.node.activate()

    def deactivate(self) -> Optional[str]:
        return self.node.deactivate()

    def ask(self) -> Optional[str]:
        return self.node.ask()

    def select_input(self, kind: str) -> Optional[str]:
        return self.node.select_input(kind)

    def scene(self, action: str, item: Optional[str], on: bool) -> Optional[str]:
        return self.node.scene(action, item, on)

    def thumbnail(self, item: str) -> Optional[np.ndarray]:
        path = self.node.thumbnail_path(item)
        return None if path is None else cv2.imread(str(path))

    def rgb_file(self, key: int) -> Optional[Tuple[Path, int]]:
        """``(sequence, frame)`` when picture ``key`` is a recorded scene's frame on disk."""
        entry = self.node.images(key)
        return (entry[1], entry[2]) if entry is not None and entry[0] == "file" else None

    def rgb(self, key: int) -> Optional[np.ndarray]:
        entry = self.node.images(key)
        if entry is None:
            return None
        if entry[0] == "file":
            return cv2.imread(str(entry[1] / "rgb" / f"{entry[2]:06d}.jpg"))
        return None if entry[1] is None else image_to_bgr(entry[1])

    def depth(self, key: int) -> Optional[np.ndarray]:
        entry = self.node.images(key)
        if entry is None:
            return None
        if entry[0] == "file":
            raw = cv2.imread(str(entry[1] / "depth" / f"{entry[2]:06d}.png"), cv2.IMREAD_UNCHANGED)
        else:
            raw = None if entry[2] is None else depth_image_to_array(entry[2])
        if raw is None:
            return None
        return raw.astype(np.float32) if raw.dtype.kind == "f" else raw.astype(np.float32) * np.float32(0.001)

    def watch(self, rgb: bool, depth: bool) -> None:
        self.node.watch(rgb, depth)

    def stream(self, offer) -> None:
        self.node.stream(offer)

    def answer(self, step: str, value) -> Optional[str]:
        return self.node.answer(step, value)

    def record(self, on: bool) -> Optional[str]:
        return self.node.record(on)

    def delete_recordings(self) -> Optional[str]:
        return self.node.delete_recordings()

    def forget(self) -> Optional[str]:
        return self.node.forget()

    def mount(self, command: dict) -> Optional[str]:
        return self.node.mount(command)

    def screen(self, target: str) -> Optional[str]:
        return self.node.screen(target)

    def stop_robot(self) -> Optional[str]:
        return self.node.stop_robot()

    def language_model(self, mode: str, api_key: Optional[str]) -> Optional[str]:
        return self.node.language_model(mode, api_key)

    def audio(self, path: str) -> None:
        return None                      # live speech plays on the robot's speaker


def _stamp_key(stamp) -> Tuple[int, int]:
    return stamp.sec, stamp.nanosec


class ConsoleNode(Node):
    def __init__(self):
        super().__init__("console")
        for name, default in (("host", "0.0.0.0"), ("port", 8080), ("root", ""),
                              ("camera_info_topic", "/camera/color/camera_info"), ("depth_range_m", [0.3, 3.0]),
                              ("max_image_hz", 5.0),
                              ("title", "Live"), ("sensor", "ORBBEC Dabai"),
                              ("detector", ""), ("settings_dir", "")):
            self.declare_parameter(name, default)
        g = lambda name: self.get_parameter(name).value  # noqa: E731
        self.depth_range = [float(v) for v in g("depth_range_m")]
        self.min_image_period = 1.0 / max(float(g("max_image_hz")), 1e-3)
        self._describe = {"title": g("title"), "sensor": g("sensor") or None, "detector": g("detector") or None}
        self._t0 = self._seconds()
        self._lock = threading.Lock()
        self.state = LiveState()
        self.frames = FrameBuilder(own_memory=False)      # the brain's scene view gives the stable facts
        self._view: Optional[dict] = None
        self._pairs: "OrderedDict[Tuple[int, int], List[Optional[Image]]]" = OrderedDict()
        self._dataset_frames: "OrderedDict[Tuple[int, int], Tuple[str, int]]" = OrderedDict()
        self._watch = (False, False)          # whether a browser shows the camera picture, the depth picture
        self._pair_subs: Dict[int, object] = {}
        self._offer = None                    # the camera stream's intake while a browser keeps it open
        self._preview_topic = ""              # the input's picture at its own rate (input announcement); "": none
        self._preview_sub: Optional[Tuple[str, object]] = None     # (topic, subscription)
        self._state_timer = None
        self._images: "OrderedDict[int, tuple]" = OrderedDict()   # ("file", sequence, frame) | ("msg", colour, depth)
        self._key = 0
        self._key_at = -math.inf
        self._size: Optional[List[int]] = None
        self._unmatched = 0
        self._camera: Optional[dict] = None    # the input's intrinsics and image size (camera_info)
        self._engine: Optional[str] = None
        self.selector = LiveSelector()
        self._requests: "queue.Queue[List[tuple]]" = queue.Queue()
        self._info_sub = None
        self._reset_at = 0.0                 # graphs stamped before this belong to a previous world
        self._camera_was: Tuple[bool, Optional[str]] = (False, None)
        self._record_on = False              # the Record toggle as last published (latched)

        self.ask_pub = self.create_publisher(Empty, "/cognitus/console/ask", 10)
        self.cut_pub = self.create_publisher(Empty, "/cognitus/speech/stop", 10)   # a tap over the robot's sentence
        self._robot_speaking = False
        self._onboarding_phase = ""          # the brain's activation and onboarding (/cognitus/onboarding/state)
        self.activate_pub = self.create_publisher(Empty, "/cognitus/console/activate", 10)
        self.deactivate_pub = self.create_publisher(Empty, "/cognitus/console/deactivate", 10)
        self.answer_pub = self.create_publisher(String, "/cognitus/onboarding/answer", 10)
        self.record_pub = self.create_publisher(Bool, "/cognitus/console/record", LATCHED)
        self.delete_pub = self.create_publisher(Empty, "/cognitus/console/delete_recordings", 10)
        self.forget_pub = self.create_publisher(Empty, "/cognitus/console/forget", 10)
        self.mount_pub = self.create_publisher(String, "/cognitus/console/mount", 10)
        self.stop_pub = self.create_publisher(Bool, "/cognitus/motion/stop", 10)
        self.llm_pub = self.create_publisher(String, "/cognitus/settings/llm", LATCHED)
        self._motion = False                     # the motion governor runs (stage 3): the STOP button shows
        self._moving = False                     # the base moves now
        self.create_subscription(String, "/cognitus/motion/governor", self._on_governor, LATCHED)
        self._robot_active = False               # the brain's latched activation, as last heard
        self.create_subscription(Bool, "/cognitus/robot/active", self._on_robot_active, LATCHED)
        self._camera_checks = {"mount": None, "check": None}   # latched mount and registration checks
        self.select_client = self.create_client(SelectInput, "/cognitus/input/select")
        self.command_client = self.create_client(DatasetCommand, "/cognitus/dataset/command")
        root = find_root(g("root") or None)
        # the language model's mode and the cloud's key (cognitus_cognition.llm_settings), in <data_dir>/cognitus
        self.settings_dir = Path(g("settings_dir") or Path(root) / "data" / "cognitus")
        self._llm = {"mode": llm_settings.read_mode(self.settings_dir), "model": None, "ready": False, "error": None}
        self.llm_pub.publish(String(data=json.dumps({"mode": self._llm["mode"]})))
        # the robot screen's switch to the desktop: scripts/screen.sh, where the kiosk is installed
        self._screen_script = Path(root) / "scripts" / "screen.sh"
        self.desktop_switch = self._screen_script.is_file() and KIOSK_UNIT.is_file()
        self._serve(g("host"), int(g("port")), root)

        self._follow_info(g("camera_info_topic"))
        self.create_subscription(CameraInfo, g("camera_info_topic"), self._on_camera_alive, qos_profile_sensor_data)
        self.create_subscription(DatasetFrame, "/cognitus/sim/frame", self._on_dataset_frame, 50)
        self.create_subscription(String, "/cognitus/scene/view", self._on_view, LATCHED)
        self.create_subscription(String, "/cognitus/camera/state", self._on_camera_state, LATCHED)
        self.create_subscription(String, "/cognitus/input/active", self._on_input, LATCHED)
        self.create_subscription(String, "/cognitus/dataset/status", self._on_status, LATCHED)
        self.create_subscription(String, "/cognitus/dataset/library", self._on_library, LATCHED)
        self.create_subscription(SceneReset, "/cognitus/scene/reset", self._on_reset, 10)
        self.create_subscription(SceneGraph, "/cognitus/scene_graph", self._on_graph, 10)
        self.create_subscription(Utterance, "/cognitus/utterance", self._on_utterance, 10)
        self.create_subscription(SpeechAudio, "/cognitus/speech_audio", self._on_speech, 10)
        self.create_subscription(String, "/cognitus/asked", self._on_question, 10)
        self.create_subscription(String, "/cognitus/searches", self._on_search, 10)
        self.create_subscription(Bool, "/cognitus/speaking", self._on_speaking, LATCHED)
        self.create_subscription(Bool, "/cognitus/person_speaking", self._on_person, 10)
        self.create_subscription(String, "/cognitus/platform", self._on_platform, LATCHED)
        self.create_subscription(String, "/cognitus/camera/mount", lambda m: self._on_camera("mount", m), LATCHED)
        self.create_subscription(String, "/cognitus/camera/check", lambda m: self._on_camera("check", m), LATCHED)
        self.create_subscription(String, "/cognitus/onboarding/state", self._on_onboarding, LATCHED)
        self.create_subscription(String, "/cognitus/recorder/state", self._on_recorder, LATCHED)
        self.create_subscription(String, "/cognitus/conversation", self._on_conversation, LATCHED)
        self.create_subscription(String, "/cognitus/llm/state", self._on_llm, LATCHED)
        self._publish_llm()
        # browser commands wake the ROS thread at once (no polling); state timeouts arm their own timer
        self._wake = self.create_guard_condition(self._on_wake)
        self.create_timer(1.0, self._check_camera)
        self.create_timer(1.0, self._governor_alive)
        self.create_timer(30.0, self._log_unmatched)
        self.get_logger().info(f"console on http://{g('host')}:{g('port')}/")

    # -- server thread
    def _serve(self, host: str, port: int, root) -> None:
        self._loop = asyncio.new_event_loop()
        app = make_app(LiveSource(self), root, find_web_dir())
        self.hub = app[HUB]
        ready = threading.Event()
        failure: List[BaseException] = []

        def run() -> None:
            asyncio.set_event_loop(self._loop)
            runner = web.AppRunner(app)
            try:
                self._loop.run_until_complete(runner.setup())
                self._loop.run_until_complete(web.TCPSite(runner, host, port).start())
            except BaseException as exc:  # reported to the node's thread
                failure.append(exc)
                ready.set()
                return
            ready.set()
            self._loop.run_forever()
            self._loop.run_until_complete(runner.cleanup())

        self._thread = threading.Thread(target=run, name="console-server", daemon=True)
        self._thread.start()
        ready.wait()
        if failure:
            raise RuntimeError(f"console server could not start on {host}:{port}: {failure[0]}")

    def shutdown(self) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5.0)

    # -- source side (called from the server thread)
    def _seconds(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def now(self) -> float:
        return self._seconds() - self._t0

    def info(self) -> dict:
        with self._lock:
            scene = self.selector.describe()
            depth_range = self.selector.depth_range or self.depth_range
        described = scene or {"title": self._describe["title"], "scene": None, "source": "live camera",
                              "sensor": self._describe["sensor"]}
        return dict(described, mode="live", engine=self._engine,      # the language model: the llm message
                    detector=self._describe["detector"], duration_s=None, camera=self._camera,
                    depth_range_m=list(depth_range),
                    capabilities={"ask": True, "stop": self._motion, "audio": False,
                                  "desktop": self.desktop_switch, "sleep": True,
                                  "stream": bool(self._preview_topic)})

    def thumbnail_path(self, item: str) -> Optional[Path]:
        with self._lock:
            scene = self.selector.scenes.get(item)
        return Path(scene["thumbnail"]) if scene and scene.get("thumbnail") else None

    def select_input(self, kind: str) -> Optional[str]:
        with self._lock:
            error, requests = self.selector.plan_source(kind, self.now())
        return error or self._request(requests)

    def scene(self, action: str, item: Optional[str], on: bool) -> Optional[str]:
        with self._lock:
            error, requests = self.selector.plan_scene(action, item, on)
        return error or self._request(requests)

    def _request(self, requests: List[tuple]) -> Optional[str]:
        if any(r[0] == "select" for r in requests) and not self.select_client.service_is_ready():
            return "perception is not running (no /cognitus/input/select)"
        if any(r[0] == "command" for r in requests) and not self.command_client.service_is_ready():
            return "the dataset player is not running (no /cognitus/dataset/command)"
        if requests:
            self._requests.put(requests)
            self._wake.trigger()
        return None

    def watch(self, rgb: bool, depth: bool) -> None:
        """Whether some browser shows the camera picture and the depth picture (called from the server thread)."""
        self._requests.put([("watch", bool(rgb), bool(depth))])
        self._wake.trigger()

    def stream(self, offer) -> None:
        """A browser opened the camera stream (``offer`` takes its pictures), or the last one closed it (None)."""
        self._requests.put([("stream", offer)])
        self._wake.trigger()

    def images(self, key: int) -> Optional[tuple]:
        with self._lock:
            return self._images.get(key)

    def activate(self) -> Optional[str]:
        if self.count_subscribers("/cognitus/console/activate") == 0:
            return "the brain is not running (nobody takes /cognitus/console/activate)"
        self.activate_pub.publish(Empty())
        return None

    def deactivate(self) -> Optional[str]:
        """The Sleep button: the brain and the voice go quiet, a playing scene stops, the start screen returns."""
        self.deactivate_pub.publish(Empty())
        self.scene("stop", None, False)          # nothing to stop (the camera, no scene) is not an error here
        return None

    def answer(self, step: str, value) -> Optional[str]:
        if self.count_subscribers("/cognitus/onboarding/answer") == 0:
            return "the brain is not running (nobody takes /cognitus/onboarding/answer)"
        self.answer_pub.publish(String(data=json.dumps({"step": step, "value": value})))
        return None

    def record(self, on: bool) -> Optional[str]:
        with self._lock:
            error = self.selector.plan_record(on)
        if error:
            return error
        if self.count_subscribers("/cognitus/console/record") == 0:
            return "the recorder is not running (nobody takes /cognitus/console/record)"
        self.record_pub.publish(Bool(data=on))
        self._record_on = on
        return None

    def delete_recordings(self) -> Optional[str]:
        if self.count_subscribers("/cognitus/console/delete_recordings") == 0:
            return "the recorder is not running (nobody takes /cognitus/console/delete_recordings)"
        self.delete_pub.publish(Empty())
        return None

    def mount(self, command: dict) -> Optional[str]:
        if self.count_subscribers("/cognitus/console/mount") == 0:
            return "perception is not running (nobody takes /cognitus/console/mount)"
        if self._moving:          # the mount places the depth cloud the collision monitor reads (as measuring pauses)
            return "the camera mount can't be changed while the robot moves"
        self.mount_pub.publish(String(data=json.dumps(command)))
        self.get_logger().info(f"camera mount: {command['action']}")
        return None

    def stop_robot(self) -> Optional[str]:
        """The STOP button: the motion governor latches a stop (it holds until a person asks for motion again)."""
        self.stop_pub.publish(Bool(data=True))
        self.get_logger().info("STOP pressed")
        return None if self._motion else "no motion is running"

    def _on_robot_active(self, msg: Bool) -> None:
        """The robot's own activation: the start screen follows it, and a robot put to sleep (by the Sleep button or
        by voice) stops a playing scene as the button does."""
        was, self._robot_active = self._robot_active, bool(msg.data)
        if was and not msg.data:
            self.scene("stop", None, False)      # nothing playing (the camera, no scene) is no error here
        self.hub.set_activated(bool(msg.data))

    def _governor_alive(self) -> None:
        """A governor that went away without its last word (a crash): the STOP button goes with it, and nothing moves
        any more (the base's driver stops on its own without commands)."""
        if self._motion and self.count_publishers("/cognitus/motion/governor") == 0:
            self._motion = False
            self.hub.refresh_hello()
            if self._moving:
                self._moving = False
                self.hub.publish({"type": "motion", "t": round(self.now(), 3), "moving": False})

    def _on_governor(self, msg: String) -> None:
        """The STOP button shows while the motion governor runs; when the wheels start to turn, the screen shows the
        panels (the live picture with what the robot measures) instead of the face."""
        state = self._json(msg, "/cognitus/motion/governor")
        motion = state is not None and state.get("reason") != "the governor stopped"
        if motion != self._motion:
            self._motion = motion
            self.hub.refresh_hello()
        moving = bool(state) and (abs(state.get("linear") or 0.0) > 0.0 or abs(state.get("angular") or 0.0) > 0.0)
        if moving != self._moving:              # the camera view hides its overlay while the base moves
            self._moving = moving
            self.hub.publish({"type": "motion", "t": round(self.now(), 3), "moving": moving})
        if moving:
            self.hub.show_while_moving()

    def language_model(self, mode: str, api_key: Optional[str]) -> Optional[str]:
        """The settings' language model: ``mode`` (local | cloud) and, when given, a new key for the cloud.  The key
        goes only to its private file; the brain hears the mode and reads the key from there."""
        if mode == "cloud" and not api_key and not llm_settings.read_key(self.settings_dir):
            return "the cloud needs a Google API key: enter it from a browser on the network"
        try:
            llm_settings.write(self.settings_dir, mode, api_key)
        except OSError as exc:
            return f"the settings could not be kept ({exc.strerror or exc})"
        self.llm_pub.publish(String(data=json.dumps({"mode": mode})))
        waiting = None if self.count_subscribers("/cognitus/settings/llm") else \
            "the brain is not running: it takes this setting when it starts"
        self._llm.update(mode=mode, model=None, ready=False, error=waiting)   # the brain says which model next
        self._publish_llm()
        self.get_logger().info(f"language model: {mode}" + (" (a new API key kept)" if api_key else ""))
        return None

    def _on_llm(self, msg: String) -> None:
        state = self._json(msg, "/cognitus/llm/state")
        if state is not None:
            self._llm.update({k: state.get(k) for k in ("mode", "model", "ready", "error")})
            self._publish_llm()

    def _publish_llm(self) -> None:
        key_set = bool(llm_settings.read_key(self.settings_dir))
        self.hub.publish(llm_message(self.now(), dict(self._llm, key_set=key_set)))

    def forget(self) -> Optional[str]:
        if self.count_subscribers("/cognitus/console/forget") == 0:
            return "the brain is not running (nobody takes /cognitus/console/forget)"
        self.forget_pub.publish(Empty())
        self.get_logger().info("forget everything: asked the brain to delete every episodic memory")
        return None

    def screen(self, target: str) -> Optional[str]:
        """Open the desktop on the robot screen in place of the kiosk (which closes, and this page with it)."""
        if not self.desktop_switch:
            return "the desktop switch is not installed on this robot (scripts/install.sh sets up the kiosk)"
        self.get_logger().info(f"screen: switching to the {target}")
        subprocess.Popen([str(self._screen_script), target], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
        return None

    def ask(self) -> Optional[str]:
        """The Ask button: the brain opens the conversation; the face follows its state."""
        if self.count_subscribers("/cognitus/console/ask") == 0:
            return "the brain is not running (nobody takes /cognitus/console/ask)"
        if self._onboarding_phase in ("introducing", "onboarding"):    # its introduction and question go on
            return "I'm introducing myself; answer my question on the card or by voice"
        if self._robot_speaking:
            self.cut_pub.publish(Empty())         # a person cut in, as "Hey Kogi" over the robot's voice does
        self.ask_pub.publish(Empty())
        self.get_logger().info("tap to talk")
        return None

    # -- ROS side: the selector
    def _on_wake(self) -> None:
        while not self._requests.empty():
            self._call(self._requests.get())
        self._emit_state()

    def _call(self, requests: List[tuple]) -> None:
        """Make the first request; the next one when it succeeded; the player's answer after the last."""
        if not requests:
            self._publish_player(force=True)
            return
        first, rest = requests[0], requests[1:]
        if first[0] == "watch":
            self._watch = (first[1], first[2])
            self._follow_pairs()
            if rest:
                self._call(rest)
            return
        if first[0] == "stream":
            self._offer = first[1]
            self._follow_preview()
            if rest:
                self._call(rest)
            return
        if first[0] == "select":
            future = self.select_client.call_async(SelectInput.Request(source=first[1]))
        else:
            future = self.command_client.call_async(DatasetCommand.Request(command=first[1], scene=first[2],
                                                                           loop=first[3]))

        def done(f) -> None:
            response = f.result()
            if response is None or not response.ok:
                text = response.message if response is not None else "no response"
                self.hub.publish({"type": "error", "message": f"{' '.join(str(v) for v in first[1:3])}: {text}"})
                return
            self._call(rest)
        future.add_done_callback(done)

    def _follow_info(self, info_topic: str) -> None:
        """The camera info of the input perception reads (its intrinsics go into hello)."""
        if self._info_sub is not None:
            self.destroy_subscription(self._info_sub)
        self._info_sub = self.create_subscription(CameraInfo, info_topic, self._on_info, qos_profile_sensor_data)

    def _follow_pairs(self) -> None:
        """Take perception's processed pairs only while a browser shows them and the camera is the input (a
        recorded scene's frames are read from disk)."""
        camera = self.selector.input == "camera"
        for which, (topic, wanted) in enumerate((("/cognitus/perception/color", self._watch[0]),
                                                 ("/cognitus/perception/depth", self._watch[1]))):
            want = camera and wanted
            if want and which not in self._pair_subs:
                self._pair_subs[which] = self.create_subscription(
                    Image, topic, lambda msg, w=which: self._on_pair(msg, w), PAIR)
            elif not want and which in self._pair_subs:
                self.destroy_subscription(self._pair_subs.pop(which))
        if not self._pair_subs:
            self._pairs.clear()

    def _follow_preview(self) -> None:
        """Take the input's preview only while a browser streams it: the camera's colour image, or a recorded
        scene's frame numbers as the player plays them (their pictures are read from disk)."""
        topic = self._preview_topic if self._offer is not None else ""
        if self._preview_sub is not None and self._preview_sub[0] != topic:
            self.destroy_subscription(self._preview_sub[1])
            self._preview_sub = None
        if topic and self._preview_sub is None:
            if self.selector.input == "dataset":
                sub = self.create_subscription(DatasetFrame, topic, self._on_scene_preview, 10)
            else:
                sub = self.create_subscription(Image, topic, self._on_preview, qos_profile_sensor_data)
            self._preview_sub = (topic, sub)

    def _on_preview(self, msg: Image) -> None:
        offer = self._offer
        if offer is not None:
            offer(bgr=lambda: image_to_bgr(msg))

    def _on_scene_preview(self, msg: DatasetFrame) -> None:
        offer, status = self._offer, self.selector.status or {}
        if offer is not None and msg.scene == status.get("scene") and status.get("sequence"):
            offer(recorded=(Path(status["sequence"]), int(msg.frame)))

    def _on_input(self, msg: String) -> None:
        announcement = json.loads(msg.data)
        with self._lock:
            changed = self.selector.input_announced(announcement)
        if changed and self._record_on and announcement.get("input") != "camera":
            self.record_pub.publish(Bool(data=False))    # the latched toggle must not reopen a recording later
            self._record_on = False
        if changed:
            self._follow_info(announcement["camera_info_topic"])
            self._follow_pairs()
            self._preview_topic = announcement.get("preview_topic") or ""
            self._follow_preview()
            self._camera = None
            self.get_logger().info(f"showing input {announcement['input']}")
            self.hub.refresh_hello()
        self._publish_player(force=True)

    def _on_status(self, msg: String) -> None:
        with self._lock:
            changed = self.selector.dataset_status(json.loads(msg.data), self.now())
        if changed:
            self.hub.refresh_hello()
        self._publish_player()

    def _publish_player(self, force: bool = False) -> None:
        """The player message, when the browsers need it (they carry the position forward themselves)."""
        with self._lock:
            player = self.selector.player_update(self.now(), force)
        if player is not None:
            self.hub.publish(player)

    def _on_library(self, msg: String) -> None:
        with self._lock:
            library = self.selector.library(json.loads(msg.data), self.now())
        self.hub.publish(library)

    def _on_camera_alive(self, _msg: CameraInfo) -> None:
        with self._lock:
            was = self.selector.camera_available(self.now())
            self.selector.camera_seen(self.now())
        if not was:
            self._check_camera(force=True)

    def _on_camera_state(self, msg: String) -> None:
        state = self._json(msg, "/cognitus/camera/state")
        if state is not None:
            with self._lock:
                changed = self.selector.camera_state(state)
            if changed:
                self._check_camera(force=True)

    def _check_camera(self, force: bool = False) -> None:
        with self._lock:
            now = self.now()
            camera = (self.selector.camera_available(now), self.selector.live_state(now))
        if force or camera != self._camera_was:
            self._camera_was = camera
            self._publish_player(force=True)

    def _on_reset(self, msg: SceneReset) -> None:
        stamp = stamp_to_sec(msg.stamp)
        if stamp <= self._reset_at:
            return
        self._reset_at = stamp
        with self._lock:
            self.state = LiveState()
            self.frames = FrameBuilder(own_memory=False)
            self._images.clear()
        self._key_at = -math.inf
        self.hub.restart()
        self.get_logger().info(f"new world ({msg.reason}): screens cleared")

    # -- ROS side: activation, onboarding and the hardware report
    def _json(self, msg: String, topic: str) -> Optional[dict]:
        try:
            data = json.loads(msg.data)
        except ValueError:
            data = None
        if not isinstance(data, dict):
            self.get_logger().warning(f"ignored a message on {topic} that is not a JSON object")
            return None
        return data

    def _on_platform(self, msg: String) -> None:
        report = self._json(msg, "/cognitus/platform")
        if report is not None:
            self.hub.publish(platform_message(self.now(), report))

    def _on_camera(self, part: str, msg: String) -> None:
        data = self._json(msg, f"/cognitus/camera/{part}")
        if data is not None:
            self._camera_checks[part] = data
            self.hub.publish(camera_message(self.now(), self._camera_checks["mount"], self._camera_checks["check"]))

    def _on_onboarding(self, msg: String) -> None:
        state = self._json(msg, "/cognitus/onboarding/state")
        if state is not None:
            self._onboarding_phase = str(state.get("phase") or "")
            self.hub.publish(onboarding_message(self.now(), state))

    def _on_recorder(self, msg: String) -> None:
        state = self._json(msg, "/cognitus/recorder/state")
        if state is None:
            return
        if state.get("stopped") and not state.get("recording") and self._record_on:
            self.record_pub.publish(Bool(data=False))    # it ended by itself: the latched toggle must not reopen it
            self._record_on = False
        self.hub.publish(recording_message(self.now(), state))

    def _on_conversation(self, msg: String) -> None:
        state = self._json(msg, "/cognitus/conversation")
        if state is not None:
            self.hub.publish(conversation_message(self.now(), state))

    # -- ROS side: the stack
    def _emit_state(self) -> None:
        """Send the state when it changed, and wake again when one of its timeouts falls due."""
        with self._lock:
            now = self.now()
            msg = self.state.tick(now)
            due = self.state.next_due(now)
        if msg is not None:
            self.hub.publish(msg)
        if self._state_timer is not None:
            self._state_timer.cancel()
            self.destroy_timer(self._state_timer)
            self._state_timer = None
        if due is not None:
            self._state_timer = self.create_timer(max(due, 0.01), self._emit_state)

    def _on_pair(self, msg: Image, which: int) -> None:
        """A half of the pair perception processed for a scene graph (0 colour, 1 depth)."""
        self._pairs.setdefault(_stamp_key(msg.header.stamp), [None, None])[which] = msg
        while len(self._pairs) > PAIRS_KEPT:
            self._pairs.popitem(last=False)

    def _on_dataset_frame(self, msg: DatasetFrame) -> None:
        self._dataset_frames[_stamp_key(msg.stamp)] = (msg.scene, int(msg.frame))
        while len(self._dataset_frames) > DATASET_FRAMES:
            self._dataset_frames.popitem(last=False)

    def _on_view(self, msg: String) -> None:
        view = self._json(msg, "/cognitus/scene/view")
        if view is not None:
            self._view = view

    def _on_info(self, msg: CameraInfo) -> None:
        camera = camera_info(msg.k, (msg.width, msg.height))
        if camera != self._camera:
            self._camera = camera
            self.hub.refresh_hello()

    def _picture(self, stamp) -> Optional[tuple]:
        """The picture of the scene graph stamped ``stamp``: a recorded scene's frame on disk, or the camera pair
        perception processed for it (None when there is none: nobody watches, or it has not arrived)."""
        key = _stamp_key(stamp)
        status = self.selector.status or {}
        if self.selector.input == "dataset":
            found = self._dataset_frames.get(key)
            if found is None or found[0] != status.get("scene") or not status.get("sequence"):
                return None
            return "file", Path(status["sequence"]), found[1]
        pair = self._pairs.pop(key, None)
        if pair is None or pair == [None, None]:
            if self._watch[0] or self._watch[1]:
                self._unmatched += 1
            return None
        shown = pair[0] if pair[0] is not None else pair[1]      # a streaming browser takes the depth half only
        self._size = [int(shown.width), int(shown.height)]
        return "msg", pair[0], pair[1]

    def _image_key(self, stamp, now: float) -> Optional[int]:
        """The picture id of the graph stamped ``stamp``; the previous one when it has none or pictures are capped."""
        picture = self._picture(stamp)
        if picture is None:
            return self._key or None
        if self._key and now - self._key_at < self.min_image_period:
            return self._key
        with self._lock:
            self._key += 1
            self._images[self._key] = picture
            while len(self._images) > IMAGE_KEYS:
                self._images.popitem(last=False)
        self._key_at = now
        return self._key

    def _on_graph(self, msg: SceneGraph) -> None:
        now = self.now()
        stamp = stamp_to_sec(msg.header.stamp)
        if stamp < self._reset_at:
            return                               # a graph of the previous world, still in flight
        if msg.engine and msg.engine != self._engine:
            self._engine = msg.engine
            self.hub.refresh_hello()
        key = self._image_key(msg.header.stamp, now)
        picture = self.images(key) if key else None
        image = {"rgb": f"/media/rgb/{key}.jpg" if picture and picture[1] is not None else None,
                 "depth": f"/media/depth/{key}.jpg" if picture and picture[2] is not None else None,
                 "size": self._size or (self._camera or {}).get("size")}
        self.hub.publish(self.frames.build(msg_to_frame(msg), now, stamp - self._t0, image, self._view))

    def _on_question(self, msg: String) -> None:
        with self._lock:
            question = self.state.question(msg.data, self.now())
        self.hub.publish(question)
        self._emit_state()

    def _on_search(self, msg: String) -> None:
        record = json.loads(msg.data)
        record["t"] = record["t"] - self._t0
        for hit in record.get("found", []) + record.get("similar", []):
            hit["captured"] = hit["captured"] - self._t0
        with self._lock:
            search = self.state.search(record, self.now())
        self.hub.publish(search)
        self._emit_state()

    def _on_utterance(self, msg: Utterance) -> None:
        with self._lock:
            self.state.utterance(msg.kind, msg.text, list(msg.refs), msg.question, float(msg.latency_s), msg.model,
                                 self.now())
        self._emit_state()

    def _on_speech(self, msg: SpeechAudio) -> None:
        with self._lock:
            speech = self.state.speech_audio(msg.text, msg.kind, list(msg.refs), float(msg.duration_s),
                                             stamp_to_sec(msg.start) - self._t0, msg.utterance, msg.last)
        self.hub.publish(speech)
        self._emit_state()

    def _on_speaking(self, msg: Bool) -> None:
        self._robot_speaking = bool(msg.data)
        with self._lock:
            self.state.speaking(bool(msg.data), self.now())
        self._emit_state()

    def _on_person(self, msg: Bool) -> None:
        with self._lock:
            self.state.person_speaking(bool(msg.data), self.now())
        self._emit_state()

    def _log_unmatched(self) -> None:
        if self._unmatched:
            self.get_logger().warn(f"{self._unmatched} scene graphs arrived before their camera pair; the previous "
                                   "picture was shown")
            self._unmatched = 0


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ConsoleNode()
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
        node.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
