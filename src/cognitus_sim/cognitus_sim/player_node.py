"""The dataset player: recorded RGB-D scenes played as if they came from the robot's camera.

It publishes a converted sequence with the original inter-frame timing scaled by the scenario's playback rate:
colour (bgr8), depth (16UC1, millimetres, registered to colour) and the colour camera's ``CameraInfo``, on the
dataset topics (``/cognitus/dataset/color/image_raw``, ``/cognitus/dataset/depth/image_raw``,
``/cognitus/dataset/color/camera_info``).  Perception reads them when its input is ``dataset``
(``/cognitus/input/select``); downstream nodes cannot tell a scene from the live camera, which is the point.

The library is every scenario of ``scenarios_dir`` whose sequence is present under ``data_root``.  Commands come
on ``/cognitus/dataset/command`` (``cognitus_msgs/srv/DatasetCommand``: load, play, pause, stop, loop); the player
is idle until a scene is loaded, or plays ``scenario`` once ``start_delay_s`` has passed (the PC simulation).

Out, besides the images: ``/cognitus/dataset/library`` and ``/cognitus/dataset/status`` (``std_msgs/String`` JSON,
latched; the status on every change and at 2 Hz while playing), ``/cognitus/scene/reset``
(``cognitus_msgs/SceneReset``) when a run starts (load, Play after Stop or the end, loop) while perception reads
the dataset,
``/cognitus/sim/frame`` (``cognitus_msgs/DatasetFrame``: the images' stamp, the scene and the frame number, so the
Console and the recorder find a scene graph's picture on disk), ``/cognitus/dataset/preview`` (``DatasetFrame``, no
images: every frame of the timeline as it falls due, whether perception gets it or not, published only while
someone subscribes: the Console's camera view at the scene's own rate) and ``/cognitus/sim/done`` (the scene ended).

The node wakes only when something is due (the next frame, the end of the scene, the status while playing, the
autoplay), never while idle, paused or stopped.  With ``max_rate_hz`` (perception's rate; 0 = every frame) it
decodes and sends only the frames perception will process; it wakes for every frame only while the preview has a
subscriber.
"""

from __future__ import annotations

import array
import json
import signal
import time
from pathlib import Path

import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Empty, String

from cognitus_msgs.msg import DatasetFrame, SceneReset
from cognitus_msgs.srv import DatasetCommand

from .library import Scene, load_scene, scene_library
from .playback import DatasetPlayer

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
STATUS_PERIOD_S = 0.5
PREVIEW_TOPIC = "/cognitus/dataset/preview"


def _scenarios_dir(value: str) -> Path:
    if value:
        return Path(value)
    from ament_index_python.packages import get_package_share_directory
    return Path(get_package_share_directory("cognitus_sim")) / "scenarios"


class PlayerNode(Node):
    def __init__(self):
        super().__init__("dataset_player")
        for name, default in (("scenarios_dir", ""), ("data_root", "/workspace"), ("scenario", ""),
                              ("start_delay_s", 3.0), ("loop", False), ("frame_id", "camera_color_optical_frame"),
                              ("color_topic", "/cognitus/dataset/color/image_raw"),
                              ("depth_topic", "/cognitus/dataset/depth/image_raw"),
                              ("camera_info_topic", "/cognitus/dataset/color/camera_info"),
                              ("max_rate_hz", 0.0)):
            self.declare_parameter(name, default)
        g = lambda name: self.get_parameter(name).value  # noqa: E731
        data_root = Path(g("data_root"))
        rate = float(g("max_rate_hz"))
        self.player = DatasetPlayer(scene_library(_scenarios_dir(g("scenarios_dir")), data_root),
                                    1.0 / rate if rate > 0 else 0.0)
        self.player.playback.loop = bool(g("loop"))
        self.frame_id = g("frame_id")
        self._info = None
        self._input = None                  # perception's input, from /cognitus/input/active (None: not known yet)

        self.color_pub = self.create_publisher(Image, g("color_topic"), qos_profile_sensor_data)
        self.depth_pub = self.create_publisher(Image, g("depth_topic"), qos_profile_sensor_data)
        self.info_pub = self.create_publisher(CameraInfo, g("camera_info_topic"), qos_profile_sensor_data)
        self.frame_pub = self.create_publisher(DatasetFrame, "/cognitus/sim/frame", 50)
        self.preview_pub = self.create_publisher(DatasetFrame, PREVIEW_TOPIC, 10)
        self.done_pub = self.create_publisher(Empty, "/cognitus/sim/done", 1)
        self.status_pub = self.create_publisher(String, "/cognitus/dataset/status", LATCHED)
        self.library_pub = self.create_publisher(String, "/cognitus/dataset/library", LATCHED)
        self.reset_pub = self.create_publisher(SceneReset, "/cognitus/scene/reset", 10)
        self.create_subscription(String, "/cognitus/input/active", self._on_input, LATCHED)
        self.create_service(DatasetCommand, "/cognitus/dataset/command", self._on_command)
        self.library_pub.publish(String(data=json.dumps(self.player.library_message())))
        self._publish_status()

        self._autoplay = None
        if g("scenario"):
            scene = load_scene(Path(g("scenario")), data_root)
            if scene is None:
                raise SystemExit(f"dataset player: the sequence of {g('scenario')} is not under {data_root}")
            self._autoplay = (scene, time.monotonic() + float(g("start_delay_s")))
        self._status_at = 0.0
        self._timer = None
        self._arm()
        names = ", ".join(self.player.library) or "none"
        self.get_logger().info(f"dataset player ready: {len(self.player.library)} scenes ({names})"
                               + (f"; playing {g('scenario')} in {g('start_delay_s')} s" if self._autoplay else ""))

    # -- commands
    def _on_command(self, request, response):
        outcome = self.player.command(request.command, request.scene, request.loop, time.monotonic())
        response.ok, response.message = outcome.ok, outcome.message
        if not outcome.ok:
            self.get_logger().warning(f"refused {request.command} {request.scene}: {outcome.message}")
            return response
        if request.command == "load":
            self._loaded()
        self.get_logger().info(f"{request.command} {request.scene or ''}".rstrip()
                               + f" -> {self.player.playback.state}")
        if outcome.restarted:
            self._reset("load " + self.player.scene.id if request.command == "load" else "restart")
        self._publish_status()
        self._arm()
        return response

    def _loaded(self) -> None:
        s: Scene = self.player.scene
        k = s.camera_matrix
        meta = json.loads((s.sequence / "meta.json").read_text())
        self._info = CameraInfo(width=meta["width"], height=meta["height"], distortion_model="plumb_bob",
                                d=[0.0] * 5, k=list(k), r=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                                p=[k[0], 0.0, k[2], 0.0, 0.0, k[4], k[5], 0.0, 0.0, 0.0, 1.0, 0.0])

    def _on_input(self, msg: String) -> None:
        self._input = json.loads(msg.data).get("input")

    def _reset(self, reason: str) -> None:
        """A run started: a new world, announced when perception reads the dataset (or is not up yet)."""
        if self._input not in (None, "dataset"):
            return
        scene = self.player.scene
        self.reset_pub.publish(SceneReset(stamp=self.get_clock().now().to_msg(), input="dataset",
                                          scene=scene.id if scene else "", reason=reason))

    # -- playback
    def _arm(self) -> None:
        """Wake when something is due: the next frame or the end of the scene, the status while playing, the
        autoplay; nothing at all while idle."""
        if self._timer is not None:
            self._timer.cancel()
            self.destroy_timer(self._timer)
            self._timer = None
        now = time.monotonic()
        due = [self.player.playback.next_due(now, every_frame=self._previewed())]
        if self.player.playback.state == "playing":
            due.append(STATUS_PERIOD_S - (now - self._status_at))
        if self._autoplay is not None:
            due.append(self._autoplay[1] - now)
        due = [d for d in due if d is not None]
        if due:
            self._timer = self.create_timer(max(min(due), 0.001), self._tick)

    def _tick(self) -> None:
        now = time.monotonic()
        if self._autoplay is not None and now >= self._autoplay[1]:
            self.player.load(self._autoplay[0], now)
            self._autoplay = None
            self._loaded()
            self._reset("load " + self.player.scene.id)
            self._publish_status()
        step = self.player.playback.step(now)
        if step.frame is not None:
            self._publish(step.frame)
        if step.shown is not None and self._previewed():
            self.preview_pub.publish(DatasetFrame(stamp=self.get_clock().now().to_msg(),
                                                  scene=self.player.scene.id, frame=step.shown))
        if step.restarted:
            self._reset("restart")
        if step.finished:
            self.done_pub.publish(Empty())
            self.get_logger().info(f"{self.player.scene.id} finished")
        if step.restarted or step.finished or (self.player.playback.state == "playing"
                                               and now - self._status_at >= STATUS_PERIOD_S):
            self._publish_status()
        self._arm()

    def _previewed(self) -> bool:
        return self.preview_pub.get_subscription_count() > 0

    def _publish_status(self) -> None:
        self._status_at = time.monotonic()
        status = self.player.status(self._status_at)
        status["stamp"] = round(self.get_clock().now().nanoseconds * 1e-9, 3)
        self.status_pub.publish(String(data=json.dumps(status)))

    def _publish(self, k: int) -> None:
        seq = self.player.scene.sequence
        bgr = cv2.imread(str(seq / "rgb" / f"{k:06d}.jpg"))
        depth = cv2.imread(str(seq / "depth" / f"{k:06d}.png"), cv2.IMREAD_UNCHANGED)
        if bgr is None or depth is None:
            self.get_logger().error(f"frame {k} of {seq} is missing")
            return
        stamp = self.get_clock().now().to_msg()
        # array.array('B') is taken as it is; bytes would be checked element by element (≈ 0.2 s per image)
        color = Image(height=bgr.shape[0], width=bgr.shape[1], encoding="bgr8", is_bigendian=0,
                      step=bgr.shape[1] * 3, data=array.array("B", bgr.tobytes()))
        dimg = Image(height=depth.shape[0], width=depth.shape[1], encoding="16UC1", is_bigendian=0,
                     step=depth.shape[1] * 2, data=array.array("B", depth.astype("<u2").tobytes()))
        for msg in (color, dimg, self._info):
            msg.header.stamp = stamp
            msg.header.frame_id = self.frame_id
        self.info_pub.publish(self._info)
        self.color_pub.publish(color)
        self.depth_pub.publish(dimg)
        self.frame_pub.publish(DatasetFrame(stamp=stamp, scene=self.player.scene.id, frame=k))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PlayerNode()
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
