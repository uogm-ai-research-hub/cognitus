"""Registration node: the ORBBEC Dabai's depth registered to its colour camera, published as an aligned RGB-D pair.

The Dabai DC1 on the LIMO Pro delivers colour from a separate UVC sensor, so the driver's depth image (infrared
camera, 640 x 400) does not share pixels with the colour image (640 x 480).  This node reads both streams, their
camera infos and the factory extrinsics the driver publishes once (``<camera>/depth_to_color``, latched
``orbbec_camera_msgs/Extrinsics``), registers each depth image into the colour camera
(:mod:`cognitus_perception.registration`) and publishes the triple the stack reads:

* ``output.color_topic``: the colour image, rectified (lens distortion removed, ``rectify_color``);
* ``output.depth_topic``: ``16UC1`` millimetres at the colour resolution, 0 where there is no reading;
* ``output.camera_info_topic``: the colour intrinsics (zero distortion once rectified);
* ``output.preview_topic``: the colour image, rectified the same way, at the camera's rate (at most ``preview_hz``)
  for people to watch (the Console's camera view), published only while someone subscribes.

All three carry the colour image's header, so they pair by identical stamps.  Colour and depth are paired by
nearest stamp (``sync_slop_s``).  Registration runs on demand: the newest pair is registered once the consumer has
finished the previous one (a message on ``ready_topic``: perception says so after every frame, processed, skipped
or failed; after ``ready_timeout_s`` without one, anyway) and at most at ``max_rate_hz``, which the launch sets to
perception's rate.  So only pairs perception will process are registered, each as fresh as the camera allows, and the CPU stays
with perception and the language model.  An empty ``ready_topic`` publishes on a fixed ``max_rate_hz`` schedule
(0 = every pair).

The calibration is checked, and the result latched on ``/cognitus/camera/check`` (``std_msgs/String`` JSON) for
the Console: at start, the depth camera's lens distortion is read and applied, and a depth-to-colour rotation that
is no rotation stops registration (a baseline outside 5-100 mm warns); on the first registered pair and every
``check_period_s`` after it, whether depth edges fall on colour edges in each image quadrant (a shift of
``ALIGNMENT_PX`` or more warns); and the time between the colour and depth images of every pair (``time_offset_ms``,
p50 / p95 / max since the last check; beyond the pairing slop it warns).  The node only subscribes to the camera
(and the ready signal) and publishes images and the check.
"""

from __future__ import annotations

import json
import math
import signal
import time
from array import array as Array
from typing import List, Optional

import numpy as np
import rclpy
from message_filters import ApproximateTimeSynchronizer, Subscriber
from orbbec_camera_msgs.msg import Extrinsics          # the driver's message (vendor workspace on the LIMO Pro)
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Empty, String


from .conversions import depth_image_to_array, stamp_to_sec
from .registration import DepthRegistration, Intrinsics, Rectifier, edge_alignment, extrinsics_problems

_CHANNELS = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
ALIGNMENT_PX = 3                    # depth edges this far from the colour edges in a quadrant: misregistered
PREVIEW_EARLY = 0.25                # share of the preview period a picture may come before its beat


def _pixels(msg: Image) -> np.ndarray:
    """An 8-bit image message as an ``(H, W, C)`` array (row padding removed)."""
    channels = _CHANNELS[msg.encoding]
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    return rows[:, : msg.width * channels].reshape(msg.height, msg.width, channels)


def _image(array: np.ndarray, header, encoding: str) -> Image:
    array = np.ascontiguousarray(array)
    msg = Image(header=header, height=array.shape[0], width=array.shape[1], encoding=encoding, is_bigendian=0,
                step=array.shape[1] * array.itemsize * (array.shape[2] if array.ndim == 3 else 1))
    # an array.array is taken as is; bytes or a list would be checked element by element (about 0.2 s per image)
    msg.data = Array("B", array.tobytes())
    return msg


class RegistrationNode(Node):
    def __init__(self) -> None:
        super().__init__("depth_registration")
        p = self.declare_parameter
        p("input.color_topic", "/dabai/color/image_raw")
        p("input.color_info_topic", "/dabai/color/camera_info")
        p("input.depth_topic", "/dabai/depth/image_raw")
        p("input.depth_info_topic", "/dabai/depth/camera_info")
        p("input.extrinsics_topic", "/dabai/depth_to_color")
        p("output.color_topic", "/camera/color/image_raw")
        p("output.depth_topic", "/camera/depth/image_raw")
        p("output.camera_info_topic", "/camera/color/camera_info")
        p("output.preview_topic", "")       # the colour at the camera's rate, for people to watch; empty: none
        p("preview_hz", 15.0)               # preview pictures per second cap
        p("rectify_color", True)            # remove the colour lens distortion; the pair is then an ideal pinhole
        p("sync_slop_s", 0.04)              # max stamp difference of a colour/depth pair
        p("max_rate_hz", 2.0)               # published pairs per second cap: perception's rate (0 = no cap)
        p("ready_topic", "/cognitus/perception/ready")   # the consumer finished a pair; empty: fixed schedule
        p("ready_timeout_s", 1.0)           # publish anyway when the consumer stays silent this long
        p("check_period_s", 60.0)           # how often the edge alignment is checked again
        g = lambda name: self.get_parameter(name).value  # noqa: E731
        self.rectify_color = bool(g("rectify_color"))
        rate = float(g("max_rate_hz"))
        self.min_period = 1.0 / rate if rate > 0 else 0.0
        self.on_demand = bool(g("ready_topic"))
        self.ready_timeout_s = float(g("ready_timeout_s"))
        self.slop_s = float(g("sync_slop_s"))
        self.check_period_s = float(g("check_period_s"))

        self._color_info: Optional[CameraInfo] = None
        self._depth_info: Optional[CameraInfo] = None
        self._extrinsics = None
        self.registration: Optional[DepthRegistration] = None
        self.rectifier: Optional[Rectifier] = None
        self._info_out: Optional[CameraInfo] = None
        self.create_subscription(CameraInfo, g("input.color_info_topic"),
                                 lambda m: self._on_info("color", m), qos_profile_sensor_data)
        self.create_subscription(CameraInfo, g("input.depth_info_topic"),
                                 lambda m: self._on_info("depth", m), qos_profile_sensor_data)
        self.create_subscription(Extrinsics, g("input.extrinsics_topic"), self._on_extrinsics, LATCHED)
        color = Subscriber(self, Image, g("input.color_topic"), qos_profile=qos_profile_sensor_data)
        depth = Subscriber(self, Image, g("input.depth_topic"), qos_profile=qos_profile_sensor_data)
        self.sync = ApproximateTimeSynchronizer([color, depth], queue_size=4, slop=float(g("sync_slop_s")))
        self.sync.registerCallback(self._on_pair)
        if self.on_demand:
            self.create_subscription(Empty, g("ready_topic"), self._on_ready, 10)

        out = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)
        self.color_pub = self.create_publisher(Image, g("output.color_topic"), out)
        self.depth_pub = self.create_publisher(Image, g("output.depth_topic"), out)
        self.info_pub = self.create_publisher(CameraInfo, g("output.camera_info_topic"), out)
        self.check_pub = self.create_publisher(String, "/cognitus/camera/check", LATCHED)
        self.preview_pub = (self.create_publisher(Image, g("output.preview_topic"), qos_profile_sensor_data)
                            if g("output.preview_topic") else None)
        self.preview_period = 1.0 / max(float(g("preview_hz")), 1e-3)
        self._preview_beat = -math.inf      # when the next preview picture is due
        self._check: dict = {}
        self._checked_at = -math.inf
        self._offsets_ms: List[float] = []

        self._next = 0.0                    # earliest time of the next published pair
        self._newest = None                 # the newest colour/depth pair not registered yet
        self._sent_at = -math.inf           # when the last pair went out
        self._ready = True                  # the consumer has finished the last pair
        self._pairs, self._published = 0, 0
        self._cost_ms: List[float] = []
        self._t_stats = time.monotonic()
        self.create_timer(10.0, self._log_stats)
        self.get_logger().info(f"registering {g('input.depth_topic')} to {g('input.color_topic')} -> "
                               f"{g('output.color_topic')} + {g('output.depth_topic')}; waiting for calibration")

    # -- calibration
    def _on_info(self, which: str, msg: CameraInfo) -> None:
        if which == "color":
            self._color_info = msg
        else:
            self._depth_info = msg
        self._calibrate()

    def _on_extrinsics(self, msg) -> None:
        self._extrinsics = msg
        self._calibrate()

    def _calibrate(self) -> None:
        if self.registration is not None or self._check.get("errors") or \
                None in (self._color_info, self._depth_info, self._extrinsics):
            return
        ci, di, ex = self._color_info, self._depth_info, self._extrinsics
        color = Intrinsics.from_k(ci.k, ci.width, ci.height)
        depth = Intrinsics.from_k(di.k, di.width, di.height)
        errors, warnings = extrinsics_problems(list(ex.rotation), list(ex.translation))
        self._check = {"errors": errors, "calibration_warnings": warnings,
                       "depth_distortion": [round(float(v), 6) for v in di.d],
                       "baseline_mm": round(1000.0 * float(np.linalg.norm(list(ex.translation))), 2)}
        for text in errors:                 # one severity per call site: rclpy refuses a change of it
            self.get_logger().error(text)
        for text in warnings:
            self.get_logger().warning(text)
        if errors:
            self._publish_check()
            return                          # no registration on a calibration that cannot be right
        self.registration = DepthRegistration(depth, color, list(ex.rotation), list(ex.translation), list(di.d))
        distortion = list(ci.d) if self.rectify_color else []
        self.rectifier = Rectifier(color, distortion)
        self.registration.register(np.zeros((depth.height, depth.width), np.uint16))   # compiled now, not on a frame
        info = CameraInfo(width=ci.width, height=ci.height, k=list(ci.k),
                          r=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],     # floats: Humble checks the types
                          p=[ci.k[0], 0.0, ci.k[2], 0.0, 0.0, ci.k[4], ci.k[5], 0.0, 0.0, 0.0, 1.0, 0.0])
        if self.rectify_color:
            info.distortion_model, info.d = "plumb_bob", [0.0] * 5
        else:
            info.distortion_model, info.d = ci.distortion_model, list(ci.d)
        self._info_out = info
        t = ", ".join(f"{1000 * v:.2f}" for v in ex.translation)
        self.get_logger().info(
            f"calibration: depth {depth.width}x{depth.height} f={depth.fx:.1f} c=({depth.cx:.1f}, {depth.cy:.1f}); "
            f"colour {color.width}x{color.height} f={color.fx:.1f} c=({color.cx:.1f}, {color.cy:.1f}), "
            f"distortion {'removed' if self.rectify_color else 'kept'}; depth->colour translation [{t}] mm; "
            f"depth distortion {self._check['depth_distortion']}")
        self._publish_check()

    # -- frames
    def _on_pair(self, color: Image, depth: Image) -> None:
        self._pairs += 1
        if self.registration is not None:     # read by the alignment check of published pairs: none without it
            self._offsets_ms.append(1000.0 * (stamp_to_sec(color.header.stamp) - stamp_to_sec(depth.header.stamp)))
        self._newest = (color, depth)
        self._preview(color)
        self._publish_when_due()

    def _preview(self, color: Image) -> None:
        """The colour picture for people to watch, rectified like the pairs: only while someone subscribes, on a
        ``preview_hz`` beat.  A picture counts for its beat when it comes at most a quarter period early, so a camera
        paced to the same rate is not halved by its jitter and a faster one is thinned to the beat."""
        if self.preview_pub is None or self.rectifier is None or self.preview_pub.get_subscription_count() == 0:
            return
        now, period = time.monotonic(), self.preview_period
        if now < self._preview_beat - PREVIEW_EARLY * period:
            return
        # the next beat follows this one; after a pause (or at first) the beat starts again from now
        self._preview_beat = (self._preview_beat if now - self._preview_beat < period else now) + period
        self.preview_pub.publish(color if self.rectifier.identity else
                                 _image(self.rectifier.rectify(_pixels(color)), color.header, color.encoding))

    def _on_ready(self, _serialized) -> None:
        self._ready = True
        self._publish_when_due()

    def _publish_when_due(self) -> None:
        if self.registration is None or self._newest is None:
            return
        now = time.monotonic()
        if now < self._next:
            return
        if self.on_demand and not self._ready and now - self._sent_at < self.ready_timeout_s:
            return                          # the consumer is still on the last pair
        color, depth = self._newest
        self._newest, self._sent_at, self._ready = None, now, False
        # on demand the period counts from this pair (the consumer's own rate gate measures the same); a fixed
        # schedule keeps its beat, so frames arriving slightly faster than the cap are not halved to every other one
        self._next = now + self.min_period if self.on_demand else max(self._next + self.min_period, now)
        registered = self.registration.register(depth_image_to_array(depth).astype(np.uint16, copy=False))
        header = color.header
        pixels = None
        if self.rectifier.identity:
            color_out = color
        else:
            pixels = self.rectifier.rectify(_pixels(color))
            color_out = _image(pixels, header, color.encoding)
        self._cost_ms.append((time.monotonic() - now) * 1000.0)
        if now - self._checked_at >= self.check_period_s:
            self._checked_at = now
            self._check_alignment(_pixels(color) if pixels is None else pixels, color.encoding, registered)
        self._info_out.header = header
        self.info_pub.publish(self._info_out)          # first: perception needs the intrinsics for the pair
        self.color_pub.publish(color_out)
        self.depth_pub.publish(_image(registered, header, "16UC1"))
        self._published += 1

    def _check_alignment(self, pixels: np.ndarray, encoding: str, registered: np.ndarray) -> None:
        """Depth edges against colour edges per quadrant, and the colour/depth time offsets since the last check."""
        import cv2
        if pixels.shape[2] == 1:
            gray = pixels[:, :, 0]
        else:
            gray = cv2.cvtColor(np.ascontiguousarray(pixels[:, :, :3]),
                                cv2.COLOR_RGB2GRAY if encoding.startswith("rgb") else cv2.COLOR_BGR2GRAY)
        shifts = edge_alignment(gray, registered)
        warnings = []
        for quadrant, shift in shifts.items():
            if shift is not None and max(map(abs, shift)) >= ALIGNMENT_PX:
                warnings.append(f"colour and depth disagree by {max(map(abs, shift))} px in the {quadrant} of the "
                                f"image")
        offsets = np.abs(self._offsets_ms) if self._offsets_ms else np.zeros(1)
        self._offsets_ms = []
        timing = {"p50": round(float(np.median(offsets)), 1), "p95": round(float(np.quantile(offsets, 0.95)), 1),
                  "max": round(float(offsets.max()), 1)}
        if timing["p95"] > 1000.0 * self.slop_s:
            warnings.append(f"colour and depth images are up to {timing['p95']:.0f} ms apart")
        for text in warnings:
            if text not in self._check.get("warnings", []):
                self.get_logger().warning(text)
        self._check.update(alignment_px={q: None if v is None else list(v) for q, v in shifts.items()},
                           time_offset_ms=timing, warnings=warnings, checked_at=round(time.time(), 1))
        self._publish_check()

    def _publish_check(self) -> None:
        self.check_pub.publish(String(data=json.dumps(self._check)))

    def _log_stats(self) -> None:
        now = time.monotonic()
        span = now - self._t_stats
        if self.registration is None:
            missing = [name for name, v in (("colour camera_info", self._color_info),
                                            ("depth camera_info", self._depth_info),
                                            ("depth_to_color extrinsics", self._extrinsics)) if v is None]
            self.get_logger().warning(f"waiting for {', '.join(missing)}")
        elif self._published == 0:
            self.get_logger().warning("0.0 Hz: no colour/depth pair within sync_slop_s")
        else:
            cost = np.percentile(self._cost_ms, [50, 95])
            self.get_logger().info(f"{self._published / span:.1f} Hz published ({self._pairs / span:.1f} Hz pairs) | "
                                   f"registration {cost[0]:.0f} / {cost[1]:.0f} ms p50 / p95")
        self._pairs, self._published, self._cost_ms, self._t_stats = 0, 0, [], now


def main(args=None) -> None:
    rclpy.init(args=args)
    node = RegistrationNode()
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
