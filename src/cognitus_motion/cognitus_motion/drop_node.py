"""ROS 2 node of the drop detector (:mod:`cognitus_motion.drops`): the edges of drops as obstacle points, and a
memory of them in the map.

Reads the depth image the sensing chain decimates for the obstacle cloud (``depth_topic``, ``depth_info_topic``) and
the camera's measured mount (``/cognitus/camera/mount``, latched JSON from perception: pitch, roll, height above
the floor), and publishes ``/cognitus/drop/points`` (``PointCloud2`` in ``base_link``, the points ``marker_height``
above the floor) for every image, empty when there is no drop, so the costmaps' voxel layer and the collision
monitor keep the robot away from an edge it sees; the governor lets the robot drive forward only while these
messages come (the drop check runs).  Whether the check runs is also latched on ``/cognitus/drop/checking``
(``std_msgs/Bool``, sent when it changes: false once no image was checked for ``CHECK_STALE_S``), for the mission
manager, which explores only while it does.  The camera's place on the base and its depth range come from the robot
profile (``robot``).  Without a measured mount (from the floor or typed in), or while the floor contradicts it (a
knocked camera not yet measured again), nothing is published, and the robot does not drive forward.

The edges are also remembered for the rest of the run (:class:`~cognitus_motion.drops.DropMemory`, the robot's pose
from TF) in the odometry's frame (``memory_frame``), which goes on smoothly when the map's frame jumps (the robot
recognised its place: RTAB-Map moved the map's frame to that place's).  The remembered cells, placed in the map with
the transform between the two frames as it is now and grown by the circle the robot's outline sweeps, are published
as a Nav2 keepout filter mask (``/cognitus/drop/keepout``, ``nav_msgs/OccupancyGrid``, latched) with its filter
description (``/cognitus/drop/filter_info``, ``nav2_msgs/CostmapFilterInfo``, latched), which both costmaps apply over
their layers: the edge stays an obstacle after the camera has lost sight of it, the voxels have decayed or a recovery
has cleared the costmaps.  The mask is sent again when the memory grew or the map's frame moved under it.  The
memory starts again only when the robot was carried (``/cognitus/place``: lifted, its odometry no longer where it
stands).
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from typing import Optional

import numpy as np
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Bool, String

from cognitus_spatial.gravity import mount_up        # numpy only: no compiled kernels

from .drops import DropConfig, DropMemory, drop_edges, keepout
from .robot import load_profile
from .ros import LATCHED, LeanNode

KEEPOUT_TOPIC = "/cognitus/drop/keepout"
FILTER_INFO_TOPIC = "/cognitus/drop/filter_info"
MASK_PERIOD_S = 1.0                                     # the mask is published again at most this often
CHECK_STALE_S = 1.0                                     # s without a checked image: the drop check no longer runs
NEWEST = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)   # a sensor's newest message, none queued


def depth_metres(msg, scale: float) -> Optional[np.ndarray]:
    """A ``16UC1`` (millimetres, times ``scale``) or ``32FC1`` (metres) image as metres; None for other encodings."""
    kinds = {"16UC1": np.uint16, "mono16": np.uint16, "32FC1": np.float32}
    if msg.encoding not in kinds:
        return None
    dtype = np.dtype(kinds[msg.encoding]).newbyteorder(">" if msg.is_bigendian else "<")
    rows = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.step)
    image = rows[:, : msg.width * dtype.itemsize].copy().view(dtype).reshape(msg.height, msg.width)
    return image.astype(np.float32) * (np.float32(scale) if dtype.itemsize == 2 else np.float32(1.0))


class DropNode(LeanNode):
    def __init__(self, tf_buffer=None):
        super().__init__("drop_detector")
        p = self.declare_parameter
        p("robot", "")
        p("depth_topic", "/cognitus/depth/small/image_raw")
        p("depth_info_topic", "/cognitus/depth/small/camera_info")
        p("depth_scale", 0.001)                         # 16UC1 depth in millimetres
        p("marker_height", 0.05)                        # m above the floor the edge points are published at
        p("map_frame", "map")                           # where the keepout mask is given ...
        p("memory_frame", "odom")                       # ... and where the edges are remembered
        g = lambda name: self.get_parameter(name).value  # noqa: E731
        robot = load_profile(g("robot"))
        if robot.camera is None or not robot.camera.min_range:
            raise RuntimeError(f"the {robot.name} profile places no depth camera with a range")
        self.camera = robot.camera
        self.config = DropConfig(min_range=robot.camera.min_range,     # a profile without the camera's range: no cap
                                 max_depth=robot.camera.max_range if robot.camera.max_range > 0 else np.inf)
        self.depth_scale = float(g("depth_scale"))
        self.marker_height = float(g("marker_height"))
        self.map_frame = str(g("map_frame"))
        self.memory_frame = str(g("memory_frame"))
        self._mask_placed: Optional[tuple] = None      # the map <- memory transform the last mask was placed with
        self.grow = robot.footprint.radius               # no part of the robot over a remembered edge
        self.memory = DropMemory()
        self._mask_due = False
        self._mask_at = 0.0
        self.K: Optional[np.ndarray] = None
        self.up: Optional[np.ndarray] = None
        self.height: Optional[float] = None
        if tf_buffer is None:
            from tf2_ros import Buffer, TransformListener
            tf_buffer = Buffer()
            self._tf_listener = TransformListener(tf_buffer, self)
        self.tf = tf_buffer
        self.pub = self.create_publisher(PointCloud2, "/cognitus/drop/points", 5)
        self.checking_pub = self.create_publisher(Bool, "/cognitus/drop/checking", LATCHED)
        self.checking, self.checked_at = False, -float("inf")
        self.checking_pub.publish(Bool(data=False))
        from nav2_msgs.msg import CostmapFilterInfo
        from nav_msgs.msg import OccupancyGrid
        self._grid_type = OccupancyGrid
        self.mask_pub = self.create_publisher(OccupancyGrid, KEEPOUT_TOPIC, LATCHED)
        info = CostmapFilterInfo(type=0, filter_mask_topic=KEEPOUT_TOPIC, base=0.0, multiplier=1.0)
        info.header.frame_id = self.map_frame
        self.create_publisher(CostmapFilterInfo, FILTER_INFO_TOPIC, LATCHED).publish(info)
        self._send_mask(np.full((1, 1), -1, dtype=np.int8), (0.0, 0.0))     # nothing remembered yet
        # the newest depth image only: a check that falls behind works on what the camera sees now, never through a
        # backlog of older images (whose points the governor would take for an old check)
        self.create_subscription(Image, g("depth_topic"), self._on_depth, NEWEST)
        self.create_subscription(CameraInfo, g("depth_info_topic"), self._on_info, qos_profile_sensor_data)
        self.create_subscription(String, "/cognitus/camera/mount", self._on_mount, LATCHED)
        from cognitus_msgs.msg import Place
        self._moved = Place.MOVED
        self.create_subscription(Place, "/cognitus/place", self._on_place, LATCHED)
        self.create_timer(MASK_PERIOD_S, self._publish_mask)
        self.create_timer(CHECK_STALE_S / 2, self._check_stale)
        self.get_logger().info(f"drop detector on {g('depth_topic')} for the {robot.name}")

    def _on_info(self, msg: CameraInfo) -> None:
        self.K = np.array(msg.k, dtype=float).reshape(3, 3)

    def _on_mount(self, msg: String) -> None:
        try:
            m = json.loads(msg.data)
            up, height = mount_up(float(m["pitch_deg"]), float(m["roll_deg"])), float(m["height_m"])
        except (ValueError, KeyError, TypeError, AttributeError):
            return                                      # the camera is not perception's input: the last one stays
        why = ("the floor contradicts the camera's mount" if m.get("contradicted")
               else "" if m.get("source") in ("floor", "manual") else "the camera's mount is not measured yet")
        if why:                                         # the floor's place is not known: no edge can be judged
            if self.up is not None:
                self.get_logger().warning(f"{why}: the drop check stops until it is measured")
            self.up = self.height = None
            return
        if self.up is None:
            self.get_logger().info("the drop check uses the camera's measured mount")
        self.up, self.height = up, height
        noise = m.get("noise")
        if isinstance(noise, list) and len(noise) == 2:
            self.config = replace(self.config, noise=(float(noise[0]), float(noise[1])))

    def _on_place(self, msg) -> None:
        if msg.state != self._moved or not self.memory.hits:
            return                                      # a place recognised: the odometry's frame goes on
        self.memory = DropMemory(self.memory.resolution, self.memory.confirm)
        self._mask_due, self._mask_placed = False, None
        self._send_mask(np.full((1, 1), -1, dtype=np.int8), (0.0, 0.0))
        self.get_logger().info("carried: the remembered drops start again where it is set down")

    def _on_depth(self, msg: Image) -> None:
        if self.K is None or self.up is None or self.height is None:
            return
        depth = depth_metres(msg, self.depth_scale)
        if depth is None:
            return
        edges = drop_edges(depth, self.K, self.up, self.height, self.config)
        c, s = np.cos(self.camera.yaw), np.sin(self.camera.yaw)
        pts = np.zeros((len(edges), 3), dtype=np.float32)    # the camera's floor axes turned onto the base's
        pts[:, 0] = self.camera.x + c * edges[:, 0] - s * edges[:, 1]
        pts[:, 1] = self.camera.y + s * edges[:, 0] + c * edges[:, 1]
        pts[:, 2] = self.marker_height
        msg.header.frame_id = "base_link"
        self.pub.publish(point_cloud2.create_cloud_xyz32(msg.header, pts.tolist()))
        self.checked_at = max(self.checked_at, msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
        self._set_checking(self._now() - self.checked_at <= CHECK_STALE_S)
        if len(pts):
            self._remember(pts[:, :2], msg.header.stamp)

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _check_stale(self) -> None:
        """The check runs while the newest image it checked was taken within ``CHECK_STALE_S``."""
        if self._now() - self.checked_at > CHECK_STALE_S:
            self._set_checking(False)

    def _set_checking(self, checking: bool) -> None:
        if checking != self.checking:
            self.checking = checking
            self.checking_pub.publish(Bool(data=checking))
            self.get_logger().info("the drop check runs" if checking else
                                   "the drop check has stopped: no image checked")

    def _remember(self, points: np.ndarray, stamp) -> None:
        """The edge points (``base_link``) placed in the map with the robot's pose at the image's time."""
        from rclpy.time import Time
        try:
            tf = self.tf.lookup_transform(self.memory_frame, "base_link", Time.from_msg(stamp))
        except Exception:
            try:                                        # a pose a moment newer: the robot moves a few millimetres
                tf = self.tf.lookup_transform(self.memory_frame, "base_link", Time())
            except Exception:
                return                                  # no odometry yet: the live points still keep the robot away
        t, q = tf.transform.translation, tf.transform.rotation
        yaw = np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        c, s = np.cos(yaw), np.sin(yaw)
        world = np.stack([t.x + c * points[:, 0] - s * points[:, 1], t.y + s * points[:, 0] + c * points[:, 1]], 1)
        if self.memory.add(world):
            self._mask_due = True

    def _publish_mask(self) -> None:
        """The remembered edges placed in the map as the frames stand now, when the memory grew or the map's frame
        moved by more than half a cell under them since the last mask."""
        if not self.memory.hits or time.monotonic() - self._mask_at < MASK_PERIOD_S:
            return
        from rclpy.time import Time
        try:
            tf = self.tf.lookup_transform(self.map_frame, self.memory_frame, Time()).transform
        except Exception:
            return                                      # no map yet
        t, q = tf.translation, tf.rotation
        placed = (t.x, t.y, float(np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))))
        edges = self.memory.edges
        moved = self._mask_placed is None or self._moved_by(placed, edges) > self.memory.resolution / 2
        if not (self._mask_due or moved):
            return
        c, s = np.cos(placed[2]), np.sin(placed[2])
        in_map = np.stack([placed[0] + c * edges[:, 0] - s * edges[:, 1],
                           placed[1] + s * edges[:, 0] + c * edges[:, 1]], axis=1)
        made = keepout(in_map, self.memory.resolution, self.grow)
        if made is None:
            return
        self._send_mask(*made)
        self._mask_due, self._mask_at, self._mask_placed = False, time.monotonic(), placed
        self.get_logger().info(f"{len(edges)} edge cells of drops remembered, placed in the map")

    def _moved_by(self, placed: tuple, edges: np.ndarray) -> float:
        """How far (m) the remembered edges moved in the map since the last mask (the farthest of them)."""
        if not len(edges):
            return 0.0
        out = []
        for x, y, yaw in (placed, self._mask_placed):
            c, s = np.cos(yaw), np.sin(yaw)
            out.append(np.stack([x + c * edges[:, 0] - s * edges[:, 1], y + s * edges[:, 0] + c * edges[:, 1]], 1))
        return float(np.max(np.hypot(*(out[0] - out[1]).T)))

    def _send_mask(self, grid: np.ndarray, origin) -> None:
        mask = self._grid_type()
        mask.header.frame_id = self.map_frame
        mask.header.stamp = self.get_clock().now().to_msg()
        mask.info.resolution = float(self.memory.resolution)
        mask.info.height, mask.info.width = grid.shape
        mask.info.origin.position.x, mask.info.origin.position.y = origin
        mask.info.origin.orientation.w = 1.0
        mask.data = grid.ravel().tolist()
        self.mask_pub.publish(mask)
