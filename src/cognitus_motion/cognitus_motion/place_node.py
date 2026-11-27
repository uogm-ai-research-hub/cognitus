"""ROS 2 node of the place manager (:mod:`cognitus_motion.places`): which of the robot's places it is in.

Inputs:

* ``/rtabmap/mapData`` (``rtabmap_msgs/MapData``): RTAB-Map's graph and its newest nodes, with their map ids;
* ``imu_topic`` (``sensor_msgs/Imu``, gravity included; the motion launch gives the IMU thinned to 20 Hz): lifted
  and set down (:class:`~cognitus_motion.places.LiftDetector`; without an IMU the robot cannot tell that it was
  carried);
* ``/cognitus/motion/state`` (latched JSON, the mission manager): a place explored to its end is marked so;
* ``/cognitus/memory/forgotten`` (``std_msgs/UInt32``, latched, the brain): how many times everything was forgotten;
  a count not applied yet leaves no place explored (the Console's "forget everything" took the object maps, and
  this node may not have run then).

Outputs: ``/cognitus/place`` (``cognitus_msgs/Place``, latched; the brain files its memories under the place, the
mission manager explores a new place or one not explored to its end); ``/cognitus/motion/stop`` (``true`` when the
robot is lifted: the wheels must not turn in someone's hands); RTAB-Map's ``trigger_new_map`` when the robot is set
down (the new map joins the place it knows as soon as it is recognised).  The service ``/cognitus/place/command``
(``cognitus_msgs/PlaceCommand``) renames a place or forgets every place (RTAB-Map's database is reset).

The places live in ``<data_dir>/cognitus/places.json``: written at once when the place changes, otherwise every
``SAVE_S`` while something changed (a map's node range).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Bool, Empty, String, UInt32

from .mapping import NAMESPACE, recognises_places
from .places import KNOWN, MOVED, NEW, RECOGNISING, LiftDetector, PlaceRegistry, PlaceTracker
from .robot import load_profile
from .ros import LATCHED, LeanNode

SAVE_S = 30.0


def quaternion_matrix(q) -> np.ndarray:
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class PlaceNode(LeanNode):
    def __init__(self, tf_buffer=None):
        super().__init__("place_manager")
        p = self.declare_parameter
        p("robot", "")
        p("data_dir", "~/projects/cognitus/data")
        p("recognise_s", 10.0)
        p("imu_topic", "/imu")
        g = lambda name: self.get_parameter(name).value  # noqa: E731
        robot = load_profile(g("robot"))
        from cognitus_msgs.msg import Place
        from cognitus_msgs.srv import PlaceCommand
        from rtabmap_msgs.msg import MapData
        from sensor_msgs.msg import Imu
        from std_srvs.srv import Empty as Trigger
        self._Place = Place
        self.registry = PlaceRegistry(Path(g("data_dir")).expanduser() / "cognitus" / "places.json")
        self.tracker = PlaceTracker(self.registry, float(g("recognise_s")), recognises_places(robot))
        self.lift = LiftDetector()
        self.tf = tf_buffer
        self._imu_rotation: Optional[np.ndarray] = None    # the IMU's frame in the base frame
        self.place_pub = self.create_publisher(Place, "/cognitus/place", LATCHED)
        self.stop_pub = self.create_publisher(Bool, "/cognitus/motion/stop", 10)
        self.forgotten_pub = self.create_publisher(Empty, "/cognitus/place/forgotten", 10)
        self.new_map = self.create_client(Trigger, f"/{NAMESPACE}/rtabmap/trigger_new_map")
        self.reset = self.create_client(Trigger, f"/{NAMESPACE}/rtabmap/reset")
        self._Empty = Trigger
        self.create_subscription(MapData, f"/{NAMESPACE}/mapData", self._on_map_data, 10)
        self.create_subscription(Imu, g("imu_topic"), self._on_imu, qos_profile_sensor_data)
        self.create_subscription(String, "/cognitus/motion/state", self._on_motion, LATCHED)
        self.create_subscription(UInt32, "/cognitus/memory/forgotten", self._on_forgotten, LATCHED)
        self.create_service(PlaceCommand, "/cognitus/place/command", self._on_command)
        self.create_timer(1.0, self._tick)
        self.create_timer(SAVE_S, self._save)
        self._publish()
        self.get_logger().info(f"place manager: {len(self.registry.places)} places known"
                               + ("" if self.tracker.can_recognise else "; no camera: every start is a new place"))

    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    # ------------------------------------------------------------ inputs
    def _on_map_data(self, msg) -> None:
        new = [(int(n.id), int(n.map_id)) for n in msg.nodes]
        if not new and self.tracker.map_id is None:
            return                                          # no node of the current map seen yet
        current = max((m for _, m in new), default=self.tracker.map_id)
        if self.tracker.on_graph(current, (int(i) for i in msg.graph.poses_id), new, self.now()):
            self._publish()

    def _on_imu(self, msg) -> None:
        force = np.array([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z])
        rate = math.sqrt(msg.angular_velocity.x ** 2 + msg.angular_velocity.y ** 2 + msg.angular_velocity.z ** 2)
        event = self.lift.feed(self.now(), self._to_base(msg.header.frame_id) @ force, rate)
        if event == "lifted" and self.tracker.lifted():
            self.stop_pub.publish(Bool(data=True))          # the wheels must not turn in someone's hands
            self.get_logger().warning("lifted: the wheels are held; where I am is found again once I am set down")
            self._publish()
        elif event == "set_down":
            asked = self.new_map.service_is_ready()
            if asked:
                self.new_map.call_async(self._Empty.Request())
            if self.tracker.set_down(new_map=asked):
                self.get_logger().info("set down: " + ("a new map begins here" if asked else
                                                       "RTAB-Map does not answer; its map goes on"))
                self._publish()

    def _to_base(self, frame: str) -> np.ndarray:
        """The rotation of the IMU's frame into the base frame (fixed: looked up once)."""
        if self._imu_rotation is None:
            rotation = np.eye(3)
            if self.tf is not None and frame and frame != "base_link":
                try:
                    from rclpy.time import Time
                    transform = self.tf.lookup_transform("base_link", frame, Time())
                    rotation = quaternion_matrix(transform.transform.rotation)
                except Exception:
                    return rotation                         # not known yet: taken as level until it is
            self._imu_rotation = rotation
        return self._imu_rotation

    def _on_motion(self, msg: String) -> None:
        try:
            state = json.loads(msg.data)
            explored = state.get("state") == "explored" and bool(state.get("complete"))     # to its end
        except (ValueError, AttributeError):
            return
        place = self.tracker.current()
        if explored and place.id:
            self.registry.mark_explored(place.id)
            self.registry.save()
            self._publish()

    def _on_forgotten(self, msg) -> None:
        if self.registry.forget_explored(int(msg.data)):
            self.registry.save()
            self._publish()
            self.get_logger().info("everything was forgotten: no place is explored any more")

    def _on_command(self, request, response):
        from cognitus_msgs.srv import PlaceCommand
        if request.command == PlaceCommand.Request.RENAME:
            response.ok = self.registry.rename(request.id, request.name)
            response.message = "" if response.ok else f"no place {request.id!r}"
        elif request.command == PlaceCommand.Request.FORGET_ALL:
            if not self.reset.service_is_ready():
                response.ok, response.message = False, "RTAB-Map does not answer: its maps cannot be forgotten now"
                return response
            self.reset.call_async(self._Empty.Request())
            self.tracker.forget_all()
            self.forgotten_pub.publish(Empty())  # the brain forgets the objects of every place with them
            response.ok, response.message = True, ""
            self.get_logger().warning("every place forgotten: RTAB-Map's database reset")
        else:
            response.ok, response.message = False, f"not a command: {request.command!r}"
        if response.ok:
            self.registry.save()
            self._publish()
        return response

    # ------------------------------------------------------------ output
    def _tick(self) -> None:
        if self.tracker.tick(self.now()):
            self._publish()

    def _save(self) -> None:
        if self.registry.dirty:
            self.registry.save()

    def _publish(self) -> None:
        current = self.tracker.current()
        msg = self._Place()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        msg.state = {RECOGNISING: self._Place.RECOGNISING, KNOWN: self._Place.KNOWN, NEW: self._Place.NEW,
                     MOVED: self._Place.MOVED}[current.state]
        msg.id = current.id
        if current.place is not None and current.id:
            msg.name, msg.explored, msg.aliases = current.place.name, current.place.explored, current.place.aliases
        self.place_pub.publish(msg)

    def close(self) -> None:
        self.registry.save()
