"""ROS 2 node of the motion governor (:mod:`cognitus_motion.governor`): the only publisher of what the base drives.

Publishes ``/cognitus/base/cmd_vel`` (``geometry_msgs/Twist``) at ``rate_hz`` without pause: the governor's output,
zero whenever nothing may move.  The base driver is launched with its velocity input remapped to this topic
(``launch/motion.launch.py``), so nothing else reaches the wheels.  On SIGINT or SIGTERM it sends zero a few times
before ROS shuts down (rclpy's own signal handler is off, so the context is still valid for that last word).

Inputs:

* ``/cognitus/motion/request`` (``Twist``): what the collision monitor lets through of the requests of Nav2, its
  behaviours and the mission manager;
* ``/cognitus/robot/active`` (``std_msgs/Bool``, latched by the brain): nothing moves before a person activated the
  robot, and Sleep stops it;
* ``/cognitus/motion/stop`` (``std_msgs/Bool``): ``true`` latches a stop ("Kogi, stop", the Console's STOP button,
  the stop model, a lift); ``/cognitus/motion/plan`` (the brain's validated plans) lifts it with a plan the person
  asked for after the stop (its ``asked_at``: one decided before it never lifts it, wherever the stop came from);
* ``/cognitus/base/state`` (JSON of :class:`~cognitus_motion.robot.BaseState`, from the robot's adapter
  :mod:`cognitus_motion.base_node`);
* the wheel odometry ``/odom``, the fused odometry ``/odometry/filtered`` (the EKF's: what Nav2, the collision
  monitor and the mission manager place the robot by) and the obstacle sensors the collision monitor and the costmaps
  use, ``/scan_filtered``, ``/cognitus/depth/points`` and the drop check ``/cognitus/drop/points``: each judged by the
  stamp of its data, read from the serialized message's header without deserialising the rest.

``enabled`` (parameter, default false) is the master switch; the motion launch sets it.  ``robot`` names the profile
(:mod:`cognitus_motion.robot`: outline, drives and their limits, how often the base reports its state),
``speed_scale`` the share of its speed limits allowed.  An Activate lifts a stop latched before it: the robot starts
afresh, as the mission manager does.  The first activation sample is the state the process starts into (the brain
latches its state from its own start), not a person pressing Activate: a governor that starts into an activation
under way (a respawn, or motion started after Activate) holds the wheels until a person asks for motion again.  The
governor's state is latched on ``/cognitus/motion/governor`` (JSON: enabled, active, latched, reason, output, drive)
whenever it changes, and every change of reason is logged.
"""

from __future__ import annotations

import json
import signal
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, PointCloud2
from std_msgs.msg import Bool, String

from .governor import Governor, GovernorConfig
from .navigation import monitor_tolerances
from .robot import BaseState, load_profile
from .ros import LATCHED, LeanNode, header_stamp

FUSED_TOPIC = "/odometry/filtered"
SCAN_TOPIC = "/scan_filtered"
DEPTH_TOPIC = "/cognitus/depth/points"
DROPS_TOPIC = "/cognitus/drop/points"


class GovernorNode(LeanNode):
    def __init__(self):
        super().__init__("motion_governor")
        p = self.declare_parameter
        p("enabled", False)
        p("robot", "")                                  # the robot profile (cognitus_motion.robot)
        p("speed_scale", 1.0)
        p("rate_hz", 20.0)
        g = lambda name: self.get_parameter(name).value  # noqa: E731
        robot = load_profile(g("robot"))
        # the robot's transform older than the collision monitor tolerates leaves the monitor blind (it lets a
        # request through unchecked): the governor holds the wheels from that age on, and every sensor watch here is
        # shorter than the monitor's own source timeout
        transform_tolerance, source_timeout = monitor_tolerances()
        config = GovernorConfig(robot=robot, speed_scale=float(g("speed_scale")),
                                status_timeout=3.0 * robot.status_period_s, fused_timeout=transform_tolerance)
        if max(config.scan_timeout, config.depth_timeout) >= source_timeout:
            raise ValueError(f"the governor's sensor timeouts must be shorter than the collision monitor's "
                             f"source_timeout ({source_timeout} s)")
        self.governor = Governor(config)
        self.governor.enabled = bool(g("enabled"))
        self._last = self.now()
        self._state = ""
        self._reason = ""
        self._starting = True                 # the next activation sample is the state this process starts into
        self._latched_at = -float("inf")      # when the latest stop was latched (a plan asked before it lifts none)

        self.cmd_pub = self.create_publisher(Twist, "/cognitus/base/cmd_vel", 10)
        self.state_pub = self.create_publisher(String, "/cognitus/motion/governor", LATCHED)
        self.create_subscription(Twist, "/cognitus/motion/request", self._on_request, 10)
        self.create_subscription(Bool, "/cognitus/motion/stop", self._on_stop, 10)
        self.create_subscription(String, "/cognitus/motion/plan", self._on_plan, 10)
        self.create_subscription(Bool, "/cognitus/robot/active", self._on_active, LATCHED)
        self.create_subscription(String, "/cognitus/base/state", self._on_base, 10)
        for kind, topic, source, qos in ((Odometry, "/odom", "odometry", 20),
                                         (Odometry, FUSED_TOPIC, "fused", 20),
                                         (LaserScan, SCAN_TOPIC, "lidar", qos_profile_sensor_data),
                                         (PointCloud2, DEPTH_TOPIC, "depth", qos_profile_sensor_data),
                                         (PointCloud2, DROPS_TOPIC, "drops", qos_profile_sensor_data)):
            self.create_subscription(kind, topic, lambda raw, s=source: self.governor.heard(s, header_stamp(raw)),
                                     qos, raw=True)
        self.create_timer(1.0 / float(g("rate_hz")), self._tick)
        self.get_logger().info(f"motion governor {'ENABLED' if self.governor.enabled else 'disabled'} for the "
                               f"{g('robot')} at {float(g('speed_scale')):.0%} of its speed limits; "
                               "publishing /cognitus/base/cmd_vel")

    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    # ------------------------------------------------------------ inputs
    def _on_request(self, msg: Twist) -> None:
        self.governor.set_request(msg.linear.x, msg.angular.z, self.now())

    def _on_stop(self, msg: Bool) -> None:
        if msg.data:
            self.governor.stop("stop was asked")
            self._latched_at = self.now()
        self._tick()

    def _on_plan(self, msg: String) -> None:
        """A person asked for motion: the stop latch lifts when they asked after it was latched."""
        try:
            plan = json.loads(msg.data)
            kind, asked_at = plan["command"]["kind"], float(plan.get("asked_at") or 0.0)
        except (ValueError, KeyError, TypeError):
            return                                      # the mission manager says what is wrong with it
        if kind != "stop" and asked_at > self._latched_at:
            self.governor.resume()
            self._tick()

    def _on_active(self, msg: Bool) -> None:
        starting, self._starting = self._starting, False
        if msg.data and not self.governor.active:
            if starting:                                # joined, not pressed: a stop it no longer knows may hold
                self.governor.stop("started while activated: waiting for a person to ask for motion")
                self._latched_at = self.now()
            else:
                self.governor.resume()                  # an activation starts afresh
        self.governor.active = bool(msg.data)
        self._tick()

    def _on_base(self, msg: String) -> None:
        try:
            state = BaseState.from_dict(json.loads(msg.data))
        except (ValueError, TypeError, AttributeError):
            self.get_logger().warning("ignored a base state that is not one")
            return
        self.governor.set_base(state, self.now())

    # ------------------------------------------------------------ output
    def _tick(self) -> None:
        now = self.now()
        v, w = self.governor.step(now, min(0.2, max(0.0, now - self._last)))    # a late tick ramps no further
        self._last = now
        if self.governor.reason != self._reason:              # every change of why the wheels do what they do
            self._reason = self.governor.reason
            self.get_logger().info(f"governor: {self._reason}")
        twist = Twist()
        twist.linear.x, twist.angular.z = float(v), float(w)
        self.cmd_pub.publish(twist)
        base = self.governor.base.value if self.governor.base is not None else None
        state = json.dumps({"enabled": self.governor.enabled, "active": self.governor.active,
                            "latched": self.governor.latched,
                            "reason": self.governor.reason, "linear": round(v, 3), "angular": round(w, 3),
                            "drive": base.drive if base else None})
        if state != self._state:
            self._state = state
            self.state_pub.publish(String(data=state))

    def halt(self) -> None:
        """Zero to the base, several times, and the state "no governor" to everyone listening (the last words before
        the node goes; a governor that dies without them is noticed by its publisher going away)."""
        for _ in range(5):
            self.cmd_pub.publish(Twist())
            time.sleep(0.02)
        self.state_pub.publish(String(data=json.dumps({"enabled": False, "active": False, "latched": True,
                                                       "reason": "the governor stopped", "linear": 0.0,
                                                       "angular": 0.0, "drive": None})))


def _interrupt(_signum, _frame) -> None:
    raise KeyboardInterrupt


def main() -> None:
    try:                                                # zero to the base before ROS goes, on SIGINT and SIGTERM
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except ImportError:                                 # pragma: no cover - an rclpy without the option
        rclpy.init()
    signal.signal(signal.SIGINT, _interrupt)
    signal.signal(signal.SIGTERM, _interrupt)
    node = GovernorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:                                    # raised by a callback the stop overtook (it published
        if rclpy.ok():                                   # after the context was shut down): the stop's, no fault
            raise
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)    # the motion unit's stop and the launch both send SIGINT: the
        signal.signal(signal.SIGTERM, signal.SIG_IGN)   # second must not cut the zero to the base short
        node.halt()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
