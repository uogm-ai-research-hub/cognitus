"""``platform`` node: publishes the hardware report latched on ``/cognitus/platform`` (std_msgs/String, JSON).

At start-up it listens to the ROS graph for ``wait_s`` seconds (camera intrinsics come from the camera driver's
``camera_info``), runs the passive discovery of ``cognitus_platform.discovery`` and publishes the report.  Every
``rescan_s`` seconds it looks again and republishes only when something changed (a camera driver started, a device was
plugged in).  The stored override ``<root>/data/platform_override.yaml`` always decides the sensor profile.
``robot_profile`` is the installation's robot profile (the body it declares; empty: none).

The node starts no driver and publishes nothing but the report.
"""

from __future__ import annotations

import json
import os
import signal

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from .discovery import Host, build_report, changed, default_override_path, load_body, load_override
from .ros_probe import GraphListener

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
TOPIC = "/cognitus/platform"


class PlatformNode(Node):
    def __init__(self) -> None:
        super().__init__("platform")
        root = self.declare_parameter("root", os.getcwd()).value
        self.override_path = self.declare_parameter("override_path", default_override_path(root)).value
        wait_s = float(self.declare_parameter("wait_s", 3.0).value)
        rescan_s = float(self.declare_parameter("rescan_s", 30.0).value)
        path = self.declare_parameter("robot_profile", "").value
        try:
            self.body = load_body(path)
        except (OSError, ValueError) as error:          # a missing profile must be visible, not fatal
            self.get_logger().error("robot profile not read ({}): no declared body in the report".format(error))
            self.body = None
        self.publisher = self.create_publisher(String, TOPIC, LATCHED)
        self.listener = GraphListener(self)
        self.host = Host()
        self.report = None
        self.create_timer(0.5, self.listener.refresh)
        self._first = self.create_timer(wait_s, self._first_scan)
        if rescan_s > 0:
            self.create_timer(rescan_s, self.scan)

    def _first_scan(self) -> None:
        self._first.cancel()
        self.scan()

    def scan(self) -> None:
        try:
            report = build_report(self.host, self.listener.snapshot(), load_override(self.override_path),
                                  body=self.body)
        except Exception as error:  # a broken override file must be visible, not fatal
            self.get_logger().error("discovery failed: {}".format(error))
            return
        if not changed(self.report, report):
            return
        first = self.report is None
        self.report = report
        self.publisher.publish(String(data=json.dumps(report)))
        profile = report["profile"]
        self.get_logger().info("{} hardware report on {}: {}; sensor profile {} ({})".format(
            "published" if first else "updated", TOPIC, report["robot"]["model"] or report["host"],
            profile["name"], profile["source"]))
        if first:
            for line in report["capabilities"]:
                self.get_logger().info("  " + line["label"])
            for note in report["notes"]:
                self.get_logger().warning("  " + note)


def main() -> None:
    rclpy.init()
    node = PlatformNode()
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
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
