"""ROS 2 node that keeps the robot's description on the camera's measured tilt and height.

The motion launch writes the URDF with the tilt measured when it starts (``camera_mount.json``), but perception
measures the camera's mount from the floor again while the robot runs (``/cognitus/camera/mount``, latched JSON:
``pitch_deg``, ``roll_deg``, ``height_m``, their ``spread`` over the frames measured).  A tilt the transforms miss sets every depth
point a range times that error off in height: on the robot (2026-10-09) the transforms held 0.85° while perception
measured 2.0°, and the floor sank 4 cm at 2.75 m in the depth cloud; tilted the other way it would rise into the
voxel layer as obstacles; a camera height the transforms miss lifts or sinks the whole cloud by that much, while
the drop detector measures the floor at the camera's measured height.  So each new measurement (``state`` "set") that
differs from the mount applied by more than its own spread is written into ``robot_state_publisher``'s
``robot_description``, which republishes the fixed transforms (:func:`description.urdf`).
"""

from __future__ import annotations

import json
import math
from typing import Optional, Tuple

from std_msgs.msg import String

from .description import camera_tilt, urdf
from .robot import load_profile
from .ros import LATCHED, LeanNode

PUBLISHER = "/robot_state_publisher/set_parameters"


def mount_to_apply(mount: dict, applied: Optional[Tuple[float, float, float]]) -> Optional[Tuple[float, float, float]]:
    """The camera's ``(roll, pitch, height)`` (rad, ROS; m above the floor) to write for a mount message, or None:
    only a measured mount (``state`` "set"), and only when it moved from ``applied`` by more than the measurement's
    own spread."""
    try:
        if mount.get("state") != "set":
            return None
        wanted = (*camera_tilt(float(mount["pitch_deg"]), float(mount["roll_deg"])), float(mount["height_m"]))
        spread = mount.get("spread") or {}
        noise = math.radians(max(float(spread.get("pitch_deg", 0.0)), float(spread.get("roll_deg", 0.0))))
        noise_m = float(spread.get("height_m", 0.0))
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    if applied is not None and max(abs(wanted[0] - applied[0]), abs(wanted[1] - applied[1])) <= noise \
            and abs(wanted[2] - applied[2]) <= noise_m:
        return None
    return wanted


class DescriptionNode(LeanNode):
    def __init__(self):
        super().__init__("description_follower")
        self.declare_parameter("robot", "")
        self.robot = load_profile(self.get_parameter("robot").value)
        from rcl_interfaces.srv import SetParameters
        self._SetParameters = SetParameters
        self.client = self.create_client(SetParameters, PUBLISHER)
        self.applied: Optional[Tuple[float, float, float]] = None    # the mount robot_state_publisher has
        self.wanted: Optional[Tuple[float, float, float]] = None     # a measured mount not written yet
        self._writing = False
        self._written = ""                    # the description the applied tilt was written in
        self._sending = ""                    # the description of the write not answered yet
        self.create_subscription(String, "/cognitus/camera/mount", self._on_mount, LATCHED)
        self.create_subscription(String, "/robot_description", self._on_description, LATCHED)
        self.create_timer(2.0, self._write)

    def _on_description(self, msg: String) -> None:
        """robot_state_publisher's description: one other than the one written here is a publisher that started
        again with the launch's (its container respawned): the measured tilt is written again.  The publisher
        announces a write before its answer arrives here, so the one in flight is this node's too."""
        if self.applied is not None and self._written and msg.data not in (self._written, self._sending):
            self.wanted, self.applied = self.applied, None
            self.get_logger().info("robot_state_publisher started again: the measured camera mount goes back in")
            self._write()

    def _on_mount(self, msg: String) -> None:
        try:
            mount = json.loads(msg.data)
        except ValueError:
            return
        wanted = mount_to_apply(mount, self.applied)
        if wanted is not None:
            self.wanted = wanted
            self._write()

    def _write(self) -> None:
        """The wanted mount into robot_state_publisher's description (again on the timer until it is taken)."""
        if self.wanted is None or self._writing or not self.client.service_is_ready():
            return
        from rclpy.parameter import Parameter
        tilt = self.wanted
        text = urdf(self.robot, *tilt)
        request = self._SetParameters.Request()
        request.parameters = [Parameter("robot_description", value=text).to_parameter_msg()]
        self._writing, self._sending = True, text

        def done(future) -> None:
            self._writing, self._sending = False, ""
            response = future.result()
            if response is not None and response.results and response.results[0].successful:
                self.applied, self._written = tilt, text
                if self.wanted == tilt:
                    self.wanted = None
                self.get_logger().info(f"camera on the base now pitch {math.degrees(tilt[1]):.2f} deg, roll "
                                       f"{math.degrees(tilt[0]):.2f} deg, {tilt[2]:.3f} m above the floor "
                                       "(measured; ROS axes, as the launch logs it)")
        self.client.call_async(request).add_done_callback(done)
