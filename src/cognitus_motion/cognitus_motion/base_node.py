"""ROS 2 node that turns the base's own status message into COGNITUS's :class:`~cognitus_motion.robot.BaseState`.

The robot's profile (``robot`` parameter, :func:`~cognitus_motion.robot.load_profile`) names the adapter
(:mod:`cognitus_motion.adapters`) that knows the vendor's message.  Publishes ``/cognitus/base/state``
(``std_msgs/String``, JSON of :meth:`BaseState.to_dict`) for every status message of the base; the governor, the
navigation supervisor and the mission manager read only that.
"""

from __future__ import annotations

import json

from std_msgs.msg import String

from .adapters import adapter, message_type
from .robot import BaseState, load_profile
from .ros import LeanNode


class BaseNode(LeanNode):
    def __init__(self):
        super().__init__("base_state")
        self.declare_parameter("robot", "")
        robot = load_profile(self.get_parameter("robot").value)
        if not robot.adapter:
            raise RuntimeError(f"the {robot.name} profile names no base adapter")
        self.adapter = adapter(robot.adapter)
        self.pub = self.create_publisher(String, "/cognitus/base/state", 10)
        self._last = None
        self.create_subscription(message_type(self.adapter), self.adapter.TOPIC, self._on_status, 10)
        self.get_logger().info(f"base state of the {robot.name} from {self.adapter.TOPIC} on /cognitus/base/state")

    def _on_status(self, msg) -> None:
        state: BaseState = self.adapter.to_state(msg)
        self.pub.publish(String(data=json.dumps(state.to_dict())))
        if (state.drive, state.commanded, state.fault) != (getattr(self._last, "drive", None),
                                                           getattr(self._last, "commanded", None),
                                                           getattr(self._last, "fault", None)):
            self.get_logger().info(f"base: {state.drive} drive, {'commanded' if state.commanded else 'not commanded'}"
                                   + (f", {state.fault}" if state.fault else ""))
        self._last = state
