"""AgileX LIMO base status (``limo_msgs/LimoStatus`` from AgileX's ``limo_base`` driver, about 2 Hz)."""

from __future__ import annotations

from ..robot import BaseState

MESSAGE = "limo_msgs.msg:LimoStatus"
TOPIC = "/limo_status"
DRIVES = {0: "differential", 1: "ackermann", 2: "omni"}      # limo_base MODE_FOUR_DIFF, MODE_ACKERMANN, MODE_MCNAMU
COMMANDED = 1                                                # control_mode while the driver commands the base


def to_state(msg) -> BaseState:
    fault = None
    if msg.error_code:
        fault = f"base error 0x{int(msg.error_code):04x}"
    elif msg.vehicle_state:
        fault = f"base not in its normal state ({int(msg.vehicle_state)})"
    return BaseState(DRIVES.get(int(msg.motion_mode), "unknown"), int(msg.control_mode) == COMMANDED, fault,
                     float(msg.battery_voltage))
