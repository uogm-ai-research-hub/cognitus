"""Camera supervisor node: the robot's camera runs only while it is perception's input.

It follows perception's input (``/cognitus/input/active``, latched) and the hardware report (``/cognitus/platform``,
latched: is a depth camera present).  When the camera becomes the input it starts ``ros2 launch <camera_launch>``
(the ORBBEC driver and depth registration, ``camera_dabai.launch.py``) as a child process in its own process group,
with the registered topics ``color_topic``, ``depth_topic`` and ``camera_info_topic`` and ``max_rate_hz``
(perception's rate, so registration delivers only the pairs perception processes); when another input is chosen,
and when the node shuts down, it stops the group (SIGINT, then SIGTERM and SIGKILL after their grace times).  While
recorded scenes play no camera process runs, which leaves its memory to the rest of the stack.  The group is recorded
in ``~/.ros/cognitus-camera.pgid``; a supervisor that starts (the launch respawns it after a crash) first stops a
camera group a killed predecessor left running.

The camera's state is latched on ``/cognitus/camera/state`` (``std_msgs/String``, JSON ``{"state", "reason"}``;
:mod:`cognitus_perception.camera_control`): ``on`` once registered frames arrive (``camera_info_topic``),
``failed`` with the reason when the launch ends by itself.  ``camera_launch:=''``: no camera (``unavailable``).
The node starts nothing but the camera and publishes nothing but its state.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from typing import Optional

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import String

from .camera_control import CameraControl, depth_camera_found, forget_group, reap_orphan, record_group, signal_group

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
SIGNALS = {"interrupt": signal.SIGINT, "terminate": signal.SIGTERM, "kill": signal.SIGKILL}


class CameraSupervisor(Node):
    def __init__(self) -> None:
        super().__init__("camera_supervisor")
        p = self.declare_parameter
        launch = str(p("camera_launch", "").value)
        self.arguments = {name: str(p(name, default).value) for name, default in (
            ("color_topic", "/camera/color/image_raw"), ("depth_topic", "/camera/depth/image_raw"),
            ("camera_info_topic", "/camera/color/camera_info"))}
        rate = float(p("max_rate_hz", 0.0).value)     # perception's rate; 0 = the camera launch's default
        if rate > 0:
            self.arguments["max_rate_hz"] = f"{rate:g}"
        self.control = CameraControl(launch, start_timeout_s=float(p("start_timeout_s", 30.0).value),
                                     stop_grace_s=float(p("stop_grace_s", 10.0).value))
        self.process: Optional[subprocess.Popen] = None
        self._published: Optional[dict] = None
        self.group_file = os.path.join(os.path.expanduser("~"), ".ros", "cognitus-camera.pgid")
        orphan = reap_orphan(self.group_file, grace=self.control.grace)
        if orphan is not None:
            self.get_logger().warning(f"stopped the camera group {orphan} a previous supervisor left running")
        self.state_pub = self.create_publisher(String, "/cognitus/camera/state", LATCHED)
        self.create_subscription(String, "/cognitus/input/active", self._on_input, LATCHED)
        self.create_subscription(String, "/cognitus/platform", self._on_platform, LATCHED)
        self.create_subscription(CameraInfo, self.arguments["camera_info_topic"], self._on_frame,
                                 qos_profile_sensor_data)
        self.create_timer(0.5, self._step)
        self._step()
        self.get_logger().info(f"camera launch: {launch or 'none'}; it runs only while the camera is the input")

    # -- events
    def _on_input(self, msg: String) -> None:
        try:
            name = json.loads(msg.data).get("input")
        except (ValueError, AttributeError):
            return
        self.control.input_announced(name)
        self._step()

    def _on_platform(self, msg: String) -> None:
        try:
            report = json.loads(msg.data)
        except ValueError:
            return
        if isinstance(report, dict):
            self.control.device(depth_camera_found(report))
            self._step()

    def _on_frame(self, _msg: CameraInfo) -> None:
        if self.control.state()["state"] == "starting":
            self.control.frame()
            self._step()

    # -- the launch process
    def _step(self) -> None:
        if self.process is not None and self.process.poll() is not None:
            code = self.process.returncode
            self.process = None
            forget_group(self.group_file)
            self.control.exited(code)
            self.get_logger().info(f"camera launch ended (code {code})")
        for action in self.control.plan(time.monotonic()):
            if action == "start":
                self._start()
            else:
                self._signal(SIGNALS[action])
        self._publish()

    def _start(self) -> None:
        command = ["ros2", "launch", self.control.launch] + [f"{k}:={v}" for k, v in self.arguments.items()]
        # its own process group; run from ROS's home, as the ORBBEC SDK writes its log under the working directory
        home = os.path.join(os.path.expanduser("~"), ".ros")
        os.makedirs(home, exist_ok=True)
        self.process = subprocess.Popen(command, cwd=home, start_new_session=True)
        record_group(self.group_file, self.process.pid)
        self.get_logger().info(f"camera starting: {' '.join(command)} (pid {self.process.pid})")

    def _signal(self, sig: int) -> None:
        if self.process is None:
            return
        try:
            signal_group(self.process.pid, sig)
            self.get_logger().info(f"camera stopping: signal {signal.Signals(sig).name} to group {self.process.pid}")
        except ProcessLookupError:
            pass

    def _publish(self) -> None:
        state = self.control.state()
        if state != self._published:
            self._published = state
            self.state_pub.publish(String(data=json.dumps(state)))
            self.get_logger().info(f"camera {state['state']}" + (f": {state['reason']}" if state["reason"] else ""))

    def stop(self) -> None:
        """Shutdown: the camera group goes with the node (SIGINT, SIGTERM, SIGKILL, waiting between them)."""
        if self.process is None:
            return
        for sig, wait_s in ((signal.SIGINT, self.control.grace[0]), (signal.SIGTERM, self.control.grace[1]),
                            (signal.SIGKILL, 1.0)):
            try:
                signal_group(self.process.pid, sig)
            except ProcessLookupError:
                break
            try:
                self.process.wait(timeout=wait_s)
                break
            except subprocess.TimeoutExpired:
                continue
        self.process = None
        forget_group(self.group_file)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = CameraSupervisor()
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
        node.stop()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
