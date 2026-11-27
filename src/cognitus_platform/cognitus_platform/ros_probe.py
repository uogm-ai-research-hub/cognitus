"""What the ROS graph already offers: the topics something publishes, and one ``CameraInfo`` of every camera-info
topic (read once while its publisher runs, again after it stopped and came back: the intrinsics do not change in
between, and reading every message would cost a deserialisation at the camera's rate).

Listening only: no driver is started and nothing is published.
"""

from __future__ import annotations

import time
from typing import Dict

CAMERA_INFO = "sensor_msgs/msg/CameraInfo"


def camera_info_fields(msg) -> dict:
    return {"width": int(msg.width), "height": int(msg.height), "k": [float(v) for v in msg.k],
            "d": [float(v) for v in msg.d], "distortion_model": msg.distortion_model,
            "frame_id": msg.header.frame_id}


class GraphListener:
    """Reads one message of every camera-info topic that is published, and lists the published topics."""

    def __init__(self, node) -> None:
        self.node = node
        self.camera_info: Dict[str, dict] = {}
        self._subscriptions: Dict[str, object] = {}     # topic -> its subscription, None once its message was read

    def topics(self) -> Dict[str, str]:
        """The topics something publishes (one only subscribed to says nothing of its driver)."""
        return {name: types[0] for name, types in self.node.get_topic_names_and_types()
                if types and self.node.count_publishers(name) > 0}

    def refresh(self) -> None:
        """Subscribes to camera-info topics published since the last call; forgets those no longer published."""
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo

        published = {name for name, types in self.node.get_topic_names_and_types()
                     if CAMERA_INFO in types and self.node.count_publishers(name) > 0}
        for name in [n for n in self._subscriptions if n not in published]:     # its driver stopped
            self._drop(name)
            self.camera_info.pop(name, None)
        for name in published - set(self._subscriptions):
            self._subscriptions[name] = self.node.create_subscription(
                CameraInfo, name, lambda msg, topic=name: self._read(topic, msg), qos_profile_sensor_data)

    def _read(self, topic: str, msg) -> None:
        self.camera_info[topic] = camera_info_fields(msg)
        self._drop(topic)
        self._subscriptions[topic] = None

    def _drop(self, topic: str) -> None:
        subscription = self._subscriptions.pop(topic, None)
        if subscription is not None:
            self.node.destroy_subscription(subscription)

    def snapshot(self) -> dict:
        topics = self.topics()
        return {"topics": topics, "camera_info": {t: v for t, v in self.camera_info.items() if t in topics}}


def collect(seconds: float) -> dict:
    """A one-off look at the graph for ``seconds`` (the CLI's ``--ros``)."""
    import rclpy

    rclpy.init()
    node = rclpy.create_node("cognitus_platform_probe")
    try:
        listener = GraphListener(node)
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            listener.refresh()
            rclpy.spin_once(node, timeout_sec=0.1)
        return listener.snapshot()
    finally:
        node.destroy_node()
        rclpy.shutdown()
