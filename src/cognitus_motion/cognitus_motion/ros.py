"""What the motion nodes share in rclpy: the latched QoS, and a node without rclpy's per-topic QoS event handlers.

rclpy (Humble) gives every publisher and subscription a handler that logs an incompatible QoS: a Python waitable that
the executor puts into its wait set and polls on every wake-up, whichever topic woke it.  In the helper process,
which hears a few hundred messages a second, that polling (with the rest of the executor's per-wake-up work), not
the callbacks, took about nine tenths of its CPU (py-spy on the robot, 2026-10-08).  The motion nodes go without
these handlers (:class:`LeanNode`); an incompatible pair is still reported by its other end when that end has the
handler (every C++ node does), and ``ros2 topic info -v`` shows the QoS of both ends.
"""

from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.qos_event import PublisherEventCallbacks, SubscriptionEventCallbacks

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)


class LeanNode(Node):
    """A node whose publishers and subscriptions carry no QoS event handler unless one is asked for."""

    def create_publisher(self, *args, event_callbacks=None, **kwargs):
        return super().create_publisher(
            *args, event_callbacks=event_callbacks or PublisherEventCallbacks(use_default_callbacks=False), **kwargs)

    def create_subscription(self, *args, event_callbacks=None, **kwargs):
        return super().create_subscription(
            *args, event_callbacks=event_callbacks or SubscriptionEventCallbacks(use_default_callbacks=False),
            **kwargs)


def header_stamp(raw: bytes) -> float:
    """The stamp (s) of a serialized message that begins with a ``std_msgs/Header``, read from its CDR bytes without
    deserializing the rest (a subscription with ``raw=True``): the 4-byte encapsulation, then ``sec`` (int32) and
    ``nanosec`` (uint32) in the byte order the encapsulation names."""
    import struct
    sec, nanosec = struct.unpack_from("<iI" if raw[1] == 1 else ">iI", raw, 4)
    return sec + nanosec * 1e-9
