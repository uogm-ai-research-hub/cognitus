"""RTAB-Map's node poses read from the serialised message: the ids and poses of a real rtabmap_msgs/MapGraph (a frame
name that leaves the next field unaligned, links with their information matrices after the poses) come back as
sent, an empty graph is empty, and bytes of another layout are refused with an error the brain catches."""

import math
import struct

import numpy as np
import pytest

from cognitus_cognition.map_graph import node_poses

rclpy_serialization = pytest.importorskip("rclpy.serialization")
msgs = pytest.importorskip("rtabmap_msgs.msg")


def graph(poses, frame_id="map_x"):
    from geometry_msgs.msg import Pose
    g = msgs.MapGraph()
    g.header.frame_id = frame_id
    g.map_to_odom.translation.x, g.map_to_odom.rotation.w = 0.3, 1.0
    g.poses_id = [node for node, _ in poses]
    for _, (x, y, z, yaw) in poses:
        p = Pose()
        p.position.x, p.position.y, p.position.z = x, y, z
        p.orientation.z, p.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        g.poses.append(p)
    link = msgs.Link()
    link.from_id, link.to_id, link.information = 3, 7, [1.0] * 36
    g.links = [link, link]
    return rclpy_serialization.serialize_message(g)


def test_the_poses_come_back_as_sent_whatever_the_alignment():
    sent = [(3, (0.0, 0.0, 0.0, 0.0)), (7, (1.25, -0.5, 0.02, 1.0)), (1203, (-3.5, 2.0, 0.0, -2.5))]
    for frame_id in ("map", "map_x", "m"):
        ids, poses = node_poses(graph(sent, frame_id))
        assert ids.tolist() == [3, 7, 1203]
        assert np.allclose(poses, [p for _, p in sent], atol=1e-9)
    ids, poses = node_poses(graph([]))
    assert ids.size == 0 and poses.shape == (0, 4)


def test_bytes_of_another_layout_are_refused():
    with pytest.raises((ValueError, struct.error)):
        node_poses(b"\x00\x01\x00\x00" + b"\x05\x00")
    with pytest.raises(ValueError):
        node_poses(b"\x07\x09\x00\x00" + bytes(64))
