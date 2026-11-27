"""RTAB-Map's node poses read straight from a serialised ``rtabmap_msgs/MapGraph`` (taken raw): the node ids and their
poses only.

The message also carries every link of the graph, each with a 36-number information matrix; deserialising all of
it in Python every second would cost the brain more as the map grows than everything else it does with the graph.
The poses come first in the message, so they are read with NumPy from the CDR bytes and the links are never touched.
Layout (CDR, little-endian, every primitive aligned to its size from the start of the payload, which follows the
4-byte encapsulation header): ``header`` (stamp: int32, uint32; frame_id: uint32 length with the terminating NUL,
then the bytes), ``map_to_odom`` (7 float64), ``poses_id`` (uint32 count, int32 each), ``poses`` (uint32 count,
then 7 float64 each: position x y z, orientation x y z w), ``links`` (not read).
"""

from __future__ import annotations

import struct
from typing import Tuple

import numpy as np


def _align(offset: int, size: int) -> int:
    return (offset + size - 1) // size * size


def node_poses(data: bytes) -> Tuple[np.ndarray, np.ndarray]:
    """``(ids, poses)`` of a serialised MapGraph: ids int64 (N,), poses (N, 4) as x, y, z and the heading (yaw)."""
    buf = memoryview(data)
    if len(buf) < 4 or buf[1] not in (0, 1):
        raise ValueError("not a CDR message")
    little = buf[1] == 1                                 # 0x0001 CDR_LE, 0x0000 CDR_BE
    end = "<" if little else ">"
    body = buf[4:]
    o = 8                                                # header.stamp
    (n,) = struct.unpack_from(end + "I", body, o)
    o += 4 + n                                           # header.frame_id
    o = _align(o, 8) + 7 * 8                             # map_to_odom
    o = _align(o, 4)
    (count,) = struct.unpack_from(end + "I", body, o)
    o += 4
    ids = np.frombuffer(body, dtype=end + "i4", count=count, offset=o).astype(np.int64)
    o = _align(o + 4 * count, 4)
    (m,) = struct.unpack_from(end + "I", body, o)
    o += 4
    if m != count:
        raise ValueError(f"{count} node ids but {m} poses")
    if m == 0:
        return ids, np.zeros((0, 4))
    o = _align(o, 8)
    p = np.frombuffer(body, dtype=end + "f8", count=7 * m, offset=o).reshape(m, 7)
    qx, qy, qz, qw = p[:, 3], p[:, 4], p[:, 5], p[:, 6]
    yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    poses = np.column_stack([p[:, 0], p[:, 1], p[:, 2], yaw])
    if not np.all(np.isfinite(poses)):
        raise ValueError("a pose is not finite")
    return ids, poses
