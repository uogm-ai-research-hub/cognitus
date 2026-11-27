"""Read what a V4L2 video device can deliver, without streaming from it.

Only the query ioctls are used (capabilities, pixel formats, frame sizes, frame rates): the device is opened
read-only and non-blocking, no buffer is requested and no stream is started, so a camera that another process is
streaming from is not disturbed.
"""

from __future__ import annotations

import fcntl
import os
import struct
from typing import List, Optional


def _ioc(direction: int, nr: int, size: int) -> int:
    return (direction << 30) | (size << 16) | (ord("V") << 8) | nr


_READ, _READ_WRITE = 2, 3
VIDIOC_QUERYCAP = _ioc(_READ, 0, 104)                # struct v4l2_capability
VIDIOC_ENUM_FMT = _ioc(_READ_WRITE, 2, 64)           # struct v4l2_fmtdesc
VIDIOC_ENUM_FRAMESIZES = _ioc(_READ_WRITE, 74, 44)   # struct v4l2_frmsizeenum
VIDIOC_ENUM_FRAMEINTERVALS = _ioc(_READ_WRITE, 75, 52)  # struct v4l2_frmivalenum

CAP_VIDEO_CAPTURE = 0x00000001
CAP_DEVICE_CAPS = 0x80000000
BUF_TYPE_VIDEO_CAPTURE = 1
FRMSIZE_TYPE_DISCRETE = 1
FRMIVAL_TYPE_DISCRETE = 1
MAX_ENTRIES = 64


def _text(raw: bytes) -> str:
    return raw.split(b"\0", 1)[0].decode("utf-8", "replace").strip()


def _fourcc(code: int) -> str:
    return struct.pack("<I", code).decode("ascii", "replace").strip()


def _rates(fd: int, pixfmt: int, width: int, height: int) -> List[float]:
    rates = []
    for index in range(MAX_ENTRIES):
        buf = bytearray(struct.pack("<IIII", index, pixfmt, width, height) + bytes(36))
        try:
            fcntl.ioctl(fd, VIDIOC_ENUM_FRAMEINTERVALS, buf)
        except OSError:
            break
        kind, num, den = struct.unpack_from("<III", buf, 16)
        if kind != FRMIVAL_TYPE_DISCRETE:
            if num:  # stepwise / continuous: report the fastest rate (the minimum interval)
                rates.append(round(den / num, 2))
            break
        if num:
            rates.append(round(den / num, 2))
    return sorted(set(rates), reverse=True)


def _sizes(fd: int, pixfmt: int) -> List[dict]:
    sizes = []
    for index in range(MAX_ENTRIES):
        buf = bytearray(struct.pack("<II", index, pixfmt) + bytes(36))
        try:
            fcntl.ioctl(fd, VIDIOC_ENUM_FRAMESIZES, buf)
        except OSError:
            break
        kind = struct.unpack_from("<I", buf, 8)[0]
        if kind == FRMSIZE_TYPE_DISCRETE:
            width, height = struct.unpack_from("<II", buf, 12)
        else:  # stepwise / continuous: the largest size stands for the range
            _, width, _, _, height, _ = struct.unpack_from("<6I", buf, 12)
        sizes.append({"size": [width, height], "fps": _rates(fd, pixfmt, width, height)})
        if kind != FRMSIZE_TYPE_DISCRETE:
            break
    return sorted(sizes, key=lambda s: s["size"][0] * s["size"][1], reverse=True)


def describe(path: str) -> Optional[dict]:
    """Card name, driver, bus and (for capture devices) the formats with sizes and rates; None if it cannot open."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        cap = bytearray(104)
        try:
            fcntl.ioctl(fd, VIDIOC_QUERYCAP, cap)
        except OSError:
            return None
        caps, device_caps = struct.unpack_from("<II", cap, 84)
        effective = device_caps if caps & CAP_DEVICE_CAPS else caps
        info = {"driver": _text(cap[0:16]), "card": _text(cap[16:48]), "bus": _text(cap[48:80]),
                "capture": bool(effective & CAP_VIDEO_CAPTURE), "formats": []}
        if not info["capture"]:
            return info
        for index in range(MAX_ENTRIES):
            buf = bytearray(struct.pack("<II", index, BUF_TYPE_VIDEO_CAPTURE) + bytes(56))
            try:
                fcntl.ioctl(fd, VIDIOC_ENUM_FMT, buf)
            except OSError:
                break
            pixfmt = struct.unpack_from("<I", buf, 44)[0]
            info["formats"].append({"fourcc": _fourcc(pixfmt), "description": _text(buf[12:44]),
                                    "sizes": _sizes(fd, pixfmt)})
        return info
    finally:
        os.close(fd)
