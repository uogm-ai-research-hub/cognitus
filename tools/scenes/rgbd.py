"""Recorded RGB-D scenes as one kind of frame, whatever dataset they come from: the input of the offline harnesses of
the abstention and naming papers (``tools/answerability``, ``tools/track_naming``), which run the product's perception
chain over them as the robot runs it over its camera.

A frame carries the colour image, the depth in metres registered to it, the camera matrix of the colour image and,
when the dataset gives it, the pose of the camera's optical frame (x right, y down, z forward) in a map whose z axis
points up (gravity), as the robot's map does (``cognitus_spatial.pipeline.place_in_world``).  Each dataset's reader
converts its own conventions to these once, here or in its own module (``arkitscenes.py``, ``scannet_sens.py``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Collection, Iterator, Optional, Tuple

import cv2
import numpy as np


@dataclass
class RGBDFrame:
    stamp: float                                   # seconds from the start of the recording
    index: int                                     # the frame's number in the recording
    bgr: np.ndarray                                # H x W x 3, uint8
    depth_m: np.ndarray                            # H x W, float32 metres, NaN where nothing was measured
    camera_matrix: Tuple[float, ...]               # fx 0 cx 0 fy cy 0 0 1 of the colour image (9 values)
    pose: Optional[Tuple[float, ...]] = None       # x y z qx qy qz qw of the optical frame in the map (z up)


def depth_metres(raw: np.ndarray, scale: float = 0.001) -> np.ndarray:
    """A 16-bit depth image (millimetres by default) as float32 metres with NaN where no reading."""
    from cognitus_spatial import depth_to_metres
    return depth_to_metres(raw, scale)


def nyu_frames(sequence: Path, every_s: float = 0.0, keep: Collection[int] = ()) -> Iterator[RGBDFrame]:
    """A recorded NYU Depth V2 raw sequence as the repository keeps it (``data/sequences_full/<scene>``: ``meta.json``
    with the camera matrix and the frame times, ``rgb/%06d.jpg``, ``depth/%06d.png`` in millimetres registered to
    colour), one frame every ``every_s`` seconds at most (0: every frame), the frames numbered in ``keep`` always among
    them (the spacing starts again at each).  NYU gives no camera pose."""
    meta = json.loads((sequence / "meta.json").read_text())
    camera = tuple(float(v) for v in np.asarray(meta["camera_matrix"], dtype=float).ravel())
    due = -np.inf
    for k, stamp in enumerate(meta["timestamps_s"]):
        if stamp < due and k not in keep:
            continue
        due = stamp + every_s
        bgr = cv2.imread(str(sequence / "rgb" / f"{k:06d}.jpg"))
        raw = cv2.imread(str(sequence / "depth" / f"{k:06d}.png"), cv2.IMREAD_UNCHANGED)
        if bgr is None or raw is None:
            raise FileNotFoundError(f"{sequence.name}: frame {k}")
        yield RGBDFrame(float(stamp), k, bgr, depth_metres(raw), camera)
