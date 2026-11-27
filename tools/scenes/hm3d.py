"""OpenEQA's HM3D episodes as RGB-D frames (``papers/04-measurement-grounded-abstention``): the colour frames OpenEQA
released, with the depth and the camera poses recovered for them by ``hm3d_poses.py``, so that the perception harness
runs over these episodes as over ScanNet's.

**What is read** (written by ``hm3d_poses.py``: ``run_episode`` and ``pose_record``).  An episode's folder
``<out>/<episode>/`` holds ``episode.json``, written last, so an episode without it is not complete (its camera
matrix ``intrinsics`` for the 1920 x 1080 frames and ``depth_png_units_per_m``); ``poses.jsonl``, one record per frame
in frame order (``index``, ``depth``, ``rgb``, ``camera_to_world``: the 4 x 4 pose of the camera's optical frame, x
right, y down, z forward, in habitat's world; ``accepted``: whether the recovered pose passed its check); and the
depth images ``<index:05d>-depth.png``, 16-bit, the planar depth along the optical axis, 0 where nothing is drawn.
The colour frame named by ``rgb`` is OpenEQA's released frame, in ``<colour root>/<episode>/``
(``data/frames/hm3d-v0`` of the benchmark's layout).

**Conventions, converted here once.**  Habitat's world has y up (habitat-sim; ``hm3d_poses.camera_rotation``); the
map of :mod:`rgbd` has z up.  The map is the world turned by +90 degrees about its x axis: map (x, y, z) = world
(x, -z, y), a proper rotation, so a floor at world height y = c lies at map height z = c.  A frame whose pose was not
accepted is left out: its depth was drawn at that pose, so neither is a measurement of the frame (unlike a ScanNet
frame whose tracking was lost, whose depth is still the sensor's); the chain reads the frames around it farther apart
in time, as it does when a frame is late.

**Time.**  The rendered frames carry no time stamps, so frame k is placed at k x 0.3 s (then the object
map's entry rule, four sightings over 1 s, means on HM3D what it means on ScanNet, read at most one frame every
0.3 s); ``every_s`` keeps one frame every ``every_s`` seconds of that time, so 0.3 s keeps every frame.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from rgbd import RGBDFrame, depth_metres

SPACING_S = 0.3
TO_MAP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])      # habitat's world (y up) into the map


def stride_for(every_s: float) -> int:
    """Frames kept: every ``stride``-th, so that kept frames lie at least ``every_s`` apart (at least 1)."""
    return max(1, math.ceil(every_s / SPACING_S - 1e-9))


def frames(episode_dir: Path, colour_root: Path, every_s: float = 0.0) -> Iterator[RGBDFrame]:
    """The episode's frames 0, ``stride``, 2 ``stride`` ... (:func:`stride_for`) whose pose was accepted, in the
    conventions of :mod:`rgbd`."""
    episode_dir = Path(episode_dir)
    meta_path = episode_dir / "episode.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{episode_dir}: no episode.json, the episode is not complete")
    meta = json.loads(meta_path.read_text())
    camera = tuple(float(v) for v in np.asarray(meta["intrinsics"], dtype=float).ravel())
    metres_per_unit = 1.0 / float(meta["depth_png_units_per_m"])
    records = [json.loads(line) for line in (episode_dir / "poses.jsonl").read_text().splitlines() if line]
    if [r["index"] for r in records] != list(range(len(records))):
        raise ValueError(f"{episode_dir}: poses.jsonl is not numbered 0 ... {len(records) - 1}")
    step = stride_for(every_s)
    for record in records[::step]:
        if not record["accepted"]:
            continue
        k = record["index"]
        bgr = cv2.imread(str(Path(colour_root) / episode_dir.name / record["rgb"]), cv2.IMREAD_COLOR)
        raw = cv2.imread(str(episode_dir / record["depth"]), cv2.IMREAD_UNCHANGED)
        if bgr is None or raw is None:
            raise FileNotFoundError(f"{episode_dir.name}: frame {k}")
        if raw.dtype != np.uint16 or raw.shape != bgr.shape[:2]:
            raise ValueError(f"{episode_dir.name}: frame {k} depth {raw.dtype} {raw.shape}, colour {bgr.shape[:2]}")
        world = np.asarray(record["camera_to_world"], dtype=float)
        pose = (tuple(float(v) for v in TO_MAP @ world[:3, 3]) +
                tuple(float(v) for v in Rotation.from_matrix(TO_MAP @ world[:3, :3]).as_quat()))
        yield RGBDFrame(k * SPACING_S, k, bgr, depth_metres(raw, metres_per_unit), camera, pose)
