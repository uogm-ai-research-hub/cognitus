"""Apple's ARKitScenes raw scans (``github.com/apple/ARKitScenes`` at commit 474aaa8, its ``raw`` assets) as RGB-D
frames (:class:`rgbd.RGBDFrame`) and the scan's annotated 3D object boxes in the same map: the recorded rooms and the
ground truth of the abstention and naming papers (``papers/04-measurement-grounded-abstention``,
``papers/05-hierarchical-object-naming``).

A scan is the folder ``<video id>/`` with ``vga_wide/``, ``vga_wide_intrinsics/``, ``lowres_depth/``, ``confidence/``,
``lowres_wide.traj`` and ``<video id>_3dod_annotation.json``; image files are named ``<video id>_<seconds>.png``, the
time of capture with three decimals.  Every convention is Apple's, read from its repository (file and line below;
``tenFpsDataLoader.py``, ``rotation.py`` and ``box_utils.py`` are in ``threedod/benchmark_scripts/utils/``) and
measured on Validation scans 41254382 and 45663107:

- Colour is ``vga_wide``, the wide camera at 640 x 480 and 30 frames a second (``raw/README.md:21-22``).  Depth is
  ``lowres_depth``, uint16 millimetres (``DATA.md:82``) at 256 x 192 and 60 frames a second (``raw/README.md:12-15``),
  registered to ``lowres_wide``, the same camera at 256 x 192: Apple back-projects each depth pixel with
  ``lowres_wide``'s intrinsics and colours it from the ``lowres_wide`` pixel of the same index
  (``tenFpsDataLoader.py:256-267, 314-330, 100``).  ``vga_wide`` and ``lowres_wide``
  are one camera at two resolutions: their intrinsics differ by the size ratio 2.5 (fx, fy, cx, cy within 0.002 px on
  every tenth frame) and ``lowres_wide`` is ``vga_wide`` area-reduced edge to edge (phase correlation: no shift above
  0.03 low-resolution pixels).  Depth is therefore brought to the colour image by nearest neighbour on the shared
  image extent (a colour pixel takes the depth pixel its centre falls in), as Apple resizes depth by nearest neighbour
  only (``depth_upsampling/dataset.py:96``).
- Intrinsics (``.pincam``: width, height, fx, fy, cx, cy, ``DATA.md:84-86``) change from frame to frame with the lens's
  focus and are read for each frame.  They scale purely with the image size although the two images share their
  edges, so they put the origin at the image's top-left corner (a pixel's centre at +0.5); the camera matrix here, in
  the product's convention (a pixel's centre at its index), is theirs with cx and cy half a pixel less.
- Confidence is uint8, 0 low to 2 high (``DATA.md:83``, ARKit's confidence levels); Apple's code does not use it.
  Measured against ARKit's own mesh of the scan (``<id>_3dod_mesh.ply``, three scans, a frame every 2 s), level 0
  lies a median 17 to 37 cm off the surface, level 1 20 to 24 mm with a fifth beyond 5 cm, level 2 10 to 13 mm (the
  mesh's vertex spacing, 7 to 10 mm) with 3 to 5 % beyond 5 cm: only level 2 (:data:`CONFIDENT`) is kept.
- Colour and depth pair by the times in their file names: a colour frame takes the depth frame nearest in time when
  it lies within half the depth stream's measured frame period (a frame captured with it, not the one before or
  after); 1969 of 1970 colour frames of 41254382 have one taken at the same time.
- ``lowres_wide.traj`` holds per line the time, an axis-angle rotation (radians) and a translation (metres)
  (``DATA.md:88-91``) of the world-to-camera transform: Apple names them ``r_w_to_p`` and ``t_w_to_p``, turns the
  axis-angle into a matrix with Rodrigues' formula and inverts the transform into the camera-to-world pose
  (``tenFpsDataLoader.py:31-42``, ``rotation.py:135-141``), which maps points back-projected through the camera
  matrix (x right, y down, z along the view: the optical frame) into the world (``tenFpsDataLoader.py:59-98``).  The
  world's z axis points up: Apple takes heading from the x and y of the view direction and treats z as height
  (``rotation.py:45-65``), every box's third axis is vertical (measured on seven scans), and the floor's normal lies
  0.6 and 0.2 degrees from +z in the two scans measured (the boxes of the toilet, bath, base cabinet and stools end
  within 1.3 cm of that floor).  The map here is Apple's world unchanged, the pose that of the optical frame in it.
- Poses come at 10 a second, at depth frames that need not be colour frames (in 41254382 the median pose is 16 ms
  from the nearest colour frame), so a frame's pose is interpolated between the poses before and after it (spherical for
  the rotation, linear for the camera's centre) when they are at most two pose periods apart, i.e. one pose missing
  at most.  Leaving each pose out and interpolating it from its neighbours 0.2 s apart misses it by a median of 2 to
  12 mm and 0.3 to 1.2 degrees over seven scans, an upper bound for the shorter gaps used here; the nearest pose
  instead could be 50 ms away.  A frame without depth or without a pose is left out.
- The iPad was held in any of four ways, so most recordings lie on their side.  Each scan is turned upright by
  gravity: the poses give the world's up in the optical frame, and the scan takes the clockwise quarter turns that
  make their mean point most nearly up the image (:meth:`_Trajectory.turns`).  Apple turns its images by the
  ``sky_direction`` of the download's ``metadata.csv`` (Up as recorded, Left a quarter turn clockwise, Right one
  counter-clockwise, Down a half turn: ``depth_upsampling/dataset.py:78-97``); on the ten Validation scans used here
  gravity gives the same turn for nine, and for 47331316, listed Down, every pose has up pointing up the recorded
  image (a median 0.73 of the up vector along -y), so Apple's half turn would show it upside down.  A frame is
  turned with its depth, its camera matrix (a clockwise quarter turn of an image ``h`` pixels high sends pixel
  ``(u, v)`` to ``(h - 1 - v, u)``: fx and fy swap, ``cx' = h - 1 - cy``, ``cy' = cx``) and its pose (the optical
  frame turned about its viewing axis: the new x is the old -y, the new y the old x); points in the map are
  unchanged.
- A box is ``segments.obbAligned`` of an annotated object (``tenFpsDataLoader.py:156-161``): its corners are
  ``normalizedAxes`` (3 x 3, row-major) transposed times the half lengths ``axesLengths`` plus ``centroid``
  (``box_utils.py:38-59``), so the rows of ``normalizedAxes`` are the box's axes in the world and ``axesLengths`` the
  full lengths along them (halved at ``box_utils.py:47``).  A scan the annotators skipped (``"skipped"``) has none
  (``threedod/benchmark_scripts/data_prepare_offline.py:79-80``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from rgbd import RGBDFrame, depth_metres

CONFIDENT = 2                                   # the lowest confidence level whose depth is kept (ARKit's "high")
QUARTER = Rotation.from_matrix([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])   # turned optical frame in the old


@dataclass
class Box:
    """An annotated object: its ``label`` as Apple writes it (lower case, words split by spaces), ``centre`` in the map,
    ``size`` (the full lengths along its own three axes) and ``rotation`` (3 x 3, its axes in the map as columns)."""

    label: str
    centre: np.ndarray
    size: np.ndarray
    rotation: np.ndarray

    def corners(self) -> np.ndarray:
        """The eight corners in the map (8 x 3); bits 2, 1 and 0 of a corner's index set mean the negative end of the
        box's first, second and third axis, so two corners share an edge when their indices differ in one bit."""
        signs = np.array([[1 - 2 * (i >> 2 & 1), 1 - 2 * (i >> 1 & 1), 1 - 2 * (i & 1)] for i in range(8)], dtype=float)
        return self.centre + (signs * self.size / 2) @ self.rotation.T


def frames(scan_dir: Path, every_s: float = 0.0) -> Iterator[RGBDFrame]:
    """The scan's colour frames with their depth and pose (conventions: module docstring), one every ``every_s``
    seconds at most (0: every frame), read one at a time and turned upright; ``stamp`` counts from the first colour
    frame and ``index`` is the colour frame's number in the recording."""
    scan_dir = Path(scan_dir)
    video = scan_dir.name
    colour = _stamps(scan_dir / "vga_wide", video)
    depth = _stamps(scan_dir / "lowres_depth", video)
    depth_times = np.array([t for t, _ in depth])
    tolerance = float(np.median(np.diff(depth_times))) / 2
    trajectory = _Trajectory(scan_dir / "lowres_wide.traj", tolerance)
    turns = trajectory.turns()
    start = colour[0][0]
    due = -np.inf
    for index, (time, name) in enumerate(colour):
        k = int(np.argmin(np.abs(depth_times - time)))
        if abs(depth_times[k] - time) > tolerance:
            continue
        pose = trajectory.at(time)
        if pose is None or time - start < due:
            continue
        due = time - start + every_s
        width, height, fx, fy, cx, cy = _pincam(scan_dir / "vga_wide_intrinsics" / f"{video}_{name}.pincam")
        bgr = cv2.imread(str(scan_dir / "vga_wide" / f"{video}_{name}.png"))
        raw = cv2.imread(str(scan_dir / "lowres_depth" / f"{video}_{depth[k][1]}.png"), cv2.IMREAD_UNCHANGED)
        confidence = cv2.imread(str(scan_dir / "confidence" / f"{video}_{depth[k][1]}.png"), cv2.IMREAD_UNCHANGED)
        if bgr is None or raw is None or confidence is None:
            raise FileNotFoundError(f"{video}: colour {name} or depth {depth[k][1]}")
        if bgr.shape[:2] != (int(height), int(width)) or width * raw.shape[0] != height * raw.shape[1]:
            raise ValueError(f"{video} {name}: colour {bgr.shape[:2]}, pincam {width:g}x{height:g}, depth {raw.shape}")
        raw = np.where(confidence >= CONFIDENT, raw, 0)
        rows = ((np.arange(bgr.shape[0]) + 0.5) * raw.shape[0] / bgr.shape[0]).astype(int)
        cols = ((np.arange(bgr.shape[1]) + 0.5) * raw.shape[1] / bgr.shape[1]).astype(int)
        camera = (fx, 0.0, cx - 0.5, 0.0, fy, cy - 0.5, 0.0, 0.0, 1.0)
        yield RGBDFrame(time - start, index, *_upright(bgr, depth_metres(raw[np.ix_(rows, cols)]), camera, pose, turns))


def boxes(scan_dir: Path) -> List[Box]:
    """The scan's annotated objects in the map of :func:`frames`, all of them, whatever Apple's benchmark keeps."""
    scan_dir = Path(scan_dir)
    path = scan_dir / f"{scan_dir.name}_3dod_annotation.json"
    annotation = json.loads(path.read_text())
    if annotation["skipped"]:
        raise ValueError(f"{path.name}: the annotators skipped this scan, it has no ground truth")
    out = []
    for item in annotation["data"]:
        box = item["segments"]["obbAligned"]
        out.append(Box(item["label"].lower().replace("_", " "), np.asarray(box["centroid"], dtype=float),
                       np.asarray(box["axesLengths"], dtype=float),
                       np.asarray(box["normalizedAxes"], dtype=float).reshape(3, 3).T))
    return out


def _upright(bgr: np.ndarray, depth: np.ndarray, camera: Tuple[float, ...], pose: Tuple[float, ...], turns: int):
    """``(bgr, depth, camera matrix, pose)`` turned ``turns`` quarter turns clockwise (module docstring)."""
    fx, cx, fy, cy = camera[0], camera[2], camera[4], camera[5]
    rotation = Rotation.from_quat(pose[3:])
    for _ in range(turns):
        height = bgr.shape[0]
        bgr, depth = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(depth, cv2.ROTATE_90_CLOCKWISE)
        fx, fy, cx, cy = fy, fx, height - 1 - cy, cx
        rotation = rotation * QUARTER
    return (bgr, depth, (fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0),
            tuple(pose[:3]) + tuple(float(v) for v in rotation.as_quat()))


class _Trajectory:
    """The camera's poses of a ``.traj`` file as poses of the optical frame in the map, read at any time between
    them."""

    def __init__(self, path: Path, tolerance: float):
        rows = np.loadtxt(path, ndmin=2)
        self.times = rows[:, 0]
        self.rotations = Rotation.from_rotvec(rows[:, 1:4]).inv()       # camera to world
        self.centres = -self.rotations.apply(rows[:, 4:7])
        self.tolerance = tolerance                                       # how far past the first or last pose
        self.max_gap = 2 * float(np.median(np.diff(self.times)))

    def turns(self) -> int:
        """The clockwise quarter turns that bring the scan's images upright: the world's up in the optical frame,
        averaged over the poses, points most nearly along -y of the turned image (a turn sends x to -y, y to x)."""
        x, y, _ = self.rotations.inv().apply([0.0, 0.0, 1.0]).mean(axis=0)
        return int(np.argmin([y, x, -y, -x]))

    def at(self, time: float) -> Optional[Tuple[float, ...]]:
        """The pose (x y z qx qy qz qw) at ``time``, or None when no pose was measured near enough to it."""
        if not self.times[0] - self.tolerance <= time <= self.times[-1] + self.tolerance:
            return None
        time = float(np.clip(time, self.times[0], self.times[-1]))
        k = min(max(int(np.searchsorted(self.times, time)), 1), len(self.times) - 1)
        before, after = self.times[k - 1], self.times[k]
        if after - before > self.max_gap:
            return None
        w = (time - before) / (after - before)
        rotation = Slerp([before, after], self.rotations[k - 1:k + 1])([time])[0]
        centre = (1 - w) * self.centres[k - 1] + w * self.centres[k]
        return tuple(float(v) for v in centre) + tuple(float(v) for v in rotation.as_quat())


def _stamps(folder: Path, video: str) -> List[Tuple[float, str]]:
    """A folder's images ``<video id>_<seconds>.png`` as (seconds, the name's time text), in time order."""
    prefix, suffix = f"{video}_", ".png"
    return sorted((float(p.name[len(prefix):-len(suffix)]), p.name[len(prefix):-len(suffix)])
                  for p in folder.iterdir() if p.name.startswith(prefix) and p.name.endswith(suffix))


def _pincam(path: Path) -> Tuple[float, ...]:
    """A ``.pincam`` file: width, height, fx, fy, cx, cy."""
    return tuple(float(v) for v in path.read_text().split())
