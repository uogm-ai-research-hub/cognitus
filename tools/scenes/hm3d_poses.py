"""Camera poses of OpenEQA's HM3D episodes recovered from their released RGB frames, and the depth rendered at them,
so that the perception harness of ``papers/04-measurement-grounded-abstention`` runs on these episodes as it runs on
ScanNet's.

    python tools/scenes/hm3d_poses.py run <frames root>/hm3d-v0 <hm3d val root> <out dir> [--shard 0/4]
    python tools/scenes/hm3d_poses.py summary <out dir>
    python tools/scenes/hm3d_poses.py verify <out dir> <frames root>/hm3d-v0

``run`` and ``verify`` need habitat-sim 0.2.5 (the version OpenEQA's README names), headless, on a GPU; ``summary``
only numpy.

**How OpenEQA rendered the frames** (github.com/facebookresearch/open-eqa at cfa3fce, ``data/hm3d/config.py`` and
``data/hm3d/extract-frames.py``, read 2026-11-16).  One simulator per episode, built from ``scene_id`` alone (no scene
dataset config, so habitat-sim's ``default`` dataset and its ``no_lights`` setup: textures are drawn unlit); an agent
of height 1.5 m and radius 0.1 m carrying a colour camera of 1920 x 1080 pixels and 90 degrees of horizontal field of
view, mounted at ``[0, sensor_position, 0]`` with no rotation, where ``sensor_position`` is the camera's height above
the agent in the episode's first stored state (1.0 m by default).  Each frame sets the agent's stored state with
``set_state``'s defaults, which put every sensor back at its mounting: the camera's pose is the agent's position raised
by ``sensor_position`` along the agent's up axis, turned by the agent's rotation.  The colour frame is the sensor's
RGBA image without alpha, written as PNG, ``<index:05d>-rgb.png``.  The stored states
(``open-eqa-hm3d-states-v0.tgz``) can no longer be downloaded, so the poses are recovered here from the frames and the
scene's mesh, ``<scene>.basis.glb`` of HM3D v0.2's validation split (the format of habitat-sim's ``hm3d_val_v0.2``
download, which OpenEQA's README asks for).

**Recovery.**  The renderer is deterministic, so the scene drawn at a frame's true pose reproduces the frame (up to
what differs between OpenEQA's rendering and this one, measured per frame).  A pose is the camera's position and its
yaw, pitch and roll (:func:`camera_rotation`).  Per frame, in order, until a pose is accepted:

* ``track``: from the previous frame's pose (accepted or not), its yaw replaced by the best yaw of a panorama drawn
  there;
* ``local``: every navigation-mesh position within :data:`LOCAL_RADIUS` of the last accepted one, at the episode's
  camera height;
* ``global``: the whole navigation mesh (:data:`GRID_M` grid) at the episode's camera height, or OpenEQA's default
  :data:`SENSOR_HEIGHT` before one is measured; then, the first time this fails before a height is measured, every
  height of :data:`HEIGHTS`.

``local`` and ``global`` score every candidate position for every yaw at once: the frame is unrolled onto a cylinder
about the vertical (:func:`cylinder_coords`) and slid along a panorama drawn at the position by four cameras 90
degrees apart (:func:`yaw_errors`); the :data:`KEEP` best are refined at the coarsest level and the
:data:`REFINE_ALL` best of those (colour residual, :func:`residuals`) to the end.  Refinement is direct image
alignment, coarse to fine over the image pyramid (:data:`LEVELS`): Gauss-Newton on the grey residual, with the
Jacobian from the drawn image's gradient and the depth drawn with it (:func:`twist_step`, :func:`align`).  Both
images are blurred at the two coarse levels (:data:`BLURRED`), which widens the basin of convergence; full
resolution uses every second row and column (:data:`SUBSET`).

**Acceptance** (:class:`Check`), at full resolution: the scene drawn at the pose must match the frame far better
than the scene drawn at any pose moved by :data:`PERTURB_M` along a world axis or turned by :data:`PERTURB_DEG` in
yaw, pitch or roll: its mean absolute colour difference on :data:`SUBSET` at most :data:`ACCEPT_RATIO` of the
smallest of the twelve perturbed ones (:func:`match_ratio`).  At a wrong local minimum the perturbed poses match
about as badly as the pose itself (a ratio near 1); at the pose that drew the frame the difference grows with the
offset and the ratio is near 0, or, where the frame differs from this rendering by a share that no pose removes,
that share's part of the perturbed difference.  The perturbations are large enough that this part stays far below
1 and small enough that a wrong minimum a few centimetres or degrees away still has a ratio near 1.  The README
beside the results states the numbers behind the scale and the threshold, and every convention of the output.

**Verification**, independent of the search: the written records are drawn again the way OpenEQA drew a frame, from
the agent's state with the camera mounted above it, and compared with the released frames and the written depth
(:func:`verify`); and OpenEQA's agent moves by one action per frame, so the step between two consecutive accepted
poses must be one action (:func:`one_action`, in the summary).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial.transform import Rotation

WIDTH, HEIGHT, HFOV_DEG = 1920, 1080, 90.0       # OpenEQA's camera (config.py, extract-frames.py)
AGENT_HEIGHT, AGENT_RADIUS = 1.5, 0.1            # OpenEQA's agent (config.py); they do not change the image
SENSOR_HEIGHT = 1.0                              # OpenEQA's default camera height above the agent (config.py)
LEVELS = (("l0", 8), ("l1", 4), ("l2", 2), ("full", 1))  # pyramid levels: name, downsampling of the frame
BLURRED = {"l0": 1.0, "l1": 1.0}                 # Gaussian sigma (pixels of the level) on both images
ALIGN_ITERATIONS = 30                            # Gauss-Newton steps per level at most (converged: it stops earlier)
LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)  # grey of the alignment (ITU-R BT.601)
HUBER = 10.0                                     # grey levels: beyond it a residual weighs HUBER / |r|
SUBSET = (slice(0, None, 2), slice(0, None, 2))  # full-resolution pixels used by the search and the perturbations
YAW_STEP_DEG = 0.5                               # angular sampling of the cylinder (columns and rows)
CYLINDER_T = 0.39                                # cylinder half-height (tan of elevation at the axis): inside the frame
RING = 240                                       # panorama cameras: square, 90 degrees, focal = the l0 frame's
HEIGHTS = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75)      # camera heights above the floor tried when the default fails
GRID_M, FLOOR_BIN_M, SAMPLES = 0.25, 0.5, 40000  # global candidates: navigation-mesh points thinned to a grid
LOCAL_RADIUS, LOCAL_GRID_M = 1.5, 0.1            # local candidates around the previous accepted position
KEEP, REFINE_ALL = 12, 3                         # candidates refined at l0, and of those refined to full resolution
PERTURB_M, PERTURB_DEG = 0.05, 1.0               # the acceptance's perturbations
ACCEPT_RATIO = 0.5                               # the acceptance's threshold (derivation in the README)
OFF_LEVELS = 16                                  # a pixel is "off" when a channel differs by more than this
STEP_TOL_M, STEP_TOL_DEG = 0.01, 0.1             # a step between frames matches an action within these
DEPTH_SCALE = 1000.0                             # depth PNG units per metre (16-bit millimetres, 0 = no depth)


# --------------------------------------------------------------------------------------------- pure functions


def focal(width: int, hfov_deg: float = HFOV_DEG) -> float:
    """Focal length in pixels of a pinhole camera ``width`` pixels wide (square pixels, as habitat-sim draws)."""
    return width / 2.0 / math.tan(math.radians(hfov_deg) / 2.0)


def intrinsics(width: int = WIDTH, height: int = HEIGHT, hfov_deg: float = HFOV_DEG) -> np.ndarray:
    """The 3 x 3 camera matrix for pixel indices whose centres are integers: pixel (0, 0) covers [-0.5, 0.5]^2, so
    the principal point, the image's centre, sits at ((width - 1) / 2, (height - 1) / 2)."""
    f = focal(width, hfov_deg)
    return np.array([[f, 0.0, (width - 1) / 2.0], [0.0, f, (height - 1) / 2.0], [0.0, 0.0, 1.0]])


def camera_rotation(yaw_deg: float, pitch_deg: float = 0.0, roll_deg: float = 0.0) -> np.ndarray:
    """Rotation of habitat's camera frame (x right, y up, looking along -z) into the world (y up): a turn by ``yaw``
    about the world's vertical (positive to the left, from -z towards -x), then ``pitch`` about the camera's x
    (positive up), then ``roll`` about its z."""
    return Rotation.from_euler("YXZ", [yaw_deg, pitch_deg, roll_deg], degrees=True).as_matrix()


def quaternion_wxyz(rotation: np.ndarray) -> List[float]:
    x, y, z, w = Rotation.from_matrix(rotation).as_quat()
    return [float(w), float(x), float(y), float(z)]


def optical_to_world(position: Sequence[float], rotation: np.ndarray) -> np.ndarray:
    """4 x 4 camera-to-world transform of the optical frame (x right, y down, z forward) of a habitat camera at
    ``position`` turned by ``rotation`` (:func:`camera_rotation`)."""
    m = np.eye(4)
    m[:3, :3] = rotation @ np.diag([1.0, -1.0, -1.0])
    m[:3, 3] = position
    return m


def area_downsample(image: np.ndarray, k: int) -> np.ndarray:
    """``image`` (H x W x C) averaged over k x k blocks, as float32; H and W must be multiples of ``k``."""
    h, w = image.shape[:2]
    if h % k or w % k:
        raise ValueError(f"{w} x {h} is not a multiple of {k}")
    x = image.astype(np.float32)
    if k == 1:
        return x
    return x.reshape(h // k, k, w // k, k, -1).mean(axis=(1, 3))


def cylinder_coords(width: int, height: int, hfov_deg: float = HFOV_DEG, step_deg: float = YAW_STEP_DEG,
                    t_max: float = CYLINDER_T) -> Tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates (row, column; integer centres) at which a pinhole image of ``hfov_deg`` is sampled to unroll
    it onto a cylinder about the camera's vertical axis.  Columns are azimuths ``-hfov / 2 + (j + 0.5) step``,
    increasing to the left (the yaw's sense); rows are heights on the unit cylinder (tan of the elevation over the
    horizontal distance) from ``+t_max`` (up) to ``-t_max``, spaced like the columns at the axis."""
    columns = int(round(hfov_deg / step_deg))
    rows = 2 * int(round(t_max / math.radians(step_deg))) + 1
    alpha = np.radians(-hfov_deg / 2.0 + (np.arange(columns) + 0.5) * step_deg)
    t = np.linspace(t_max, -t_max, rows)
    x = -np.tan(alpha)[None, :]                                  # camera x (right) of the ray at unit depth
    up = t[:, None] * np.sqrt(1.0 + x ** 2)                      # camera y (up) at unit depth
    f = focal(width, hfov_deg)
    u = (width - 1) / 2.0 + f * x
    v = (height - 1) / 2.0 - f * up
    if v.min() < -0.5 or v.max() > height - 0.5:
        raise ValueError(f"cylinder of half-height {t_max} leaves a {width} x {height} image")
    return np.broadcast_to(v, (rows, columns)).copy(), np.broadcast_to(u, (rows, columns)).copy()


def to_cylinder(image: np.ndarray, coords: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """``image`` (H x W x C) sampled bilinearly at ``coords`` (:func:`cylinder_coords`): rows x columns x C."""
    v, u = coords
    return np.stack([map_coordinates(image[..., c], [v, u], order=1, mode="nearest")
                     for c in range(image.shape[2])], axis=-1).astype(np.float32)


def yaw_errors(query: np.ndarray, panorama: np.ndarray) -> np.ndarray:
    """Mean squared difference between the cylinder of a frame (rows x n x C) and a panorama (rows x N x C) whose
    column 0 lies at the azimuth of the frame's column 0 when the frame's yaw is 0, for every yaw ``s`` (in columns,
    ``s`` = 0 ... N - 1): the frame's column j meets the panorama's column (j + s) mod N."""
    n, total = query.shape[1], panorama.shape[1]
    padded = np.zeros(panorama.shape, dtype=np.float64)
    padded[:, :n] = query
    window = np.zeros(total)
    window[:n] = 1.0
    fq, fp, fp2 = np.fft.rfft(padded, axis=1), np.fft.rfft(panorama, axis=1), np.fft.rfft(panorama ** 2, axis=1)
    cross = np.fft.irfft((np.conj(fq) * fp).sum(axis=(0, 2)), n=total)
    energy = np.fft.irfft((np.conj(np.fft.rfft(window))[None, :, None] * fp2).sum(axis=(0, 2)), n=total)
    return (float((query.astype(np.float64) ** 2).sum()) - 2.0 * cross + energy) / query.size


def thin(points: np.ndarray, cell: float, floor_bin: float) -> np.ndarray:
    """One point per ``cell`` x ``cell`` square of the floor plan and ``floor_bin`` of height (the first one met),
    in a fixed order."""
    keys = np.floor(np.c_[points[:, 0] / cell, points[:, 1] / floor_bin, points[:, 2] / cell]).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(first)]


def mean_square(r: np.ndarray) -> float:
    return float(np.einsum("i,i->", r, r, dtype=np.float64)) / r.size


def pose_from_matrix(m: np.ndarray) -> np.ndarray:
    """x y z yaw pitch roll (metres, degrees) of an optical camera-to-world, the inverse of :func:`optical_to_world`
    with :func:`camera_rotation`."""
    angles = Rotation.from_matrix(m[:3, :3] @ np.diag([1.0, -1.0, -1.0])).as_euler("YXZ", degrees=True)
    return np.r_[m[:3, 3], angles]


def move(pose: Sequence[float], twist: Sequence[float]) -> np.ndarray:
    """``pose`` after the camera moves by ``twist`` (vx vy vz in metres, wx wy wz in radians, in its optical frame;
    to first order, as the alignment linearises it)."""
    step = np.eye(4)
    step[:3, :3] = Rotation.from_rotvec(np.asarray(twist[3:], dtype=float)).as_matrix()
    step[:3, 3] = twist[:3]
    return pose_from_matrix(optical_to_world(pose[:3], camera_rotation(*pose[3:6])) @ step)


def interaction(xn: np.ndarray, yn: np.ndarray, inverse_depth: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Motion of normalised image coordinates (x right, y down) of a static point at the given inverse depth per unit
    of the camera's twist (vx vy vz wx wy wz in its optical frame): the point interaction matrix of image-based
    visual servoing (Chaumette and Hutchinson, IEEE Robotics & Automation Magazine 13(4), 2006, eq. 11), N x 6 per
    coordinate."""
    zero = np.zeros_like(xn)
    du = np.stack([-inverse_depth, zero, xn * inverse_depth, xn * yn, -(1.0 + xn * xn), yn], axis=1)
    dv = np.stack([zero, -inverse_depth, yn * inverse_depth, 1.0 + yn * yn, -xn * yn, -xn], axis=1)
    return du, dv


def twist_step(grey: np.ndarray, depth: np.ndarray, target: np.ndarray, camera: np.ndarray,
               pixels: Tuple[slice, slice], huber: float = HUBER) -> Tuple[np.ndarray, float]:
    """One Gauss-Newton step of direct image alignment (forward compositional): ``grey`` (H x W) and its planar
    ``depth`` drawn at the current pose, ``target`` the frame's grey on ``pixels`` (rows, columns), ``camera`` the
    3 x 3 matrix.  Moving the camera by a twist d shifts the drawn image to I(x - f L d) (brightness constancy,
    :func:`interaction`), so the residual changes by -grad I . f L d; the step minimises the Huber-weighted squares
    over the pixels with depth.  Returns the twist and the mean squared residual before it."""
    gy, gx = np.gradient(grey)
    rows = np.arange(grey.shape[0])[pixels[0]]
    cols = np.arange(grey.shape[1])[pixels[1]]
    v, u = np.meshgrid(rows.astype(np.float32), cols.astype(np.float32), indexing="ij")
    z = depth[pixels].ravel()
    ok = np.isfinite(z) & (z > 0)
    r = (grey[pixels] - target).ravel()[ok]
    f, cx, cy = camera[0, 0], camera[0, 2], camera[1, 2]
    du, dv = interaction(((u.ravel() - cx) / f)[ok], ((v.ravel() - cy) / f)[ok], 1.0 / z[ok])
    b = -(gx[pixels].ravel()[ok] * f)[:, None] * du - (gy[pixels].ravel()[ok] * f)[:, None] * dv
    w = np.minimum(1.0, huber / np.maximum(np.abs(r), 1e-12))
    bw = b * w[:, None]
    a = (bw.T @ b).astype(np.float64)
    g = (bw.T @ r).astype(np.float64)
    a += np.eye(6) * max(float(np.trace(a)), 1.0) * 1e-12
    return -np.linalg.solve(a, g), mean_square(r)


def perturbations(pose: Sequence[float], metres: float = PERTURB_M, degrees: float = PERTURB_DEG) -> List[np.ndarray]:
    """The twelve poses moved by ``metres`` along each world axis and turned by ``degrees`` in yaw, pitch and roll,
    either way (pose: x y z yaw pitch roll)."""
    out = []
    for i in range(6):
        for sign in (1.0, -1.0):
            p = np.asarray(pose, dtype=float).copy()
            p[i] += sign * (metres if i < 3 else degrees)
            out.append(p)
    return out


def match_ratio(error_subset: float, perturbed: Sequence[float]) -> float:
    """A pose's colour difference over the smallest of its perturbed poses' (infinite when that is 0: the image
    does not fix the pose)."""
    low = min(perturbed)
    return error_subset / low if low > 0 else float("inf")


def accepted(error_subset: float, perturbed: Sequence[float]) -> bool:
    """The acceptance rule of the module docstring."""
    return match_ratio(error_subset, perturbed) <= ACCEPT_RATIO


def depth_png(depth_m: np.ndarray) -> np.ndarray:
    """Depth in metres as 16-bit units of 1 / :data:`DEPTH_SCALE` metre, 0 where there is none (0, not finite, or
    beyond the 16-bit range)."""
    d = np.asarray(depth_m, dtype=np.float64) * DEPTH_SCALE
    ok = np.isfinite(d) & (d > 0) & (d <= 65535)
    out = np.zeros(d.shape, dtype=np.uint16)
    out[ok] = np.round(d[ok]).astype(np.uint16)
    return out


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                return h.hexdigest()
            h.update(block)


def pose_record(index: int, pose: Sequence[float], sensor_height: float) -> Dict:
    """The output's pose fields of a frame (README): the camera's position and rotation in habitat's world, its
    optical camera-to-world, and the agent's state under OpenEQA's mounting (``sensor_height`` along the agent's up
    axis, no rotation)."""
    rotation = camera_rotation(*pose[3:6])
    position = np.asarray(pose[:3], dtype=float)
    agent = position - rotation @ np.array([0.0, sensor_height, 0.0])
    return {"index": index, "rgb": f"{index:05d}-rgb.png", "depth": f"{index:05d}-depth.png",
            "camera_position": [round(float(v), 6) for v in position],
            "camera_rotation_wxyz": [round(v, 8) for v in quaternion_wxyz(rotation)],
            "yaw_pitch_roll_deg": [round(float(v), 5) for v in pose[3:6]],
            "camera_to_world": [[round(float(v), 8) for v in row] for row in optical_to_world(position, rotation)],
            "agent_position": [round(float(v), 6) for v in agent],
            "agent_rotation_wxyz": [round(v, 8) for v in quaternion_wxyz(rotation)]}


# ------------------------------------------------------------------------------------------------- the renderer


def simulator(glb: Path, cameras: Sequence[Tuple[str, str, Tuple[int, int], float]], mount: float = 0.0, gpu: int = 0):
    """habitat-sim on ``glb`` configured as OpenEQA configures it (``config.py``: ``scene_id`` alone, seed 42, an
    agent of :data:`AGENT_HEIGHT` and :data:`AGENT_RADIUS`), carrying ``cameras`` (uuid, "colour" or "depth",
    (width, height), yaw in radians), each of :data:`HFOV_DEG`, mounted at ``[0, mount, 0]``."""
    os.environ.setdefault("MAGNUM_LOG", "quiet")
    os.environ.setdefault("HABITAT_SIM_LOG", "quiet")
    import habitat_sim
    from habitat_sim.agent import AgentConfiguration

    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = str(glb)
    sim_cfg.random_seed = 42
    sim_cfg.gpu_device_id = gpu
    agent = AgentConfiguration()
    agent.height, agent.radius = AGENT_HEIGHT, AGENT_RADIUS
    kinds = {"colour": habitat_sim.SensorType.COLOR, "depth": habitat_sim.SensorType.DEPTH}
    agent.sensor_specifications = []
    for uuid, kind, (width, height), yaw in cameras:
        spec = habitat_sim.CameraSensorSpec()
        spec.uuid, spec.sensor_type, spec.hfov = uuid, kinds[kind], HFOV_DEG
        spec.resolution = [height, width]
        spec.position = [0.0, mount, 0.0]
        spec.orientation = [0.0, yaw, 0.0]
        agent.sensor_specifications.append(spec)
    return habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent]))


def draw(sim, uuid: str) -> np.ndarray:
    """A sensor's image at the agent's current state: a view of habitat's buffer (RGB of RGBA, or depth), valid until
    the sensor draws again."""
    sensor = sim._sensors[uuid]
    sensor.draw_observation()
    obs = sensor.get_observation()
    return obs[..., :3] if obs.ndim == 3 else obs


class Scene:
    """One HM3D scene in habitat-sim (:func:`simulator`) with the cameras of the search: one per pyramid level, four
    panorama cameras 90 degrees apart, and a depth camera per pyramid level.  Every camera sits at the agent's origin
    without rotation (the panorama's turned about the vertical), so the agent's state is the camera's pose.  The
    depth cameras give the planar depth (along the optical axis) in metres, 0 where nothing is drawn."""

    def __init__(self, glb: Path, gpu: int = 0):
        import quaternion
        from habitat_sim.agent import AgentState

        self._state, self._quaternion = AgentState, quaternion.quaternion
        cameras = [(name, "colour", (WIDTH // k, HEIGHT // k), 0.0) for name, k in LEVELS]
        cameras += [(f"ring{i}", "colour", (RING, RING), i * math.pi / 2) for i in range(4)]
        cameras += [(f"depth_{name}", "depth", (WIDTH // k, HEIGHT // k), 0.0) for name, k in LEVELS]
        self.sim = simulator(glb, cameras, gpu=gpu)
        self.agent = self.sim.get_agent(0)
        self.pathfinder = self.sim.pathfinder
        if not self.pathfinder.is_loaded:
            raise RuntimeError(f"{glb}: no navigation mesh")
        self.ring_coords = cylinder_coords(RING, RING)
        self.renders = 0

    def close(self) -> None:
        self.sim.close()

    def place(self, pose: Sequence[float]) -> None:
        """Put the cameras at ``pose`` (x y z yaw pitch roll; metres, degrees)."""
        state = self._state()
        state.position = np.asarray(pose[:3], dtype=np.float32)
        state.rotation = self._quaternion(*quaternion_wxyz(camera_rotation(*pose[3:6])))
        self.agent.set_state(state)

    def draw(self, uuid: str) -> np.ndarray:
        self.renders += 1
        return draw(self.sim, uuid)

    def colour(self, pose: Sequence[float], level: str) -> np.ndarray:
        self.place(pose)
        return self.draw(level)

    def depth(self, pose: Sequence[float]) -> np.ndarray:
        self.place(pose)
        return self.draw("depth_full")

    def panorama(self, position: Sequence[float]) -> np.ndarray:
        """The cylinder about ``position`` (:func:`yaw_errors`' panorama): the four cameras' images unrolled with the
        frame's angular sampling, side by side in increasing azimuth."""
        self.place(list(position[:3]) + [0.0, 0.0, 0.0])
        faces = []
        for i in range(4):
            img = self.draw(f"ring{i}").astype(np.float32)
            faces.append(to_cylinder(gaussian_filter(img, (BLURRED["l0"], BLURRED["l0"], 0)), self.ring_coords))
        return np.concatenate(faces, axis=1)

    def floor_below(self, position: Sequence[float], height: float = SENSOR_HEIGHT) -> Optional[np.ndarray]:
        """The navigation-mesh point nearest to the point ``height`` below ``position``."""
        p = np.asarray(position[:3], dtype=np.float32) - np.array([0.0, height, 0.0], dtype=np.float32)
        q = np.asarray(self.pathfinder.snap_point(p), dtype=np.float64)
        return q if np.all(np.isfinite(q)) else None

    def navigable_points(self, samples: int = SAMPLES, seed: int = 0) -> np.ndarray:
        self.pathfinder.seed(seed)
        return np.array([self.pathfinder.get_random_navigable_point() for _ in range(samples)], dtype=np.float64)

    def local_positions(self, centre: np.ndarray, floor_y: float) -> np.ndarray:
        """Navigation-mesh points on a :data:`LOCAL_GRID_M` grid within :data:`LOCAL_RADIUS` of ``centre`` (floor
        plan), on the floor at ``floor_y``."""
        r = np.arange(-LOCAL_RADIUS, LOCAL_RADIUS + 1e-9, LOCAL_GRID_M)
        out = []
        for dx in r:
            for dz in r:
                if dx * dx + dz * dz > LOCAL_RADIUS ** 2:
                    continue
                p = np.array([centre[0] + dx, floor_y, centre[2] + dz], dtype=np.float32)
                q = np.asarray(self.pathfinder.snap_point(p), dtype=np.float64)
                if np.all(np.isfinite(q)) and math.hypot(q[0] - p[0], q[2] - p[2]) < LOCAL_GRID_M / 2 \
                        and abs(q[1] - floor_y) < FLOOR_BIN_M:
                    out.append(q)
        return thin(np.array(out), LOCAL_GRID_M / 2, FLOOR_BIN_M) if out else np.zeros((0, 3))


# ----------------------------------------------------------------------------------------------- the search


@dataclass
class Frame:
    """A released frame: its pixels as int16 (whole and on :data:`SUBSET`), its pyramid (float32; full resolution
    on :data:`SUBSET`; blurred at the :data:`BLURRED` levels), the grey of each level and its cylinder."""
    rgb16: np.ndarray
    subset16: np.ndarray
    levels: Dict[str, np.ndarray]
    grey: Dict[str, np.ndarray]
    cylinder: np.ndarray

    @staticmethod
    def load(path: Path, coords_l0) -> "Frame":
        rgb = np.asarray(Image.open(path).convert("RGB"))
        if rgb.shape != (HEIGHT, WIDTH, 3):
            raise ValueError(f"{path}: {rgb.shape}, expected {(HEIGHT, WIDTH, 3)}")
        levels = {}
        for name, k in LEVELS:
            img = area_downsample(rgb[SUBSET] if name == "full" else rgb, k if name != "full" else 1)
            if name in BLURRED:
                img = gaussian_filter(img, (BLURRED[name], BLURRED[name], 0))
            levels[name] = img
        rgb16 = rgb.astype(np.int16)
        grey = {name: levels[name] @ LUMA for name, _ in LEVELS}
        return Frame(rgb16, np.ascontiguousarray(rgb16[SUBSET]), levels, grey, to_cylinder(levels["l0"], coords_l0))


def residuals(scene: Scene, frame: Frame, level: str) -> Callable[[np.ndarray], np.ndarray]:
    """The colour residual (float32 vector) of a pose at ``level`` (on :data:`SUBSET` at full resolution), both
    images blurred at the :data:`BLURRED` levels.  The frame is the scene drawn at its true pose, so blurring keeps
    the true pose at zero residual while it smooths the residual's dependence on the pose."""
    target = frame.levels[level]
    sigma = BLURRED.get(level)

    def residual(pose: np.ndarray) -> np.ndarray:
        img = scene.colour(pose, level)
        img = (img[SUBSET] if level == "full" else img).astype(np.float32)
        if sigma:
            img = gaussian_filter(img, (sigma, sigma, 0))
        return (img - target).ravel()

    return residual


def align(scene: Scene, frame: Frame, pose: Sequence[float], level: str,
          iterations: int = ALIGN_ITERATIONS) -> Tuple[np.ndarray, int]:
    """Direct image alignment at ``level`` (:func:`twist_step`) from ``pose``, the drawn grey blurred as the frame's
    at the :data:`BLURRED` levels: a step that raises the residual is halved from the best pose instead; stops after
    ``iterations`` steps or when the step moves no point by more than a micrometre at 1 m.  Returns the pose with
    the lowest residual drawn and the number of images drawn."""
    k = dict(LEVELS)[level]
    camera = intrinsics(WIDTH // k, HEIGHT // k)
    pixels = SUBSET if level == "full" else (slice(None), slice(None))
    sigma = BLURRED.get(level)
    point, best, best_cost, step, drawn = np.asarray(pose, dtype=float), None, float("inf"), None, 0
    for _ in range(iterations):
        grey = scene.colour(point, level).astype(np.float32) @ LUMA
        if sigma:
            grey = gaussian_filter(grey, sigma)
        delta, cost = twist_step(grey, scene.draw(f"depth_{level}"), frame.grey[level], camera, pixels)
        drawn += 2
        if cost < best_cost:
            best, best_cost, step = point, cost, delta
        else:
            step = step / 2.0
        if np.all(np.abs(step) < 1e-6):
            break
        point = move(best, step)
    return best, drawn


def refine(scene: Scene, frame: Frame, pose: Sequence[float], levels: Sequence[str]) -> Tuple[np.ndarray, int]:
    """The pose aligned at each of ``levels`` in turn (:func:`align`), with the number of images drawn."""
    point, evals = np.asarray(pose, dtype=float), 0
    for level in levels:
        point, n = align(scene, frame, point, level)
        evals += n
    return point, evals


@dataclass
class Check:
    """Full-resolution match of a pose: ``error``, the mean absolute colour difference (0-255) between the frame and
    the scene drawn at the pose over every pixel and channel; ``error_subset``, the same on :data:`SUBSET`;
    ``perturbed``, the same on :data:`SUBSET` at each of the twelve :func:`perturbations`; ``share_off``, the share
    of pixels where some channel differs by more than :data:`OFF_LEVELS`."""
    error: float
    error_subset: float
    perturbed: List[float]
    share_off: float

    @property
    def ratio(self) -> float:
        return match_ratio(self.error_subset, self.perturbed)

    @property
    def accepted(self) -> bool:
        return accepted(self.error_subset, self.perturbed)

    def record(self) -> Dict:
        return {"error": round(self.error, 5), "error_subset": round(self.error_subset, 5),
                "ratio": round(self.ratio, 6), "perturbed_min": round(min(self.perturbed), 5),
                "perturbed": [round(v, 4) for v in self.perturbed], "share_off": round(self.share_off, 6)}


def full_check(scene: Scene, frame: Frame, pose: Sequence[float]) -> Check:
    diff = np.abs(scene.colour(pose, "full").astype(np.int16) - frame.rgb16)
    error, share, error_subset = float(diff.mean()), float((diff.max(axis=2) > OFF_LEVELS).mean()), \
        float(diff[SUBSET].mean())
    perturbed = [float(np.abs(scene.colour(p, "full")[SUBSET].astype(np.int16) - frame.subset16).mean())
                 for p in perturbations(pose)]
    return Check(error, error_subset, perturbed, share)


def coarse(scene: Scene, frame: Frame, positions: np.ndarray, heights: Sequence[float],
           keep: int = KEEP) -> List[np.ndarray]:
    """The ``keep`` best poses (yaw from the cylinder, pitch and roll 0) over floor ``positions`` raised by each of
    ``heights``, at most one per position and height."""
    scored = []
    for h in heights:
        for p in positions:
            camera = p + np.array([0.0, h, 0.0])
            errors = yaw_errors(frame.cylinder, scene.panorama(camera))
            s = int(np.argmin(errors))
            scored.append((float(errors[s]), camera, s * YAW_STEP_DEG))
    scored.sort(key=lambda item: item[0])
    return [np.r_[c, yaw, 0.0, 0.0] for _, c, yaw in scored[:keep]]


def best_of(scene: Scene, frame: Frame, candidates: List[np.ndarray]) -> Tuple[np.ndarray, int]:
    """Every candidate refined at l0, the :data:`REFINE_ALL` best of them through the other levels; the one with the
    lowest full-resolution residual."""
    evals, first = 0, []
    for c in candidates:
        p, n = refine(scene, frame, c, ["l0"])
        first.append((mean_square(residuals(scene, frame, "l0")(p)), p))
        evals += n + 1
    first.sort(key=lambda item: item[0])
    finals = []
    for _, p in first[:REFINE_ALL]:
        q, n = refine(scene, frame, p, [name for name, _ in LEVELS[1:]])
        finals.append((mean_square(residuals(scene, frame, "full")(q)), q))
        evals += n + 1
    finals.sort(key=lambda item: item[0])
    return finals[0][1], evals


def localise(scene: Scene, frame: Frame, previous: Optional[np.ndarray], anchor: Optional[np.ndarray],
             height: Optional[float], floor_y: Optional[float], grid: np.ndarray,
             sweep: bool) -> Tuple[np.ndarray, str, Check, List[Dict]]:
    """The routes of the module docstring in order (``previous``: the previous frame's pose; ``anchor``: the last
    accepted one; ``sweep``: whether the global search may try every height), stopping at the first accepted pose;
    else the checked pose with the lowest error, not accepted."""
    routes: List[Tuple[str, Sequence[float]]] = []
    if previous is not None:
        routes.append(("track", ()))
    if anchor is not None and floor_y is not None and height is not None:
        routes.append(("local", (height,)))
    routes.append(("global", (height if height is not None else SENSOR_HEIGHT,)))
    if height is None and sweep:
        routes.append(("global", tuple(h for h in HEIGHTS if h != SENSOR_HEIGHT)))
    tried, attempts = [], []
    for route, heights in routes:
        if route == "track":
            yaw = int(np.argmin(yaw_errors(frame.cylinder, scene.panorama(previous)))) * YAW_STEP_DEG
            start = np.r_[previous[:3], yaw, previous[4:6]]
            pose, n = refine(scene, frame, start, [name for name, _ in LEVELS])
        else:
            positions = scene.local_positions(anchor, floor_y) if route == "local" else grid
            if len(positions) == 0:
                attempts.append({"route": route, "positions": 0})
                continue
            pose, n = best_of(scene, frame, coarse(scene, frame, positions, heights))
        check = full_check(scene, frame, pose)
        attempts.append({"route": route, "heights": [round(float(h), 4) for h in heights],
                         "error": round(check.error, 5), "ratio": round(check.ratio, 6), "accepted": check.accepted})
        tried.append((pose, route, check))
        if check.accepted:
            return pose, route, check, attempts
    pose, route, check = min(tried, key=lambda item: item[2].error)
    return pose, route, check, attempts


# ------------------------------------------------------------------------------------------------- an episode


def run_episode(episode: str, frames_root: Path, hm3d_root: Path, out_root: Path, limit: Optional[int] = None,
                log=print) -> Dict:
    """Recover the episode's poses, write its depth images (every frame's, a failed frame's at its best unaccepted
    pose), ``poses.jsonl`` and ``episode.json`` (written last: an episode with it is complete)."""
    scene_id = episode.rsplit("-", 1)[1]
    found = sorted(hm3d_root.glob(f"*-{scene_id}/{scene_id}.basis.glb"))
    if len(found) != 1:
        raise FileNotFoundError(f"{episode}: {len(found)} meshes for {scene_id} under {hm3d_root}")
    glb = found[0]
    navmesh = glb.with_name(f"{scene_id}.basis.navmesh")
    folder = frames_root / episode
    paths = sorted(folder.glob("*-rgb.png"))
    if [p.name for p in paths] != [f"{i:05d}-rgb.png" for i in range(len(paths))]:
        raise ValueError(f"{folder}: frames are not numbered 0 ... {len(paths) - 1}")
    paths = paths[:limit] if limit else paths
    out = out_root / episode
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    scene = Scene(glb)
    coords = cylinder_coords(WIDTH // 8, HEIGHT // 8)
    grid = thin(scene.navigable_points(), GRID_M, FLOOR_BIN_M)
    log(f"{episode}: {len(paths)} frames, scene {glb.parent.name}, {len(grid)} global positions, "
        f"navigable area {scene.pathfinder.navigable_area:.1f} m2")
    rows = []
    previous, anchor, height, floor_y, swept = None, None, None, None, False
    for k, path in enumerate(paths):
        t0, renders0 = time.time(), scene.renders
        frame = Frame.load(path, coords)
        pose, route, check, attempts = localise(scene, frame, previous, anchor, height, floor_y, grid, not swept)
        swept = swept or any(len(a.get("heights", ())) > 1 for a in attempts)
        floor = scene.floor_below(pose, height if height is not None else SENSOR_HEIGHT)
        previous = pose
        if check.accepted:
            anchor = pose
            if floor is not None:
                floor_y = float(floor[1])
                height = float(pose[1] - floor[1]) if height is None else height
        Image.fromarray(depth_png(scene.depth(pose))).save(out / f"{k:05d}-depth.png")
        rows.append({"pose": [float(v) for v in pose], "accepted": check.accepted, "route": route,
                     "check": check.record(), "attempts": attempts,
                     "floor_y": None if floor is None else round(float(floor[1]), 6),
                     "floor_offset_m": None if floor is None else round(math.hypot(floor[0] - pose[0],
                                                                                   floor[2] - pose[2]), 6),
                     "renders": scene.renders - renders0, "seconds": round(time.time() - t0, 2)})
        tried = "; ".join(f"{a['route']}{a.get('heights') or ''}: " + (f"error {a['error']:.3f} ratio {a['ratio']:.4f}"
                                                                     if "error" in a else "no positions")
                          for a in attempts)
        log(f"{episode} {k:05d} {route:6s} {'ok ' if check.accepted else 'BAD'} error {check.error:.3f} "
            f"ratio {check.ratio:.4f} perturbed {min(check.perturbed):.3f} off {check.share_off:.4f} "
            f"pose {np.round(pose, 4).tolist()} renders {scene.renders - renders0} {time.time() - t0:.1f}s"
            f"{'' if len(attempts) == 1 and check.accepted else ' | ' + tried}")
    scene.close()
    heights = [r["pose"][1] - r["floor_y"] for r in rows if r["accepted"] and r["floor_y"] is not None]
    sensor_height = float(np.median(heights)) if heights else SENSOR_HEIGHT
    with open(out / "poses.jsonl", "w") as f:
        for k, r in enumerate(rows):
            record = pose_record(k, r["pose"], sensor_height)
            record.update({"accepted": r["accepted"], "floor_y": r["floor_y"], "floor_offset_m": r["floor_offset_m"],
                           "match": dict(r["check"], route=r["route"], attempts=r["attempts"],
                                         renders=r["renders"], seconds=r["seconds"])})
            f.write(json.dumps(record) + "\n")
    summary = {"episode": episode, "scene": glb.parent.name, "glb": str(glb), "glb_sha256": sha256(glb),
               "navmesh_sha256": sha256(navmesh), "frames": len(rows),
               "accepted": sum(r["accepted"] for r in rows),
               "failed": [k for k, r in enumerate(rows) if not r["accepted"]],
               "sensor_height_m": round(sensor_height, 6),
               "camera_height_above_navmesh_m": {"min": round(min(heights), 6), "max": round(max(heights), 6)}
               if heights else None,
               "width": WIDTH, "height": HEIGHT, "hfov_deg": HFOV_DEG, "intrinsics": intrinsics().tolist(),
               "depth_png_units_per_m": DEPTH_SCALE, "renders": scene.renders,
               "seconds": round(time.time() - started, 1)}
    (out / "episode.json").write_text(json.dumps(summary, indent=1) + "\n")
    log(f"{episode}: done, {summary['accepted']} of {len(rows)} accepted, {summary['seconds']} s")
    return summary


def step(a: Dict, b: Dict) -> Tuple[float, float]:
    """Horizontal distance (metres) and yaw change (degrees, -180 to 180) from ``poses.jsonl`` record ``a`` to
    ``b``."""
    pa, pb = a["camera_position"], b["camera_position"]
    return (math.hypot(pb[0] - pa[0], pb[2] - pa[2]),
            (b["yaw_pitch_roll_deg"][0] - a["yaw_pitch_roll_deg"][0] + 180.0) % 360.0 - 180.0)


def steps(records: Sequence[Dict]) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """The :func:`step` between consecutive frames that are both accepted, from ``poses.jsonl`` records in frame
    order, with the index of the later frame of each pair."""
    pairs = [(a, b) for a, b in zip(records, records[1:]) if a["accepted"] and b["accepted"]]
    moves = np.array([step(a, b) for a, b in pairs]).reshape(-1, 2)
    return moves[:, 0], moves[:, 1], [b["index"] for _, b in pairs]


def actions(distance: np.ndarray, turn: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
    """An episode's two action sizes, from its steps (:func:`steps`): the most frequent length, to a centimetre, of
    the steps that move without turning, and the most frequent size, to a tenth of a degree, of the turns made
    without moving (``None`` where the episode has no such step).  OpenEQA's episodes come in more than one action
    set, so each episode's is read from its own steps."""
    still, straight = distance <= STEP_TOL_M, np.abs(turn) <= STEP_TOL_DEG
    moved, turned = distance[straight & ~still], np.abs(turn[still & ~straight])
    return (modes(moved, 2, 1)[0][0] if len(moved) else None, modes(turned, 1, 1)[0][0] if len(turned) else None)


def one_action(distance: np.ndarray, turn: np.ndarray, forward_m: Optional[float],
               turn_deg: Optional[float]) -> np.ndarray:
    """Which steps are one action of the trajectory, within :data:`STEP_TOL_M` and :data:`STEP_TOL_DEG`: a move of
    ``forward_m`` without turning, or a turn of ``turn_deg`` either way without moving (:func:`actions`).  Two poses
    recovered independently from their frames land on an action this closely only when both are right; a step that
    the simulator slid along a wall or lifted onto a stair is not one action and is reported with the rest."""
    still, straight = distance <= STEP_TOL_M, np.abs(turn) <= STEP_TOL_DEG
    forward = straight & (np.abs(distance - forward_m) <= STEP_TOL_M) if forward_m is not None else ~straight
    turned = still & (np.abs(np.abs(turn) - turn_deg) <= STEP_TOL_DEG) if turn_deg is not None else ~still
    return forward | turned


def modes(values: np.ndarray, decimals: int, count: int = 6) -> List[List[float]]:
    """The ``count`` most frequent values after rounding to ``decimals``, with their frequencies."""
    rounded, frequency = np.unique(np.round(values, decimals) + 0.0, return_counts=True)
    return [[float(rounded[i]), int(frequency[i])] for i in np.argsort(-frequency, kind="stable")[:count]]


def failed_chains(episode: str, records: Sequence[Dict], forward_m: Optional[float],
                  turn_deg: Optional[float]) -> List[Dict]:
    """Every frame that failed, from ``poses.jsonl`` records in frame order, with its match and its chain: the run of
    consecutive failed frames it belongs to (``chain``, first and last index), how many accepted frames bound that
    run (``chain_anchors``, 0 to 2) and whether every step from the accepted frame before it to the one after it is
    one action of the episode's (``chain_steps_one_action``; :func:`one_action`).  Context for the unaccepted poses,
    not an acceptance."""
    out, i = [], 0
    while i < len(records):
        if records[i]["accepted"]:
            i += 1
            continue
        j = i
        while j + 1 < len(records) and not records[j + 1]["accepted"]:
            j += 1
        lo, hi = max(i - 1, 0), min(j + 1, len(records) - 1)
        moves = np.array([step(a, b) for a, b in zip(records[lo:hi], records[lo + 1:hi + 1])]).reshape(-1, 2)
        chain = {"chain": [records[i]["index"], records[j]["index"]],
                 "chain_anchors": int(i > 0) + int(j + 1 < len(records)),
                 "chain_steps_one_action": bool(one_action(moves[:, 0], moves[:, 1], forward_m, turn_deg).all())}
        out += [{"episode": episode, "index": r["index"],
                 **{k: r["match"][k] for k in ("error", "ratio", "perturbed_min")}, **chain} for r in records[i:j + 1]]
        i = j + 1
    return out


def summarise(out_root: Path) -> Dict:
    """Every finished episode's counts, the distributions behind the acceptance and the steps between consecutive
    accepted frames, with each episode's action sizes (:func:`actions`), every step that is not one action
    (:func:`one_action`) and every accepted frame whose steps from the frame before and to the frame after both are
    not (a pose off by more than the tolerances, or two slides in a row), and every frame that failed with its chain
    (:func:`failed_chains`; ``summary.json``)."""
    episodes, errors, ratios, perturbed, pitch_roll, heights, failed = [], [], [], [], [], [], {}
    accepted_ratios, rejected_ratios, routes, distances, turns, off_action, rejected = [], [], {}, [], [], [], []
    off_both = []
    for meta in sorted(out_root.glob("*/episode.json")):
        e = json.loads(meta.read_text())
        if e["failed"]:
            failed[e["episode"]] = e["failed"]
        records = [json.loads(line) for line in (meta.parent / "poses.jsonl").read_text().splitlines()]
        d, t, index = steps(records)
        forward_m, turn_deg = actions(d, t)
        on = one_action(d, t, forward_m, turn_deg)
        episodes.append({**{k: e[k] for k in ("episode", "scene", "frames", "accepted", "failed", "sensor_height_m",
                                              "camera_height_above_navmesh_m", "seconds")},
                         "action": {"forward_m": forward_m, "turn_deg": turn_deg}, "steps": len(d),
                         "steps_one_action": int(on.sum())})
        distances.append(d)
        turns.append(t)
        off = [[e["episode"], k, round(float(a), 4), round(float(b), 3)]
               for k, a, b, ok in zip(index, d, t, on) if not ok]
        off_action += off
        late = {k for _, k, _, _ in off}
        off_both += [[e["episode"], k] for k in sorted(late) if k + 1 in late]
        rejected += failed_chains(e["episode"], records, forward_m, turn_deg)
        for r in records:
            m = r["match"]
            errors.append(m["error"])
            ratios.append(m["ratio"])
            perturbed.append(m["perturbed_min"])
            routes[m["route"]] = routes.get(m["route"], 0) + 1
            rejected_ratios += [a["ratio"] for a in m["attempts"] if "ratio" in a and not a["accepted"]]
            if r["accepted"]:
                accepted_ratios.append(m["ratio"])
                pitch_roll.append(r["yaw_pitch_roll_deg"][1:])
                if r["floor_y"] is not None:
                    heights.append(r["camera_position"][1] - r["floor_y"])

    def q(values, ps=(0, 1, 5, 50, 95, 99, 100)):
        return {f"p{p}": round(float(np.percentile(values, p)), 5) for p in ps} if len(values) else None

    pr = np.abs(np.array(pitch_roll)) if pitch_roll else np.zeros((0, 2))
    return {"episodes": len(episodes), "frames": sum(e["frames"] for e in episodes),
            "accepted": sum(e["accepted"] for e in episodes), "failed": failed, "failed_frames": rejected,
            "thresholds": {"accept_ratio": ACCEPT_RATIO, "perturb_m": PERTURB_M, "perturb_deg": PERTURB_DEG},
            "routes": routes, "error": q(errors), "ratio": q(ratios), "ratio_accepted": q(accepted_ratios),
            "ratio_rejected_attempts": q(rejected_ratios), "rejected_attempts": len(rejected_ratios),
            "perturbed_min": q(perturbed),
            "abs_pitch_deg": q(pr[:, 0]), "abs_roll_deg": q(pr[:, 1]),
            "camera_height_above_navmesh_m": q(heights),
            "steps": {"pairs": int(sum(len(d) for d in distances)),
                      "distance_m": modes(np.concatenate(distances), 3) if distances else [],
                      "turn_deg": modes(np.concatenate(turns), 2) if turns else [],
                      "action_sets": [[f, t, n] for (f, t), n in Counter(
                          (e["action"]["forward_m"], e["action"]["turn_deg"]) for e in episodes).most_common()],
                      "tolerance": {"m": STEP_TOL_M, "deg": STEP_TOL_DEG},
                      "one_action": int(sum(e["steps_one_action"] for e in episodes)), "off_action": off_action,
                      "off_action_both_sides": off_both},
            "seconds": round(sum(e["seconds"] for e in episodes), 1), "per_episode": episodes}


def verify(out_root: Path, frames_root: Path, per_episode: int = 3, gpu: int = 0) -> Dict:
    """The written results checked as OpenEQA draws a frame, apart from the search: for ``per_episode`` accepted
    frames spread over each finished episode, a simulator whose only cameras (colour and depth) are mounted at
    ``[0, sensor_height_m, 0]`` (:func:`simulator`) takes the recorded ``agent_position`` and
    ``agent_rotation_wxyz`` through ``set_state``.  Its colour image is compared with the released frame (mean
    absolute difference, as :attr:`Check.error`) and its depth, encoded by :func:`depth_png`, with the depth PNG
    read back (``verify.json``).  The recorded pose is rounded to a micrometre, so a depth may move by its last
    millimetre and a pixel on an occluding edge may see the other surface."""
    import quaternion
    from habitat_sim.agent import AgentState

    rows = []
    for meta in sorted(out_root.glob("*/episode.json")):
        e = json.loads(meta.read_text())
        good = [r for r in map(json.loads, (meta.parent / "poses.jsonl").read_text().splitlines()) if r["accepted"]]
        if not good:
            continue
        cameras = [("rgb", "colour", (WIDTH, HEIGHT), 0.0), ("depth", "depth", (WIDTH, HEIGHT), 0.0)]
        sim = simulator(Path(e["glb"]), cameras, mount=e["sensor_height_m"], gpu=gpu)
        agent = sim.get_agent(0)
        for i in sorted({int(round(v)) for v in np.linspace(0, len(good) - 1, per_episode)}):
            r = good[i]
            state = AgentState()
            state.position = np.asarray(r["agent_position"], dtype=np.float32)
            state.rotation = quaternion.quaternion(*r["agent_rotation_wxyz"])
            agent.set_state(state)
            frame = np.asarray(Image.open(frames_root / e["episode"] / r["rgb"]).convert("RGB")).astype(np.int16)
            error = float(np.abs(draw(sim, "rgb").astype(np.int16) - frame).mean())
            written = np.asarray(Image.open(meta.parent / r["depth"]))
            diff = np.abs(depth_png(draw(sim, "depth")).astype(np.int32) - written.astype(np.int32))
            rows.append({"episode": e["episode"], "index": r["index"], "error_recorded": r["match"]["error"],
                         "error": round(error, 5), "depth_png_dtype": str(written.dtype),
                         "depth_max_diff_mm": int(diff.max()),
                         "depth_share_over_1mm": round(float((diff > 1).mean()), 7),
                         "depth_share_none": round(float((written == 0).mean()), 6)})
        sim.close()
    gaps = [abs(r["error"] - r["error_recorded"]) for r in rows]
    return {"frames": len(rows), "per_episode": per_episode,
            "error_max": max((r["error"] for r in rows), default=None),
            "error_minus_recorded_max": round(max(gaps), 5) if gaps else None,
            "depth_max_diff_mm": max((r["depth_max_diff_mm"] for r in rows), default=None),
            "depth_png_dtypes": sorted({r["depth_png_dtype"] for r in rows}), "rows": rows}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("frames", type=Path, help="OpenEQA's hm3d-v0 folder of episode folders")
    run.add_argument("hm3d", type=Path, help="HM3D v0.2 validation split, habitat format (<nnnnn-scene>/*.basis.glb)")
    run.add_argument("out", type=Path)
    run.add_argument("--episodes", nargs="*", default=None)
    run.add_argument("--limit", type=int, default=None, help="only the first frames of each episode (trial runs)")
    run.add_argument("--shard", default="0/1", help="i/n: every n-th episode from the i-th")
    run.add_argument("--redo", action="store_true", help="also episodes that are complete")
    summ = sub.add_parser("summary")
    summ.add_argument("out", type=Path)
    ver = sub.add_parser("verify")
    ver.add_argument("out", type=Path)
    ver.add_argument("frames", type=Path)
    ver.add_argument("--per-episode", type=int, default=3)
    args = ap.parse_args(argv)
    if args.command == "summary":
        summary = summarise(args.out)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(json.dumps({k: v for k, v in summary.items() if k != "per_episode"}, indent=1))
        return 0
    if args.command == "verify":
        result = verify(args.out, args.frames, args.per_episode)
        (args.out / "verify.json").write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))
        return 0
    episodes = args.episodes or sorted(p.name for p in args.frames.iterdir() if p.is_dir() and "-hm3d-" in p.name)
    i, n = (int(v) for v in args.shard.split("/"))
    for episode in episodes[i::n]:
        if (args.out / episode / "episode.json").exists() and not args.redo:
            continue
        run_episode(episode, args.frames, args.hm3d, args.out, args.limit, log=lambda s: print(s, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
