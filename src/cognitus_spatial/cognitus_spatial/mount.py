"""The camera mount measured from the floor: pitch, roll and height, and the depth noise law of the sensor.

A robot's camera is fixed to it, so on level ground gravity is one direction in the camera frame and the floor one
plane.  Both are measured on whatever robot COGNITUS runs on, never assumed:

* **floor fit** (:func:`fit_floor`): a plane in inverse depth is linear, ``w = 1/z = θ·r`` with
  ``r = K⁻¹(u, v, 1)``; for the floor ``θ = −up / h``, so up, pitch, roll and the camera height ``h`` come from one
  weighted least-squares fit in which every sample is weighted by its inverse-depth noise (Tukey-robust, so object
  bases and mixed pixels drop out).  A RANSAC in the same space finds the floor first: the best-supported
  horizontal plane within ``max_tilt_deg`` of the prior up, or a parallel plane at least 5 cm lower with a quarter of
  its support (the floor is the lowest large level; a table top never becomes the floor);
* **measurement** (:class:`MountCalibration`): over ``MEASURE_FRAMES`` frames taken while the robot stands still (in
  one standing period: a move starts it again, as the per-pixel spread across a move would be the scene's change),
  the median pitch, roll and height of the floor fits is the mount, accepted when they agree (``MAX_SPREAD``);
* **noise law**: over the same frames, the per-pixel temporal spread of the depth, binned by range and fitted to
  ``σ(z) = a + b z²``; the residuals of the floor fits widen it when the floor is rougher than the spread alone
  says; without a usable estimate the conservative structured-light default stays;
* **the base's tilt**: a robot standing with two wheels on a rug leans with its camera, and the floor leans in the
  camera by as much while the mount is unchanged.  The base's IMU tells the two apart: its gravity while the robot
  stands still (``base_up``, the base's axes) is kept with the measurement, and the camera's up on the floor it stands
  on now is the measured up moved by the base's tilt since (:func:`tilted_up`).  The drift check, the physical
  engines, the drop check and the robot's description use that up.  Measured on the LIMO Pro
  (2026-10-26, wheels put on a rug's edge: the base leaned 1.9 to 2.6 degrees): what the IMU does not explain stayed
  within 0.9 degrees, under ``DRIFT_DEG``, where the floor alone leaned up to 2.7 degrees.  Without an IMU (a recorded
  scene, no motion stack) the mount is used as measured;
* **drift**: while the robot stands still the floor is compared with the mount every few frames, looked for as far as
  a measurement looks (``MAX_TILT_DEG``: a knock or a re-mounted camera may tilt it far); when most of the last
  ``DRIFT_FRAMES`` floors lean more than ``DRIFT_DEG`` away from it, the mount may have moved, or the floor in view
  is not the floor the base stands on (a rug's edge, a threshold: the IMU explains only the base's own tilt).  A
  moved mount leans every floor, and by the same rotation in the camera; a local floor leans only where it lies.  So
  where the robot's position is known (the motion stack's map), the mount counts as moved only when two leaning
  floors lie at different places (their patches' centres in the map further apart than the patches' radii) and lean
  the same way (within ``DRIFT_DEG`` of each other); a lean seen at one place is a warning about that floor and
  nothing else.  Without a position (no motion stack: the robot cannot drive) the leaning floors decide alone.  A
  moved mount is measured again (a measured one) and is ``contradicted`` until a measurement succeeds or most floors
  agree with it again: what stands on the floor's place (the drop check) does not use it.  A mount typed in by hand
  is kept and only warned about.

Signs (:func:`cognitus_spatial.gravity.mount_up`): positive pitch looks down, positive roll raises the camera's
right side, pitch applied first.  srm-v3 takes the result through ``PhysicalConfig.mount_up`` and
``camera_height_min = height − H0_MARGIN``; its decisions on a given mount are unchanged.
"""

from __future__ import annotations

import json
import math
import os
from collections import deque
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .gravity import mount_up

STRIDE = 4                      # pixels between the depth samples of a floor fit
MAX_TILT_DEG = 30.0             # a floor may lean this far from the prior up (the mount in use)
H_RANGE = (0.05, 2.5)           # m: camera heights a floor may lie at
MIN_POINTS = 300                # floor samples a fit needs
TUKEY_C = 4.685
MEASURE_FRAMES = 20             # still frames of one measurement
MIN_FITS = 12                   # of them with a floor
MAX_SPREAD = {"pitch_deg": 0.3, "roll_deg": 0.3, "height_m": 0.01}    # median absolute deviations accepted
DRIFT_DEG = 1.25                # a floor leaning further than this from the mount counts towards a drift
DRIFT_FRAMES = 10               # floors that decide a drift; most of them must lean
CHECK_EVERY = 5                 # once the mount is known, every this many still frames is compared with it
TILT_STEP_DEG = 0.2             # the base's tilt moved the camera's up this far: the mount in use follows it
H0_MARGIN = 0.05                # srm-v3's H0 lies this far below the camera height
DEFAULT_NOISE = (0.0011, 0.0016)   # structured-light depth std a + b z² (m), the conservative default
NOISE_BIN_M = 0.25
LIMITS = {"pitch_deg": (-60.0, 60.0), "roll_deg": (-30.0, 30.0), "height_m": (0.05, 2.5)}


def pitch_roll(up: Sequence[float]) -> Tuple[float, float]:
    """``(pitch_deg, roll_deg)`` of an up direction in the camera optical frame: the inverse of ``mount_up``."""
    u = np.asarray(up, float) / np.linalg.norm(up)
    return math.degrees(math.asin(-u[2])), math.degrees(math.atan2(u[0], -u[1]))


OPTICAL = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])   # base axes (x ahead, z up) -> optical


def tilted_up(up: Sequence[float], base_then: Sequence[float], base_now: Sequence[float]) -> np.ndarray:
    """The camera's up when the base's up (its IMU's gravity, the base's axes) moved from ``base_then`` to
    ``base_now``: the base's rotation between the two, in the camera's optical axes.  The camera's own small tilt
    on the base is left out of that change of axes (its error is the product of two small angles)."""
    a, b = (np.asarray(v, float) / np.linalg.norm(v) for v in (base_then, base_now))
    axis, c = np.cross(a, b), float(np.clip(a @ b, -1.0, 1.0))
    s = float(np.linalg.norm(axis))
    if s < 1e-12:
        return np.asarray(up, float) / np.linalg.norm(up)
    k = OPTICAL @ (axis / s)
    u = np.asarray(up, float)
    u = u * c + np.cross(k, u) * s + k * (k @ u) * (1.0 - c)        # Rodrigues
    return u / np.linalg.norm(u)


# --------------------------------------------------------------------------------------------------- floor fit
@dataclass
class FloorFit:
    theta: np.ndarray               # the floor as w = theta . r
    support: int                    # samples on it
    residual_z: np.ndarray          # |depth residual| (m) of up to 2,000 floor samples ...
    z: np.ndarray                   # ... and their depths, for the noise law
    centre: np.ndarray = field(default_factory=lambda: np.zeros(3))    # the floor patch's centroid (camera, m)
    radius: float = 0.0             # its RMS distance from the centroid (m)

    @property
    def up(self) -> np.ndarray:
        return -self.theta / np.linalg.norm(self.theta)

    @property
    def height(self) -> float:
        return 1.0 / float(np.linalg.norm(self.theta))

    @property
    def pitch_roll(self) -> Tuple[float, float]:
        return pitch_roll(self.up)


def samples(depth_m: np.ndarray, K: np.ndarray, depth_range: Tuple[float, float], stride: int = STRIDE):
    """Rays ``r`` (N x 3, z = 1), inverse depths ``w`` and depths ``z`` of the valid samples on the stride grid."""
    H, W = depth_m.shape
    v, u = np.mgrid[0:H:stride, 0:W:stride]
    z = depth_m[v, u].astype(np.float64).ravel()
    ok = np.isfinite(z) & (z >= depth_range[0]) & (z <= depth_range[1])
    r = np.column_stack([(u.ravel()[ok] - K[0, 2]) / K[0, 0], (v.ravel()[ok] - K[1, 2]) / K[1, 1],
                         np.ones(int(ok.sum()))])
    return r, 1.0 / z[ok], z[ok]


def sigma_w(z: np.ndarray, noise: Tuple[float, float]) -> np.ndarray:
    """Inverse-depth noise of a reading at depth ``z`` under the depth noise law ``a + b z²``."""
    a, b = noise
    return (a + b * z ** 2) / z ** 2


def _ransac(r, w, sw, prior_up, max_tilt_deg, rng, hypotheses=300, k=6.0):
    n = len(w)
    sub = np.arange(n) if n <= 3000 else rng.choice(n, 3000, replace=False)
    picks = rng.integers(0, n, size=(hypotheses, 3))
    R = r[picks]                                                     # (h, 3, 3)
    ok = np.abs(np.linalg.det(R)) > 1e-9
    thetas = np.zeros((hypotheses, 3))
    thetas[ok] = np.linalg.solve(R[ok], w[picks[ok]][..., None])[..., 0]
    norm = np.linalg.norm(thetas, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ups = -thetas / norm[:, None]
        heights = 1.0 / norm
    ok &= (norm > 0) & (ups @ prior_up >= math.cos(math.radians(max_tilt_deg)))
    ok &= (heights >= H_RANGE[0]) & (heights <= H_RANGE[1])
    if not ok.any():
        return None
    thetas, ups, heights = thetas[ok], ups[ok], heights[ok]
    support = (np.abs(w[sub][None, :] - thetas @ r[sub].T) < k * sw[sub][None, :]).sum(axis=1)
    best = int(np.argmax(support))
    lower = (ups @ ups[best] >= math.cos(math.radians(3.0))) & (heights > heights[best] + 0.05) & \
        (support >= max(50, 0.25 * support[best]))
    if lower.any():                                                  # the floor is the lowest large level
        best = int(np.flatnonzero(lower)[np.argmax(support[lower])])
    return thetas[best]


def fit_floor(depth_m: np.ndarray, K: np.ndarray, prior_up: Sequence[float], depth_range: Tuple[float, float],
              noise: Tuple[float, float] = DEFAULT_NOISE, max_tilt_deg: float = MAX_TILT_DEG,
              rng: Optional[np.random.Generator] = None) -> Optional[FloorFit]:
    """The floor of one depth image (metres, NaN = no reading), or None when none is seen."""
    rng = rng or np.random.default_rng(0)
    K = np.asarray(K, float)
    r, w, z = samples(depth_m, K, depth_range)
    if len(w) < MIN_POINTS:
        return None
    sw = sigma_w(z, noise)
    theta = _ransac(r, w, sw, np.asarray(prior_up, float) / np.linalg.norm(prior_up), max_tilt_deg, rng)
    if theta is None:
        return None
    near = np.abs(w - r @ theta) <= 10 * sw                          # the plane's neighbourhood
    if near.sum() < MIN_POINTS:
        return None
    r, w, z, sw = r[near], w[near], z[near], sw[near]
    scale = 1.0
    for iteration in range(5):                                       # Tukey-biweight IRLS
        res = (w - r @ theta) / sw
        if iteration == 0:
            scale = max(1.0, 1.4826 * float(np.median(np.abs(res))))
        u = res / (TUKEY_C * scale)
        weight = np.where(np.abs(u) < 1.0, (1.0 - u ** 2) ** 2, 0.0) / sw ** 2
        M = (r * weight[:, None]).T @ r
        if np.linalg.cond(M) > 1e12:
            return None
        theta = np.linalg.solve(M, (r * weight[:, None]).T @ w)
    res = (w - r @ theta) / sw
    inlier = np.abs(res) < TUKEY_C * scale
    if inlier.sum() < MIN_POINTS:
        return None
    fit = FloorFit(theta, int(inlier.sum()), np.zeros(0), np.zeros(0))
    if not (H_RANGE[0] <= fit.height <= H_RANGE[1]):
        return None
    keep = np.flatnonzero(inlier)
    if keep.size > 2000:
        keep = keep[np.linspace(0, keep.size - 1, 2000).astype(int)]
    zk = z[keep]
    points = r[keep] * zk[:, None]
    fit.centre = points.mean(axis=0)
    fit.radius = float(np.sqrt(np.mean(np.sum((points - fit.centre) ** 2, axis=1))))
    fit.residual_z = np.abs(1.0 / (r[keep] @ theta) - zk)            # depth the plane predicts minus the reading
    fit.z = zk
    return fit


# --------------------------------------------------------------------------------------------------- noise law
class NoiseSampler:
    """Per-pixel temporal statistics of the depth on the stride grid, over the frames of a measurement."""

    def __init__(self):
        self.n = self.s = self.ss = None

    def add(self, depth_m: np.ndarray, depth_range: Tuple[float, float]) -> None:
        z = depth_m[::STRIDE, ::STRIDE].astype(np.float64)
        ok = np.isfinite(z) & (z >= depth_range[0]) & (z <= depth_range[1])
        if self.n is None or self.n.shape != z.shape:
            self.n, self.s, self.ss = np.zeros(z.shape), np.zeros(z.shape), np.zeros(z.shape)
        self.n += ok
        self.s += np.where(ok, z, 0.0)
        self.ss += np.where(ok, z * z, 0.0)

    def law(self, fits: Sequence[FloorFit], frames: int) -> Optional[Tuple[float, float]]:
        """``(a, b)`` of ``σ(z) = a + b z²`` from the spread of pixels read in at least three quarters of the frames,
        widened to the floor fits' residuals where those are larger; None when it cannot be told (fewer than three
        depth bins over at least a metre) or comes out implausible."""
        if self.n is None:
            return None
        full = self.n >= max(3, 0.75 * frames)
        mean = np.where(full, self.s / np.maximum(self.n, 1), np.nan)
        std = np.sqrt(np.maximum(np.where(full, self.ss / np.maximum(self.n, 1), np.nan) - mean ** 2, 0.0))
        mean, std = mean[full], std[full]
        bins = np.floor(mean / NOISE_BIN_M).astype(int)
        centres, spreads, counts = [], [], []
        for b in np.unique(bins):
            sel = bins == b
            if sel.sum() >= 50:
                centres.append((b + 0.5) * NOISE_BIN_M)
                spreads.append(float(np.median(std[sel])))       # robust to pixels flipping between two surfaces
                counts.append(float(sel.sum()))
        if len(centres) < 3 or centres[-1] - centres[0] < 1.0:
            return None
        z, s, wt = np.array(centres), np.array(spreads), np.sqrt(counts)
        A = np.column_stack([np.ones_like(z), z ** 2]) * wt[:, None]
        a, b = np.linalg.lstsq(A, s * wt, rcond=None)[0]
        if a < 0:                                                    # non-negative terms
            a, b = 0.0, float(np.sum(wt ** 2 * s * z ** 2) / np.sum(wt ** 2 * z ** 4))
        elif b < 0:
            a, b = float(np.average(s, weights=wt ** 2)), 0.0
        residual = np.concatenate([f.residual_z for f in fits]) if fits else np.zeros(0)
        depth = np.concatenate([f.z for f in fits]) if fits else np.zeros(0)
        if residual.size >= 200:                                     # a rougher floor than the spread: wider law
            scale = 1.4826 * float(np.median(residual / (a + b * depth ** 2)))
            a, b = (a * min(scale, 3.0), b * min(scale, 3.0)) if scale > 1.0 else (a, b)
        if not (0.0 <= a <= 0.01 and 0.0002 <= b <= 0.02):
            return None
        return round(float(a), 6), round(float(b), 6)


# --------------------------------------------------------------------------------------------------- the mount
@dataclass
class Mount:
    pitch_deg: float
    roll_deg: float
    height_m: float
    source: str = "profile"         # profile (assumed) | floor (measured) | manual (typed in on the Console)
    noise: Tuple[float, float] = DEFAULT_NOISE
    measured_at: float = 0.0        # wall time of the measurement or entry
    spread: Dict[str, float] = field(default_factory=dict)     # median absolute deviations of the measurement
    base_up: Optional[Tuple[float, float, float]] = None       # the base IMU's up while it was measured

    @property
    def up(self) -> np.ndarray:
        return mount_up(self.pitch_deg, self.roll_deg)

    @property
    def camera_height_min(self) -> float:
        return self.height_m - H0_MARGIN

    def to_dict(self) -> dict:
        return {"pitch_deg": round(self.pitch_deg, 3), "roll_deg": round(self.roll_deg, 3),
                "height_m": round(self.height_m, 4), "source": self.source, "noise": list(self.noise),
                "measured_at": round(self.measured_at, 1), "spread": self.spread,
                "base_up": None if self.base_up is None else [round(float(v), 6) for v in self.base_up]}


def mount_problem(values: dict) -> Optional[str]:
    """Why a mount cannot be right (outside the limits a camera on a ground robot can have), or None."""
    for key, (lo, hi) in LIMITS.items():
        v = values.get(key)
        if not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
            return f"{key} {v!r} is outside {lo:g}..{hi:g}"
    return None


def load_mount(path: str) -> Tuple[Optional[Mount], str]:
    """The stored mount and "" , or None and why it is not used (missing, unreadable, implausible)."""
    if not path or not os.path.exists(path):
        return None, "no stored mount"
    try:
        data = json.loads(Path(path).read_text())
        problem = mount_problem(data)
        if problem:
            return None, f"stored mount ignored: {problem}"
        noise = tuple(float(v) for v in data.get("noise", DEFAULT_NOISE))
        base_up = data.get("base_up")
        base_up = tuple(float(v) for v in base_up) if base_up is not None else None
        return Mount(float(data["pitch_deg"]), float(data["roll_deg"]), float(data["height_m"]),
                     str(data.get("source", "floor")), noise if len(noise) == 2 else DEFAULT_NOISE,
                     float(data.get("measured_at", 0.0)), dict(data.get("spread", {})),
                     base_up if base_up is not None and len(base_up) == 3 else None), ""
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return None, f"stored mount unreadable: {exc}"


def save_mount(path: str, mount: Mount) -> None:
    """Write the mount atomically (a power cut never leaves half a file)."""
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    part.write_text(json.dumps(mount.to_dict(), indent=1))
    os.replace(part, target)


def _angle(a: Sequence[float], b: Sequence[float]) -> float:
    """Degrees between two unit directions."""
    return math.degrees(math.acos(float(np.clip(np.asarray(a, float) @ np.asarray(b, float), -1.0, 1.0))))


@dataclass
class _Vote:
    """One floor compared with the mount: whether it leans, by how much (its up minus the up expected, the camera's
    axes), and where its patch lies in the map (None without a position)."""
    lean: bool
    offset: np.ndarray
    place: Optional[np.ndarray] = None
    radius: float = 0.0


def _moved(a: _Vote, b: _Vote) -> bool:
    """Two leaning floors that say the mount moved: at different places (the patches apart) and leaning the same
    way."""
    apart = float(np.linalg.norm(a.place[:2] - b.place[:2])) > a.radius + b.radius
    return apart and math.degrees(float(np.linalg.norm(a.offset - b.offset))) <= DRIFT_DEG


def _mad(values: Sequence[float]) -> float:
    v = np.asarray(values, float)
    return float(np.median(np.abs(v - np.median(v))))


class MountCalibration:
    """The mount of the camera: measured from the floor while the robot stands still, watched for drift after.

    ``observe`` takes every processed frame of the robot's camera, with the base IMU's up while the base stands
    still, and returns an event for the node: ``measured`` (a new mount), ``failed`` (no consistent floor; the mount
    in use stays), ``drift`` (the floor no longer agrees with the mount), ``local`` (the floor leans at one place
    only: warned about, the mount stays in use), ``agrees`` (it agrees again with a contradicted mount, or where it
    leant), ``tilted`` (the base's tilt moved the camera's up, :attr:`up`), or None.
    """

    def __init__(self, profile: Mount, stored: Optional[Mount], depth_range: Tuple[float, float]):
        self.profile = profile
        self.mount = stored or profile
        self.depth_range = depth_range
        self.measuring = stored is None             # a robot without a measured mount measures it first
        self.contradicted = False                   # the floor disagreed with the mount and nothing measured since
        self.warning = ""
        self._fits: List[FloorFit] = []
        self._frames = 0
        self._noise = NoiseSampler()
        self._recent: Deque[_Vote] = deque(maxlen=DRIFT_FRAMES)
        self._local = False                         # the warning is about a floor leaning at one place
        self._still = 0
        self._rng = np.random.default_rng(0)
        self.base_up: Optional[np.ndarray] = None    # the base IMU's up the last time the base stood still
        self._base_ups: List[np.ndarray] = []
        self._applied = self.up

    @property
    def up(self) -> np.ndarray:
        """The camera's up on the floor the base stands on now: the mount's, moved by the base's tilt since it was
        measured (when the IMU's up is known both then and now)."""
        if self.mount.base_up is None or self.base_up is None:
            return self.mount.up
        return tilted_up(self.mount.up, self.mount.base_up, self.base_up)

    def measure(self) -> None:
        """Start a measurement ("measure from the floor")."""
        self.measuring, self._fits, self._frames, self._noise = True, [], 0, NoiseSampler()
        self._base_ups = []
        self._recent.clear()

    def set_manual(self, values: dict, now: float) -> Optional[str]:
        """Use a mount typed in on the Console; returns why it is refused, or None."""
        problem = mount_problem(values)
        if problem:
            return problem
        self.mount = Mount(float(values["pitch_deg"]), float(values["roll_deg"]), float(values["height_m"]),
                           "manual", self.mount.noise, now)
        self.measuring, self.contradicted, self.warning, self._local = False, False, "", False
        self._recent.clear()
        self._applied = self.up
        return None

    def observe(self, depth_m: np.ndarray, K: np.ndarray, still: bool, now: float,
                base_up: Optional[Sequence[float]] = None,
                camera_pose: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> Optional[str]:
        """``camera_pose``: rotation and translation of the camera's optical frame in the map at the frame's time
        (where the robot's position is known)."""
        if not still:                               # a moving camera measures nothing about its mount, and a
            if self.measuring and self._frames:     # measurement is of one standing period: it starts again
                self.measure()
            return None
        if base_up is not None:
            self.base_up = np.asarray(base_up, float) / np.linalg.norm(base_up)
        if self.measuring:
            return self._measure_frame(depth_m, K, now)
        up = self.up
        if _angle(up, self._applied) > TILT_STEP_DEG:
            self._applied = up
            return "tilted"
        self._still += 1
        if self._still % CHECK_EVERY:
            return None
        fit = fit_floor(depth_m, K, up, self.depth_range, self.mount.noise, MAX_TILT_DEG, self._rng)
        if fit is None:
            return None
        lean = _angle(fit.up, up)
        place = None if camera_pose is None else camera_pose[0] @ fit.centre + camera_pose[1]
        self._recent.append(_Vote(lean > DRIFT_DEG, fit.up - up, place, fit.radius))
        if len(self._recent) < DRIFT_FRAMES:
            return None
        leaning = sum(v.lean for v in self._recent)
        if leaning >= 0.8 * DRIFT_FRAMES:
            placed = [v for v in self._recent if v.lean and v.place is not None]
            if any(v.place is not None for v in self._recent) and \
                    not any(_moved(a, b) for a, b in combinations(placed, 2)):
                if self._local or self.contradicted:
                    return None
                self._local = True
                self.warning = (f"the floor here leans {lean:.1f} degrees away from the camera mount: seen at one "
                                f"place only, the mount stays in use")
                return "local"
            self._recent.clear()
            self._local = False
            self.warning = (f"the floor leans {lean:.1f} degrees away from the camera mount "
                            f"({'measuring it again' if self.mount.source != 'manual' else 'set by hand'})")
            if self.mount.source != "manual":
                self.contradicted = True
                self.measure()
            return "drift"
        if (self.contradicted or self._local) and leaning <= 0.2 * DRIFT_FRAMES:
            self.contradicted, self._local, self.warning = False, False, ""
            return "agrees"
        return None

    def _measure_frame(self, depth_m, K, now) -> Optional[str]:
        self._frames += 1
        self._noise.add(depth_m, self.depth_range)
        fit = fit_floor(depth_m, K, self.up, self.depth_range, self.mount.noise, MAX_TILT_DEG, self._rng)
        if fit is not None:
            self._fits.append(fit)
            if self.base_up is not None:
                self._base_ups.append(self.base_up)
        if self._frames < MEASURE_FRAMES:
            return None
        self.measuring = False
        if len(self._fits) < MIN_FITS:
            return self._failed(f"no floor seen in {MEASURE_FRAMES - len(self._fits)} of {MEASURE_FRAMES} frames")
        angles = np.array([f.pitch_roll for f in self._fits])
        heights = np.array([f.height for f in self._fits])
        spread = {"pitch_deg": _mad(angles[:, 0]), "roll_deg": _mad(angles[:, 1]), "height_m": _mad(heights)}
        too_wide = [k for k, v in spread.items() if v > MAX_SPREAD[k]]
        if too_wide:
            return self._failed(f"the floor fits disagree ({', '.join(too_wide)})")
        noise = self._noise.law(self._fits, self._frames) or self.mount.noise
        base_up = None                              # the base's up over the frames the floor was seen in (one
        if self._base_ups:                          # standing period: a frame without a still reading adds none)
            mean = np.mean(self._base_ups, axis=0)
            base_up = tuple(float(v) for v in mean / np.linalg.norm(mean))
        self.mount = Mount(float(np.median(angles[:, 0])), float(np.median(angles[:, 1])), float(np.median(heights)),
                           "floor", noise, now, {k: round(v, 4) for k, v in spread.items()}, base_up)
        self.contradicted, self._local, self.warning = False, False, ""
        self._applied = self.up
        return "measured"

    def _failed(self, why: str) -> str:
        self.warning = why + (": the floor still contradicts the mount in use" if self.contradicted
                              else ": the mount was not changed")
        return "failed"

    def status(self) -> dict:
        """For ``/cognitus/camera/mount`` (the Console, the drop check, the robot's description)."""
        state = ("measuring" if self.measuring else "contradicted" if self.contradicted
                 else "assumed" if self.mount.source == "profile" else "set")
        pitch, roll = pitch_roll(self._applied)     # on the floor the base stands on now
        tilt = (None if self.mount.base_up is None or self.base_up is None
                else round(_angle(self.mount.base_up, self.base_up), 3))
        return {"state": state, "contradicted": self.contradicted,      # measuring again after a drift too
                "progress": [self._frames, MEASURE_FRAMES] if self.measuring else None,
                "warning": self.warning, **self.mount.to_dict(),
                "measured": {"pitch_deg": round(self.mount.pitch_deg, 3), "roll_deg": round(self.mount.roll_deg, 3)},
                "pitch_deg": round(pitch, 3), "roll_deg": round(roll, 3), "base_tilt_deg": tilt}


def profile_mount(up: Optional[Sequence[float]], camera_height_min: float) -> Mount:
    """The mount a sensor profile assumes (its up direction and H0), before anything is measured."""
    pitch, roll = pitch_roll(up) if up is not None else (0.0, 0.0)
    return Mount(pitch, roll, camera_height_min + H0_MARGIN, "profile", DEFAULT_NOISE)
