"""Fig. 3 of ``papers/04-measurement-grounded-abstention``: why "not in my map" is not "not in
the room", drawn as a plan of one recorded ARKitScenes scan and of the scene state the robot's chain left of it.

    python tools/figures/answerability_coverage.py <scan dir> <states dir> <absence report> --label sofa --out <dir>
        [--calibration <report>] [--models models] [--config perception.yaml]

``<states dir>`` is ``run_scenes.py``'s output with floor plans and the named search's keyframes, ``<absence
report>`` ``absence.py``'s over the same states (or over states equal to them but for the keyframes).  The
scan's frames are read again as the scene run read them (the state's frame spacing).  The plan is seen from above,
orthographically, turned so that the walls run along the image's sides (:func:`wall_angle`), with its long side
across and the object on the left (:func:`plan_turn`).

* **Floor plan**: every measured cell of the state's ``floor_plan`` in :data:`COVERED` or :data:`MEASURED`
  (covered: measured often and long enough for an object there to enter the map); space no frame measured is white.
* **Structure**, as an architect's plan draws it: each frame's confident depth within the profile's trusted range,
  fused by :func:`pointcloud.fuse` and counted down onto the floor (:func:`floor_layer`).  What stands in the cut
  (:data:`CUT` above the floor: walls, doors, tall furniture) is drawn solid, what lies lower (from
  :data:`STRUCTURE_LOW`: tables, counters, seats) faint.  The floor is the cloud's own (:func:`floor_height`).
* **Camera**: the frames' positions as a path from a start dot to an end square, and the fans (:func:`fan`) of one
  frame every :data:`FAN_EVERY` seconds and of the frame that showed most of the object.
* **Object**: the footprint of the scan's annotated box of ``--label`` (exactly one, which the absence report must
  list as never shown or shown too briefly for the map) and its distance from the nearest camera position.  How much
  of it each frame showed is ``absence.shown_share``; the colour image of the frame that showed most is the inset.
* **Decisions**: ``truth.py``'s "where is the" template for the object's word, decided by :func:`cognitus_cognition.answerability.decide`
  as the experiments decide (``layer.py``): over the state's scene as the layer builds it
  (:func:`layer.measured_scene`: the word matched to the detector's labels as the robot matches it, and searched for
  in the state's keyframes when the memory holds nothing surely of its kind) with the actions of
  :data:`cognitus_cognition.answerability.ROBOT_ACTIONS`, without the coverage gate (every scene counts as explored) and with it at the
  threshold that ``--calibration`` certifies (:func:`coverage_threshold.certified`, kappa*); with what the search
  found: its keyframe, the hit's label and confidence, and where the hit lies against the object's footprint.

Writes ``<out>/fig1_scan.pdf`` (the plan, a raster at :data:`DPI`), ``<out>/fig1_view.pdf`` (the inset) and
``<out>/fig1.json``: every number the figure and its caption show, and the places, in inches from the plan's lower
left corner, at which ``figures/fig1.tex`` sets its labels.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
for _folder in ("tools/figures", "tools/scenes", "tools/answerability"):
    sys.path.insert(0, str(REPO / _folder))
from pointcloud import fuse, save_pdf  # noqa: E402

# Okabe and Ito's blue and yellow: apart by a CIELAB distance of at least 60 for protan, deutan and tritan viewers
# (the Machado model of ``test_pointcloud.py``), and neither is an outcome colour of pointcloud.PALETTE
COVERED, MEASURED = (0, 114, 178), (240, 228, 66)
STRUCTURE = (60, 60, 60)          # the grey of a spot with the most structure above it
PATH, BOX = (110, 40, 130), (0, 0, 0)     # the camera's path and fans, and the object's footprint
CALIBRATION = (REPO / "papers/04-measurement-grounded-abstention/results/perception/results"
               / "episodes_search.calibration.json")   # kappa*, as the paper calibrated it

DPI = 300
WIDTH_IN = 3.4                    # the plan's width in the full-width figure
MARGIN_IN = 0.05                  # free border around what the plan must show
SUPERSAMPLE = 2                   # the plan is drawn at twice the pixels and averaged down, so its edges are smooth
# line widths in points: the path on a white casing, the footprint, a fan's edge (the best frame's heavier), the
# nearest-distance line
PATH_PT, CASING_PT, BOX_PT, FAN_PT, BEST_FAN_PT, NEAREST_PT = 1.0, 2.0, 1.1, 0.45, 0.9, 0.6
MARK_PT = 2.6                     # the start dot's radius and the end square's half side
FAN_ALPHA, BEST_FAN_ALPHA = 0.12, 0.3   # how much of the path's colour a fan lays over what lies under it
DASH_PT = 2.5                     # dash and gap of the nearest-distance line

STRUCTURE_LOW = 0.10              # m above the floor: lower points are the floor itself (its noise, rugs, skirting)
CUT = (1.1, 1.5)                  # m above the floor: the plan's cut, above counters and table tops with what stands
                                  # on them and below wall cupboards (an architect's plan cuts at about 1.2 m)
DENSITY_BIN = 0.02                # m: the squares the structure is counted in
# fused points (1 cm voxels) over one square: a wall through the cut puts about 2 a square for every centimetre of
# its height, so SOLID in the cut is a wall seen over 4 cm of it; FAINT below the cut is a horizontal surface (a
# table top puts about 4 voxels a square); fewer are noise
SOLID, FAINT = 8, 3
FAINT_OPACITY = 0.3               # how much of STRUCTURE a faint square lays over its cell's colour
CLOSE_BINS = 3                    # squares: each level is closed over this window, filling the voxels' gaps
FLOOR_BIN = 0.01                  # m: the height bands in which the floor is looked for
ANGLE_STEP = 0.5                  # degrees: the steps in which the walls' direction is searched

FAN_EVERY = 10.0                  # s between the frames whose fans are drawn
FAN_STEP = 2.0                    # degrees of bearing a fan's edge point covers
FAN_STRIDE = 4                    # pixels between the depth samples a fan reads in each direction


def floor_height(points: np.ndarray, camera_lowest: float) -> float:
    """The floor's height in the map: the middle of the :data:`FLOOR_BIN` height band below every camera position
    that holds the most points.  The floor lies under the camera and is the largest surface there."""
    z = points[points[:, 2] < camera_lowest, 2]
    counts, edges = np.histogram(z, bins=np.arange(z.min(), camera_lowest + FLOOR_BIN, FLOOR_BIN))
    return float(edges[int(np.argmax(counts))] + FLOOR_BIN / 2)


def covered_cells(plan: Mapping, sightings: int, seconds: float) -> np.ndarray:
    """Which cells of a floor plan (``FloorPlan.to_dict``) frames measured in at least ``sightings`` frames over at
    least ``seconds``: the covered cells of :mod:`floorplan`."""
    cells = np.asarray(plan["cells"], dtype=np.float64).reshape(-1, 5)
    return (cells[:, 2] >= sightings) & (cells[:, 4] - cells[:, 3] >= seconds)


def fan(depth: np.ndarray, camera: Sequence[float], pose: Sequence[float]) -> np.ndarray:
    """A frame's fan on the floor (K x 2, map metres): its position, then, for every :data:`FAN_STEP` degrees of
    bearing in which its depth measured something, the farthest point measured in that direction, by distance along
    the floor.  The depth's own range and the surfaces that stopped it bound the fan, so it shows what the frame
    reached; NaN depth is no measurement."""
    from scipy.spatial.transform import Rotation

    origin = np.asarray(pose[:2], dtype=np.float64)
    sampled = depth[::FAN_STRIDE, ::FAN_STRIDE]
    rows, cols = np.nonzero(np.isfinite(sampled))
    if not len(rows):
        return origin[None]
    z = sampled[rows, cols].astype(np.float64)
    fx, cx, fy, cy = camera[0], camera[2], camera[4], camera[5]
    rays = np.column_stack([(cols * FAN_STRIDE - cx) / fx * z, (rows * FAN_STRIDE - cy) / fy * z, z])
    turn = Rotation.from_quat(pose[3:]).as_matrix()
    flat = (rays @ turn.T)[:, :2]                       # from the camera to each point, in the map, along the floor
    heading = math.atan2(turn[1, 2], turn[0, 2])        # the optical axis laid on the floor
    bearing = np.angle(np.exp(1j * (np.arctan2(flat[:, 1], flat[:, 0]) - heading)))
    step = math.radians(FAN_STEP)
    bins = np.floor(bearing / step).astype(int)
    reach = np.zeros(bins.max() - bins.min() + 1)
    np.maximum.at(reach, bins - bins.min(), np.hypot(flat[:, 0], flat[:, 1]))
    held = np.nonzero(reach > 0)[0]
    angles = heading + (held + bins.min() + 0.5) * step
    return np.vstack([origin, origin + reach[held, None] * np.column_stack([np.cos(angles), np.sin(angles)])])


@dataclass
class Views:
    """What the frames read for the figure looked from: each frame's stamp, position (x y z), fan (:func:`fan`) and
    the share of the object it showed (``absence.shown_share``), and the colour image of the frame that showed most
    (the first of them on a tie)."""

    stamps: List[float] = field(default_factory=list)
    positions: List[Sequence[float]] = field(default_factory=list)
    fans: List[np.ndarray] = field(default_factory=list)
    shares: List[float] = field(default_factory=list)
    best_image: Optional[np.ndarray] = None

    def read(self, frames: Iterable, trusted: Tuple[float, float], noise: Tuple[float, float],
             samples: Tuple[np.ndarray, np.ndarray]) -> Iterator:
        """``frames`` with depth outside ``trusted`` removed, each recorded on its way through; ``samples`` are the
        object's face samples (``absence.face_samples``) and ``noise`` the profile's depth noise."""
        from absence import shown_share

        lo, hi = trusted
        for frame in frames:
            share = shown_share(*samples, frame.depth_m, frame.camera_matrix, frame.pose, trusted, noise)
            if share > max(self.shares, default=-1.0):
                self.best_image = frame.bgr
            with np.errstate(invalid="ignore"):
                depth = np.where((frame.depth_m >= lo) & (frame.depth_m <= hi), frame.depth_m, np.nan)
            self.stamps.append(frame.stamp)
            self.positions.append(frame.pose[:3])
            self.fans.append(fan(depth, frame.camera_matrix, frame.pose))
            self.shares.append(share)
            yield replace(frame, depth_m=depth.astype(np.float32))

    def fan_frames(self) -> List[int]:
        """The frames whose fans are drawn, in time order: the one that showed most of the object, and the one
        nearest each multiple of :data:`FAN_EVERY` seconds from the first frame unless it lies within half that of
        the first."""
        stamps = np.asarray(self.stamps) - self.stamps[0]
        best = int(np.argmax(self.shares))
        picked = {int(np.argmin(np.abs(stamps - t))) for t in np.arange(0.0, stamps[-1] + 1e-9, FAN_EVERY)}
        return sorted({k for k in picked if abs(stamps[k] - stamps[best]) >= FAN_EVERY / 2} | {best})


def turn(xy: np.ndarray, degrees: float) -> np.ndarray:
    """Points (K x 2) turned anticlockwise by ``degrees``."""
    a = math.radians(degrees)
    return np.asarray(xy, dtype=np.float64) @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])


def structure_levels(structure: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``(levels, corner)``: how much of :data:`STRUCTURE` each :data:`DENSITY_BIN` square of the map (rows along x,
    columns along y) takes, from the structure's points over it (K x 3: x, y and height above the floor): 1 where
    :data:`SOLID` stand within :data:`CUT`, else :data:`FAINT_OPACITY` where :data:`FAINT` lie below it, each level
    closed over :data:`CLOSE_BINS` squares; and the map position of the first square's corner."""
    xy = structure[:, :2]
    corner = np.floor(xy.min(axis=0) / DENSITY_BIN) * DENSITY_BIN - CLOSE_BINS * DENSITY_BIN
    index = np.floor((xy - corner) / DENSITY_BIN).astype(int)
    shape = tuple(index.max(axis=0) + CLOSE_BINS + 1)
    cut, below = np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32)
    within = structure[:, 2] >= CUT[0]
    np.add.at(cut, (index[within, 0], index[within, 1]), 1.0)
    np.add.at(below, (index[~within, 0], index[~within, 1]), 1.0)
    window = np.ones((CLOSE_BINS, CLOSE_BINS), dtype=np.uint8)
    solid, faint = (cv2.morphologyEx((counts >= least).astype(np.uint8), cv2.MORPH_CLOSE, window).astype(bool)
                    for counts, least in ((cut, SOLID), (below, FAINT)))
    return np.where(solid, 1.0, np.where(faint, FAINT_OPACITY, 0.0)).astype(np.float32), corner


def wall_angle(xy: np.ndarray) -> float:
    """The walls' direction in the map, degrees in [0, 90): the turn, searched every :data:`ANGLE_STEP` over a
    quarter turn, after which the points in the plan's cut (``xy``, K x 2) pile up most sharply along both axes (the
    sum of the squared counts of their :data:`DENSITY_BIN` bins), as walls do when they run along an axis."""
    def sharpness(degrees: float) -> float:
        uv = np.floor(turn(xy, -degrees) / DENSITY_BIN).astype(np.int64)
        uv -= uv.min(axis=0)
        return float(sum(np.square(np.bincount(uv[:, k]).astype(np.float64)).sum() for k in (0, 1)))

    return float(max(np.arange(0.0, 90.0, ANGLE_STEP), key=sharpness))


def plan_turn(walls: float, shown: np.ndarray, centre: Sequence[float]) -> float:
    """The turn (degrees) that lays the walls along the image's sides: of the four that do, the one that makes what
    the plan shows (``shown``, K x 2) wider than tall, if one does, and puts ``centre`` (the object) left of the
    middle."""
    def score(degrees: float) -> Tuple[bool, bool]:
        uv = turn(shown, degrees)
        extent = uv.max(axis=0) - uv.min(axis=0)
        u = turn(np.asarray(centre, dtype=np.float64)[None], degrees)[0, 0]
        return bool(extent[0] >= extent[1]), bool(u < (uv[:, 0].min() + uv[:, 0].max()) / 2)

    return max((-walls + 90.0 * q for q in range(4)), key=score)


@dataclass(frozen=True)
class PlanFrame:
    """The plan's frame: map points turned by ``degrees``, ``(u0, v0)`` the turned position of the image's upper
    left corner and ``px_per_m`` pixels a metre at :data:`DPI`; ``size`` (width, height) in pixels at :data:`DPI`."""

    degrees: float
    u0: float
    v0: float
    px_per_m: float
    size: Tuple[int, int]

    @classmethod
    def around(cls, shown: np.ndarray, degrees: float) -> "PlanFrame":
        """The frame :data:`WIDTH_IN` wide that shows every point of ``shown`` (K x 2) with :data:`MARGIN_IN` to
        spare."""
        uv = turn(shown, degrees)
        lo, hi = uv.min(axis=0), uv.max(axis=0)
        width, margin = int(round(WIDTH_IN * DPI)), MARGIN_IN * DPI
        px_per_m = (width - 2 * margin) / (hi[0] - lo[0])
        height = int(math.ceil((hi[1] - lo[1]) * px_per_m + 2 * margin))
        return cls(degrees, lo[0] - margin / px_per_m, hi[1] + margin / px_per_m, px_per_m, (width, height))

    def pixels(self, xy: np.ndarray, scale: int = 1) -> np.ndarray:
        """Map points (K x 2) as pixel positions (column, row) in the image drawn at ``scale`` times :data:`DPI`."""
        uv = turn(xy, self.degrees)
        return np.column_stack([uv[:, 0] - self.u0, self.v0 - uv[:, 1]]) * self.px_per_m * scale

    def inches(self, xy: Sequence[float]) -> List[float]:
        """A map point as inches from the image's lower left corner, as ``figures/fig1.tex`` places its labels."""
        col, row = self.pixels(np.asarray(xy, dtype=np.float64)[None])[0]
        return [round(col / DPI, 3), round((self.size[1] - row) / DPI, 3)]


def floor_layer(frame: PlanFrame, plan: Mapping, sightings: int, seconds: float, structure: np.ndarray) -> np.ndarray:
    """The floor plan's cells and the structure (K x 3: x, y, height above the floor) over them, drawn at
    :data:`SUPERSAMPLE` (float RGB): every pixel is carried back into the map, coloured by the cell it falls in, and
    greyed by the structure counted over it (module docstring)."""
    width, height = frame.size[0] * SUPERSAMPLE, frame.size[1] * SUPERSAMPLE
    cols, rows = np.meshgrid(np.arange(width, dtype=np.float32) + 0.5, np.arange(height, dtype=np.float32) + 0.5)
    scale = frame.px_per_m * SUPERSAMPLE
    uv = np.stack([frame.u0 + cols / scale, frame.v0 - rows / scale], axis=-1).reshape(-1, 2)
    xy = turn(uv, -frame.degrees).reshape(height, width, 2).astype(np.float32)
    del cols, rows, uv

    cells = np.asarray(plan["cells"], dtype=np.float64).reshape(-1, 5)
    ij = cells[:, :2].astype(int)
    first = ij.min(axis=0)
    grid = np.zeros(tuple(ij.max(axis=0) - first + 1), dtype=np.uint8)            # 0 unmeasured, 1 measured, 2 covered
    grid[ij[:, 0] - first[0], ij[:, 1] - first[1]] = np.where(covered_cells(plan, sightings, seconds), 2, 1)
    i = np.floor(xy[..., 0] / plan["cell"]).astype(int) - first[0]
    j = np.floor(xy[..., 1] / plan["cell"]).astype(int) - first[1]
    inside = (i >= 0) & (i < grid.shape[0]) & (j >= 0) & (j < grid.shape[1])
    kind = np.zeros(i.shape, dtype=np.uint8)
    kind[inside] = grid[i[inside], j[inside]]
    image = np.full((height, width, 3), 255.0, dtype=np.float32)
    image[kind == 1], image[kind == 2] = MEASURED, COVERED

    levels, corner = structure_levels(structure)
    across = ((xy[..., 1] - corner[1]) / DENSITY_BIN - 0.5).astype(np.float32)      # the levels' columns run along y
    down = ((xy[..., 0] - corner[0]) / DENSITY_BIN - 0.5).astype(np.float32)
    grey = cv2.remap(levels, across, down, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)[..., None]
    return image * (1 - grey) + np.asarray(STRUCTURE, dtype=np.float32) * grey


def _width(points: float) -> int:
    """A line width in points as whole pixels of the supersampled image."""
    return max(1, int(round(points / 72 * DPI * SUPERSAMPLE)))


def _polyline(image: np.ndarray, frame: PlanFrame, xy: np.ndarray, colour, points: float, closed: bool = False) -> None:
    pts = np.round(frame.pixels(xy, SUPERSAMPLE) * 16).astype(np.int32)        # four fractional bits
    cv2.polylines(image, [pts], closed, colour, _width(points), cv2.LINE_AA, shift=4)


def draw(frame: PlanFrame, base: np.ndarray, views: Views, fans: Sequence[int], best: int, footprint: np.ndarray,
         nearest: Tuple[int, np.ndarray]) -> np.ndarray:
    """The plan (uint8 RGB at :data:`DPI`): the floor layer ``base``, the fans of the frames ``fans`` (the frame
    ``best``, the one that showed most of the object, stronger and on top), the object's ``footprint`` (K x 2), the
    dashed line from the camera position ``nearest[0]`` to the footprint's nearest point ``nearest[1]``, and the path
    from a start dot to an end square."""
    image = np.clip(base, 0, 255).astype(np.uint8)
    order = [k for k in fans if k != best] + [best]
    for k in order:
        shade, alpha = image.copy(), BEST_FAN_ALPHA if k == best else FAN_ALPHA
        cv2.fillPoly(shade, [np.round(frame.pixels(views.fans[k], SUPERSAMPLE) * 16).astype(np.int32)], PATH,
                     cv2.LINE_AA, shift=4)
        image = cv2.addWeighted(shade, alpha, image, 1 - alpha, 0)
    for k in order:
        _polyline(image, frame, views.fans[k], PATH, BEST_FAN_PT if k == best else FAN_PT, closed=True)
    _polyline(image, frame, footprint, BOX, BOX_PT, closed=True)

    start, end = np.asarray(views.positions[nearest[0]][:2], dtype=np.float64), nearest[1]
    dash = DASH_PT / 72 * DPI / frame.px_per_m                                     # metres of one dash
    length = float(np.linalg.norm(end - start))
    for a in np.arange(0.0, length, 2 * dash):
        _polyline(image, frame, np.vstack([start + (end - start) * a / length,
                                           start + (end - start) * min(a + dash, length) / length]), BOX, NEAREST_PT)

    path = np.asarray([p[:2] for p in views.positions], dtype=np.float64)
    _polyline(image, frame, path, (255, 255, 255), CASING_PT)
    _polyline(image, frame, path, PATH, PATH_PT)
    r = MARK_PT / 72 * DPI * SUPERSAMPLE
    (sx, sy), (ex, ey) = frame.pixels(path[[0, -1]], SUPERSAMPLE)
    edge = _width(PATH_PT / 2)
    cv2.circle(image, (int(round(sx * 16)), int(round(sy * 16))), int(round(r * 16)), (255, 255, 255),
               -1, cv2.LINE_AA, shift=4)
    cv2.circle(image, (int(round(sx * 16)), int(round(sy * 16))), int(round((r - edge) * 16)), PATH, -1, cv2.LINE_AA,
               shift=4)
    cv2.rectangle(image, (int(round((ex - r) * 16)), int(round((ey - r) * 16))),
                  (int(round((ex + r) * 16)), int(round((ey + r) * 16))), (255, 255, 255), -1, cv2.LINE_AA, shift=4)
    cv2.rectangle(image, (int(round((ex - r + edge) * 16)), int(round((ey - r + edge) * 16))),
                  (int(round((ex + r - edge) * 16)), int(round((ey + r - edge) * 16))), PATH, -1, cv2.LINE_AA, shift=4)
    return cv2.resize(image, frame.size, interpolation=cv2.INTER_AREA)


def footprint_of(box) -> np.ndarray:
    """The annotated box seen from above: the outline of its corners laid on the floor (K x 2)."""
    return cv2.convexHull(box.corners()[:, :2].astype(np.float32)).reshape(-1, 2).astype(np.float64)


def nearest_on(polygon: np.ndarray, point: Sequence[float]) -> Tuple[float, np.ndarray]:
    """``(distance, nearest point)`` from ``point`` to a closed ``polygon`` (K x 2) along the floor; 0 and the point
    itself when it lies inside."""
    p = np.asarray(point, dtype=np.float64)[:2]
    if cv2.pointPolygonTest(polygon.astype(np.float32), (float(p[0]), float(p[1])), False) >= 0:
        return 0.0, p
    a, b = polygon, np.roll(polygon, -1, axis=0)
    t = np.clip(np.einsum("ij,ij->i", p - a, b - a) / np.einsum("ij,ij->i", b - a, b - a), 0.0, 1.0)
    candidates = a + t[:, None] * (b - a)
    distances = np.linalg.norm(candidates - p, axis=1)
    k = int(np.argmin(distances))
    return float(distances[k]), candidates[k]


@dataclass
class Measured:
    """The heavy part of the figure, read from the scan: ``views`` of the frames, the fused points between
    :data:`STRUCTURE_LOW` and the top of :data:`CUT` above the ``floor`` (``structure``, K x 3: x, y and height above
    the floor), and how many points the fused cloud holds."""

    views: Views
    structure: np.ndarray
    floor: float
    points: int


def measure(scan_dir: Path, state: dict, box) -> Measured:
    """Read the scan's frames as the scene run read them (module docstring)."""
    from absence import face_samples
    from arkitscenes import frames
    from cognitus_spatial.profiles import physical

    profile = physical(state["profile"])
    views = Views()
    points, _ = fuse(views.read(frames(scan_dir, state["every_s"]), profile.depth_range, profile.noise,
                                face_samples(box.centre, box.size, box.rotation)))
    if len(views.stamps) != state["frames"]:
        raise ValueError(f"{scan_dir.name}: {len(views.stamps)} frames read, the scene run read {state['frames']}")
    floor = floor_height(points, min(p[2] for p in views.positions))
    height = points[:, 2] - floor
    band = (height >= STRUCTURE_LOW) & (height <= CUT[1])
    structure = np.column_stack([points[band, :2], height[band]]).astype(np.float64)
    return Measured(views, structure, floor, len(points))


def decisions(state: dict, labels: Sequence[str], word: str, by_meaning: Optional[Callable[[str], Sequence[str]]],
              explored_at: float) -> dict:
    """The "where is the" question about ``word`` decided as the layer decides, without the coverage gate and with it
    at ``explored_at``, and the named search for the word (None when the memory held its kind and none was made;
    ``found`` false when no keyframe holds it): the hit's keyframe (its number, of ``keyframes``, and time), label,
    confidence, the key it is taken as and where it lies (the map object's place, or the place its view measured)."""
    from cognitus_cognition.answerability import decide
    from cognitus_cognition.answerability import ROBOT_ACTIONS
    from layer import measured_scene
    from truth import templates

    if "views" not in state:
        raise ValueError("the state keeps no keyframes for the named search")
    question = dict(templates(word))["where is the"]
    scenes = {gate: measured_scene(state, labels, by_meaning, k) for gate, k in (("without_gate", 0.0),
                                                                                ("with_gate", explored_at))}
    out: dict = {"question": f"Where is the {word}?", "explored_at": explored_at,
                 "explored": scenes["with_gate"].explored()}
    for gate, scene in scenes.items():
        d = decide(question, scene, ROBOT_ACTIONS)
        out[gate] = {"act": d.act, "reason": d.reason, "word": d.word, "objects": list(d.keys)}
    scene = scenes["without_gate"]
    if word not in scene.searched:
        out["search"] = None
        return out
    hit = scene.searched[word]
    out["search"] = {"word": word, "keyframes": len(state["views"]), "found": hit is not None}
    if hit is not None:
        place = scene.found[hit["key"]] if hit["key"] in scene.found else state["objects"][hit["key"]]
        out["search"].update(hit, position=place["position"])
    return out


def search_place(search: Optional[dict], footprint: np.ndarray, t0: float) -> Optional[dict]:
    """The search's record with its hit's time from the first frame read (``t_s``) and its distance along the floor
    from the object's ``footprint`` (0 inside it; None when its view measured no place)."""
    if not search or not search["found"]:
        return search
    place = search["position"]
    return dict(search, t_s=round(search["t"] - t0, 1),
                footprint_m=None if place is None else round(nearest_on(footprint, place)[0], 2))


def figure(measured: Measured, plan: Mapping, sightings: int, seconds: float, box, row: Mapping, out: Path) -> dict:
    """Draw the plan and the inset into ``out`` from what :func:`measure` read; returns the figure's own numbers and
    label places for ``fig1.json``.  The frame that showed most of the object must show what the absence report
    says (``row``)."""
    views = measured.views
    best = int(np.argmax(views.shares))
    if round(views.shares[best], 3) != row["best_share"]:
        raise ValueError(f"the frames show {views.shares[best]:.3f} of the object, the report {row['best_share']}")
    footprint = footprint_of(box)
    reach = [nearest_on(footprint, p) for p in views.positions]
    closest = int(np.argmin([d for d, _ in reach]))
    fans = views.fan_frames()

    cells = np.asarray(plan["cells"], dtype=np.float64).reshape(-1, 5)[:, :2] * plan["cell"]
    corners = np.vstack([cells + offset for offset in ((0, 0), (plan["cell"], 0), (0, plan["cell"]),
                                                       (plan["cell"], plan["cell"]))])
    path = np.asarray([p[:2] for p in views.positions], dtype=np.float64)
    shown = np.vstack([corners, path, footprint, *(views.fans[k] for k in fans)])
    in_cut = measured.structure[measured.structure[:, 2] >= CUT[0], :2]
    frame = PlanFrame.around(shown, plan_turn(wall_angle(in_cut), shown, box.centre[:2]))
    image = draw(frame, floor_layer(frame, plan, sightings, seconds, measured.structure), views, fans, best,
                 footprint, (closest, reach[closest][1]))
    out.mkdir(parents=True, exist_ok=True)
    save_pdf(out / "fig1_scan.pdf", image)
    save_pdf(out / "fig1_view.pdf", np.ascontiguousarray(views.best_image[..., ::-1]))

    t0 = views.stamps[0]
    outline = turn(footprint, frame.degrees)                    # the footprint's bounds as the plan shows them
    outline = turn(np.array([outline.min(axis=0), outline.max(axis=0)]), -frame.degrees)
    return {
        "object": {"nearest_camera_m": round(reach[closest][0], 2), "best_frame_s": round(views.stamps[best] - t0, 1)},
        "plan": {
            "width_in": round(frame.size[0] / DPI, 3), "height_in": round(frame.size[1] / DPI, 3),
            "in_per_m": round(frame.px_per_m / DPI, 4), "turn_deg": round(frame.degrees, 1),
            "object_in": [frame.inches(corner) for corner in (outline.min(axis=0), outline.max(axis=0))],
            "nearest_in": [frame.inches(path[closest]), frame.inches(reach[closest][1])],
            "fans_every_s": FAN_EVERY, "fans_s": [round(views.stamps[k] - t0, 1) for k in fans],
            "cut_m": list(CUT), "structure_from_m": STRUCTURE_LOW,
        },
    }



def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scan", type=Path)
    ap.add_argument("states", type=Path)
    ap.add_argument("absence", type=Path)
    ap.add_argument("--label", required=True, help="the annotated object, as arkitscenes.boxes names it")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--calibration", type=Path, default=CALIBRATION, help="the coverage threshold's calibration")
    ap.add_argument("--models", type=Path, default=REPO / "models")
    ap.add_argument("--config", type=Path, default=REPO / "src/cognitus_perception/config/perception.yaml")
    args = ap.parse_args(argv)
    from arkitscenes import boxes
    from cognitus_spatial.object_map import ObjectMapConfig
    from cognitus_spatial.profiles import physical
    from coverage_threshold import certified
    from scene import name_matcher
    from scene import scene_coverage
    from truth import WORDS

    scan = args.scan.name
    state = json.loads((args.states / f"{scan}.json").read_text())
    labels = [line for line in (args.states / "labels.txt").read_text().splitlines() if line]
    plan, cfg = state["floor_plan"], ObjectMapConfig()
    found = [b for b in boxes(args.scan) if b.label == args.label]
    rows = [r for r in json.loads(args.absence.read_text())["objects"]
            if r["scene"] == scan and r["label"] == args.label]
    if len(found) != 1 or len(rows) != 1:
        raise ValueError(f"{scan}: {len(found)} boxes and {len(rows)} report rows labelled {args.label!r}")
    box, row = found[0], rows[0]
    if row.get("cause") not in ("never shown", "shown briefly"):
        raise ValueError(f"{scan} {args.label}: the views showed it long enough ({row.get('cause')})")

    word = WORDS["arkitscenes"][args.label]
    decided = decisions(state, labels, word, name_matcher(args.config, args.models), certified(args.calibration))
    measured = measure(args.scan, state, box)
    own = figure(measured, plan, cfg.confirm_sightings, cfg.confirm_s, box, row, args.out)
    decided["search"] = search_place(decided["search"], footprint_of(box), measured.views.stamps[0])
    record = {
        "scan": scan, "frames": state["frames"],
        "span_s": round(measured.views.stamps[-1] - measured.views.stamps[0], 1), "every_s": state["every_s"],
        "trusted_range_m": list(physical(state["profile"]).depth_range), "objects_in_map": len(state["objects"]),
        "cells_measured": len(plan["cells"]),
        "cells_covered": int(covered_cells(plan, cfg.confirm_sightings, cfg.confirm_s).sum()),
        "coverage": round(scene_coverage(state), 4),
        "object": {"label": args.label, "word": word,
                   **{k: row[k] for k in ("cause", "frames_shown", "seconds_shown", "best_share",
                                          "footprint_covered")}, **own["object"]},
        "floor_m": round(measured.floor, 3), "points": measured.points, "plan": own["plan"],
        **decided,
    }
    (args.out / "fig1.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
