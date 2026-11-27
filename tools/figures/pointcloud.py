"""Point-cloud figures of real measured scenes: the renderer behind figure 1 of
``papers/04-measurement-grounded-abstention`` and ``papers/05-hierarchical-object-naming`` and behind the stills of the
presentation videos.

The abstention method decides from a robot's measured scene whether to answer a question, ask which object is meant,
correct a false premise or decline; the naming method names tracked objects only as specifically as the evidence allows.
Their figures show the measured scene itself as a 3D point cloud, the objects a decision is about in the colour of its
outcome (:data:`PALETTE`: a held premise green, a failed one red, an undecided one grey) and the rest of the room in
grey, so that colour carries the decision and nothing else.

:func:`fuse` back-projects recorded RGB-D frames (``tools/scenes/rgbd.py``) into one coloured cloud averaged over a
voxel grid, leaving out the mixed pixels that float between an object and what lies behind it.  :func:`render` draws
a cloud from a perspective :class:`Camera` (:func:`look_at`) with numpy and OpenCV only, the same bytes for the same
input:

* splats: every point is a camera-facing square or disc of one world size, so its size on the screen follows its
  depth, and a z-buffer keeps the nearest point at each pixel;
* eye-dome lighting (C. Boucheny, PhD thesis, Grenoble, 2009; the shading of CloudCompare and Potree, with Potree's
  constants): every pixel is darkened by how far its screen neighbours lie in front of it in log depth, which shows
  the shape of surfaces without their normals; it reads the depth smoothed within each surface, so neither the flat
  splats nor the sensor's depth steps draw lines of their own;
* supersampling: everything is drawn at ``supersample`` times the output size and averaged down, the anti-aliasing;
* overlays (:class:`Lines`): 3D box edges (:func:`box_edges`), a camera's path (:func:`polyline`) and camera frustums
  (:func:`frustum`), hidden where a nearer surface covers them or drawn on top.

:func:`save_png` and :func:`save_pdf` write the result; the PDF embeds the raster unresampled at 300 dpi for LaTeX.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# the outcome a point's object stands for (``classes`` of :func:`render`); NEUTRAL is the rest of the scene
NEUTRAL, HELD, FAILED, UNDECIDED = 0, 1, 2, 3

# Okabe and Ito's colour-blind safe set ("Color Universal Design", 2002): bluish green and vermillion stay apart for
# protan, deutan and tritan viewers, and each outcome colour keeps a WCAG contrast of at least 3:1 against both
# themes' backgrounds over its whole texture range (``test_pointcloud.py`` checks both)
PALETTE = {HELD: (0, 158, 115), FAILED: (213, 94, 0), UNDECIDED: (128, 128, 128)}

# Rec. 709 luma weights: the brightness of a point's colour, used to grey the rest of the scene
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


@dataclass(frozen=True)
class Theme:
    """How a figure looks on its medium: the page, the grey of the room behind the highlighted objects, and how much
    of an object's own shading its outcome colour keeps."""
    background: Tuple[int, int, int]    # RGB of the empty canvas
    rest: Tuple[float, float]           # the grey band (sRGB, 0 to 1) the unhighlighted scene's luma is mapped into
    texture: Tuple[float, float]        # brightness factor of a highlighted point at luma 0 and at luma 1


# light for print (the white page), dark for video stills (the studio's background, ``tools/studio/render.py``).  The
# rest bands keep at least 0.1 away from the undecided grey over its texture range (0.38 to 0.50 light, 0.50 to 0.65
# dark) so grey reads as an outcome, not as the room; the texture factors only move a highlighted point away
# from the background, so the object's own shading never lowers its contrast with the page.
THEMES = {
    "light": Theme((255, 255, 255), (0.64, 0.94), (0.75, 1.0)),
    "dark": Theme((9, 12, 20), (0.16, 0.40), (1.0, 1.3)),
}

NEAR = 0.01               # metres: points and line ends closer to the eye than this are clipped
EDL_NEIGHBOURS = 8        # screen neighbours on a circle around each pixel (Potree, CloudCompare)
EDL_GAIN = 300.0          # Potree's scale from mean log2-depth difference to shading exponent
EDL_BACKGROUND = 100.0    # Potree's response of an empty pixel beside a point: the cloud's dark silhouette
SURFACE_STEP = 0.02       # depth step between neighbouring pixels, relative to the depth, that still counts as one
                          # surface: a depth sensor's noise and quantisation (under 1 % at room range) and the splat
                          # staircase stay below it, the gap between two objects lies above it
LINE_SAMPLES_PER_PX = 2   # depth tests per pixel along an overlay line, finer than one pixel so no gap slips through
LINE_SHIFT = 4            # fractional bits of OpenCV's line coordinates: lines placed to 1/16 of a pixel
MERGE_ROWS = 1_000_000    # voxels held before fuse merges them: bounds its memory to about 60 MB a million voxels
KEY_BITS = 21             # bits per axis of a voxel key: 2^21 voxels a side, 21 km at 1 cm
SEED = 0                  # fixed seed of the subsample above max_points, so a figure renders the same every time
MAX_INDEX = 2 ** 24       # float32 holds every integer below this exactly: the z-buffer's index limit


def _pose(pose: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """The rotation (3 x 3) and translation of a pose ``x y z qx qy qz qw`` (``RGBDFrame.pose``)."""
    t = np.asarray(pose[:3], dtype=np.float64)
    x, y, z, w = np.asarray(pose[3:7], dtype=np.float64) / np.linalg.norm(pose[3:7])
    rotation = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return rotation, t


# --- the cloud ---------------------------------------------------------------------------------------------------

def _on_surface(depth: np.ndarray, support: int) -> np.ndarray:
    """The measured pixels that lie on a surface: at least ``support`` of their eight neighbours measured within
    :data:`SURFACE_STEP` of their depth.  A mixed pixel at an object's edge averages the object and what lies behind
    it, so it floats between the two with few neighbours on either; a pixel inside a surface has eight, one on its
    edge five, one in its corner three.  ``support`` 0 keeps every measured pixel."""
    measured = np.isfinite(depth) & (depth > 0)
    if support <= 0:
        return measured
    height, width = depth.shape
    padded = np.pad(np.where(measured, depth, np.nan), 1, constant_values=np.nan)
    count = np.zeros(depth.shape, dtype=np.int8)
    with np.errstate(invalid="ignore"):                         # NaN neighbours compare False: not support
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx or dy:
                    near = padded[1 + dy:1 + dy + height, 1 + dx:1 + dx + width]
                    count += np.abs(near - depth) < SURFACE_STEP * depth
    return measured & (count >= support)


def _back_project(frame, support: int) -> Tuple[np.ndarray, np.ndarray]:
    """The pixels of a frame on a surface (:func:`_on_surface`) as points (N x 3, float64) in the map, or in the
    camera's optical frame when the frame has no pose, with their RGB colours (N x 3, uint8)."""
    depth = frame.depth_m
    if depth.shape != frame.bgr.shape[:2]:
        raise ValueError("depth must be registered to the colour image")
    fx, _, cx, _, fy, cy = frame.camera_matrix[:6]
    v, u = np.nonzero(_on_surface(depth, support))
    z = depth[v, u].astype(np.float64)
    xyz = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=1)
    if frame.pose is not None:
        rotation, translation = _pose(frame.pose)
        xyz = xyz @ rotation.T + translation
    return xyz, frame.bgr[v, u, ::-1]


def _reduce(keys: np.ndarray, xyz: np.ndarray, rgb: np.ndarray, count: np.ndarray) -> Tuple[np.ndarray, ...]:
    """Rows that share a voxel key summed into one: the sorted keys, the sums of position and colour, the counts."""
    uniq, inverse = np.unique(keys, return_inverse=True)
    n = len(uniq)
    xyz_sum = np.stack([np.bincount(inverse, xyz[:, i], n) for i in range(3)], axis=1)
    rgb_sum = np.stack([np.bincount(inverse, rgb[:, i], n) for i in range(3)], axis=1)
    return uniq, xyz_sum, rgb_sum, np.bincount(inverse, count, n)


def _merge(blocks: List[Tuple[np.ndarray, ...]]) -> Tuple[np.ndarray, ...]:
    """Blocks of voxel sums (:func:`_reduce`) as one, voxels met in several blocks summed."""
    return _reduce(*(np.concatenate(parts) for parts in zip(*blocks)))


def fuse(frames: Iterable, every: int = 1, voxel: float = 0.01, max_points: int = 2_000_000,
         support: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """One coloured cloud from recorded RGB-D frames (``tools/scenes/rgbd.RGBDFrame``): points (N x 3, float32) and
    their RGB colours (N x 3, uint8).

    Every ``every``-th frame is back-projected with its camera matrix; frames with a pose land in the map, a frame
    without one stays in its camera's optical frame, so it must be the only frame used.  Mixed pixels at depth edges,
    which float between an object and what lies behind it, are left out (``support``, :func:`_on_surface`).  Points
    that fall into one cube of side ``voxel`` metres are averaged into one (position and colour), which evens the
    density between near and far surfaces and averages the depth noise of overlapping frames; ``voxel`` 0 keeps
    every pixel.  Frames are read one at a time, so a long recording never sits in memory.  Above ``max_points`` a
    fixed random subset is kept, the same for the same input."""
    blocks: List[Tuple[np.ndarray, ...]] = []
    rows, used, unposed, offset = 0, 0, False, 0
    for k, frame in enumerate(frames):
        if k % every:
            continue
        if used and (unposed or frame.pose is None):
            raise ValueError("a frame without a pose sits in its own camera frame: fuse it alone")
        unposed = frame.pose is None
        used += 1
        xyz, rgb = _back_project(frame, support)
        if voxel > 0:
            q = np.floor(xyz / voxel).astype(np.int64) + (1 << (KEY_BITS - 1))
            if q.min(initial=0) < 0 or q.max(initial=0) >= 1 << KEY_BITS:
                raise ValueError(f"the scene spans more than 2^{KEY_BITS} voxels of {voxel} m")
            keys = (q[:, 0] << (2 * KEY_BITS)) | (q[:, 1] << KEY_BITS) | q[:, 2]
        else:
            keys = np.arange(offset, offset + len(xyz), dtype=np.int64)
            offset += len(xyz)
        blocks.append(_reduce(keys, xyz, rgb, np.ones(len(xyz))))
        rows += len(blocks[-1][0])
        if rows > MERGE_ROWS:
            blocks = [_merge(blocks)]
            rows = len(blocks[0][0])
    if not used:
        raise ValueError("no frame to fuse")
    _, xyz_sum, rgb_sum, count = _merge(blocks)
    points = (xyz_sum / count[:, None]).astype(np.float32)
    colours = np.rint(rgb_sum / count[:, None]).astype(np.uint8)
    if len(points) > max_points:
        keep = np.sort(np.random.default_rng(SEED).choice(len(points), max_points, replace=False))
        points, colours = points[keep], colours[keep]
    return points, colours


# --- the camera --------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Camera:
    """Where a figure is seen from: the rotation that takes the cloud's axes to the camera's optical frame (x right,
    y down, z forward, as ``RGBDFrame.pose``), the eye in the cloud's frame, and the horizontal field of view."""
    rotation: np.ndarray
    eye: np.ndarray
    fov_deg: float = 60.0

    def optical(self, points: np.ndarray) -> np.ndarray:
        """``points`` (N x 3) in the camera's optical frame."""
        return (np.asarray(points, dtype=np.float64) - self.eye) @ self.rotation.T


def look_at(eye: Sequence[float], target: Sequence[float], up: Sequence[float], fov_deg: float = 60.0) -> Camera:
    """A camera at ``eye`` looking at ``target``, ``up`` pointing up the image (+z for a map, -y for a cloud in a
    camera's own optical frame)."""
    eye = np.asarray(eye, dtype=np.float64)
    forward = np.asarray(target, dtype=np.float64) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.asarray(up, dtype=np.float64))
    if np.linalg.norm(right) < 1e-9:
        raise ValueError("up must not point along the view")
    right /= np.linalg.norm(right)
    return Camera(np.stack([right, np.cross(forward, right), forward]), eye, fov_deg)


def intrinsics(fov_deg: float, size: Tuple[int, int]) -> np.ndarray:
    """The camera matrix of an image of ``size`` (width, height) whose width spans ``fov_deg`` degrees: square
    pixels, the principal point at the centre, pixel centres at integer coordinates (OpenCV's convention)."""
    width, height = size
    f = 0.5 * width / np.tan(np.radians(fov_deg) / 2)
    return np.array([[f, 0.0, (width - 1) / 2], [0.0, f, (height - 1) / 2], [0.0, 0.0, 1.0]])


# --- overlays ----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Lines:
    """Straight 3D segments drawn over a cloud in one colour: ``segments`` (S x 2 x 3) in the cloud's frame, RGB
    ``colour``, ``width`` in output pixels, and whether a nearer surface hides them (``occluded``) or they are drawn
    on top of everything."""
    segments: np.ndarray
    colour: Tuple[int, int, int]
    width: float = 2.0
    occluded: bool = True


def box_edges(centre: Sequence[float], size: Sequence[float], rotation: Optional[np.ndarray] = None) -> np.ndarray:
    """The twelve edges (12 x 2 x 3) of a box of ``size`` (its three side lengths) at ``centre``, turned by
    ``rotation`` (box axes to the cloud's frame; none for a box along the cloud's axes)."""
    signs = np.array([[(i >> a & 1) * 2 - 1 for a in range(3)] for i in range(8)], dtype=np.float64)
    turn = np.eye(3) if rotation is None else np.asarray(rotation, dtype=np.float64)
    corners = np.asarray(centre, dtype=np.float64) + (signs * np.asarray(size, dtype=np.float64) / 2) @ turn.T
    # two corners share an edge when their sign patterns differ in exactly one axis
    pairs = [(i, i | 1 << a) for i in range(8) for a in range(3) if not i >> a & 1]
    return np.stack([corners[[i, j]] for i, j in pairs])


def polyline(points: Sequence[Sequence[float]]) -> np.ndarray:
    """A path through ``points`` (K x 3), such as a camera's trajectory, as its K - 1 segments."""
    p = np.asarray(points, dtype=np.float64)
    return np.stack([p[:-1], p[1:]], axis=1)


def frustum(camera_matrix: Sequence[float], image_size: Tuple[int, int], pose: Optional[Sequence[float]] = None,
            depth: float = 0.2) -> np.ndarray:
    """A camera drawn as the pyramid its image sees, cut ``depth`` metres in front of it: the eight edges
    (8 x 2 x 3) from the optical centre to the image corners and around the image.  ``camera_matrix`` and ``pose``
    as an ``RGBDFrame`` holds them; no pose places the camera at the origin of its own optical frame."""
    fx, _, cx, _, fy, cy = camera_matrix[:6]
    width, height = image_size
    image = [(-0.5, -0.5), (width - 0.5, -0.5), (width - 0.5, height - 0.5), (-0.5, height - 0.5)]
    corners = np.array([[(u - cx) * depth / fx, (v - cy) * depth / fy, depth] for u, v in image])
    apex = np.zeros(3)
    if pose is not None:
        rotation, translation = _pose(pose)
        corners = corners @ rotation.T + translation
        apex = translation
    return np.stack([np.stack([apex, c]) for c in corners] + [corners[[i, (i + 1) % 4]] for i in range(4)])


# --- rendering ---------------------------------------------------------------------------------------------------

def _disc(r: int) -> List[Tuple[int, int]]:
    """A disc of radius ``r`` pixels as the fewest centred rectangles (half width, half height) whose union it is:
    an erosion by each rectangle is separable and fast, a disc-shaped kernel is not."""
    reach = (r + 0.5) ** 2                      # half a pixel of slack rounds the small discs
    half = [int(np.sqrt(reach - dy * dy)) for dy in range(r + 1)]
    return [(half[dy], dy) for dy in range(r + 1) if dy == r or half[dy] > half[dy + 1]]


def _splat(u: np.ndarray, v: np.ndarray, radius: np.ndarray, shape: Tuple[int, int], round_: bool) -> np.ndarray:
    """The z-buffer: for each pixel the index of the nearest point whose splat covers it, -1 where none does.

    Points arrive sorted nearest first, so an index orders depth and the z-test is a minimum over indices.  Their
    splat radii (integer pixels) then fall with depth, so points of one radius are a contiguous run: each run is
    drawn as single pixels (the nearest wins a shared pixel), spread over its splat by a minimum filter (an
    erosion) and merged into the buffer by the minimum again."""
    height, width = shape
    best = np.full(shape, np.inf, dtype=np.float32)
    if not len(radius):
        return np.full(shape, -1, dtype=np.int32)
    starts = np.r_[0, np.flatnonzero(np.diff(radius)) + 1]
    for a, b in zip(starts, np.r_[starts[1:], len(radius)]):
        r = int(radius[a])
        ui, vi = u[a:b], v[a:b]
        x0, x1 = int(ui.min()) - r, int(ui.max()) + r + 1
        y0, y1 = int(vi.min()) - r, int(vi.max()) + r + 1
        if x1 <= 0 or y1 <= 0 or x0 >= width or y0 >= height:
            continue
        work = np.full((y1 - y0, x1 - x0), np.inf, dtype=np.float32)
        cells, first = np.unique((vi - y0) * (x1 - x0) + (ui - x0), return_index=True)
        work.ravel()[cells] = (a + first).astype(np.float32)
        if r:
            spread = None
            for half_w, half_h in (_disc(r) if round_ else [(r, r)]):
                kernel = np.ones((2 * half_h + 1, 2 * half_w + 1), dtype=np.uint8)
                eroded = cv2.erode(work, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=float(np.inf))
                spread = eroded if spread is None else np.minimum(spread, eroded)
            work = spread
        cx0, cy0 = max(x0, 0), max(y0, 0)
        cx1, cy1 = min(x1, width), min(y1, height)
        region = best[cy0:cy1, cx0:cx1]
        np.minimum(region, work[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0], out=region)
    best[best >= MAX_INDEX] = -1
    return best.astype(np.int32)


def _eye_dome(depth: np.ndarray, radius_px: float, strength: float, smooth_px: int) -> np.ndarray:
    """The eye-dome shade (1 unshaded, towards 0 dark) of each pixel of a depth image (inf where empty).

    Each pixel compares its log2 depth with :data:`EDL_NEIGHBOURS` pixels on a circle of ``radius_px`` around it and
    sums by how much each neighbour lies in front of it; a plane facing the camera sums nothing, a pixel just behind
    an edge sums the step, and an empty pixel beside the cloud takes :data:`EDL_BACKGROUND` (the silhouette).

    Splats are flat, so a slanted surface reaches the depth buffer as a staircase, one step per splat, and a
    structured-light sensor adds steps of its own (its depth quantisation); EDL would draw every step as a line.  The
    log depth it reads is therefore first averaged by a tent filter about one splat wide (two boxes of
    2 ``smooth_px`` + 1 pixels), within a surface only: a pixel takes the average when that differs from its own by
    less than :data:`SURFACE_STEP`, so the edges between objects stay sharp.  The z-buffer itself is not smoothed."""
    has = np.isfinite(depth)
    log = np.zeros(depth.shape, dtype=np.float32)
    np.log2(depth, out=log, where=has)
    if smooth_px > 0:
        smooth, mass = log, has.astype(np.float32)               # log is 0 where empty: sums over measured pixels
        for _ in range(2):                                      # a box twice: a tent, at a cost free of its width
            smooth = cv2.blur(smooth, (2 * smooth_px + 1,) * 2)
            mass = cv2.blur(mass, (2 * smooth_px + 1,) * 2)
        smooth /= np.maximum(mass, np.float32(1e-6))
        del mass
        same = np.abs(smooth - log) < np.log2(1 + SURFACE_STEP)
        np.copyto(log, smooth, where=same & has)
        del smooth, same
    log[~has] = np.nan
    m = int(np.ceil(radius_px))
    padded = np.pad(log, m, constant_values=np.nan)
    del log
    height, width = depth.shape
    centre = padded[m:m + height, m:m + width]
    response = np.zeros(depth.shape, dtype=np.float32)
    beside = np.zeros(depth.shape, dtype=np.uint8)              # measured neighbours of each pixel
    for k in range(EDL_NEIGHBOURS):
        angle = 2 * np.pi * k / EDL_NEIGHBOURS
        dx, dy = int(round(radius_px * np.cos(angle))), int(round(radius_px * np.sin(angle)))
        near = padded[m + dy:m + dy + height, m + dx:m + dx + width]
        step = centre - near                                    # NaN where either pixel is empty
        response += np.fmax(step, 0, out=step)                  # fmax drops the NaN: an empty pair adds nothing
        beside += np.isfinite(near)
    empty = ~has
    response[empty] = EDL_BACKGROUND * beside[empty]
    response *= -strength * EDL_GAIN / EDL_NEIGHBOURS
    return np.exp(response, out=response)


def _point_colours(colours: np.ndarray, classes: Optional[np.ndarray], theme: Theme) -> np.ndarray:
    """Each point's drawn colour (N x 3, float32 0 to 255): its measured colour without classes; with them, the rest
    of the scene greyed into the theme's band and each highlighted point its outcome's colour, shaded by its own
    brightness so the object keeps its measured texture."""
    rgb = colours.astype(np.float32)
    if classes is None:
        return rgb
    classes = np.asarray(classes)
    if classes.shape != (len(rgb),):
        raise ValueError("one class per point")
    unknown = set(np.unique(classes).tolist()) - {NEUTRAL, *PALETTE}
    if unknown:
        raise ValueError(f"unknown classes {sorted(unknown)}")
    luma = rgb @ LUMA / 255
    lo, hi = theme.rest
    out = np.repeat((255 * (lo + (hi - lo) * luma))[:, None], 3, axis=1)
    dark, light = theme.texture
    for cls, colour in PALETTE.items():
        sel = classes == cls
        out[sel] = np.asarray(colour, dtype=np.float32) * (dark + (light - dark) * luma[sel, None])
    return np.clip(out, 0, 255)


def _clip_param(start: np.ndarray, delta: np.ndarray, lo: Sequence[float], hi: Sequence[float]) -> Tuple[float, ...]:
    """The part [s0, s1] of the screen segment ``start + s * delta`` (s in 0..1) inside a rectangle (Liang and
    Barsky), empty when s0 > s1."""
    s0, s1 = 0.0, 1.0
    for axis in range(2):
        for p, q in ((-delta[axis], start[axis] - lo[axis]), (delta[axis], hi[axis] - start[axis])):
            if p == 0:
                if q < 0:
                    return 1.0, 0.0
            elif p < 0:
                s0 = max(s0, q / p)
            else:
                s1 = min(s1, q / p)
    return s0, s1


def _visible_runs(a: np.ndarray, b: np.ndarray, k: np.ndarray, depth: Optional[np.ndarray], shape: Tuple[int, int],
                  margin: float) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """The visible pieces of one segment (optical frame) as screen end points in OpenCV's fixed point: clipped to
    the near plane and the canvas, then, with a ``depth`` buffer, tested every half pixel and cut where a surface
    lies more than ``margin`` metres in front of it."""
    if a[2] < NEAR and b[2] < NEAR:
        return []
    if a[2] < NEAR:
        a = a + (b - a) * (NEAR - a[2]) / (b[2] - a[2])
    elif b[2] < NEAR:
        b = b + (a - b) * (NEAR - b[2]) / (a[2] - b[2])
    pa = k[:2, :2] @ (a[:2] / a[2]) + k[:2, 2]
    pb = k[:2, :2] @ (b[:2] / b[2]) + k[:2, 2]
    height, width = shape
    s0, s1 = _clip_param(pa, pb - pa, (-1.0, -1.0), (width, height))
    if s0 > s1:
        return []
    n = int(np.ceil(np.linalg.norm(pb - pa) * (s1 - s0) * LINE_SAMPLES_PER_PX)) + 1
    s = np.linspace(s0, s1, n)
    xy = pa + s[:, None] * (pb - pa)
    visible = np.ones(n, dtype=bool)
    if depth is not None:
        z = 1 / ((1 - s) / a[2] + s / b[2])        # 1 / depth is linear along a projected segment
        px = np.clip(np.floor(xy + 0.5).astype(np.int64), 0, [width - 1, height - 1])
        visible = z <= depth[px[:, 1], px[:, 0]] + margin
    edges = np.flatnonzero(np.diff(np.r_[False, visible, False].astype(np.int8)))
    fixed = np.rint(xy * (1 << LINE_SHIFT)).astype(np.int64)
    return [(tuple(fixed[i].tolist()), tuple(fixed[j - 1].tolist())) for i, j in zip(edges[::2], edges[1::2])]


def render(points: np.ndarray, colours: np.ndarray, camera: Camera, size: Tuple[int, int],
           classes: Optional[np.ndarray] = None, lines: Sequence[Lines] = (), theme: str = "light",
           point_size: float = 0.015, round_splats: bool = True, supersample: int = 2, edl_strength: float = 1.0,
           edl_radius: float = 1.4, max_splat_px: float = 8.0, occlusion_margin: float = 0.03) -> np.ndarray:
    """A cloud (``points`` N x 3, RGB ``colours`` N x 3 uint8) seen by ``camera`` as an RGB image of ``size``
    (width, height), uint8.

    ``point_size`` is a splat's side or diameter in metres, a little over the spacing of neighbouring points so the
    splats close the gaps between them and no more, which keeps edges sharp (about 1.5 voxels of :func:`fuse`; a
    single frame's one-pixel registration cracks need about twice its pixel footprint); on the screen a splat is
    clamped to ``max_splat_px`` output pixels of radius, so points right in front of the eye do not swamp the image.

    ``classes`` (one per point: :data:`NEUTRAL` or a key of :data:`PALETTE`) greys the scene and colours the
    highlighted objects.  ``edl_strength`` 0 turns eye-dome lighting off; ``edl_radius`` is its neighbour distance in
    output pixels (Potree's defaults).  ``lines`` are drawn after the shading, each hidden where a surface lies more
    than ``occlusion_margin`` metres in front of it (splats are flat and depth sensors are noisy by about a
    centimetre at room range, so a line on a surface must not vanish into it) or on top of everything."""
    style = THEMES[theme]
    width, height = size[0] * supersample, size[1] * supersample
    k = intrinsics(camera.fov_deg, (width, height))
    f = k[0, 0]

    cam = camera.optical(points)
    front = np.flatnonzero(cam[:, 2] > NEAR)
    cam = cam[front]
    z = cam[:, 2]
    u = f * cam[:, 0] / z + k[0, 2]
    v = f * cam[:, 1] / z + k[1, 2]
    radius = np.minimum(0.5 * point_size * f / z, max_splat_px * supersample)
    inside = np.flatnonzero((u > -radius - 1) & (u < width + radius) & (v > -radius - 1) & (v < height + radius))
    keep = inside[np.argsort(z[inside], kind="stable")]       # nearest first: the z-buffer's order
    if len(keep) >= MAX_INDEX:
        raise ValueError(f"at most {MAX_INDEX} points in view")
    order = front[keep]                                        # the same points' rows in the input
    u, v, z, radius = u[keep], v[keep], z[keep], radius[keep]
    smooth_px = max(1, int(round(np.median(radius)))) if len(radius) else 1   # one typical splat, for EDL

    index = _splat(np.floor(u + 0.5).astype(np.int64), np.floor(v + 0.5).astype(np.int64),
                   np.floor(radius).astype(np.int64), (height, width), round_splats)
    covered = index >= 0
    hit = index[covered]
    depth = np.full((height, width), np.inf, dtype=np.float32)
    depth[covered] = z[hit]

    drawn = _point_colours(np.asarray(colours)[order], None if classes is None else np.asarray(classes)[order], style)
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:] = style.background
    image[covered] = np.rint(drawn).astype(np.uint8)[hit]
    del hit
    if edl_strength > 0:
        shade = _eye_dome(depth, edl_radius * supersample, edl_strength, smooth_px)
        for c in range(3):                                      # one channel at a time keeps the float copies small
            image[..., c] = np.rint(image[..., c] * shade)

    for item in lines:
        segments = camera.optical(np.asarray(item.segments, dtype=np.float64).reshape(-1, 3)).reshape(-1, 2, 3)
        thickness = max(1, int(round(item.width * supersample)))
        colour = tuple(int(c) for c in item.colour)
        for a, b in segments:
            for p, q in _visible_runs(a, b, k, depth if item.occluded else None, (height, width), occlusion_margin):
                cv2.line(image, p, q, colour, thickness, cv2.LINE_AA, LINE_SHIFT)

    if supersample == 1:
        return image
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


# --- files -------------------------------------------------------------------------------------------------------

def save_png(path: Path, image: np.ndarray) -> None:
    """An RGB image as a PNG file."""
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise OSError(f"could not write {path}")


def save_pdf(path: Path, image: np.ndarray, dpi: int = 300) -> None:
    """An RGB image as a one-page PDF whose page is the image at ``dpi``, ready for ``\\includegraphics`` at its
    natural size.  The raster is embedded pixel for pixel and losslessly (Flate); the file is written directly, since
    a page that only shows one image needs five small objects, and a plotting library rounds its placement to whole
    points, which resamples it."""
    height, width = image.shape[:2]
    page = [f"{n * 72 / dpi:g}" for n in (width, height)]            # PDF measures in points, 72 to the inch
    pixels = zlib.compress(np.ascontiguousarray(image, dtype=np.uint8).tobytes())
    content = f"q {page[0]} 0 0 {page[1]} 0 0 cm /Im0 Do Q".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page[0]} {page[1]}] "
         f"/Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>").encode(),
        (f"<< /Type /XObject /Subtype /Image /Width {width} /Height {height} /ColorSpace /DeviceRGB "
         f"/BitsPerComponent 8 /Filter /FlateDecode /Length {len(pixels)} >>\nstream\n").encode()
        + pixels + b"\nendstream",
        f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")         # the second line marks the file as binary
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode()
    Path(path).write_bytes(bytes(out))
