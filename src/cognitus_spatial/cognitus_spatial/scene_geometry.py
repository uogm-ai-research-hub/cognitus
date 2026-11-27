"""Geometry of one RGB-D frame for physical reasoning (srm-v3).

Everything here lives on the *grid*: every second pixel of the registered
depth image, back-projected to metres in the camera optical frame.  The module
turns a frame and the detector's masks into

* surface normals (box-smoothed points, central differences over two grid
  steps, kept only where the four neighbours two steps away are
  depth-continuous with the centre; the 5x5 smoothing before reaches four
  steps, so a normal beside a depth edge can still mix both sides: srm-v4
  keeps no normal within two grid steps of a depth edge, srm-v3 keeps the
  reference's behaviour);
* the **structure layer**: horizontal levels (floor, table tops, shelves) and
  vertical planes (walls, cabinet fronts) found by voting, as connected
  segments;
* **object points**: each mask eroded by 2 px, intersected with valid depth,
  on the grid (the un-eroded mask when fewer than 20 points remain), with the
  per-object summaries the relations read (bearings, plan hull, a thinned
  point set, the lower boundary);
* the **region map**: detected objects (a pixel claimed by several masks goes
  to the smallest box) plus the structure surfaces that no object owns, each
  with its depth-layer core (the depth-continuous part of the region).

Every function reproduces the frozen reference prototypes of the method
(``physlib``, ``robust``, ``rel_lib``) decision for decision; loops over
pixels, columns and components are vectorised.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

from . import kernels

STRIDE = 2
EPS = 0.05                      # m: contact / order tolerance of the method


# --------------------------------------------------------------------------- grid and normals
@dataclass
class Grid:
    """The back-projected stride-2 grid of one frame."""

    X: np.ndarray                    # (h, w, 3) points in metres, NaN where depth is missing
    ok: np.ndarray                   # (h, w) valid depth
    K: np.ndarray
    n: Optional[np.ndarray] = None   # (h, w, 3) unit normals towards the camera, NaN where none

    @property
    def shape(self) -> Tuple[int, int]:
        return self.ok.shape

    @property
    def Z(self) -> np.ndarray:
        return self.X[..., 2]


def back_project(depth: np.ndarray, K: np.ndarray) -> Grid:
    """The stride-2 grid of a depth image in metres (NaN = no reading)."""
    H, W = depth.shape
    v, u = np.mgrid[0:H:STRIDE, 0:W:STRIDE]
    z = depth[v, u].astype(np.float64)
    ok = np.isfinite(z) & (z > 0.0)                 # a zero is no reading, never a point at the camera centre
    z = np.where(ok, z, np.nan)
    X = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], axis=-1)
    return Grid(X, ok, np.asarray(K, np.float64))


def normals(X: np.ndarray, ok: np.ndarray, k: int = 2, win: int = 5) -> np.ndarray:
    """Unit normals (towards the camera) from box-smoothed points, central differences over +-k grid steps."""
    Xs = np.empty_like(X)
    w = np.maximum(cv2.blur(ok.astype(np.float64), (win, win)), 1e-9)
    for c in range(3):
        Xs[..., c] = cv2.blur(np.where(ok, X[..., c], 0.0), (win, win)) / w
    kernels.capped_threads()
    return kernels.grid_normals(Xs, X, ok, k)


# --------------------------------------------------------------------------- gravity-aligned frames
def egocentric_axes(up: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(up, right, forward): right = the camera x axis levelled, forward = up x right."""
    up = np.asarray(up, float) / np.linalg.norm(up)
    ex = np.array([1.0, 0.0, 0.0])
    r = ex - (ex @ up) * up
    r /= np.linalg.norm(r)
    return up, r, np.cross(up, r)


def wall_axes(up: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(forward, right) of the structure layer's wall-azimuth histogram (camera z levelled)."""
    ez = np.array([0.0, 0.0, 1.0])
    f = ez - (ez @ up) * up
    f /= np.linalg.norm(f)
    return f, np.cross(f, up)


def horizontal_basis(up: np.ndarray) -> np.ndarray:
    """3 x 2 orthonormal basis of the horizontal plane (plan coordinates of the support tests)."""
    helper = np.array([1.0, 0, 0]) if abs(up[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(up, helper)
    e1 /= np.linalg.norm(e1)
    return np.stack([e1, np.cross(up, e1)], axis=1)


# --------------------------------------------------------------------------- structure layer
@dataclass
class Surface:
    """A structure segment: a horizontal level or a vertical plane (normal . X = offset)."""

    kind: str                    # "H" (horizontal level) or "V" (vertical plane)
    normal: np.ndarray
    offset: float
    height: float                # level height along up (NaN for vertical planes)
    size: int                    # grid points of the segment


def _peaks(values: np.ndarray, bin_w: float, min_count: float, min_sep: float) -> List[float]:
    if values.size == 0:
        return []
    lo, hi = values.min(), values.max()
    nb = max(1, int(np.ceil((hi - lo) / bin_w)) + 1)
    hist = np.bincount(((values - lo) / bin_w).astype(int), minlength=nb)
    sm = ndimage.gaussian_filter1d(hist.astype(float), 1.0)
    order = np.argsort(-sm)
    taken: List[int] = []
    sep = int(round(min_sep / bin_w))
    for b in order[: int((sm >= min_count).sum())]:
        if sm[b] < min_count:
            break
        if any(abs(b - t) <= sep for t in taken):
            continue
        taken.append(int(b))
    return [lo + (b + 0.5) * bin_w for b in taken]


def _fit_plane(P: np.ndarray) -> Tuple[np.ndarray, float]:
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    n = vt[-1]
    return n, float(n @ c)


def structure(grid: Grid, up: np.ndarray, horiz_deg: float = 15.0, vert_deg: float = 15.0, min_pts: int = 60,
              tol_k: float = 3.0, tol_min: float = 0.015) -> Tuple[np.ndarray, List[Surface]]:
    """Planar support levels (horizontal) and vertical planes as connected segments on the grid.

    Returns the segment grid (-1 = none) and the surfaces in segment order.
    """
    X, n, ok = grid.X, grid.n, grid.ok
    H, W = ok.shape
    kernels.capped_threads()
    h, cu, tol, upward, flat_ok, vertical = kernels.structure_fields(
        X, n, ok, up, np.cos(np.deg2rad(horiz_deg)), np.cos(np.deg2rad(horiz_deg + 10)),
        np.sin(np.deg2rad(vert_deg)), tol_min, tol_k)
    # Candidate points, gathered once: a vertical plane's normal lies within 10 deg of horizontal and a member's
    # normal within vert_deg + 10 deg of the plane's, so a member's normal is within vert_deg + 20 deg of
    # horizontal (half a degree of margin; the exact test is applied to every candidate).
    Xf, nf, tolf = X.reshape(-1, 3), n.reshape(-1, 3), tol.reshape(-1)
    ih, iv = kernels.structure_candidates(ok, flat_ok, cu, np.sin(np.deg2rad(vert_deg + 20.5)))
    Xh, th, nh = kernels.gather_points(ih, Xf, tolf, nf)
    Xv, tv, nv = kernels.gather_points(iv, Xf, tolf, nf)
    seg = -np.ones(H * W, np.int64)                 # flat grids
    claimed = np.zeros(H * W, bool)
    pos = -np.ones(H * W, np.int64)
    surfaces: List[Surface] = []
    candidates = []
    uy, ux = np.nonzero(upward)
    h_up = h[uy, ux]
    for hk in _peaks(h_up, 0.01, min_pts, 0.04):
        sel = np.abs(h_up - hk) <= 0.03
        if sel.sum() < min_pts:
            continue
        nk, dk = _fit_plane(X[uy[sel], ux[sel]])
        if nk @ up < 0:
            nk, dk = -nk, -dk
        if nk @ up < np.cos(np.deg2rad(10.0)):
            nk, dk = up, hk
        candidates.append((hk, nk, dk, kernels.plane_members(ih, Xh, th, nh, nk, dk, 0.0, False, claimed, False)))
    for hk, nk, dk, member in sorted(candidates, key=lambda t: t[0]):
        for size in kernels.claim_components(member, claimed, seg, pos, W, min_pts, len(surfaces)):
            surfaces.append(Surface("H", nk, dk, hk, size))
    vy, vx = np.nonzero(vertical)
    if vy.size == 0:
        return seg.reshape(H, W), surfaces
    f, r = wall_axes(up)
    Xvert = X[vy, vx]
    nhor = n[vy, vx] - cu[vy, vx][:, None] * up
    psi = np.arctan2(nhor @ r, nhor @ f)
    vp = vy * W + vx
    near_cos = np.cos(np.deg2rad(vert_deg + 10))
    for dpsi in _peaks(np.mod(psi, 2 * np.pi), np.deg2rad(2.0), min_pts, np.deg2rad(10.0)):
        nd = np.cos(dpsi) * f + np.sin(dpsi) * r
        pick = kernels.free_in_direction(psi, vp, claimed, dpsi, np.deg2rad(10.0))
        if pick.size < min_pts:
            continue
        Xs = Xvert[pick]
        off_sel = Xs @ nd
        if not off_sel.size:
            continue
        for rho in _peaks(off_sel, 0.02, min_pts, 0.06):
            band = np.abs(off_sel - rho) <= 0.04
            if band.sum() < min_pts:
                continue
            nk, dk = _fit_plane(Xs[band])
            if nk @ nd < 0:
                nk, dk = -nk, -dk
            if abs(nk @ up) > np.sin(np.deg2rad(10.0)):
                nk, dk = nd, rho
            member = kernels.plane_members(iv, Xv, tv, nv, nk, dk, near_cos, True, claimed, True)
            for size in kernels.claim_components(member, claimed, seg, pos, W, min_pts, len(surfaces)):
                surfaces.append(Surface("V", nk, dk, float("nan"), size))
    return seg.reshape(H, W), surfaces


# --------------------------------------------------------------------------- object points
TRIM_PX = 2
N_MIN = 20
VOXEL = 0.02
N_MAX = 1500
BASE_ROWS = (2, 4)


@dataclass
class ObjectPoints:
    """Point summary of one detected object (None when it has fewer than 20 points)."""

    P: np.ndarray                   # points (camera frame), row-major grid order
    th: np.ndarray                  # bearing of every point about the vertical through the camera
    h: np.ndarray                   # height along up
    T: Tuple[float, float]          # bearing interval [Q05, Q95]
    tc: float                       # median bearing
    hull: Optional[np.ndarray]      # plan-view hull vertices (l, d) of the trimmed points
    hrng: np.ndarray                # horizontal range of every point
    S: np.ndarray                   # 2-cm voxel-thinned point set (<= 1,500 points) for proximity
    lo3: np.ndarray
    hi3: np.ndarray
    cols: np.ndarray                # lower boundary: (bearing, hidden) per grid column
    _grid3: Optional[tuple] = field(default=None, repr=False)

    def grid3(self, cell: float) -> tuple:
        """The proximity set bucketed in cubic cells of side ``cell``."""
        if self._grid3 is None:
            self._grid3 = tuple(kernels.hash_grid3(self.S, cell))
        return self._grid3


def object_points(grid: Grid, mask: np.ndarray, box: Tuple[int, int, int, int],
                  axes: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]) -> Optional[ObjectPoints]:
    """Summary of one object from its full-resolution mask and mask box (x0, y0, x1, y1); ``axes`` = (up, right,
    forward) or None without gravity (then only the camera-frame points and the proximity set are filled)."""
    idx, g, gy0, gx0 = kernels.object_grid_points(mask, grid.ok, np.asarray(box, np.int64), TRIM_PX, N_MIN)
    if len(idx) < N_MIN:
        return None
    return summarise(grid, idx, g, gy0, gx0, axes)


def proximity_set(P: np.ndarray) -> np.ndarray:
    """The 2-cm voxel-thinned point set (at most ``N_MAX`` points, evenly spaced in grid order) for proximity."""
    S = P[kernels.first_in_voxel(P, VOXEL)]
    if len(S) > N_MAX:
        S = S[np.linspace(0, len(S) - 1, N_MAX).astype(int)]
    return S


def summarise(grid: Grid, idx: np.ndarray, g: np.ndarray, gy0: int, gx0: int,
              axes: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]], S: Optional[np.ndarray] = None,
              lower_boundary=kernels.lower_boundary_cols) -> ObjectPoints:
    """The summary of an object's grid points ``idx`` (flat, row-major), ``g`` their grid mask over the mask box
    placed at grid row / column gy0, gx0; ``S``: its proximity set (thinned from the points when None)."""
    P = grid.X.reshape(-1, 3)[idx]
    if S is None:
        S = proximity_set(P)
    if axes is None:
        nan = float("nan")
        return ObjectPoints(P, np.zeros(0), np.zeros(0), (nan, nan), nan, None, np.zeros(0), S,
                            S.min(axis=0), S.max(axis=0), np.zeros((0, 2)))
    up, r, f = axes
    lat, d, h = kernels.plan_frame(P, up, r, f)
    th = np.arctan2(lat, d)
    qs = [kernels.quantile_fast(th, q) for q in (0.05, 0.5, 0.95)]
    lq = [kernels.quantile_fast(lat, q) for q in (0.02, 0.98)]
    dq = [kernels.quantile_fast(d, q) for q in (0.02, 0.98)]
    keep = (lat >= lq[0]) & (lat <= lq[1]) & (d >= dq[0]) & (d <= dq[1])
    hull = None
    if keep.sum() >= 3:
        pts = np.column_stack([lat[keep], d[keep]])
        pts = pts[kernels.outside_octagon(pts[:, 0], pts[:, 1], 1e-9)]     # interior points are never vertices
        try:
            hull = pts[ConvexHull(pts).vertices]
        except Exception:                   # degenerate (collinear) footprint: no hull, as in the reference
            hull = None
    return ObjectPoints(P, th, h, (qs[0], qs[2]), qs[1], hull, np.hypot(lat, d), S, S.min(axis=0), S.max(axis=0),
                        lower_boundary(g, gy0, gx0, grid.Z, grid.X, r, f, BASE_ROWS[0], BASE_ROWS[1], EPS))


# --------------------------------------------------------------------------- region map
@dataclass
class RegionMap:
    """Regions on the grid: 1..n_objects are detections, the rest structure surfaces (0 = unlabelled)."""

    labels: np.ndarray                     # (h, w) int region id
    n_objects: int
    surface_of: Dict[int, int]             # region id -> index into the structure surfaces
    core: np.ndarray                       # (h, w) int: region id on its depth-layer core, else 0

    @property
    def n_regions(self) -> int:
        return self.n_objects + len(self.surface_of)


class RegionIndex:
    """Flat (row-major) grid indices of every region's pixels and of its depth-layer core."""

    def __init__(self, labels: np.ndarray, core: np.ndarray):
        self.n_regions = int(labels.max()) if labels.size else 0
        self._full = kernels.group_by_label(labels.ravel(), self.n_regions)
        self._core = kernels.group_by_label(core.ravel(), self.n_regions)

    @property
    def core_groups(self) -> Tuple[np.ndarray, np.ndarray]:
        """(order, offsets) of the core pixels grouped by region."""
        return self._core

    @staticmethod
    def _get(group, k: int) -> Optional[np.ndarray]:
        order, offsets = group
        a, b = offsets[k], offsets[k + 1]
        return order[a:b] if b > a else None

    def ids(self) -> range:
        return range(1, self.n_regions + 1)

    def pixels(self, k: int) -> Optional[np.ndarray]:
        """All grid pixels of region k (None when it has none)."""
        return self._get(self._full, k)

    def core_pixels(self, k: int) -> Optional[np.ndarray]:
        """The depth-layer core of region k (None when it has no valid depth)."""
        return self._get(self._core, k)


def resolve_ownership(masks: Sequence[np.ndarray], boxes: Sequence[Sequence[float]]) -> np.ndarray:
    """Object label grid: a grid pixel claimed by several masks goes to the smallest box."""
    area = [max(1.0, (b[2] - b[0]) * (b[3] - b[1])) for b in boxes]
    lab = np.zeros(masks[0].shape, np.int64) if masks else None
    taken = None
    for i in np.argsort(area):
        m = masks[i]
        if taken is None:
            taken = np.zeros_like(m)
        mm = m & ~taken
        lab[mm] = i + 1
        taken |= mm
    return lab


def region_map(grid: Grid, masks_grid: Sequence[np.ndarray], boxes: Sequence[Sequence[float]],
               seg: np.ndarray, surfaces: Sequence[Surface]) -> RegionMap:
    """Detections plus the structure surfaces not owned by detected objects."""
    labels, n_obj, surface_of = region_labels(grid, masks_grid, boxes, seg, surfaces)
    return RegionMap(labels, n_obj, surface_of, depth_cores(grid, labels))


def region_labels(grid: Grid, masks_grid: Sequence[np.ndarray], boxes: Sequence[Sequence[float]],
                  seg: np.ndarray, surfaces: Sequence[Surface]) -> Tuple[np.ndarray, int, Dict[int, int]]:
    """(label grid, number of objects, region id -> surface index) of the region map."""
    labels = (resolve_ownership(masks_grid, boxes) if len(masks_grid)
              else np.zeros(grid.shape, np.int64))
    n_obj = len(masks_grid)
    owned = labels > 0
    surface_of: Dict[int, int] = {}
    if surfaces:
        on_seg = seg >= 0
        total = np.bincount(seg[on_seg], minlength=len(surfaces))
        mine = np.bincount(seg[on_seg & owned], minlength=len(surfaces))
        lut = np.zeros(len(surfaces), np.int64)
        nid = n_obj
        for s in range(len(surfaces)):
            if mine[s] > 0.5 * total[s]:
                continue
            nid += 1
            lut[s] = nid
            surface_of[nid] = s
        free = on_seg & ~owned
        labels[free] = lut[seg[free]]
    return labels, n_obj, surface_of


def depth_cores(grid: Grid, labels: np.ndarray, min_share: float = 0.10, a: float = 0.02, b: float = 0.02
                ) -> np.ndarray:
    """Depth-layer core of every region: its 4-neighbour depth-continuity components (neighbours differ by
    <= a + b z) holding >= 10 % of the region's valid points, else its largest component."""
    lab = np.where(grid.ok, labels, 0)
    return kernels.depth_layer_cores(lab, grid.Z, int(labels.max()) if labels.size else 0, min_share, a, b)


def ground_plane_regions(regions: "RegionIndex", grid: Grid, up: np.ndarray, h_min: float,
                         min_pts: int = 30) -> Tuple[set, Optional[Tuple[np.ndarray, float]]]:
    """Ground root: the lowest upward-facing region lying at least ``h_min`` below the camera, plus the other
    upward-facing regions on its plane that are at least a quarter of its size.  Empty without a floor."""
    Xf = grid.X.reshape(-1, 3)
    order, offsets = regions.core_groups
    cnt, n_ok, n_up, med = kernels.ground_candidate_stats(order, offsets, Xf, grid.n.reshape(-1, 3), up,
                                                          np.cos(np.deg2rad(20)), min_pts)
    cand = [(float(med[k]), k) for k in regions.ids()
            if cnt[k] >= min_pts and n_ok[k] >= min_pts and n_up[k] / n_ok[k] >= 0.5 and med[k] <= -h_min]
    if not cand:
        return set(), None
    h0, k0 = min(cand)
    P0 = Xf[regions.core_pixels(k0)]
    c = P0.mean(axis=0)
    _, _, vt = np.linalg.svd(P0 - c, full_matrices=False)
    nrm, d = vt[-1], float(vt[-1] @ c)
    if nrm @ up < 0:
        nrm, d = -nrm, -d
    if nrm @ up < np.cos(np.deg2rad(15)):
        nrm, d = up, h0
    ground = {k0}
    for _, k in cand:
        if k != k0 and cnt[k] >= 0.25 * cnt[k0] and \
                kernels.share_on_plane(regions.core_pixels(k), Xf, nrm, d, EPS) >= 0.5:
            ground.add(k)
    return ground, (nrm, d)

