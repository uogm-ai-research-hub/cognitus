"""Geometry of srm-v4 (:mod:`srm4`): what srm-v4 measures differently from srm-v3 (:mod:`scene_geometry`, which it
otherwise reuses).

* **Normals**: the depth gate follows the surface's own slope (an inverse-depth second difference), so a floor
  seen at a grazing angle keeps its normals; no normal is kept within two grid steps of a depth edge,
  where the 5 x 5 smoothing window reaches across it.
* **Depth-layer cores**: slope-aware continuity; a detected object keeps its dominant layer and the layers
  overlapping it in depth, so background or a nearer occluder inside the mask is not part of it.
* **Ground root**: the plane the upward-facing candidate regions agree on (the most points within EPS of it), with
  no upward-facing surface more than 2 EPS below it, and the plane's own offset for H0.
* **Object points**: the object's own depth layer (the principled definition; srm-v3's plain mask, the mask
  without mixed pixels at depth edges and the depth-owned mask ring stay selectable as comparators for the
  offline measurement), and a lower boundary read along the slope of the surface below it.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from . import kernels, kernels4
from .scene_geometry import (EPS, N_MIN, TRIM_PX, Grid, ObjectPoints, RegionIndex, RegionMap, Surface,
                             proximity_set, region_labels, summarise)

NORMAL_GATE = (0.03, 0.05)          # srm-v3's tolerance of the normal gate, a + b z (m)
CORE_GATE = (0.02, 0.02)            # srm-v3's tolerance of depth-layer continuity, a + b z (m)
CORE_SHARE = 0.10                   # a surface's layers holding at least this share are its core (srm-v3)
UP_COS = math.cos(math.radians(20.0))   # a normal within 20 deg of up faces up (srm-v3's ground test)
FLAT_COS = math.cos(math.radians(15.0))  # a fitted plane within 15 deg of up is horizontal (srm-v3)
MAX_INCIDENCE_TAN = math.tan(math.radians(79.0))   # mixed-pixel test: steepest surface between neighbours
RING_CELLS = 2                      # grid cells (4 px, one mask-prototype cell) of the contested mask ring
RING_HALF = 4                       # grid cells: half the reference window of the ring test (about 15 px)
RING_INNER_MIN = 10                 # inner pixels a mask needs for the ring test
RING_C0 = 0.01                      # m: allowance of the ring test
POINTS = ("core", "mask", "witness", "ring")


# --------------------------------------------------------------------------- normals and layers
def normals4(X: np.ndarray, ok: np.ndarray, slope_gate: bool = True, edge_band: bool = True, k: int = 2,
             win: int = 5) -> np.ndarray:
    """Unit normals (towards the camera) from box-smoothed points, central differences over +-k grid steps, with
    the slope-aware depth gate (``slope_gate``; srm-v3's otherwise) and no normal within win // 2 grid steps of a
    depth edge (``edge_band``)."""
    Xs = np.empty_like(X)
    w = np.maximum(cv2.blur(ok.astype(np.float64), (win, win)), 1e-9)
    for c in range(3):
        Xs[..., c] = cv2.blur(np.where(ok, X[..., c], 0.0), (win, win)) / w
    kernels.capped_threads()
    n, edge = kernels4.grid_normals4(Xs, X, ok, k, NORMAL_GATE[0], NORMAL_GATE[1], slope_gate)
    if edge_band:
        reach = 2 * (win // 2) + 1
        band = cv2.dilate(edge.astype(np.uint8), np.ones((reach, reach), np.uint8)).astype(bool)
        n[band] = np.nan
    return n


def layers(grid: Grid, labels: np.ndarray, n_objects: int, slope: bool = True) -> np.ndarray:
    """Depth-layer core of every region of a label grid (:func:`kernels4.depth_layers4`)."""
    lab = np.where(grid.ok, labels, 0)
    n_regions = int(labels.max()) if labels.size else 0
    return kernels4.depth_layers4(lab, grid.Z, n_regions, n_objects, CORE_SHARE, CORE_GATE[0], CORE_GATE[1], slope)


def region_map4(grid: Grid, masks_grid: Sequence[np.ndarray], boxes: Sequence[Sequence[float]],
                seg: np.ndarray, surfaces: Sequence[Surface], slope: bool = True, dominant: bool = True
                ) -> RegionMap:
    """srm-v3's region map with srm-v4's depth-layer cores: slope-aware continuity (``slope``), and an object's
    dominant layer as its core (``dominant``; srm-v3's share rule for every region otherwise)."""
    labels, n_obj, surface_of = region_labels(grid, masks_grid, boxes, seg, surfaces)
    return RegionMap(labels, n_obj, surface_of, layers(grid, labels, n_obj if dominant else 0, slope))


# --------------------------------------------------------------------------- ground root
def _plane(P: np.ndarray, up: np.ndarray, h: float) -> Tuple[np.ndarray, float]:
    """Least-squares plane (normal towards up, offset) of the points; ``up`` at height ``h`` when the fit leans
    more than 15 deg from up (as srm-v3)."""
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    nrm, d = vt[-1], float(vt[-1] @ c)
    if nrm @ up < 0:
        nrm, d = -nrm, -d
    if nrm @ up < FLAT_COS:
        nrm, d = np.asarray(up, float), h
    return nrm, d


def ground_plane_regions4(regions: RegionIndex, grid: Grid, up: np.ndarray, h_min: float, consensus: bool = True,
                          min_pts: int = 30) -> Tuple[Set[int], Optional[Tuple[np.ndarray, float]]]:
    """Ground root by plane consensus: among the upward-facing regions (srm-v3's candidates), every
    candidate's plane is scored by the candidate points lying within EPS of it; a plane with at least ``min_pts``
    upward-facing points more than 2 EPS below it is not the floor (a desk with the floor seen beneath it), nor one
    less than ``h_min`` below the camera by its own offset.  The best-supported plane (the lowest on a tie) is
    fitted again to every candidate point on it; the ground is its region plus the other candidates of at least a
    quarter of its size lying on it (srm-v3).  Without ``consensus``, srm-v3's root (the lowest candidate whose
    median height is at least ``h_min`` below the camera)."""
    from .scene_geometry import ground_plane_regions
    if not consensus:
        return ground_plane_regions(regions, grid, up, h_min, min_pts)
    Xf, nf = grid.X.reshape(-1, 3), grid.n.reshape(-1, 3)
    order, offsets = regions.core_groups
    cnt, n_ok, n_up, med = kernels.ground_candidate_stats(order, offsets, Xf, nf, up, UP_COS, min_pts)
    cand = [k for k in regions.ids() if cnt[k] >= min_pts and n_ok[k] >= min_pts and n_up[k] / n_ok[k] >= 0.5]
    if not cand:
        return set(), None
    points = {k: Xf[regions.core_pixels(k)] for k in cand}
    allP = np.concatenate([points[k] for k in cand])
    upward = grid.ok.ravel() & (np.nan_to_num(nf @ np.asarray(up, float), nan=-1.0) >= UP_COS)
    Xu = Xf[upward]
    best, best_key = None, None
    for k in cand:
        nrm, d = _plane(points[k], up, float(med[k]))
        if -d < h_min:                                   # the camera is less than h_min above this plane
            continue
        if int((Xu @ nrm - d < -2 * EPS).sum()) >= min_pts:
            continue                                     # an upward-facing surface lies below it
        support = int((np.abs(allP @ nrm - d) <= EPS).sum())
        key = (support, -float(med[k]))
        if best_key is None or key > best_key:
            best, best_key = (k, nrm, d), key
    if best is None:
        return set(), None
    k0, nrm, d = best
    on = allP[np.abs(allP @ nrm - d) <= EPS]
    if len(on) >= 3:
        nrm, d = _plane(on, nrm, d)
    ground = {k0}
    for k in cand:
        if k != k0 and cnt[k] >= 0.25 * cnt[k0] and \
                kernels.share_on_plane(regions.core_pixels(k), Xf, nrm, d, EPS) >= 0.5:
            ground.add(k)
    return ground, (nrm, d)


# --------------------------------------------------------------------------- object points
def mixed_cells(grid: Grid, noise: Tuple[float, float]) -> np.ndarray:
    """Grid cells that may be mixed pixels at a depth edge (:func:`kernels4.edge_cells`)."""
    return kernels4.edge_cells(grid.Z, grid.ok, float(grid.K[0, 0]), noise[0], noise[1], MAX_INCIDENCE_TAN)


def _grid_crop(grid: Grid, mask: np.ndarray, box: Tuple[int, int, int, int]) -> Tuple[np.ndarray, int, int]:
    """The object's grid mask with valid depth over its mask box's grid rows / columns (the crop of
    :func:`kernels.object_grid_points`), with its first grid row and column."""
    h, w = grid.shape
    gy0, gx0 = (box[1] + 1) // 2, (box[0] + 1) // 2
    gy1, gx1 = min(h, (box[3] + 1) // 2), min(w, (box[2] + 1) // 2)
    full = mask[2 * gy0:2 * gy1:2, 2 * gx0:2 * gx1:2] & grid.ok[gy0:gy1, gx0:gx1]
    return full, gy0, gx0


def own_cells(grid: Grid, mask: np.ndarray, box: Tuple[int, int, int, int], variant: str, slope: bool,
              noise: Tuple[float, float]) -> Tuple[np.ndarray, int, int]:
    """The grid cells of the mask box that are the object's own: its dominant depth layer (``core``) or the mask
    with the ring cells that the inner depths disown removed (``ring``)."""
    full, gy0, gx0 = _grid_crop(grid, mask, box)
    Z = grid.Z[gy0:gy0 + full.shape[0], gx0:gx0 + full.shape[1]]
    if variant == "core":
        own = kernels4.depth_layers4(full.astype(np.int64), Z, 1, 1, CORE_SHARE, CORE_GATE[0], CORE_GATE[1],
                                     slope) > 0
    else:
        side = 2 * RING_CELLS + 1
        inner = cv2.erode(full.astype(np.uint8), np.ones((side, side), np.uint8), borderValue=0).astype(bool)
        own = full if inner.sum() < RING_INNER_MIN else \
            kernels4.ring_owned(full, Z, inner, RING_HALF, noise[0], noise[1], RING_C0)
    return own, gy0, gx0


def object_points4(grid: Grid, mask: np.ndarray, box: Tuple[int, int, int, int],
                   axes: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]], variant: str = "core",
                   slope_layers: bool = True, slope_boundary: bool = True,
                   noise: Tuple[float, float] = (0.0011, 0.0016), mixed: Optional[np.ndarray] = None
                   ) -> Optional[ObjectPoints]:
    """srm-v3's object summary (:func:`scene_geometry.object_points`) on the object's own points: srm-v3's grid
    points (the mask eroded by 2 px, with depth) that lie in its own cells (``core`` / ``ring``, see
    :func:`own_cells`, with slope-aware layers when ``slope_layers``; srm-v3's set when fewer than 20 remain), all
    of them with a proximity set without mixed cells (``witness``; ``mixed`` = :func:`mixed_cells`), or srm-v3's
    (``mask``).  With ``slope_boundary`` the lower boundary is read along the slope of the surface below it."""
    if variant not in POINTS:
        raise ValueError(f"unknown object point set {variant!r}; known: {POINTS}")
    idx, g, gy0, gx0 = kernels.object_grid_points(mask, grid.ok, np.asarray(box, np.int64), TRIM_PX, N_MIN)
    if len(idx) < N_MIN:
        return None
    S = None
    if variant in ("core", "ring"):
        own, oy, ox = own_cells(grid, mask, box, variant, slope_layers, noise)
        W = grid.shape[1]
        sel = own[idx // W - oy, idx % W - ox]
        if sel.sum() >= N_MIN:
            idx = idx[sel]
            g = g & own[:g.shape[0], :g.shape[1]]
    elif variant == "witness" and mixed is not None:
        clean = ~mixed.ravel()[idx]
        if clean.sum() >= N_MIN:
            S = proximity_set(grid.X.reshape(-1, 3)[idx[clean]])
    lower = kernels4.lower_boundary_cols4 if slope_boundary else kernels.lower_boundary_cols
    return summarise(grid, idx, g, gy0, gx0, axes, S, lower)
