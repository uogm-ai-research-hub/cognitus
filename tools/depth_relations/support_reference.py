"""Physical support reference: which ground-truth object rests on which.

The relation oracle (:mod:`oracle`) replays the predicates on ground-truth
geometry, so it measures whether a rule is reproduced from detections; it
cannot say whether the rule is right.  This module answers the physical
question from ground-truth geometry and gravity alone, with no image-plane
rule and no threshold of the method in it, so it can score any ``on`` rule
on the same footing.

* **NYU Depth v2.**  Instance masks and the depth map give every object's 3D
  points.  Gravity is the normal of a plane fitted to the points labelled
  ``floor``.  Object A rests on object B when, at the height of A's base (its
  lowest points), B has points directly under at least ``MIN_COVERAGE`` of
  that base, and those points form a surface (not a line) within
  ``MAX_TILT_DEG`` of horizontal.  A's base must be visible: when most of
  A's lowest edge in the image has something nearer the camera right below
  it, that edge is where A disappears behind another object, not where it
  stands, and no support is claimed for A.  An object standing beside B on the floor fails, because what
  lies under its base is the floor; an object pushed against a wall fails,
  because the wall's surface there is vertical; a book on a shelf passes.
  Floor, walls and ceilings are never the object on top: the lowest visible
  edge of a wall behind a counter meets the counter top exactly as a resting
  base would, and only the class says it continues behind it.  This uses the
  dataset's labels, as the floor plane does; it is part of the reference, not
  of the method.  Frames with too little visible floor get no reference and
  are counted as not covered.
* **SUN RGB-D.**  The annotated 3D boxes are given in a gravity-aligned frame
  (z up).  A rests on B when A's bottom face is within ``BOX_CONTACT_M`` of
  B's top face and A's footprint overlaps B's by at least ``MIN_COVERAGE`` of
  A's footprint.

The tolerances are fixed in advance from the sensor and the annotation, not
fitted to any rule: the vertical contact tolerance is about three times the
Kinect depth noise at 3 m, the horizontal reach matches it, and the box
tolerance allows for the coarseness of hand-drawn 3D boxes.

The reference is three-valued.  Besides the support pairs it establishes, it
names the objects it cannot judge: objects with too few measured points, about
which it can say nothing, and objects whose base it cannot see, which it
cannot place on anything.  A pair involving them is undecided, and scoring
leaves it out for every rule alike, instead of counting it as "not on".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.spatial import cKDTree

Pair = Tuple[int, int]          # (index of the object on top, index of its support) in sample.gt_objects


@dataclass(frozen=True)
class SupportReference:
    """What the ground-truth geometry of one frame says about support.

    ``pairs`` are the (top, support) pairs it establishes.  ``unmeasured``
    objects have too little geometry to be judged at all; ``base_unseen``
    objects cannot be the object on top because their base is not visible.
    """

    pairs: FrozenSet[Pair]
    unmeasured: FrozenSet[int] = frozenset()
    base_unseen: FrozenSet[int] = frozenset()

    def decided(self, top: int, support: int) -> bool:
        """Whether the reference decides the pair (top on support) either way."""
        return (top not in self.unmeasured and support not in self.unmeasured
                and top not in self.base_unseen)

BASE_BAND_M = 0.02              # an object's base: its points within this height of its lowest point
CONTACT_M = 0.05                # vertical tolerance between a base point and a supporting point
REACH_M = 0.05                  # horizontal reach of a supporting point under a base point
MIN_COVERAGE = 0.30             # share of the base (or footprint) that must be supported
MAX_TILT_DEG = 30.0             # a supporting surface may tilt this far from horizontal
MIN_SURFACE_POINTS = 6          # points needed to fit the supporting surface
MIN_SURFACE_SPREAD = 0.25       # second over first principal spread: a surface, not a line
MAX_HIDDEN_BASE = 0.5           # share of an object's lowest edge that may be hidden by something nearer
BELOW_PX = 2                    # how far below the lowest edge to look for an occluder
MIN_BASE_POINTS = 8               # enough for a coverage decision on small objects (phones, cups)
MIN_FLOOR_POINTS = 500
FLOOR_INLIER_M = 0.02           # RANSAC inlier distance for the floor plane
FLOOR_ITERATIONS = 200
PIXEL_STRIDE = 2                # every second pixel in each direction
BOX_CONTACT_M = 0.10
FLOOR_NAMES = frozenset({"floor"})
STRUCTURE_NAMES = frozenset({"floor", "wall", "ceiling"})   # never the object on top


# ---------------------------------------------------------------------------
# NYU Depth v2: masks, depth and a floor plane
# ---------------------------------------------------------------------------

def _points(depth: np.ndarray, K: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Back-projected camera-frame points of the pixels in ``keep`` (every PIXEL_STRIDE-th)."""
    sub = np.zeros_like(keep)
    sub[::PIXEL_STRIDE, ::PIXEL_STRIDE] = True
    v, u = np.nonzero(keep & sub & np.isfinite(depth) & (depth > 0))
    z = depth[v, u].astype(np.float64)
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], axis=1)


def floor_frame(points: np.ndarray, seed: int = 0) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """``(up, origin)`` of the floor plane fitted to ``points``, ``up`` pointing at the camera side."""
    if len(points) < MIN_FLOOR_POINTS:
        return None
    rng = np.random.default_rng(seed)
    best_inliers = None
    for _ in range(FLOOR_ITERATIONS):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal /= norm
        inliers = np.abs((points - a) @ normal) < FLOOR_INLIER_M
        if best_inliers is None or inliers.sum() > best_inliers.sum():
            best_inliers = inliers
    if best_inliers is None or best_inliers.sum() < MIN_FLOOR_POINTS:
        return None
    on_plane = points[best_inliers]
    origin = on_plane.mean(axis=0)
    _, _, vt = np.linalg.svd(on_plane - origin, full_matrices=False)
    up = vt[-1]
    if up @ (-origin) < 0:          # the camera, at the origin of its frame, is above the floor
        up = -up
    return up, origin


def _horizontal_basis(up: np.ndarray) -> np.ndarray:
    helper = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(up, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    return np.stack([e1, e2], axis=1)            # 3 x 2


def support_pairs_from_masks(depth: np.ndarray, instance_mask: np.ndarray, gt_objects: Sequence[dict],
                             K: np.ndarray) -> Optional[SupportReference]:
    """The support reference of one NYU frame, or ``None`` when its floor is not visible enough."""
    floor = np.zeros(instance_mask.shape, dtype=bool)
    for obj in gt_objects:
        if str(obj.get("class_name", "")).strip().lower() in FLOOR_NAMES:
            floor |= instance_mask == obj.get("instance_id")
    frame = floor_frame(_points(depth, K, floor))
    if frame is None:
        return None
    up, origin = frame
    flat = _horizontal_basis(up)
    heights: Dict[int, np.ndarray] = {}
    plan: Dict[int, np.ndarray] = {}
    unmeasured: Set[int] = set()
    base_unseen: Set[int] = set()
    for idx, obj in enumerate(gt_objects):
        inst = obj.get("instance_id")
        if not isinstance(inst, int) or inst <= 0:
            unmeasured.add(idx)
            continue
        pts = _points(depth, K, instance_mask == inst)
        if len(pts) < MIN_BASE_POINTS:
            unmeasured.add(idx)
            continue
        rel = pts - origin
        heights[idx] = rel @ up
        plan[idx] = rel @ flat
    pairs: Set[Pair] = set()
    for a, h_a in heights.items():
        if str(gt_objects[a].get("class_name", "")).strip().lower() in STRUCTURE_NAMES:
            continue
        if _base_hidden(depth, instance_mask == gt_objects[a]["instance_id"]):
            base_unseen.add(a)
            continue
        low = np.percentile(h_a, 2.0)
        base = h_a <= low + BASE_BAND_M
        if base.sum() < MIN_BASE_POINTS:
            base_unseen.add(a)
            continue
        base_h, base_xy = h_a[base], plan[a][base]
        lo, hi = base_xy.min(axis=0) - REACH_M, base_xy.max(axis=0) + REACH_M
        for b, h_b in heights.items():
            if b == a:
                continue
            near = ((h_b >= base_h.min() - CONTACT_M) & (h_b <= base_h.max() + CONTACT_M)
                    & np.all(plan[b] >= lo, axis=1) & np.all(plan[b] <= hi, axis=1))
            if near.sum() == 0:
                continue
            tree = cKDTree(plan[b][near])
            cand_h = h_b[near]
            supported = 0
            contact: Set[int] = set()
            for xy, h in zip(base_xy, base_h):
                hits = [k for k in tree.query_ball_point(xy, REACH_M) if abs(cand_h[k] - h) <= CONTACT_M]
                if hits:
                    supported += 1
                    contact.update(hits)
            if supported >= MIN_COVERAGE * len(base_h) and _horizontal(plan[b][near], cand_h, contact):
                pairs.add((a, b))
    return SupportReference(frozenset(pairs), frozenset(unmeasured), frozenset(base_unseen))


def _horizontal(plan_xy: np.ndarray, h: np.ndarray, contact: Set[int]) -> bool:
    """Whether the contact points form a surface, not a line, within MAX_TILT_DEG of horizontal."""
    if len(contact) < MIN_SURFACE_POINTS:
        return False
    idx = np.fromiter(contact, dtype=int)
    pts = np.column_stack([plan_xy[idx], h[idx]])
    pts = pts - pts.mean(axis=0)
    _, spread, axes = np.linalg.svd(pts, full_matrices=False)
    if spread[0] <= 0 or spread[1] < MIN_SURFACE_SPREAD * spread[0]:
        return False
    return abs(axes[-1][2]) >= np.cos(np.deg2rad(MAX_TILT_DEG))


def _base_hidden(depth: np.ndarray, mask: np.ndarray) -> bool:
    """Whether most of the object's lowest image edge has something nearer right below it.

    For each image column of the object, the pixel BELOW_PX rows under its
    lowest pixel is compared with that lowest pixel: nearer by more than
    CONTACT_M means an occluder hides the object's continuation; outside the
    image means the base is cut off.  Either way the base is not seen.
    """
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return True
    lowest = {}
    for r, c in zip(rows, cols):
        if r > lowest.get(c, -1):
            lowest[c] = r
    hidden = 0
    for c, r in lowest.items():
        below = r + BELOW_PX
        if below >= depth.shape[0]:
            hidden += 1
            continue
        d_obj, d_below = depth[r, c], depth[below, c]
        if np.isfinite(d_obj) and np.isfinite(d_below) and d_below < d_obj - CONTACT_M:
            hidden += 1
    return hidden > MAX_HIDDEN_BASE * len(lowest)


# ---------------------------------------------------------------------------
# SUN RGB-D: gravity-aligned 3D boxes
# ---------------------------------------------------------------------------

def _clip(subject: List[np.ndarray], clipper: List[np.ndarray]) -> List[np.ndarray]:
    """Sutherland-Hodgman clipping of a convex polygon by a convex polygon (both counter-clockwise)."""
    out = list(subject)
    for i in range(len(clipper)):
        a, b = clipper[i], clipper[(i + 1) % len(clipper)]
        edge = b - a
        inside = lambda p: edge[0] * (p[1] - a[1]) - edge[1] * (p[0] - a[0]) >= 0  # noqa: E731
        current, out = out, []
        for j in range(len(current)):
            p, q = current[j], current[(j + 1) % len(current)]
            if inside(q):
                if not inside(p):
                    out.append(_intersection(p, q, a, b))
                out.append(q)
            elif inside(p):
                out.append(_intersection(p, q, a, b))
        if not out:
            break
    return out


def _intersection(p, q, a, b) -> np.ndarray:
    d1, d2 = q - p, b - a
    denom = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(denom) < 1e-12:
        return q
    t = ((a[0] - p[0]) * d2[1] - (a[1] - p[1]) * d2[0]) / denom
    return p + t * d1


def _area(poly: Sequence[np.ndarray]) -> float:
    if len(poly) < 3:
        return 0.0
    xy = np.asarray(poly)
    return 0.5 * abs(np.dot(xy[:, 0], np.roll(xy[:, 1], -1)) - np.dot(xy[:, 1], np.roll(xy[:, 0], -1)))


def _ccw_hull(points: np.ndarray) -> List[np.ndarray]:
    pts = sorted(map(tuple, np.unique(np.round(points, 6), axis=0)))
    if len(pts) < 3:
        return [np.asarray(p) for p in pts]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return [np.asarray(p) for p in lower[:-1] + upper[:-1]]


def support_pairs_from_world_boxes(gt_objects: Sequence[dict]) -> Optional[SupportReference]:
    """The support reference of one SUN RGB-D frame from its gravity-aligned boxes, or ``None`` without them."""
    boxes = {i: o["bbox_world"] for i, o in enumerate(gt_objects) if o.get("bbox_world")}
    if not boxes:
        return None
    unmeasured = frozenset(i for i in range(len(gt_objects)) if i not in boxes)
    hulls = {i: _ccw_hull(np.asarray(b["footprint"], dtype=np.float64)) for i, b in boxes.items()}
    pairs: Set[Pair] = set()
    for a, box_a in boxes.items():
        area_a = _area(hulls[a])
        if area_a <= 0:
            continue
        for b, box_b in boxes.items():
            if b == a or abs(box_a["z_min"] - box_b["z_max"]) > BOX_CONTACT_M:
                continue
            if _area(_clip(hulls[a], hulls[b])) >= MIN_COVERAGE * area_a:
                pairs.add((a, b))
    return SupportReference(frozenset(pairs), unmeasured)


# ---------------------------------------------------------------------------
# Dispatch and scoring
# ---------------------------------------------------------------------------

def support_pairs(sample) -> Optional[SupportReference]:
    """The physical support reference of a sample, or ``None`` when it carries no usable geometry."""
    gt = getattr(sample, "gt_objects", None) or []
    if getattr(sample, "instance_mask", None) is not None and getattr(sample, "depth", None) is not None:
        return support_pairs_from_masks(sample.depth, sample.instance_mask, gt,
                                        np.asarray(sample.intrinsics, dtype=np.float64))
    return support_pairs_from_world_boxes(gt)


def score_on_against_support(predicted_pairs: Iterable[Pair], reference: SupportReference,
                             matched: Set[int]) -> Tuple[int, int, int]:
    """(TP, FP, FN) of predicted ``on`` pairs, in ground-truth indices, against the reference.

    Only pairs whose two objects were both detected are scored, the same
    oracle-matched convention :mod:`relation_metrics` uses, and
    only pairs the reference decides: a prediction about an object the
    reference cannot judge is neither right nor wrong.
    """
    predicted = {p for p in predicted_pairs
                 if p[0] in matched and p[1] in matched and reference.decided(*p)}
    truth = {p for p in reference.pairs if p[0] in matched and p[1] in matched}
    return len(predicted & truth), len(predicted - truth), len(truth - predicted)
