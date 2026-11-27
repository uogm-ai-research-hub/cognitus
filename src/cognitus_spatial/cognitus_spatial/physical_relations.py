"""The thirteen physical relations of srm-v3, each TRUE, FALSE or UNKNOWN.

Read off the object points (gravity-aligned egocentric frame), the support
forest and the boundary depth test.  For a 3-D point: height h along up,
bearing theta about the vertical through the camera (a bearing does not
change when the camera pitches or rolls).

==============  ==========================================================================================
label           TRUE when
==============  ==========================================================================================
left_of         median bearing of i < median bearing of j - 3 deg (right_of is the mirror)
above           i and j share a viewing column, i's top is > EPS above j's, and i rests on j (measured),
                or the plan footprints are stacked and i's bottom is not below j's top - EPS, or i's bottom
                is > EPS above j's top with i's lower boundary seen (below is the mirror)
in_front_of     shared column, not stacked, no measured support between them, and the plan hull of i is
                nearer than j's in the shared wedge of bearings at both ends (behind is the mirror)
near            the k-th smallest surface-to-surface distance is <= 0.5 m
on              i's measured support edge: held from below by j
attached_to     i's measured support edge: held from behind by j (enclosed by j, or mounted flush on it)
coplanar        both edges measured, same type, same holder (all ground regions are one floor)
occludes        boundary depth test (occluded_by is the mirror)
overlap         box IoU > 0.1
==============  ==========================================================================================

UNKNOWN is reported where the sensor did not measure the relation: no gravity
(every label except near, occludes, overlap), fewer than 20 object points
(left/right, above/below, in front/behind, near), a shared viewing column with
fewer than five points of either object, a hidden lower boundary, an inferred
support edge (on, attached_to, coplanar, and the support exclusions of above
and in front), or a boundary with fewer than ten valid depth comparisons.
The TRUE decisions reproduce the frozen reference of the method
(``rel_lib.relations`` with the forest's measured support) exactly.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import kernels
from .occlusion import NO_BOUNDARY, BoundaryVotes
from .scene_geometry import EPS, ObjectPoints
from .support_forest import SupportEdge

TRUE, FALSE, UNKNOWN = 1, 0, -1
LABELS = ("left_of", "right_of", "above", "below", "in_front_of", "behind", "near", "on", "attached_to",
          "coplanar", "occludes", "occluded_by", "overlap")
SYMMETRIC = frozenset({"near", "coplanar", "overlap"})
MIRROR = {"right_of": "left_of", "below": "above", "behind": "in_front_of", "occluded_by": "occludes"}

TAU_THETA = math.radians(3.0)
OMEGA = 0.5
N_COL = 5
LAM = 0.5
IOU = 0.1
PLAN_CELL = 0.02
_K3 = np.ones((3, 3), np.uint8)
_NOT_ALIGNED, _THIN = "not aligned", "thin"


# --------------------------------------------------------------------------- pair geometry (rel_lib)
def column(a: ObjectPoints, b: ObjectPoints):
    """Shared viewing column: (lo, hi, (Q95, Q05) of a's heights in it, (Q95, Q05) of b's), or why there is none."""
    lo, hi = max(a.T[0], b.T[0]), min(a.T[1], b.T[1])
    if not hi > lo or hi - lo < OMEGA * min(a.T[1] - a.T[0], b.T[1] - b.T[0]):
        return _NOT_ALIGNED
    na, nb, hi_a, hi_b, lo_a, lo_b = kernels.column_stats(a.th, a.h, b.th, b.h, lo, hi)
    if na < N_COL or nb < N_COL:
        return _THIN
    return lo, hi, (hi_a, lo_a), (hi_b, lo_b)


def _clip_halfplane(poly: List[np.ndarray], a: float, b: float) -> List[np.ndarray]:
    """Keep the part of a polygon with a*l + b*d >= 0 (Sutherland-Hodgman)."""
    out = []
    n = len(poly)
    for k in range(n):
        P, Q = poly[k], poly[(k + 1) % n]
        sp, sq = a * P[0] + b * P[1], a * Q[0] + b * Q[1]
        if sp >= 0:
            out.append(P)
        if (sp >= 0) != (sq >= 0):
            t = sp / (sp - sq)
            out.append(P + t * (Q - P))
    return out


def _seg_dist0(P: np.ndarray, Q: np.ndarray) -> float:
    v = Q - P
    t = np.clip(-(P @ v) / max(v @ v, 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(P + t * v))


def wedge_extent(o: ObjectPoints, lo: float, hi: float) -> Tuple[float, float]:
    """[R-, R+]: nearest and farthest horizontal range of o's plan hull inside the bearing wedge [lo, hi]."""
    if o.hull is not None:
        poly = _clip_halfplane(list(o.hull), math.cos(lo), -math.sin(lo))
        if poly:
            poly = _clip_halfplane(poly, -math.cos(hi), math.sin(hi))
        if len(poly) >= 3:
            V = np.array(poly)
            rmin = min(_seg_dist0(V[k], V[(k + 1) % len(V)]) for k in range(len(V)))
            return rmin, float(np.linalg.norm(V, axis=1).max())
    q = np.quantile(o.hrng[(o.th >= lo) & (o.th <= hi)], [0.05, 0.95])
    return float(q[0]), float(q[1])


def stacked(a: ObjectPoints, b: ObjectPoints) -> bool:
    """The plan footprints (2-cm raster, one cell thicker) overlap by >= half of the smaller one."""
    if a.hull is None or b.hull is None:
        return False
    lo = np.minimum(a.hull.min(0), b.hull.min(0)) - 2 * PLAN_CELL
    hi = np.maximum(a.hull.max(0), b.hull.max(0)) + 2 * PLAN_CELL
    W, H = (np.ceil((hi - lo) / PLAN_CELL).astype(int) + 1)
    if W * H > 4_000_000:
        return False

    def raster(poly):
        im = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(im, np.round((poly - lo) / PLAN_CELL).astype(np.int32), 1)
        return cv2.dilate(im, _K3).astype(bool)

    A, B = raster(a.hull), raster(b.hull)
    return (A & B).sum() >= OMEGA * min(A.sum(), B.sum())


def near_distance(a: ObjectPoints, b: ObjectPoints) -> float:
    """k-th smallest nearest-neighbour distance between the thinned sets, k = max(3, ceil(1 % of the smaller)),
    when it is within the near threshold (NaN beyond it); the box gap when the boxes are already farther
    apart."""
    gap = np.maximum(0.0, np.maximum(a.lo3 - b.hi3, b.lo3 - a.hi3))
    if np.linalg.norm(gap) > LAM:
        return float(np.linalg.norm(gap))
    s, t = (a, b) if len(a.S) <= len(b.S) else (b, a)
    k = min(max(3, int(math.ceil(0.01 * len(s.S)))), len(s.S))
    return float(kernels.near_kth(s.S, t.S, *t.grid3(LAM), LAM, k))


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# --------------------------------------------------------------------------- the 13 labels
class Relations:
    """States (TRUE 1 / FALSE 0 / UNKNOWN -1) of every label on every ordered pair, plus the measured value."""

    def __init__(self, n: int):
        self.n = n
        self.state = {label: np.full((n, n), FALSE, np.int8) for label in LABELS}
        self.value = {label: np.full((n, n), np.nan) for label in LABELS}
        for label in LABELS:
            np.fill_diagonal(self.state[label], FALSE)

    def set(self, label: str, i: int, j: int, state: int, value: float = float("nan")) -> None:
        self.state[label][i, j] = state
        self.value[label][i, j] = value

    def edges(self, state: int) -> List[Tuple[int, int, str, float]]:
        """(i, j, label, value) of every pair in ``state``; symmetric labels once per pair (i < j)."""
        out = []
        for label in LABELS:
            ii, jj = np.nonzero(self.state[label] == state)
            for i, j in zip(ii.tolist(), jj.tolist()):
                if i == j or (label in SYMMETRIC and j < i):
                    continue
                out.append((i, j, label, float(self.value[label][i, j])))
        return out


def _support(edge: Optional[SupportEdge], ground: set) -> Optional[Tuple[str, object]]:
    """(type, holder) of a measured edge with all ground regions merged into one floor; None if inferred."""
    if edge is None or not edge.measured:
        return None
    return edge.type, ("floor" if edge.holder in ground else edge.holder)


def compute_relations(objs: Sequence[Optional[ObjectPoints]], boxes: Sequence[Sequence[float]],
                      occlusion: Dict[Tuple[int, int], BoundaryVotes], edges: Sequence[Optional[SupportEdge]],
                      ground: set, gravity: bool) -> Relations:
    """All labels for n objects.  ``edges[i]`` is object i's support edge (region i + 1), None without a
    forest; ``occlusion[(i, j)]`` the boundary votes of every pair that shares a boundary."""
    n = len(objs)
    R = Relations(n)
    U = UNKNOWN

    def measured_on(i: int, j: int) -> bool:
        e = edges[i]
        return e is not None and e.measured and e.type == "below" and e.holder == j + 1

    def inferred_to(i: int, j: int) -> bool:
        e = edges[i]
        return e is not None and not e.measured and e.holder == j + 1

    stack: Dict[Tuple[int, int], bool] = {}
    columns: Dict[Tuple[int, int], object] = {}
    extents: Dict[Tuple[int, int], Tuple[Tuple[float, float], Tuple[float, float]]] = {}

    def stacked_pair(i: int, j: int) -> bool:
        key = (min(i, j), max(i, j))
        if key not in stack:
            stack[key] = stacked(objs[key[0]], objs[key[1]])
        return stack[key]

    def column_of(i: int, j: int):
        """The pair's shared column, measured once for both orders, with i's quantiles first."""
        key = (min(i, j), max(i, j))
        if key not in columns:
            columns[key] = column(objs[key[0]], objs[key[1]])
        col = columns[key]
        if isinstance(col, str) or i < j:
            return col
        lo, hi, first, second = col
        return lo, hi, second, first

    def wedges(i: int, j: int, lo: float, hi: float) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """[R-, R+] of i and of j in the pair's wedge, computed once for both orders."""
        key = (min(i, j), max(i, j))
        if key not in extents:
            extents[key] = (wedge_extent(objs[key[0]], lo, hi), wedge_extent(objs[key[1]], lo, hi))
        ext = extents[key]
        return ext if i < j else (ext[1], ext[0])

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            a, b = objs[i], objs[j]
            pts = a is not None and b is not None
            # ---- support labels from the forest's measured edges
            if not gravity:
                for label in ("on", "attached_to", "coplanar"):
                    R.set(label, i, j, U)
            else:
                ei = edges[i]
                for label, kind in (("on", "below"), ("attached_to", "behind")):
                    if ei is None or not ei.measured:
                        R.set(label, i, j, U)
                    elif ei.type == kind and ei.holder == j + 1:
                        R.set(label, i, j, TRUE)
                si, sj = _support(ei, ground), _support(edges[j], ground)
                if si is None or sj is None:
                    R.set("coplanar", i, j, U)
                elif si == sj and si[0] in ("below", "behind"):
                    R.set("coplanar", i, j, TRUE)
            # ---- point relations
            if not pts:
                for label in ("left_of", "above", "in_front_of", "near"):
                    R.set(label, i, j, U)
            else:
                if j > i:
                    d = near_distance(a, b)
                    state = TRUE if d <= LAM else FALSE
                    R.set("near", i, j, state, d)
                    R.set("near", j, i, state, d)
                if not gravity:
                    for label in ("left_of", "above", "in_front_of"):
                        R.set(label, i, j, U)
                else:
                    diff = b.tc - a.tc
                    R.set("left_of", i, j, TRUE if a.tc < b.tc - TAU_THETA else FALSE, math.degrees(diff))
                    _vertical_and_depth(R, i, j, a, column_of(i, j), wedges, measured_on, inferred_to,
                                        stacked_pair)
            # ---- image relations
            v = occlusion.get((i, j), NO_BOUNDARY)
            if v.boundary == 0:
                R.set("occludes", i, j, FALSE)
            elif v.valid < 10:
                R.set("occludes", i, j, U, float(v.valid))
            else:
                R.set("occludes", i, j, TRUE if v.occludes else FALSE, v.plus / v.valid)
            iou = box_iou(boxes[i], boxes[j])
            R.set("overlap", i, j, TRUE if iou > IOU else FALSE, iou)
    occ = R.state["occludes"]
    both = (occ == TRUE) & (occ.T == TRUE)
    occ[both] = UNKNOWN
    for mirror, base in MIRROR.items():
        R.state[mirror] = R.state[base].T.copy()
        R.value[mirror] = R.value[base].T.copy()
    return R


def _vertical_and_depth(R: Relations, i: int, j: int, a: ObjectPoints, col, wedges, measured_on, inferred_to,
                        stacked_pair) -> None:
    if col is _NOT_ALIGNED:
        return                                        # above and in_front_of stay FALSE
    if col is _THIN:
        R.set("above", i, j, UNKNOWN)
        R.set("in_front_of", i, j, UNKNOWN)
        return
    lo, hi, (hi_i, lo_i), (hi_j, _) = col
    st = stacked_pair(i, j)
    on_ij = measured_on(i, j)
    if hi_i > hi_j + EPS:
        if on_ij or (st and lo_i >= hi_j - EPS):
            R.set("above", i, j, TRUE, hi_i - hi_j)
        elif lo_i > hi_j + EPS:
            c = a.cols
            inc = (c[:, 0] >= lo) & (c[:, 0] <= hi)
            seen = bool(inc.any() and c[inc, 1].mean() <= 0.5)
            R.set("above", i, j, TRUE if seen else UNKNOWN, lo_i - hi_j)
        elif inferred_to(i, j):
            R.set("above", i, j, UNKNOWN)
    if st or on_ij or measured_on(j, i):
        return
    ri, rj = wedges(i, j, lo, hi)
    if ri[0] < rj[0] - EPS and ri[1] < rj[1] - EPS:
        R.set("in_front_of", i, j, UNKNOWN if inferred_to(i, j) or inferred_to(j, i) else TRUE, rj[0] - ri[0])
