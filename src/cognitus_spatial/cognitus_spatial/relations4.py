"""The thirteen relations of srm-v4 (:mod:`srm4`): srm-v3's (:mod:`physical_relations`) with the changes
chosen for srm-v4, each switchable through :class:`srm4.Options`:

* **left_of from both ends**: i is left of j only when both ends of i's bearing interval [Q05, Q95] and its
  median lie more than 3 deg left of j's; when one interval holds the other there is no side (the table is not
  left of the book on it);
* **on implies above**: a measured "on" makes "above" true where the object's top is not below the holder's
  (within the tolerance): an object thinner than EPS on a table; an object on a lower shelf of a taller holder keeps
  srm-v3's height test (a book on a bookcase's lower shelf is not above the bookcase);
* **EPS follows the noise law**: the contact / order tolerance of above and in_front_of is
  max(EPS, 2 sigma(z)) at the farther object's depth, sigma(z) = a + b z^2 the sensor profile's noise;
* **coplanar is "on the same surface"**: same holder and type (srm-v3), and base heights within that
  tolerance where height tells surfaces apart, on a holder below them (two shelves of one bookcase); two objects
  against one vertical holder (pictures on a wall) share its surface whatever their heights;
* **occludes UNKNOWN for overlapping or nested masks**: where the masks share pixels and no boundary was
  compared, nothing was measured.

The occlusion votes themselves come from :mod:`srm4` (srm-v3's comparison with the noise law's tolerance).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Set, Tuple

import numpy as np

from .occlusion import NO_BOUNDARY, BoundaryVotes
from .physical_relations import (_NOT_ALIGNED, _THIN, FALSE, IOU, LAM, MIRROR, TAU_THETA, TRUE, UNKNOWN, Relations,
                                 _support, box_iou, column, near_distance, stacked, wedge_extent)
from .scene_geometry import EPS, ObjectPoints
from .support_forest import SupportEdge


def base_height(o: ObjectPoints) -> float:
    """The object's robust lowest height along up (the k-th lowest, k = max(5, 0.5 % of its points))."""
    k = min(len(o.h), max(5, math.ceil(0.005 * len(o.h))))
    return float(np.partition(o.h, k - 1)[k - 1])


def compute_relations4(objs: Sequence[Optional[ObjectPoints]], boxes: Sequence[Sequence[float]],
                       occlusion: Dict[Tuple[int, int], BoundaryVotes], edges: Sequence[Optional[SupportEdge]],
                       ground: Set[int], gravity: bool, options, shared: Set[Tuple[int, int]],
                       noise: Tuple[float, float]) -> Relations:
    """All labels for n objects (as :func:`physical_relations.compute_relations`); ``shared``: the ordered pairs
    whose masks share pixels; ``noise``: the sensor's depth noise (a, b)."""
    o = options
    n = len(objs)
    R = Relations(n)
    U = UNKNOWN
    stack: Dict[Tuple[int, int], bool] = {}
    columns: Dict[Tuple[int, int], object] = {}
    extents: Dict[Tuple[int, int], Tuple[Tuple[float, float], Tuple[float, float]]] = {}
    depth = [float(np.median(a.P[:, 2])) if a is not None else float("nan") for a in objs]

    def eps(i: int, j: int) -> float:
        if not o.noise_eps:
            return EPS
        z = max(depth[i], depth[j])
        return max(EPS, 2.0 * (noise[0] + noise[1] * z * z)) if math.isfinite(z) else EPS

    def measured_on(i: int, j: int) -> bool:
        e = edges[i]
        return e is not None and e.measured and e.type == "below" and e.holder == j + 1

    def inferred_to(i: int, j: int) -> bool:
        e = edges[i]
        return e is not None and not e.measured and e.holder == j + 1

    def stacked_pair(i: int, j: int) -> bool:
        key = (min(i, j), max(i, j))
        if key not in stack:
            stack[key] = stacked(objs[key[0]], objs[key[1]])
        return stack[key]

    def column_of(i: int, j: int):
        key = (min(i, j), max(i, j))
        if key not in columns:
            columns[key] = column(objs[key[0]], objs[key[1]])
        col = columns[key]
        if isinstance(col, str) or i < j:
            return col
        lo, hi, first, second = col
        return lo, hi, second, first

    def wedges(i: int, j: int, lo: float, hi: float):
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
                    if not o.same_surface:
                        R.set("coplanar", i, j, TRUE)
                    elif not pts:
                        R.set("coplanar", i, j, U)
                    elif si[0] == "behind":
                        R.set("coplanar", i, j, TRUE)
                    else:
                        gap = abs(base_height(a) - base_height(b))
                        R.set("coplanar", i, j, TRUE if gap <= eps(i, j) else FALSE, gap)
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
                    left = a.tc < b.tc - TAU_THETA
                    if o.bearing_extents:
                        left = left and a.T[0] < b.T[0] - TAU_THETA and a.T[1] < b.T[1] - TAU_THETA
                    R.set("left_of", i, j, TRUE if left else FALSE, math.degrees(b.tc - a.tc))
                    _vertical_and_depth4(R, i, j, a, column_of(i, j), wedges, measured_on, inferred_to,
                                         stacked_pair, eps(i, j), o.on_above)
            # ---- image relations
            v = occlusion.get((i, j), NO_BOUNDARY)
            if v.boundary == 0:
                R.set("occludes", i, j, U if o.overlap_unknown and (i, j) in shared else FALSE)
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


def _vertical_and_depth4(R: Relations, i: int, j: int, a: ObjectPoints, col, wedges, measured_on, inferred_to,
                         stacked_pair, eps: float, on_above: bool) -> None:
    """srm-v3's above and in_front_of (:func:`physical_relations._vertical_and_depth`) with the pair's tolerance
    ``eps`` and, with ``on_above``, above TRUE where i is measured on j and i's top is not below j's in their shared
    column (or they share none to compare)."""
    on_ij = measured_on(i, j)
    implied = on_above and on_ij and (isinstance(col, str) or col[2][0] >= col[3][0] - eps)
    if implied:
        value = float("nan") if isinstance(col, str) else col[2][0] - col[3][0]
        R.set("above", i, j, TRUE, value)
    if col is _NOT_ALIGNED:
        return
    if col is _THIN:
        if not implied:
            R.set("above", i, j, UNKNOWN)
        R.set("in_front_of", i, j, UNKNOWN)
        return
    lo, hi, (hi_i, lo_i), (hi_j, _) = col
    st = stacked_pair(i, j)
    if not implied and hi_i > hi_j + eps:
        if on_ij or (st and lo_i >= hi_j - eps):
            R.set("above", i, j, TRUE, hi_i - hi_j)
        elif lo_i > hi_j + eps:
            c = a.cols
            inc = (c[:, 0] >= lo) & (c[:, 0] <= hi)
            seen = bool(inc.any() and c[inc, 1].mean() <= 0.5)
            R.set("above", i, j, TRUE if seen else UNKNOWN, lo_i - hi_j)
        elif inferred_to(i, j):
            R.set("above", i, j, UNKNOWN)
    if st or on_ij or measured_on(j, i):
        return
    ri, rj = wedges(i, j, lo, hi)
    if ri[0] < rj[0] - eps and ri[1] < rj[1] - eps:
        R.set("in_front_of", i, j, UNKNOWN if inferred_to(i, j) or inferred_to(j, i) else TRUE, rj[0] - ri[0])
