"""Support forest (srm-v3): one holder and one support type for every region of the frame.

Every region of the region map (detected objects and structure surfaces) is
held by exactly one thing: another region, a ground region, or the hidden
floor.  The type says how: *ground* (the region is itself floor), *below*
(carried from underneath) or *behind* (hangs on, or is fixed into, a surface
behind it).  An ordered list of tests decides; the first that applies wins,
physical tests on depth first, image-plane rules next, priors last:

====  =================================================================  ========  =========
step  test                                                               type      evidence
====  =================================================================  ========  =========
1     the region is a ground region                                      ground    depth
2     floor contact: visible base on the ground plane                    below     depth
3     bearing contact: >= 30 % of the base rests on bearing points of j  below     depth
      and (>= 30 % of the footprint lies over j, or j's body continues
      behind its front face at the contact height)
4     surround: one region owns >= 90 % of the ring around the region    behind    image
5     flush mounting: >= 50 % of the ring lies on j at mounting depth    behind    depth
6     size prior: a body >= 0.6 m stands on the floor                    below     prior
7     region beneath in the image, if its top is not above the base      below     image
8     floor default                                                      below     default
9     cycle breaking (a body cannot carry what carries it)               below     probe
====  =================================================================  ========  =========

Steps 1-5 are **measured**, steps 6-9 **inferred**; on, attached_to and
coplanar are stated only from measured edges, and an inferred edge only turns
above and in_front_of to UNKNOWN for its pair.  The port reproduces the frozen reference of the method
(``bench_final.evidence`` + ``final_rule.final_predictions``) decision for
decision, including its rounding of the evidence to millimetres and shares to
three decimals; the probe trace is evaluated only over the contact band it is
read in, and the drop probe only for regions on a support cycle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.spatial import ConvexHull

from . import kernels
from .scene_geometry import EPS, Grid, RegionIndex, ground_plane_regions, horizontal_basis

PHI = 30.0              # deg: a bearing surface is within this of horizontal
KAPPA = 0.3             # share of the base that must rest on the holder
CONTAIN = 0.3           # share of the footprint that must lie over the holder
ATTACH = 0.5            # flush-ring share
SURROUND = 0.9          # surround share
LARGE = 0.6             # m: size prior
BENEATH_SLACK = 0.10    # m
STEP = 0.02             # m: probe step
MAX_DROP = 3.0          # m
BAND = 2 * EPS + STEP
GROUND_REFINE = 300     # grid points of ground before its plane replaces gravity

MEASURED_PATHS = frozenset({"ground", "ground_contact", "contact", "surrounded", "attached"})
EVIDENCE = {"ground": "depth", "ground_contact": "depth", "contact": "depth", "surrounded": "image",
            "attached": "depth", "large": "prior", "beneath": "image", "floor": "default",
            "cycle_broken": "probe"}
TYPES = {0: "ground", 1: "below", 2: "behind"}
HIDDEN = -1             # holder of a region whose floor is not visible


@dataclass
class SupportEdge:
    region: int                 # region id (1..n_regions)
    holder: int                 # region id, 0 = none (type ground), -1 = hidden floor
    type: str                   # ground | below | behind
    path: str                   # the deciding test
    measured: bool
    evidence: str


@dataclass
class Forest:
    edges: Dict[int, SupportEdge]
    ground: Set[int]
    plane: Optional[Tuple[np.ndarray, float]]       # ground plane (normal, offset) in the camera frame
    up: np.ndarray                                  # gravity after the ground-plane refinement


# --------------------------------------------------------------------------- per-region geometry
@dataclass
class RegionGeometry:
    """Points of one region's depth-layer core (``prep_v3`` of the reference)."""

    P: np.ndarray
    h: np.ndarray
    xy: np.ndarray
    rc: np.ndarray
    nu: np.ndarray
    n3: np.ndarray
    spacing: np.ndarray
    base: np.ndarray
    has_base: bool
    q05: float                  # 5 % and 95 % quantiles of height
    q95: float
    hmin: float
    hmax: float
    _contact: Optional[kernels.ContactData] = field(default=None, repr=False)

    @property
    def bxy(self) -> np.ndarray:
        return self.xy[self.base]

    @property
    def bh(self) -> np.ndarray:
        return self.h[self.base]

    @property
    def brc(self) -> np.ndarray:
        return self.rc[self.base]

    def contact(self) -> kernels.ContactData:
        if self._contact is None:
            self._contact = kernels.ContactData(self)
        return self._contact


def region_geometry(grid: Grid, pix: np.ndarray, up: np.ndarray, flat: np.ndarray) -> Optional[RegionGeometry]:
    if pix is None or len(pix) < 8:
        return None
    H, W = grid.shape
    P, h, xy, rc, nu, n3, spacing, base, q05, q95, hmin, hmax = kernels.region_points(
        pix, grid.X.reshape(-1, 3), grid.n.reshape(-1, 3), up, flat, H, W)
    return RegionGeometry(P, h, xy, rc, nu, n3, spacing, base, bool(base.sum() >= 8), q05, q95, hmin, hmax)


def contact_cover(pi: RegionGeometry, pj: RegionGeometry) -> float:
    """Share of i's base points that touch bearing points of j: points of j at the base height (+-EPS) within a
    horizontal reach max(RHO, K_GRID x sampling interval) of a base point (constants in :mod:`kernels`), found
    within RHO (plan and height) or within K_GRID grid steps in the image, that face up (within PHI) or are a true
    top of j."""
    bh = pi.bh
    if pj.hmax < bh.min() - EPS or pj.hmin > bh.max() + EPS:
        return 0.0
    hits = kernels.contact_count(pi, pj, pj.contact(), float(np.cos(np.deg2rad(PHI))))
    return hits / len(bh) if hits else 0.0


def footprint_inside(pi: RegionGeometry, pocc: RegionGeometry) -> float:
    """Share of i's plan footprint inside the convex hull of the other region's footprint."""
    Q = pocc.xy
    if len(Q) > 3000:
        Q = Q[:: len(Q) // 3000 + 1]
    try:
        hull = Q[ConvexHull(Q).vertices]
    except Exception:            # degenerate footprint (too few or collinear points): nothing inside, as the reference
        return 0.0
    # contiguous: the kernel then has one signature, the one the warm-up compiles
    return kernels.points_in_convex(hull, np.ascontiguousarray(pi.xy[:: max(1, len(pi.xy) // 500)]))


# --------------------------------------------------------------------------- ring and column tests
def _crop(pix: np.ndarray, W: int, H: int, pad: int) -> Tuple[int, int, int, int]:
    rr, cc = pix // W, pix % W
    return max(0, rr.min() - pad), min(H, rr.max() + 1 + pad), max(0, cc.min() - pad), min(W, cc.max() + 1 + pad)


def _local_mask(pix: np.ndarray, box: Tuple[int, int, int, int], W: int) -> np.ndarray:
    y0, y1, x0, x1 = box
    m = np.zeros((y1 - y0, x1 - x0), bool)
    m[pix // W - y0, pix % W - x0] = True
    return m


def surrounded(labels: np.ndarray, pix: np.ndarray, n_labels: int, ring: int = 2) -> Optional[int]:
    """The region owning >= 90 % of the 2-step ring around the region (unlabelled pixels count), else None."""
    H, W = labels.shape
    box = _crop(pix, W, H, ring)
    m = _local_mask(pix, box, W)
    j = kernels.surround_holder(kernels.ring_l1(m, ring), labels[box[0]:box[1], box[2]:box[3]], n_labels, SURROUND)
    return None if j < 0 else int(j)


def attach_scores(pix: np.ndarray, labels: np.ndarray, Z: np.ndarray, n_labels: int, ring: int = 2,
                  behind: float = 0.10) -> Dict[int, float]:
    """Share of the region's outer ring (valid depth) that belongs to each region and lies flush behind it
    (between 5 cm in front of and 10 cm behind the region's nearest boundary pixel)."""
    H, W = labels.shape
    y0, y1, x0, x1 = box = _crop(pix, W, H, ring)
    counts, tot = kernels.attach_counts(_local_mask(pix, box, W), labels[y0:y1, x0:x1], Z[y0:y1, x0:x1],
                                        kernels.OFFSETS_2, n_labels, behind)
    if tot == 0:
        return {}
    return {int(j): float(counts[j] / tot) for j in np.nonzero(counts)[0] if j > 0}


def _lowest(pix: np.ndarray, W: int) -> Tuple[np.ndarray, np.ndarray]:
    return kernels.lowest_rows(pix // W, pix % W, W)


def region_beneath(labels: np.ndarray, pix: np.ndarray, n_labels: int, k: int, max_rows: int = 15) -> Optional[int]:
    """The region met first most often walking down from the bottom edge (image plane), within 15 grid rows."""
    cols, low = _lowest(pix, labels.shape[1])
    j = kernels.beneath_vote(cols, low, labels, n_labels, k, max_rows)
    return None if j < 0 else int(j)


def base_visibility(pix: np.ndarray, labels: np.ndarray, n_labels: int, Z: np.ndarray, rows: Tuple[int, int] = (1, 4)
                    ) -> Tuple[float, Set[int]]:
    """(share of bottom-edge columns whose base is visible, regions occluding >= 20 % of them)."""
    cols, low = _lowest(pix, labels.shape[1])
    visible, occluder = kernels.base_visibility_cols(cols, low, labels, n_labels, Z, rows[0], rows[1], EPS)
    n = cols.size
    votes = np.bincount(occluder[occluder > 0])
    return visible / max(1, n), {int(o) for o in np.nonzero(votes)[0] if votes[o] >= 0.2 * n}


# --------------------------------------------------------------------------- probes along gravity
def _probe_pixel(q: np.ndarray, K: np.ndarray, shape: Tuple[int, int]) -> Optional[Tuple[int, int, int, int]]:
    if not q[2] > 0.1:
        return None
    u = K[0, 0] * q[0] / q[2] + K[0, 2]
    v = K[1, 1] * q[1] / q[2] + K[1, 2]
    gi, gj = int(round(v / 2)), int(round(u / 2))
    H, W = shape
    if not (0 <= gi < H and 0 <= gj < W):
        return None
    return max(0, gi - 1), min(H, gi + 2), max(0, gj - 1), min(W, gj + 2)


def _ground_height(c: np.ndarray, hc: float, up: np.ndarray, plane) -> Optional[float]:
    if plane is None:
        return None
    nrm, d = plane
    den = float(nrm @ up)
    if abs(den) > 1e-6:
        return hc - (float(nrm @ c) - d) / den
    return None


def band_owners(P: np.ndarray, b: float, b_rounded: float, up: np.ndarray, grid: Grid, labels: np.ndarray,
                k: int, plane) -> Set[int]:
    """Hidden-body contact: regions met on, or hidden behind, the vertical line under the centroid inside the
    contact band b - 2 EPS - STEP <= h <= b - EPS, whose surface there lies within 2 EPS of the base height."""
    c = P.mean(axis=0)
    hc = float(c @ up)
    g_h = _ground_height(c, hc, up, plane)
    Z = grid.Z
    owners: Set[int] = set()
    prev = None
    h = b - EPS
    while h > b - MAX_DROP:
        if g_h is not None and h <= g_h + EPS:
            break
        h_r = round(h, 3)
        if not b_rounded - h_r <= BAND:
            break
        item = (0, "unknown", None)
        win = _probe_pixel(c - (hc - h) * up, grid.K, labels.shape)
        if win is not None:
            y0, y1, x0, x1 = win
            labs = labels[y0:y1, x0:x1].ravel()
            zs = Z[y0:y1, x0:x1].ravel()
            okp = np.isfinite(zs) & (labs > 0)
            if okp.any():
                L = int(np.bincount(labs[okp]).argmax())
                sel = okp & (labs == L)
                zq = float(np.median(zs[sel]))
                pts = grid.X[y0:y1, x0:x1].reshape(-1, 3)[sel]
                hs = round(float(np.median(pts @ up)), 3)
                r = zq - (c - (hc - h) * up)[2]
                rel = "surface" if abs(r) <= EPS else ("free" if r > EPS else "behind")
                item = (L if L != k else -2, rel, hs)
        if prev is None or prev[:2] != item[:2]:
            owner, rel, hs = item
            if owner not in (0, -2) and rel in ("surface", "behind") and (hs is None or abs(hs - b_rounded) <= 2 * EPS):
                owners.add(owner)
        prev = item
        h -= STEP
    return owners


def drop_probe(P: np.ndarray, b: float, up: np.ndarray, grid: Grid, labels: np.ndarray, k: int,
               occluders: Set[int], plane, max_holders: int = 4) -> List[object]:
    """Holders met walking down the vertical line under the centroid ("ground" when the ground plane is
    reached): surfaces it lies on, or regions it is hidden behind that do not occlude the base edge."""
    c = P.mean(axis=0)
    hc = float(c @ up)
    g_h = _ground_height(c, hc, up, plane)
    Z = grid.Z
    holders: List[object] = []
    skip: Set[int] = set()
    h = b - EPS
    while h > b - MAX_DROP:
        if g_h is not None and h <= g_h + EPS:
            holders.append("ground")
            break
        q = c - (hc - h) * up
        win = _probe_pixel(q, grid.K, labels.shape)
        if win is not None:
            y0, y1, x0, x1 = win
            labs = labels[y0:y1, x0:x1].ravel()
            zs = Z[y0:y1, x0:x1].ravel()
            okp = np.isfinite(zs) & (labs != k) & (labs > 0) & ~np.isin(labs, list(skip))
            if okp.any():
                L = int(np.bincount(labs[okp]).argmax())
                r = float(np.median(zs[okp & (labs == L)])) - q[2]
                if abs(r) <= EPS or (r < -EPS and L not in occluders):
                    holders.append(L)
                    skip.add(L)
                    if len(holders) >= max_holders:
                        break
        h -= STEP
    return holders


# --------------------------------------------------------------------------- the rule
def _break_cycles(preds: Dict[int, Tuple[Tuple[int, int], str]], base_q05: Dict[int, float], probe, floor_id,
                  passes: int = 5) -> Dict[int, Tuple[Tuple[int, int], str]]:
    """In each support cycle replace the edge whose supporter's base lies highest above the carried region's
    base by the first drop-probe holder outside the cycle (the floor default when none)."""
    out = dict(preds)
    bh = lambda x: base_q05.get(x, -9)                                              # noqa: E731

    def cycle_of(k):
        seen, cur = [], k
        while cur in out and out[cur][0][0] > 0 and cur not in seen:
            seen.append(cur)
            cur = out[cur][0][0]
        return seen[seen.index(cur):] if cur in seen else None

    for _ in range(passes):
        changed = False
        for k in list(out):
            cyc = cycle_of(k)
            if cyc is None:
                continue
            kk = max(cyc, key=lambda x: bh(out[x][0][0]) - bh(x))
            bad = out[kk][0][0]
            alt = None
            for L in probe(kk):
                if L == "ground":
                    alt = floor_id(kk)
                    break
                if L != bad and L not in cyc:
                    alt = L
                    break
            out[kk] = ((alt if alt is not None else floor_id(kk), 1), "cycle_broken")
            changed = True
        if not changed:
            break
    for k in list(out):                       # guard: an edge still on a cycle falls back to the floor default
        cyc = cycle_of(k)
        if cyc is not None:
            out[cyc[0]] = ((floor_id(cyc[0]), 1), "cycle_broken")
    return out


class _Solver:
    """The decisions of the forest, one region at a time, measuring each piece of evidence only when the rule
    reads it."""

    def __init__(self, grid: Grid, labels: np.ndarray, regions: RegionIndex, up: np.ndarray, ground: Set[int],
                 plane):
        self.grid, self.labels, self.regions, self.up = grid, labels, regions, up
        self.ground, self.plane = ground, plane
        self.flat = horizontal_basis(up)
        self._geo: Dict[int, Optional[RegionGeometry]] = {}
        self._floor_rc: Dict[int, np.ndarray] = {}
        self.index = kernels.ContactIndex(regions, grid, up, self.flat)

    def geo(self, k: int) -> Optional[RegionGeometry]:
        if k not in self._geo:
            self._geo[k] = region_geometry(self.grid, self.regions.core_pixels(k), self.up, self.flat)
        return self._geo[k]

    def floor_id(self, k: int) -> int:
        """The ground region nearest to the region's base in the image (every 7th ground pixel), the largest
        ground region for a region without depth-layer points, the hidden floor without ground."""
        regions, ground, W = self.regions, self.ground, self.labels.shape[1]
        if not ground:
            return HIDDEN
        pi = self.geo(k)
        if pi is None:
            sizes = {g: len(regions.core_pixels(g)) for g in ground}
            return int(max(sizes, key=sizes.get))
        bc = pi.brc.mean(axis=0)

        def gap(g):
            if g not in self._floor_rc:
                pix = regions.core_pixels(g)[::7]
                self._floor_rc[g] = np.column_stack([pix // W, pix % W])
            return np.min(np.linalg.norm(self._floor_rc[g] - bc, axis=1))
        return int(min(ground, key=gap))

    def decide(self, k: int) -> Tuple[Tuple[int, int], str]:
        """((holder, type), test) of region k: the frozen rule (``rules4.rule(use_trace=False)``, which falls back
        to ``rules.decide(use_attach=True)``), on the evidence rounded as the reference rounds it."""
        regions, labels, Z, ground, plane = self.regions, self.labels, self.grid.Z, self.ground, self.plane
        nl = regions.n_regions
        if k in ground:
            return (0, 0), "ground"
        full = regions.pixels(k)
        if full is None:
            return (self.floor_id(k), 1), "floor"
        pi = self.geo(k)
        cm = regions.core_pixels(k)
        if cm is None:
            cm = full
        has_geo = bool(pi is not None and pi.has_base)
        if has_geo:
            if plane is not None:
                b_above_g = round(float(np.median(pi.P[pi.base] @ plane[0] - plane[1])), 3)
                if abs(b_above_g) <= EPS and round(base_visibility(cm, labels, nl, Z)[0], 3) >= 0.5:
                    return (self.floor_id(k), 1), "ground_contact"
            covs = {j: contact_cover(pi, self.geo(j)) for j in self.index.candidates(pi, k, ground)}
            owners = None
            for j, c in sorted(covs.items(), key=lambda t: -t[1])[:2]:
                if not round(c, 3) >= KAPPA:
                    continue
                if round(footprint_inside(pi, self.geo(j)), 3) >= CONTAIN:
                    return (int(j), 1), "contact"
                if owners is None:
                    owners = band_owners(pi.P, pi.q05, round(pi.q05, 3), self.up, self.grid, labels, k, plane)
                if j in owners:
                    return (int(j), 1), "contact"
        s = surrounded(labels, full, nl)
        if s is not None:
            return (s, 2), "surrounded"
        att = {j: v for j, v in attach_scores(cm, labels, Z, nl).items() if j not in ground}
        if att:
            ja = max(att, key=att.get)
            if round(att[ja], 3) >= ATTACH:
                return (ja, 2), "attached"
        if has_geo and round(max(pi.q95 - pi.q05, float(np.ptp(pi.xy, axis=0).max())), 3) >= LARGE:
            return (self.floor_id(k), 1), "large"
        bj = region_beneath(labels, full, nl, k)
        if bj is not None:
            if not (has_geo and self.geo(bj) is not None) or round(self.geo(bj).q95 - pi.q05, 3) <= BENEATH_SLACK:
                return (bj, 1), "beneath"
        return (self.floor_id(k), 1), "floor"

    def probe(self, k: int) -> List[object]:
        pi = self.geo(k)
        if pi is None:
            return []
        occ = base_visibility(self.regions.core_pixels(k), self.labels, self.regions.n_regions, self.grid.Z)[1]
        return drop_probe(pi.P, pi.q05, self.up, self.grid, self.labels, k, occ, self.plane)

    def base_q05(self) -> Dict[int, float]:
        return {k: round(self.geo(k).q05, 3) for k in self.regions.ids() if self.geo(k) is not None}


def _on_cycle(preds: Dict[int, Tuple[Tuple[int, int], str]]) -> bool:
    for k in preds:
        seen, cur = set(), k
        while cur in preds and preds[cur][0][0] > 0 and cur not in seen:
            seen.add(cur)
            cur = preds[cur][0][0]
        if cur in seen:
            return True
    return False


def support_forest(grid: Grid, labels: np.ndarray, regions: RegionIndex, up: np.ndarray, h_min: float,
                   wanted: Sequence[int], ground_regions=ground_plane_regions, solver=None) -> Forest:
    """The support edges of the ``wanted`` regions and of every region on their support chains.

    The edges of these regions are those of the forest over every region of the frame: an edge outside their
    chains can change one of theirs only through cycle breaking, so when a cycle is reachable from them the
    whole forest is decided and its cycles are broken as in the reference.  ``ground_regions`` finds the ground
    root and ``solver`` makes the solver of the rule (srm-v4 passes its own; srm-v3's by default).
    """
    ground, plane = ground_regions(regions, grid, up, h_min)
    if plane is not None and sum(len(regions.core_pixels(g)) for g in ground) >= GROUND_REFINE:
        up = plane[0] / np.linalg.norm(plane[0])
        ground, plane = ground_regions(regions, grid, up, h_min)
    solver = (solver or _Solver)(grid, labels, regions, up, ground, plane)
    preds: Dict[int, Tuple[Tuple[int, int], str]] = {}
    todo = list(wanted)
    while todo:
        k = todo.pop()
        if k in preds:
            continue
        preds[k] = solver.decide(k)
        holder = preds[k][0][0]
        if holder > 0 and holder not in preds:
            todo.append(holder)
    if _on_cycle(preds):
        preds = {k: solver.decide(k) for k in regions.ids()}
        preds = _break_cycles(preds, solver.base_q05(), solver.probe, solver.floor_id)
    edges = {k: SupportEdge(k, int(s), TYPES[t], path, path in MEASURED_PATHS, EVIDENCE[path])
             for k, ((s, t), path) in sorted(preds.items())}
    return Forest(edges, ground, plane, up)
