"""Support forest of srm-v4 (:mod:`srm4`): srm-v3's ordered tests (:mod:`support_forest`) with the fixes
chosen for srm-v4, each switchable through :class:`srm4.Options`:

* **robust base**: the base is every point within 2 cm of the object's robust lowest height (the k-th lowest,
  k = max(5, 0.5 % of the points)) instead of its 5 % height quantile, so a legged table or a chair whose feet
  touch the floor keeps that contact;
* **base visibility along the slope**: the surface below a bottom edge is carried up to the edge along its own
  slope before it is compared, so a floor's perspective is not an occluder;
* **physical tops**: a point bears as the top of its body only if it does not face down and the image above
  it is not a nearer surface; a wall, or a body thinner than 5 cm along the line of sight, bears only through
  upward-facing points;
* **centroid over the holder**: the band probe under the centroid confirms a holder only where it meets the
  holder's surface, or where the probe point, hidden behind the holder, lies over the holder's plan footprint; an
  occlusion cut (a cabinet behind a box, its base hidden by the box's top) is not a contact;
* **surround with depth**: a ground region surrounds nothing, and at least half of the ring around the region
  must lie at most 0.4 m behind it; a region whose base is on the floor is never held from behind;
* **the occluder is not the holder beneath**: walking down the image from an occluded base meets the
  occluder first, which then is not taken as the inferred holder.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.spatial import ConvexHull

from . import kernels, kernels4
from .scene_geometry import EPS, Grid, RegionIndex
from .support_forest import (ATTACH, BAND, BENEATH_SLACK, CONTAIN, KAPPA, LARGE, MAX_DROP, PHI, STEP, _ground_height,
                             _lowest, _probe_pixel, _Solver, attach_scores, base_visibility, drop_probe,
                             footprint_inside, region_beneath, region_geometry, surrounded)

SURROUND_BEHIND = 0.40      # m: the ring of a surrounded region lies at most this far behind it (a shelf's depth)
SURROUND_SHARE = 0.5        # share of the ring that must lie in that depth window
THIN = 0.05                 # m: a body thinner than this along the line of sight bears only through its top face


def base_visibility4(pix: np.ndarray, labels: np.ndarray, n_labels: int, Z: np.ndarray,
                     rows: Tuple[int, int] = (1, 4)) -> Tuple[float, Set[int]]:
    """srm-v3's base visibility (:func:`support_forest.base_visibility`) along the surface's slope."""
    cols, low = _lowest(pix, labels.shape[1])
    visible, occluder = kernels4.base_visibility_cols4(cols, low, labels, n_labels, Z, rows[0], rows[1], EPS)
    n = cols.size
    votes = np.bincount(occluder[occluder > 0])
    return visible / max(1, n), {int(o) for o in np.nonzero(votes)[0] if votes[o] >= 0.2 * n}


def band_owners4(P: np.ndarray, b: float, b_rounded: float, up: np.ndarray, grid: Grid, labels: np.ndarray, k: int,
                 plane, over) -> Set[int]:
    """srm-v3's hidden-body contact (:func:`support_forest.band_owners`), accepting a region met behind the probe
    point only when ``over(region, point)`` (the point lies over the region's plan footprint)."""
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
        q = c - (hc - h) * up
        win = _probe_pixel(q, grid.K, labels.shape)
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
                r = zq - q[2]
                rel = "surface" if abs(r) <= EPS else ("free" if r > EPS else "behind")
                item = (L if L != k else -2, rel, hs)
        if prev is None or prev[:2] != item[:2]:
            owner, rel, hs = item
            if owner not in (0, -2) and (hs is None or abs(hs - b_rounded) <= 2 * EPS) and \
                    (rel == "surface" or (rel == "behind" and over(owner, q))):
                owners.add(owner)
        prev = item
        h -= STEP
    return owners


class Solver4(_Solver):
    """srm-v3's solver with srm-v4's tests (see the module docstring)."""

    def __init__(self, grid: Grid, labels: np.ndarray, regions: RegionIndex, up: np.ndarray, ground: Set[int],
                 plane, options, walls: Set[int]):
        super().__init__(grid, labels, regions, up, ground, plane)
        self.options = options
        self.walls = walls                      # regions that are vertical structure surfaces
        self._tops: Dict[int, np.ndarray] = {}
        self._thin: Dict[int, bool] = {}
        self._hull: Dict[int, Optional[np.ndarray]] = {}
        self._visibility: Dict[int, Tuple[float, Set[int]]] = {}

    def geo(self, k: int):
        if k not in self._geo:
            g = region_geometry(self.grid, self.regions.core_pixels(k), self.up, self.flat)
            if g is not None and self.options.robust_base:
                n = len(g.h)
                kth = min(n, max(5, math.ceil(0.005 * n)))
                g.base = g.h <= np.partition(g.h, kth - 1)[kth - 1] + 0.02
                g.has_base = bool(g.base.sum() >= 8)
            self._geo[k] = g
        return self._geo[k]

    def visibility(self, k: int, pix: np.ndarray) -> Tuple[float, Set[int]]:
        if k not in self._visibility:
            n = self.regions.n_regions
            if self.options.slope_visibility:
                self._visibility[k] = base_visibility4(pix, self.labels, n, self.grid.Z)
            else:
                self._visibility[k] = base_visibility(pix, self.labels, n, self.grid.Z)
        return self._visibility[k]

    def cover(self, pi, j: int) -> float:
        """Share of i's base points that touch bearing points of j (srm-v3's contact cover, with physical tops)."""
        pj = self.geo(j)
        bh = pi.bh
        if pj.hmax < bh.min() - EPS or pj.hmin > bh.max() + EPS:
            return 0.0
        data = pj.contact()
        cos_phi = float(np.cos(np.deg2rad(PHI)))
        if not self.options.physical_tops:
            hits = kernels.contact_count(pi, pj, data, cos_phi)
        else:
            if j not in self._tops:
                self._tops[j] = kernels4.tops_seen(pj.rc, self.grid.Z, EPS)
            hits = kernels4.cover4(pi.bxy, pi.bh, pi.brc, pj.xy, pj.h, pj.P, pj.nu, pj.n3, data.has_normal,
                                   self._tops[j], self.upward_only(j), data.reach, cos_phi, data.pixel, data.r0,
                                   data.c0, *data.near, *data.plane, data.memo)
        return hits / len(bh) if hits else 0.0

    def upward_only(self, j: int) -> bool:
        """A wall, or a body thinner than THIN along the line of sight, bears only through upward-facing points."""
        if j in self.walls:
            return True
        if j not in self._thin:
            g = self.geo(j)
            if g is None:
                return False
            forward = np.array([0.0, 0.0, 1.0]) - self.up[2] * self.up
            forward /= np.linalg.norm(forward)
            depth = g.P @ forward
            self._thin[j] = bool(np.quantile(depth, 0.98) - np.quantile(depth, 0.02) < THIN)
        return self._thin[j]

    def over(self, j: int, q: np.ndarray) -> bool:
        """Whether the 3-D point q lies over region j's plan footprint (the hull of its points in plan)."""
        if j not in self._hull:
            g = self.geo(j)
            hull = None
            if g is not None and len(g.xy) >= 3:
                Q = g.xy[:: len(g.xy) // 3000 + 1]
                try:
                    hull = Q[ConvexHull(Q).vertices]
                except Exception:           # degenerate footprint (a face seen edge-on): nothing lies over it
                    hull = None
            self._hull[j] = hull
        hull = self._hull[j]
        if hull is None:
            return False
        return kernels.points_in_convex(hull, (q @ self.flat)[None, :]) > 0.0

    def decide(self, k: int) -> Tuple[Tuple[int, int], str]:
        """srm-v3's rule (:meth:`_Solver.decide`) with srm-v4's tests."""
        o = self.options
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
        on_ground = False
        if has_geo:
            if plane is not None:
                b_above_g = round(float(np.median(pi.P[pi.base] @ plane[0] - plane[1])), 3)
                on_ground = abs(b_above_g) <= EPS
                if on_ground and round(self.visibility(k, cm)[0], 3) >= 0.5:
                    return (self.floor_id(k), 1), "ground_contact"
            covs = {j: self.cover(pi, j) for j in self.index.candidates(pi, k, ground)}
            owners = None
            for j, c in sorted(covs.items(), key=lambda t: -t[1])[:2]:
                if not round(c, 3) >= KAPPA:
                    continue
                if round(footprint_inside(pi, self.geo(j)), 3) >= CONTAIN:
                    return (int(j), 1), "contact"
                if owners is None:
                    over = self.over if o.centroid_contact else (lambda region, point: True)
                    owners = band_owners4(pi.P, pi.q05, round(pi.q05, 3), self.up, self.grid, labels, k, plane, over)
                if j in owners:
                    return (int(j), 1), "contact"
        if not (o.surround_depth and on_ground):
            s = surrounded(labels, full, nl)
            if s is not None and o.surround_depth and (s in ground or attach_scores(
                    full, labels, Z, nl, behind=SURROUND_BEHIND).get(s, 0.0) < SURROUND_SHARE):
                s = None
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
        if bj is not None and o.beneath_not_occluder and bj in self.visibility(k, cm)[1]:
            bj = None
        if bj is not None:
            if not (has_geo and self.geo(bj) is not None) or round(self.geo(bj).q95 - pi.q05, 3) <= BENEATH_SLACK:
                return (bj, 1), "beneath"
        return (self.floor_id(k), 1), "floor"

    def probe(self, k: int) -> List[object]:
        pi = self.geo(k)
        if pi is None:
            return []
        occ = self.visibility(k, self.regions.core_pixels(k))[1]
        return drop_probe(pi.P, pi.q05, self.up, self.grid, self.labels, k, occ, self.plane)


def solver4(options, walls: Set[int]):
    """The solver factory :func:`support_forest.support_forest` takes."""
    return lambda grid, labels, regions, up, ground, plane: Solver4(grid, labels, regions, up, ground, plane,
                                                                    options, walls)
