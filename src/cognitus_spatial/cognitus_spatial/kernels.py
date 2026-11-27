"""Compiled kernels of the physical reasoning layer (srm-v3): the grid passes (gravity cones, normals, structure
fields), the structure layer's candidate lists and components, the region kernels (depth-layer cores, ground root,
region summaries, ring / beneath / base-visibility tests), the object summaries and pair tests, the occlusion votes,
and the contact test of the support forest.

The contact test of the support forest asks, for every base point of a region, whether a *bearing* point of
another region lies within reach; whether a point bears load depends on the points of its own region within
0.30 m.  Done with k-d trees and NumPy this is the dominant cost of a frame, so it runs here as numba-compiled
loops over spatial hash grids, with early exits and a per-point memo of the bearing test (a point's bearing
does not depend on which region is tested against it).  The decisions are the ones of the reference
(``forest.contact_cover`` / ``forest.bearing``): the same neighbourhoods, the same inequalities.
"""

from __future__ import annotations

import math
from typing import Iterator, Set

import numba
import numpy as np
from numba import njit, prange

# Threads of the two parallel grid kernels (grid_normals, structure_fields): each has a few milliseconds of work per
# frame, so a bigger team only adds wake-ups and barrier waits, and its spinning threads take cores from speech and
# the language model.  Two keep nearly all of the gain on an idle CPU.  The outputs do not depend on the count.
GRID_THREADS = 2


def capped_threads() -> None:
    """Limit the calling thread's numba team for the next parallel kernel to ``GRID_THREADS``."""
    numba.set_num_threads(max(1, min(GRID_THREADS, numba.config.NUMBA_NUM_THREADS)))

R_PLANE = 0.30                     # m: neighbourhood of the true-top test
RHO = 0.05                         # m: definitional horizontal reach of a contact
K_GRID = 4.0                       # grid steps: reach that follows the sampling interval
REACH_3D = math.hypot(RHO, RHO)    # m: (plan, height) ball of the contact candidates
REACH_IMG = 4.0 + 1e-6             # grid steps: image ball of the contact candidates


@njit(cache=True)
def hash_grid(xy, cell):
    """Points bucketed in square plan cells of side ``cell`` (neighbours within ``cell`` lie in the 3 x 3 block
    of cells around a query): (x0, y0, 1 / cell, nx, ny, order, start, end)."""
    m = xy.shape[0]
    x0, y0 = xy[:, 0].min(), xy[:, 1].min()
    inv = 1.0 / cell
    key = np.empty(m, np.int64)
    nx = 0
    ny = 0
    ix = np.empty(m, np.int64)
    iy = np.empty(m, np.int64)
    for i in range(m):
        ix[i] = int(math.floor((xy[i, 0] - x0) * inv))
        iy[i] = int(math.floor((xy[i, 1] - y0) * inv))
        nx = max(nx, ix[i] + 1)
        ny = max(ny, iy[i] + 1)
    counts = np.zeros(nx * ny, np.int64)
    for i in range(m):
        key[i] = ix[i] * ny + iy[i]
        counts[key[i]] += 1
    end = np.cumsum(counts)
    start = end - counts
    fill = start.copy()
    order = np.empty(m, np.int64)
    for i in range(m):
        order[fill[key[i]]] = i
        fill[key[i]] += 1
    return x0, y0, inv, nx, ny, order, start, end


@njit(cache=True)
def contact_arrays(rc, spacing, n3):
    """(r0, c0, pixel index map, reach per point, has-normal per point) of one region."""
    r0, c0 = rc[:, 0].min(), rc[:, 1].min()
    r1, c1 = rc[:, 0].max(), rc[:, 1].max()
    pixel = -np.ones((r1 - r0 + 1, c1 - c0 + 1), np.int64)
    m = rc.shape[0]
    reach = np.empty(m)
    has_normal = np.empty(m, np.bool_)
    for i in range(m):
        pixel[rc[i, 0] - r0, rc[i, 1] - c0] = i
        reach[i] = max(RHO, K_GRID * min(spacing[i], 0.05))
        has_normal[i] = math.sqrt(n3[i, 0] ** 2 + n3[i, 1] ** 2 + n3[i, 2] ** 2) >= 0.5
    return r0, c0, pixel, reach, has_normal


class ContactData:
    """Per-region arrays of the compiled contact test, built once per frame and region."""

    def __init__(self, g):
        self.near = hash_grid(g.xy, REACH_3D)
        self.plane = hash_grid(g.xy, R_PLANE)
        self.r0, self.c0, self.pixel, self.reach, self.has_normal = contact_arrays(g.rc, g.spacing, g.n3)
        self.memo = -np.ones(len(g.h), np.int8)


@njit(cache=True)
def _bearing(p, xy, h, P, nu, n3, has_normal, cos_phi, g_x0, g_y0, g_inv, g_nx, g_ny, g_order, g_start, g_end,
             memo):
    if memo[p] >= 0:
        return memo[p] == 1
    if nu[p] >= cos_phi:
        memo[p] = 1
        return True
    hp = h[p] + 0.03
    cx = int(math.floor((xy[p, 0] - g_x0) * g_inv))
    cy = int(math.floor((xy[p, 1] - g_y0) * g_inv))
    r2 = R_PLANE * R_PLANE
    for gx in range(max(cx - 1, 0), min(cx + 2, g_nx)):
        for gy in range(max(cy - 1, 0), min(cy + 2, g_ny)):
            cell = gx * g_ny + gy
            for k in range(g_start[cell], g_end[cell]):
                q = g_order[k]
                if not h[q] > hp:
                    continue
                dx = xy[q, 0] - xy[p, 0]
                dy = xy[q, 1] - xy[p, 1]
                if dx * dx + dy * dy > r2:
                    continue
                if has_normal[p]:
                    s = (P[q, 0] - P[p, 0]) * n3[p, 0] + (P[q, 1] - P[p, 1]) * n3[p, 1] + \
                        (P[q, 2] - P[p, 2]) * n3[p, 2]
                    if abs(s) <= 0.03:
                        memo[p] = 0
                        return False
                elif math.sqrt(dx * dx + dy * dy) <= 0.02:
                    memo[p] = 0
                    return False
    memo[p] = 1
    return True


@njit(cache=True)
def _cover(bxy, bh, brc, xy, h, P, nu, n3, has_normal, reach, cos_phi, pixel, r0, c0,
           n_x0, n_y0, n_inv, n_nx, n_ny, n_order, n_start, n_end,
           p_x0, p_y0, p_inv, p_nx, p_ny, p_order, p_start, p_end, memo):
    covered = 0
    r3 = REACH_3D * REACH_3D
    ri2 = REACH_IMG * REACH_IMG
    H, W = pixel.shape
    for s in range(len(bh)):
        hit = False
        for dr in range(-4, 5):
            if hit:
                break
            rr = brc[s, 0] + dr - r0
            if rr < 0 or rr >= H:
                continue
            for dc in range(-4, 5):
                if dr * dr + dc * dc > ri2:
                    continue
                cc = brc[s, 1] + dc - c0
                if cc < 0 or cc >= W:
                    continue
                q = pixel[rr, cc]
                if q < 0 or abs(h[q] - bh[s]) > 0.05:
                    continue
                dx = xy[q, 0] - bxy[s, 0]
                dy = xy[q, 1] - bxy[s, 1]
                if math.sqrt(dx * dx + dy * dy) <= reach[q] and _bearing(
                        q, xy, h, P, nu, n3, has_normal, cos_phi, p_x0, p_y0, p_inv, p_nx, p_ny, p_order, p_start,
                        p_end, memo):
                    hit = True
                    break
        if not hit:
            cx = int(math.floor((bxy[s, 0] - n_x0) * n_inv))
            cy = int(math.floor((bxy[s, 1] - n_y0) * n_inv))
            for gx in range(max(cx - 1, 0), min(cx + 2, n_nx)):
                if hit:
                    break
                for gy in range(max(cy - 1, 0), min(cy + 2, n_ny)):
                    if hit:
                        break
                    cell = gx * n_ny + gy
                    for k in range(n_start[cell], n_end[cell]):
                        q = n_order[k]
                        dx = xy[q, 0] - bxy[s, 0]
                        dy = xy[q, 1] - bxy[s, 1]
                        dh = h[q] - bh[s]
                        if dx * dx + dy * dy + dh * dh > r3 or abs(dh) > 0.05:
                            continue
                        if math.sqrt(dx * dx + dy * dy) <= reach[q] and _bearing(
                                q, xy, h, P, nu, n3, has_normal, cos_phi, p_x0, p_y0, p_inv, p_nx, p_ny, p_order,
                                p_start, p_end, memo):
                            hit = True
                            break
        if hit:
            covered += 1
    return covered


def contact_count(pi, pj, data: ContactData, cos_phi: float) -> int:
    """Base points of region i that touch a bearing point of region j."""
    return int(_cover(pi.bxy, pi.bh, pi.brc, pj.xy, pj.h, pj.P, pj.nu, pj.n3, data.has_normal, data.reach, cos_phi,
                      data.pixel, data.r0, data.c0, *data.near, *data.plane, data.memo))


@njit(cache=True)
def region_boxes(order, offsets, X, up, flat, W, min_pts):
    """Per region core with >= min_pts points: (ids, lo, hi) of (plan x, plan y, height, grid row, grid col)."""
    R = len(offsets) - 2
    ids = np.empty(R, np.int64)
    lo = np.empty((R, 5))
    hi = np.empty((R, 5))
    n = 0
    v = np.empty(5)
    for k in range(1, R + 1):
        a, b = offsets[k], offsets[k + 1]
        if b - a < min_pts:
            continue
        for t in range(5):
            lo[n, t] = np.inf
            hi[n, t] = -np.inf
        for i in range(a, b):
            p = order[i]
            v[0] = X[p, 0] * flat[0, 0] + X[p, 1] * flat[1, 0] + X[p, 2] * flat[2, 0]
            v[1] = X[p, 0] * flat[0, 1] + X[p, 1] * flat[1, 1] + X[p, 2] * flat[2, 1]
            v[2] = X[p, 0] * up[0] + X[p, 1] * up[1] + X[p, 2] * up[2]
            v[3] = p // W
            v[4] = p % W
            for t in range(5):
                lo[n, t] = min(lo[n, t], v[t])
                hi[n, t] = max(hi[n, t], v[t])
        ids[n] = k
        n += 1
    return ids[:n], lo[:n], hi[:n]


@njit(cache=True)
def touching(ids, lo, hi, bxy, bh, brc, reach3, reach_img, margin):
    """Regions whose boxes are within reach of a base (height +-5 cm, and plan reach or image reach)."""
    out = np.empty(len(ids), np.int64)
    m = 0
    blo = np.array([bxy[:, 0].min(), bxy[:, 1].min(), bh.min(), brc[:, 0].min(), brc[:, 1].min()])
    bhi = np.array([bxy[:, 0].max(), bxy[:, 1].max(), bh.max(), brc[:, 0].max(), brc[:, 1].max()])
    for i in range(len(ids)):
        if hi[i, 2] < blo[2] - 0.05 - margin or lo[i, 2] > bhi[2] + 0.05 + margin:
            continue
        plan = True
        for t in range(2):
            if lo[i, t] - bhi[t] > reach3 + margin or blo[t] - hi[i, t] > reach3 + margin:
                plan = False
        img = True
        for t in range(3, 5):
            if lo[i, t] - bhi[t] > reach_img or blo[t] - hi[i, t] > reach_img:
                img = False
        if plan or img:
            out[m] = ids[i]
            m += 1
    return out[:m]


class ContactIndex:
    """Plan, height and image bounding boxes of every region's depth-layer core, to skip region pairs that
    cannot touch (a margin of 1e-9 m keeps the skip exact under rounding)."""

    MARGIN = 1e-9

    def __init__(self, regions, grid, up: np.ndarray, flat: np.ndarray):
        order, offsets = regions.core_groups
        self.ids, self.lo, self.hi = region_boxes(order, offsets, grid.X.reshape(-1, 3), up, flat, grid.shape[1], 8)

    def candidates(self, g, k: int, exclude: Set[int]) -> Iterator[int]:
        """Regions whose bearing points could touch the base of region k (geometry ``g``), ascending."""
        for j in touching(self.ids, self.lo, self.hi, g.bxy, g.bh, g.brc, REACH_3D, REACH_IMG, self.MARGIN):
            if j != k and j not in exclude:
                yield int(j)


# --------------------------------------------------------------------------- grid kernels
@njit(cache=True, nogil=True)
def cone_mean_up(n, up0, cos_cones, min_normals):
    """G1 cone narrowing on unit normals ``n`` (m x 3): orient towards the current up, average the normals in
    the cone, repeat with the next cone; stops at the first cone with fewer than ``min_normals``."""
    m = n.shape[0]
    up = up0.copy()
    sign = np.ones(m)
    for i in range(m):
        if n[i, 0] * up[0] + n[i, 1] * up[1] + n[i, 2] * up[2] < 0:
            sign[i] = -1.0
    for c in range(len(cos_cones)):
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        cnt = 0
        for i in range(m):
            a0, a1, a2 = sign[i] * n[i, 0], sign[i] * n[i, 1], sign[i] * n[i, 2]
            if a0 * up[0] + a1 * up[1] + a2 * up[2] >= cos_cones[c]:
                s0 += a0
                s1 += a1
                s2 += a2
                cnt += 1
        if cnt < min_normals:
            break
        v0, v1, v2 = s0 / cnt, s1 / cnt, s2 / cnt
        norm = math.sqrt(v0 * v0 + v1 * v1 + v2 * v2)
        up[0], up[1], up[2] = v0 / norm, v1 / norm, v2 / norm
        for i in range(m):
            a0, a1, a2 = sign[i] * n[i, 0], sign[i] * n[i, 1], sign[i] * n[i, 2]
            if a0 * up[0] + a1 * up[1] + a2 * up[2] < 0:
                sign[i] = -sign[i]
    return up


@njit(cache=True, parallel=True, nogil=True)
def grid_normals(Xs, X, ok, k):
    """Unit normals from smoothed points ``Xs``: cross product of central differences over +-k grid steps, only
    where the four neighbours are valid and depth-continuous with the centre (|dz| <= 0.03 + 0.05 z), oriented
    towards the camera; NaN elsewhere."""
    H, W = ok.shape
    n = np.full((H, W, 3), np.nan)
    for r in prange(k, H - k):
        for c in range(k, W - k):
            if not (ok[r, c] and ok[r, c + k] and ok[r, c - k] and ok[r + k, c] and ok[r - k, c]):
                continue
            a0 = Xs[r, c + k, 0] - Xs[r, c - k, 0]
            a1 = Xs[r, c + k, 1] - Xs[r, c - k, 1]
            a2 = Xs[r, c + k, 2] - Xs[r, c - k, 2]
            b0 = Xs[r + k, c, 0] - Xs[r - k, c, 0]
            b1 = Xs[r + k, c, 1] - Xs[r - k, c, 1]
            b2 = Xs[r + k, c, 2] - Xs[r - k, c, 2]
            c0 = a1 * b2 - a2 * b1
            c1 = a2 * b0 - a0 * b2
            c2 = a0 * b1 - a1 * b0
            nn = math.sqrt(c0 * c0 + c1 * c1 + c2 * c2)
            if not nn > 1e-12:
                continue
            z = X[r, c, 2]
            tol = 0.03 + 0.05 * z
            if abs(X[r, c + k, 2] - z) > tol or abs(X[r, c - k, 2] - z) > tol or \
                    abs(X[r + k, c, 2] - z) > tol or abs(X[r - k, c, 2] - z) > tol:
                continue
            u0, u1, u2 = c0 / nn, c1 / nn, c2 / nn
            if u0 * X[r, c, 0] + u1 * X[r, c, 1] + u2 * X[r, c, 2] > 0:
                u0, u1, u2 = -u0, -u1, -u2
            n[r, c, 0] = u0
            n[r, c, 1] = u1
            n[r, c, 2] = u2
    return n


@njit(cache=True, nogil=True)
def structure_candidates(ok, flat, cu, sin_v):
    """Flat grid indices of the points a horizontal level can hold (valid depth, flat or no normal) and of the
    points a vertical plane can hold (valid depth, no normal or |n . up| <= ``sin_v``), in raster order."""
    H, W = ok.shape
    ih = np.empty(H * W, np.int64)
    iv = np.empty(H * W, np.int64)
    a = 0
    b = 0
    for r in range(H):
        for c in range(W):
            if not ok[r, c]:
                continue
            p = r * W + c
            if flat[r, c]:
                ih[a] = p
                a += 1
            v = cu[r, c]
            if math.isnan(v) or abs(v) <= sin_v:
                iv[b] = p
                b += 1
    return ih[:a], iv[:b]


@njit(cache=True, nogil=True)
def gather_points(idx, X, tol, n):
    """Points, membership tolerances and normals of the flat grid indices ``idx``, contiguous."""
    m = len(idx)
    Xc = np.empty((m, 3))
    nc = np.empty((m, 3))
    tc = np.empty(m)
    for i in range(m):
        p = idx[i]
        for k in range(3):
            Xc[i, k] = X[p, k]
            nc[i, k] = n[p, k]
        tc[i] = tol[p]
    return Xc, tc, nc


@njit(cache=True, nogil=True)
def plane_members(idx, Xc, tc, nc, nk, dk, cos_n, use_normal, claimed, skip_claimed):
    """The candidates (``idx`` with their gathered points) within their tolerance of the plane nk . X = dk; with
    ``use_normal`` the normal (where there is one) must be within acos(cos_n) of nk; with ``skip_claimed`` claimed
    points are left out.  Flat grid indices in raster order."""
    out = np.empty(len(idx), np.int64)
    m = 0
    for i in range(len(idx)):
        p = idx[i]
        if skip_claimed and claimed[p]:
            continue
        d = abs(Xc[i, 0] * nk[0] + Xc[i, 1] * nk[1] + Xc[i, 2] * nk[2] - dk)
        if not d <= tc[i]:
            continue
        if use_normal and not math.isnan(nc[i, 0]):
            if not nc[i, 0] * nk[0] + nc[i, 1] * nk[1] + nc[i, 2] * nk[2] >= cos_n:
                continue
        out[m] = p
        m += 1
    return out[:m]


@njit(cache=True)
def _find(parent, i):
    root = i
    while parent[root] != root:
        root = parent[root]
    while parent[i] != root:
        nxt = parent[i]
        parent[i] = root
        i = nxt
    return root


@njit(cache=True, nogil=True)
def claim_components(members, claimed, seg, pos, W, min_pts, start):
    """Give the 8-connected components of the unclaimed ``members`` (flat grid indices in raster order, grid
    width W) with >= ``min_pts`` points the segment ids ``start``, ``start`` + 1, ... in raster order of their first
    point and mark them claimed; returns their sizes.  ``pos`` is a flat grid of -1, used as scratch and restored."""
    kept = [np.int64(0)][:0]
    free = np.empty(len(members), np.int64)
    k = 0
    for p in members:
        if not claimed[p]:
            pos[p] = k
            free[k] = p
            k += 1
    parent = np.arange(k)
    for i in range(k):
        p = free[i]
        r = p // W
        c = p - r * W
        for dr, dc in ((-1, -1), (-1, 0), (-1, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if rr < 0 or cc < 0 or cc >= W:
                continue
            j = pos[rr * W + cc]
            if j < 0:
                continue
            a, b = _find(parent, i), _find(parent, j)
            if a != b:
                if a < b:
                    parent[b] = a
                else:
                    parent[a] = b
    lab = np.zeros(k, np.int64)
    root_label = np.zeros(k, np.int64)
    sizes = np.zeros(k + 1, np.int64)
    count = 0
    for i in range(k):
        root = _find(parent, i)
        if root_label[root] == 0:
            count += 1
            root_label[root] = count
        lab[i] = root_label[root]
        sizes[lab[i]] += 1
    new_id = -np.ones(count + 1, np.int64)
    nxt = start
    for q in range(1, count + 1):
        if sizes[q] >= min_pts:
            new_id[q] = nxt
            nxt += 1
            kept.append(sizes[q])
    for i in range(k):
        p = free[i]
        pos[p] = -1
        if new_id[lab[i]] >= 0:
            seg[p] = new_id[lab[i]]
            claimed[p] = True
    return kept


@njit(cache=True, parallel=True, nogil=True)
def structure_fields(X, n, ok, up, cos_up, cos_flat, sin_vert, tol_min, tol_k):
    """Per grid point: height h along up (NaN without depth), the up-component of the normal cu (NaN without
    a normal), the plane-membership tolerance max(tol_min, tol_k sigma_z), and the masks upward-facing,
    flat-or-no-normal and vertical."""
    H, W = ok.shape
    h = np.full((H, W), np.nan)
    cu = np.full((H, W), np.nan)
    tol = np.empty((H, W))
    upward = np.zeros((H, W), np.bool_)
    flat = np.zeros((H, W), np.bool_)
    vertical = np.zeros((H, W), np.bool_)
    for r in prange(H):
        for c in range(W):
            z = X[r, c, 2] if ok[r, c] else 1.0
            s = 0.0012 + 0.0019 * (z - 0.4) ** 2
            tol[r, c] = max(tol_min, tol_k * s)
            if ok[r, c]:
                h[r, c] = X[r, c, 0] * up[0] + X[r, c, 1] * up[1] + X[r, c, 2] * up[2]
            if math.isnan(n[r, c, 0]):
                flat[r, c] = True
                continue
            v = n[r, c, 0] * up[0] + n[r, c, 1] * up[1] + n[r, c, 2] * up[2]
            cu[r, c] = v
            upward[r, c] = v >= cos_up
            flat[r, c] = v >= cos_flat
            vertical[r, c] = abs(v) <= sin_vert
    return h, cu, tol, upward, flat, vertical


@njit(cache=True, nogil=True)
def free_in_direction(psi, vp, claimed, dpsi, max_angle):
    """Indices of the vertical points (flat grid indices ``vp``) not yet claimed whose normal azimuth lies within
    ``max_angle`` of dpsi."""
    out = np.empty(len(psi), np.int64)
    two_pi = 2.0 * math.pi
    m = 0
    for i in range(len(psi)):
        if claimed[vp[i]]:
            continue
        t = (psi[i] - dpsi) % two_pi
        if min(t, two_pi - t) <= max_angle:
            out[m] = i
            m += 1
    return out[:m]


# --------------------------------------------------------------------------- region kernels
@njit(cache=True)
def group_by_label(flat, n_labels):
    """Indices of ``flat`` grouped by label 1..n_labels (row-major inside each group): (order, offsets), the
    pixels of label k being order[offsets[k]:offsets[k + 1]]."""
    counts = np.zeros(n_labels + 2, np.int64)
    for v in flat:
        counts[v + 1] += 1
    offsets = np.cumsum(counts)[:n_labels + 2]
    fill = offsets.copy()
    order = np.empty(len(flat), np.int64)
    for i in range(len(flat)):
        v = flat[i]
        order[fill[v]] = i
        fill[v] += 1
    return order, offsets


@njit(cache=True)
def depth_layer_cores(lab, Z, n_regions, min_share, a, b):
    """Depth-layer core of every region (``lab`` = region id on valid depth, else 0): 4-neighbour components of
    equal label whose depths differ by <= a + b min(z1, z2); components holding >= ``min_share`` of the region
    are kept, else the largest one (the first in raster order on a tie)."""
    H, W = lab.shape
    parent = np.arange(H * W)
    for r in range(H):
        for c in range(W):
            k = lab[r, c]
            if k == 0:
                continue
            p = r * W + c
            z = Z[r, c]
            if c + 1 < W and lab[r, c + 1] == k:
                z2 = Z[r, c + 1]
                if abs(z - z2) <= a + b * min(z, z2):
                    x, y = _find(parent, p), _find(parent, p + 1)
                    if x != y:
                        parent[max(x, y)] = min(x, y)
            if r + 1 < H and lab[r + 1, c] == k:
                z2 = Z[r + 1, c]
                if abs(z - z2) <= a + b * min(z, z2):
                    x, y = _find(parent, p), _find(parent, p + W)
                    if x != y:
                        parent[max(x, y)] = min(x, y)
    comp = -np.ones(H * W, np.int64)
    root_comp = -np.ones(H * W, np.int64)
    n_comp = 0
    comp_size = np.zeros(H * W, np.int64)
    comp_region = np.zeros(H * W, np.int64)
    region_size = np.zeros(n_regions + 1, np.int64)
    for r in range(H):
        for c in range(W):
            k = lab[r, c]
            if k == 0:
                continue
            p = r * W + c
            root = _find(parent, p)
            if root_comp[root] < 0:
                root_comp[root] = n_comp
                comp_region[n_comp] = k
                n_comp += 1
            q = root_comp[root]
            comp[p] = q
            comp_size[q] += 1
            region_size[k] += 1
    keep = np.zeros(n_comp, np.bool_)
    has_keep = np.zeros(n_regions + 1, np.bool_)
    best = -np.ones(n_regions + 1, np.int64)
    for q in range(n_comp):
        k = comp_region[q]
        if comp_size[q] >= min_share * region_size[k]:
            keep[q] = True
            has_keep[k] = True
        if best[k] < 0 or comp_size[q] > comp_size[best[k]]:
            best[k] = q
    for k in range(1, n_regions + 1):
        if not has_keep[k] and best[k] >= 0:
            keep[best[k]] = True
    core = np.zeros((H, W), np.int64)
    for r in range(H):
        for c in range(W):
            q = comp[r * W + c]
            if q >= 0 and keep[q]:
                core[r, c] = lab[r, c]
    return core


@njit(cache=True)
def quantile_sorted(s, q):
    """``np.quantile(x, q)`` (linear method) of the sorted values ``s``, numerically identical."""
    n = len(s)
    v = (n - 1) * q
    if v >= n - 1:
        return s[n - 1]
    if v < 0:
        return s[0]
    p = int(math.floor(v))
    g = v - p
    a, b = s[p], s[p + 1]
    d = b - a
    if g >= 0.5:
        return b - d * (1 - g)
    return a + d * g


@njit(cache=True)
def median_sorted(s):
    n = len(s)
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


@njit(cache=True)
def ground_candidate_stats(order, offsets, X, n, up, cos_up, min_pts):
    """Per region core (grouped pixels): (points, points with a normal, of them facing up within acos(cos_up),
    median height along up); the median only for cores with >= min_pts points and normals, half facing up."""
    R = len(offsets) - 2
    cnt = np.zeros(R + 1, np.int64)
    n_ok = np.zeros(R + 1, np.int64)
    n_up = np.zeros(R + 1, np.int64)
    med = np.full(R + 1, np.nan)
    for k in range(1, R + 1):
        a, b = offsets[k], offsets[k + 1]
        cnt[k] = b - a
        if b - a < min_pts:
            continue
        for i in range(a, b):
            p = order[i]
            if not (math.isnan(n[p, 0]) or math.isnan(n[p, 1]) or math.isnan(n[p, 2])):
                n_ok[k] += 1
                if n[p, 0] * up[0] + n[p, 1] * up[1] + n[p, 2] * up[2] >= cos_up:
                    n_up[k] += 1
        if n_ok[k] < min_pts or n_up[k] / n_ok[k] < 0.5:
            continue
        hs = np.empty(b - a)
        for i in range(a, b):
            p = order[i]
            hs[i - a] = X[p, 0] * up[0] + X[p, 1] * up[1] + X[p, 2] * up[2]
        hs.sort()
        med[k] = median_sorted(hs)
    return cnt, n_ok, n_up, med


@njit(cache=True)
def share_on_plane(pix, X, nrm, d, eps):
    """Share of the points within ``eps`` of the plane nrm . X = d."""
    hit = 0
    for p in pix:
        if abs(X[p, 0] * nrm[0] + X[p, 1] * nrm[1] + X[p, 2] * nrm[2] - d) <= eps:
            hit += 1
    return hit / len(pix)


@njit(cache=True)
def region_points(pix, X, n, up, flat, H, W):
    """Arrays of one region's depth-layer core for the support tests: points, height, plan coordinates, grid
    (row, column), up-cosine of the normal (0 without), normal (0 without), local sampling interval (largest 3-D
    distance to a 4-neighbour of the same core), base mask (height <= Q05 + 2 cm) and Q05 / Q95 of height."""
    m = len(pix)
    P = np.empty((m, 3))
    h = np.empty(m)
    xy = np.empty((m, 2))
    rc = np.empty((m, 2), np.int64)
    nu = np.zeros(m)
    n3 = np.zeros((m, 3))
    inside = np.zeros(H * W, np.bool_)
    for i in range(m):
        inside[pix[i]] = True
    for i in range(m):
        p = pix[i]
        for c in range(3):
            P[i, c] = X[p, c]
        h[i] = P[i, 0] * up[0] + P[i, 1] * up[1] + P[i, 2] * up[2]
        xy[i, 0] = P[i, 0] * flat[0, 0] + P[i, 1] * flat[1, 0] + P[i, 2] * flat[2, 0]
        xy[i, 1] = P[i, 0] * flat[0, 1] + P[i, 1] * flat[1, 1] + P[i, 2] * flat[2, 1]
        rc[i, 0] = p // W
        rc[i, 1] = p % W
        if not (math.isnan(n[p, 0]) or math.isnan(n[p, 1]) or math.isnan(n[p, 2])):
            nu[i] = n[p, 0] * up[0] + n[p, 1] * up[1] + n[p, 2] * up[2]
        for c in range(3):
            if not math.isnan(n[p, c]):
                n3[i, c] = n[p, c]
    spacing = np.zeros(m)
    for i in range(m):
        r, c = rc[i, 0], rc[i, 1]
        best = np.nan
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            r2 = min(max(r + dr, 0), H - 1)
            c2 = min(max(c + dc, 0), W - 1)
            q = r2 * W + c2
            if not inside[q]:
                continue
            d0 = X[q, 0] - P[i, 0]
            d1 = X[q, 1] - P[i, 1]
            d2 = X[q, 2] - P[i, 2]
            dist = math.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
            if math.isnan(best) or dist > best:
                best = dist
        spacing[i] = 0.0 if math.isnan(best) else best
    hs = np.sort(h)
    q05 = quantile_sorted(hs, 0.05)
    q95 = quantile_sorted(hs, 0.95)
    base = h <= q05 + 0.02
    return P, h, xy, rc, nu, n3, spacing, base, q05, q95, hs[0], hs[m - 1]


@njit(cache=True)
def points_in_convex(poly, pts):
    """Share of the points inside (or on) the counter-clockwise convex polygon ``poly``."""
    inside = 0
    k = len(poly)
    for i in range(len(pts)):
        x, y = pts[i, 0], pts[i, 1]
        ok = True
        for j in range(k):
            ax, ay = poly[j, 0], poly[j, 1]
            bx, by = poly[(j + 1) % k, 0], poly[(j + 1) % k, 1]
            if (bx - ax) * (y - ay) - (by - ay) * (x - ax) < 0:
                ok = False
                break
        if ok:
            inside += 1
    return inside / len(pts)


@njit(cache=True)
def ring_l1(mask, radius):
    """Pixels within L1 distance ``radius`` of the mask but not in it (``binary_dilation`` with the cross
    element iterated ``radius`` times, minus the mask)."""
    H, W = mask.shape
    out = np.zeros((H, W), np.bool_)
    for r in range(H):
        for c in range(W):
            if not mask[r, c]:
                continue
            for dr in range(-radius, radius + 1):
                rem = radius - abs(dr)
                for dc in range(-rem, rem + 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < H and 0 <= cc < W and not mask[rr, cc]:
                        out[rr, cc] = True
    return out


@njit(cache=True)
def surround_holder(ring, labels, n_labels, share):
    """The region owning >= ``share`` of the ring (unlabelled pixels count), else -1."""
    total = 0
    counts = np.zeros(n_labels + 1, np.int64)
    for r in range(ring.shape[0]):
        for c in range(ring.shape[1]):
            if ring[r, c]:
                total += 1
                counts[labels[r, c]] += 1
    if total == 0:
        return -1
    best = -1
    for j in range(1, len(counts)):
        if counts[j] > 0 and (best < 0 or counts[j] > counts[best]):
            best = j
    if best < 0:
        return -1
    return best if counts[best] / total >= share else -1


@njit(cache=True)
def lowest_rows(rows, cols, W):
    """Columns (ascending) of a pixel set and the lowest row in each."""
    low = -np.ones(W, np.int64)
    for i in range(len(rows)):
        if rows[i] > low[cols[i]]:
            low[cols[i]] = rows[i]
    cs = np.nonzero(low >= 0)[0]
    return cs, low[cs]


@njit(cache=True)
def beneath_vote(cols, low, labels, n_labels, k, max_rows):
    """Most frequent first other region met walking down <= max_rows from each bottom-edge pixel (ties: the
    first voted), else -1."""
    H = labels.shape[0]
    votes = np.zeros(n_labels + 1, np.int64)
    first = np.full(n_labels + 1, len(cols) + 1, np.int64)
    for i in range(len(cols)):
        for rr in range(low[i] + 1, min(H, low[i] + 1 + max_rows)):
            v = labels[rr, cols[i]]
            if v > 0 and v != k:
                votes[v] += 1
                if first[v] > i:
                    first[v] = i
                break
    best = -1
    for j in range(len(votes)):
        if votes[j] > 0 and (best < 0 or votes[j] > votes[best]
                             or (votes[j] == votes[best] and first[j] < first[best])):
            best = j
    return best


@njit(cache=True)
def base_visibility_cols(cols, low, labels, n_labels, Z, r0, r1, eps):
    """Bottom-edge visibility: (visible columns, per column the occluding region or 0 / -1 when not occluded).
    A column is occluded when the median depth of grid rows r0..r1 below its lowest pixel is nearer than the
    edge (median of that pixel and the one above) by more than eps; no valid depth below or at the edge counts
    as visible; a column whose band is outside the image is neither."""
    H = labels.shape[0]
    visible = 0
    occluder = -np.ones(len(cols), np.int64)
    zb = np.empty(r1 - r0 + 1)
    for i in range(len(cols)):
        c, r = cols[i], low[i]
        if r + r0 > H - 1:
            continue
        nb = 0
        for rr in range(r + r0, min(H, r + r1 + 1)):
            z = Z[rr, c]
            if not math.isnan(z):
                zb[nb] = z
                nb += 1
        za = Z[r - 1, c] if r >= 1 else np.nan
        zc = Z[r, c]
        if math.isnan(za) and math.isnan(zc):
            z0 = np.nan
        elif math.isnan(za):
            z0 = zc
        elif math.isnan(zc):
            z0 = za
        else:
            z0 = (min(za, zc) + max(za, zc)) / 2.0
        if nb == 0 or math.isnan(z0):
            visible += 1
            continue
        s = np.sort(zb[:nb])
        if median_sorted(s) < z0 - eps:
            counts = np.zeros(n_labels + 1, np.int64)
            for rr in range(r + r0, min(H, r + r1 + 1)):
                if not math.isnan(Z[rr, c]) and labels[rr, c] > 0:
                    counts[labels[rr, c]] += 1
            occluder[i] = np.argmax(counts) if counts.max() > 0 else 0
            continue
        visible += 1
    return visible, occluder


# --------------------------------------------------------------------------- object kernels
@njit(cache=True, nogil=True)
def object_grid_points(mask, ok, box, trim, n_min):
    """The object's grid points inside its mask box (x0, y0, x1, y1): the mask eroded by ``trim`` px (square
    kernel; pixels outside the image do not erode), sampled every second pixel, with valid depth; the un-eroded
    mask when fewer than ``n_min`` remain.  Returns (flat grid indices in row-major order, the grid mask over
    the box's grid rows / columns, its first grid row and column)."""
    H, W = mask.shape
    h, w = ok.shape
    gy0, gx0 = (box[1] + 1) // 2, (box[0] + 1) // 2
    gy1, gx1 = min(h, (box[3] + 1) // 2), min(w, (box[2] + 1) // 2)
    g = np.zeros((max(gy1 - gy0, 0), max(gx1 - gx0, 0)), np.bool_)
    full = np.zeros_like(g)
    n_g = 0
    n_full = 0
    for i in range(gy0, gy1):
        y = 2 * i
        for j in range(gx0, gx1):
            x = 2 * j
            if not (mask[y, x] and ok[i, j]):
                continue
            full[i - gy0, j - gx0] = True
            n_full += 1
            inner = True
            for yy in range(max(0, y - trim), min(H, y + trim + 1)):
                for xx in range(max(0, x - trim), min(W, x + trim + 1)):
                    if not mask[yy, xx]:
                        inner = False
                        break
                if not inner:
                    break
            if inner:
                g[i - gy0, j - gx0] = True
                n_g += 1
    if n_g < n_min:
        g, n_g = full, n_full
    idx = np.empty(n_g, np.int64)
    m = 0
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            if g[i, j]:
                idx[m] = (i + gy0) * w + (j + gx0)
                m += 1
    return idx, g, gy0, gx0


@njit(cache=True, nogil=True)
def first_in_voxel(P, voxel):
    """Indices (ascending) of the first point of every occupied voxel of side ``voxel``."""
    m = P.shape[0]
    q = np.empty((m, 3), np.int64)
    for i in range(m):
        for c in range(3):
            q[i, c] = int(math.floor(P[i, c] / voxel))
    lo0, lo1, lo2 = q[:, 0].min(), q[:, 1].min(), q[:, 2].min()
    s1 = q[:, 1].max() - lo1 + 1
    s2 = q[:, 2].max() - lo2 + 1
    key = np.empty(m, np.int64)
    for i in range(m):
        key[i] = ((q[i, 0] - lo0) * s1 + (q[i, 1] - lo1)) * s2 + (q[i, 2] - lo2)
    order = np.argsort(key)
    first = np.empty(m, np.int64)
    n = 0
    for t in range(m):
        if t == 0 or key[order[t]] != key[order[t - 1]]:
            first[n] = order[t]
            n += 1
        elif order[t] < first[n - 1]:
            first[n - 1] = order[t]
    return np.sort(first[:n])


@njit(cache=True, nogil=True)
def lower_boundary_cols(g, gy0, gx0, Z, X, r, f, rows0, rows1, eps):
    """(bearing, hidden) per grid column of the object (grid mask ``g`` placed at grid row / column gy0, gx0):
    bearing of its lowest pixel; hidden when the median depth of grid rows rows0..rows1 below it is nearer
    than the edge (median of the object's lowest three grid rows in that column) by > eps, or when that band is
    outside the image."""
    H = Z.shape[0]
    hh, ww = g.shape
    n = 0
    for c in range(ww):
        for rr in range(hh):
            if g[rr, c]:
                n += 1
                break
    out = np.empty((n, 2))
    k = 0
    vals = np.empty(4)
    for c in range(ww):
        low = -1
        for rr in range(hh - 1, -1, -1):
            if g[rr, c]:
                low = rr
                break
        if low < 0:
            continue
        R, C = low + gy0, c + gx0
        out[k, 0] = math.atan2(X[R, C, 0] * r[0] + X[R, C, 1] * r[1] + X[R, C, 2] * r[2],
                               X[R, C, 0] * f[0] + X[R, C, 1] * f[1] + X[R, C, 2] * f[2])
        if R + rows0 > H - 1:
            out[k, 1] = 1.0
            k += 1
            continue
        m = 0
        for rr in range(max(0, low - 2), low + 1):
            if g[rr, c] and not math.isnan(Z[rr + gy0, C]):
                vals[m] = Z[rr + gy0, C]
                m += 1
        z0 = median_sorted(np.sort(vals[:m])) if m > 0 else np.nan
        m = 0
        for RR in range(R + rows0, min(H, R + rows1 + 1)):
            if not math.isnan(Z[RR, C]):
                vals[m] = Z[RR, C]
                m += 1
        hidden = m > 0 and not math.isnan(z0) and median_sorted(np.sort(vals[:m])) < z0 - eps
        out[k, 1] = 1.0 if hidden else 0.0
        k += 1
    return out


# --------------------------------------------------------------------------- occlusion kernel
@njit(cache=True, nogil=True)
def _sigma(z):
    return 0.0012 + 0.0019 * (max(z, 0.4) - 0.4) ** 2


@njit(cache=True, nogil=True)
def boundary_counts(py, px, qy, qx, A, B, z, valid, walk, snap, gap, k_sigma):
    """(valid comparisons, votes +1, votes -1) at the boundary pixels (py, px) of A minus B, each read along the
    line to its nearest pixel (qy, qx) of B minus A: snap to the largest depth step within +-snap px, else the
    first valid pixel walking into A and into B (shadow walk)."""
    H, W = z.shape
    T = walk + gap + 2 * snap + 2
    n_in = walk + snap + 1
    ns = 2 * snap + 1
    zp = np.empty(ns)
    n_valid = 0
    plus = 0
    minus = 0
    for i in range(len(py)):
        dy = float(qy[i] - py[i])
        dx = float(qx[i] - px[i])
        norm = math.sqrt(dy * dy + dx * dx)
        dy /= norm
        dx /= norm
        for t in range(ns):
            tt = t - snap
            yy = int(np.rint(py[i] + tt * dy))
            xx = int(np.rint(px[i] + tt * dx))
            if 0 <= yy < H and 0 <= xx < W and valid[yy, xx]:
                zp[t] = z[yy, xx]
            else:
                zp[t] = np.nan
        best = -1.0
        za = np.nan
        zb = np.nan
        prev = -1
        for t in range(ns):
            if math.isnan(zp[t]):
                continue
            if prev >= 0:
                step = abs(zp[t] - zp[prev])
                if step > best:
                    best = step
                    za = zp[prev]
                    zb = zp[t]
            prev = t
        if math.isnan(za) or math.isnan(zb):
            fa = np.nan
            for t in range(n_in):
                yy = int(np.rint(py[i] + (-t) * dy))
                xx = int(np.rint(px[i] + (-t) * dx))
                if not (0 <= yy < H and 0 <= xx < W and A[yy, xx] and not B[yy, xx]):
                    break
                if valid[yy, xx]:
                    fa = z[yy, xx]
                    break
            fb = np.nan
            k_enter = -1
            for t in range(T):
                yy = int(np.rint(py[i] + (t + 1) * dy))
                xx = int(np.rint(px[i] + (t + 1) * dx))
                in_b = 0 <= yy < H and 0 <= xx < W and B[yy, xx] and not A[yy, xx]
                if k_enter < 0:
                    if not in_b:
                        continue
                    k_enter = t
                    if k_enter > gap + snap:
                        break
                elif not in_b:
                    break
                if t - k_enter > walk:
                    break
                if valid[yy, xx]:
                    fb = z[yy, xx]
                    break
            if not (math.isnan(fa) or math.isnan(fb)):
                za, zb = fa, fb
        if math.isnan(za) or math.isnan(zb):
            continue
        n_valid += 1
        tol = k_sigma * math.sqrt(_sigma(za) ** 2 + _sigma(zb) ** 2)
        diff = zb - za
        if diff > tol:
            plus += 1
        elif -diff > tol:
            minus += 1
    return n_valid, plus, minus


# --------------------------------------------------------------------------- object summary kernels
@njit(cache=True, nogil=True)
def kth_pair(a, k):
    """The k-th and (k+1)-th smallest values of ``a`` (the second is the k-th when k is the last index)."""
    p = np.partition(a, k)
    if k + 1 >= len(a):
        return p[k], p[k]
    return p[k], p[k + 1:].min()


@njit(cache=True, nogil=True)
def quantile_fast(a, q):
    """``np.quantile(a, q)`` (linear method) by partial selection, numerically identical."""
    n = len(a)
    v = (n - 1) * q
    if v >= n - 1:
        return a.max()
    if v < 0:
        return a.min()
    p = int(math.floor(v))
    g = v - p
    lo, hi = kth_pair(a, p)
    d = hi - lo
    if g >= 0.5:
        return hi - d * (1 - g)
    return lo + d * g


@njit(cache=True, nogil=True)
def plan_frame(P, up, r, f):
    """Lateral, forward and height coordinates and the bearing of every point."""
    m = P.shape[0]
    lat = np.empty(m)
    d = np.empty(m)
    h = np.empty(m)
    for i in range(m):
        lat[i] = P[i, 0] * r[0] + P[i, 1] * r[1] + P[i, 2] * r[2]
        d[i] = P[i, 0] * f[0] + P[i, 1] * f[1] + P[i, 2] * f[2]
        h[i] = P[i, 0] * up[0] + P[i, 1] * up[1] + P[i, 2] * up[2]
    return lat, d, h


@njit(cache=True, nogil=True)
def outside_octagon(x, y, margin):
    """Mask of the points that may be vertices of the convex hull: every point not strictly inside (by
    ``margin``) the octagon spanned by the extreme points along the axes and the diagonals."""
    m = len(x)
    ext = np.empty((8, 2))
    keys = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [-1.0, 1.0], [-1.0, 0.0], [-1.0, -1.0], [0.0, -1.0],
                     [1.0, -1.0]])
    for k in range(8):
        best = -np.inf
        for i in range(m):
            v = keys[k, 0] * x[i] + keys[k, 1] * y[i]
            if v > best:
                best = v
                ext[k, 0] = x[i]
                ext[k, 1] = y[i]
    keep = np.ones(m, np.bool_)
    for i in range(m):
        inside = True
        for k in range(8):
            ax, ay = ext[k, 0], ext[k, 1]
            bx, by = ext[(k + 1) % 8, 0], ext[(k + 1) % 8, 1]
            if (bx - ax) * (y[i] - ay) - (by - ay) * (x[i] - ax) <= margin * (abs(bx - ax) + abs(by - ay)):
                inside = False
                break
        keep[i] = not inside
    return keep


# --------------------------------------------------------------------------- relation kernels
@njit(cache=True, nogil=True)
def hash_grid3(P, cell):
    """Points bucketed in cubic cells of side ``cell``: (origin, 1 / cell, dims, order, start, end)."""
    m = P.shape[0]
    o = np.empty(3)
    for c in range(3):
        o[c] = P[:, c].min()
    inv = 1.0 / cell
    idx = np.empty((m, 3), np.int64)
    dims = np.zeros(3, np.int64)
    for i in range(m):
        for c in range(3):
            idx[i, c] = int(math.floor((P[i, c] - o[c]) * inv))
            dims[c] = max(dims[c], idx[i, c] + 1)
    key = (idx[:, 0] * dims[1] + idx[:, 1]) * dims[2] + idx[:, 2]
    counts = np.zeros(dims[0] * dims[1] * dims[2], np.int64)
    for i in range(m):
        counts[key[i]] += 1
    end = np.cumsum(counts)
    start = end - counts
    fill = start.copy()
    order = np.empty(m, np.int64)
    for i in range(m):
        order[fill[key[i]]] = i
        fill[key[i]] += 1
    return o, inv, dims, order, start, end


@njit(cache=True, nogil=True)
def near_kth(S, T, o, inv, dims, order, start, end, lam, k):
    """The k-th smallest distance from the points of S to their nearest point of T (bucketed in cells of side
    ``lam``) when at least k of them lie within ``lam``; NaN otherwise."""
    found = np.empty(len(S))
    n = 0
    lam2 = lam * lam
    for i in range(len(S)):
        cx = int(math.floor((S[i, 0] - o[0]) * inv))
        cy = int(math.floor((S[i, 1] - o[1]) * inv))
        cz = int(math.floor((S[i, 2] - o[2]) * inv))
        best = np.inf
        for gx in range(max(cx - 1, 0), min(cx + 2, dims[0])):
            for gy in range(max(cy - 1, 0), min(cy + 2, dims[1])):
                for gz in range(max(cz - 1, 0), min(cz + 2, dims[2])):
                    cell = (gx * dims[1] + gy) * dims[2] + gz
                    for t in range(start[cell], end[cell]):
                        q = order[t]
                        d0 = T[q, 0] - S[i, 0]
                        d1 = T[q, 1] - S[i, 1]
                        d2 = T[q, 2] - S[i, 2]
                        d = d0 * d0 + d1 * d1 + d2 * d2
                        if d < best:
                            best = d
        if best <= lam2:
            dist = math.sqrt(best)
            if dist <= lam:
                found[n] = dist
                n += 1
    if n < k:
        return np.nan
    return np.partition(found[:n], k - 1)[k - 1]


@njit(cache=True, nogil=True)
def column_stats(th_a, h_a, th_b, h_b, lo, hi):
    """Points of each object in the bearing column [lo, hi] and the height quantiles read in it:
    (count a, count b, Q95 of a, Q95 of b, Q05 of a, Q05 of b)."""
    ha = np.empty(len(th_a))
    na = 0
    for i in range(len(th_a)):
        if th_a[i] >= lo and th_a[i] <= hi:
            ha[na] = h_a[i]
            na += 1
    hb = np.empty(len(th_b))
    nb = 0
    for i in range(len(th_b)):
        if th_b[i] >= lo and th_b[i] <= hi:
            hb[nb] = h_b[i]
            nb += 1
    if na < 5 or nb < 5:
        return na, nb, np.nan, np.nan, np.nan, np.nan
    return (na, nb, quantile_fast(ha[:na], 0.95), quantile_fast(hb[:nb], 0.95), quantile_fast(ha[:na], 0.05),
            quantile_fast(hb[:nb], 0.05))


# --------------------------------------------------------------------------- nearest pixels (distance transform)
def disc_offsets(radius: int) -> np.ndarray:
    """Pixel offsets (dy, dx) within Euclidean ``radius``, in the order the exact Euclidean distance transform of
    scipy.ndimage resolves ties: by distance, then by dx, then by dy (verified exhaustively on random masks)."""
    offs = [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)
            if dy * dy + dx * dx <= radius * radius]
    return np.array(sorted(offs, key=lambda o: (o[0] ** 2 + o[1] ** 2, o[1], o[0])), np.int64)


OFFSETS_2 = disc_offsets(2)
OFFSETS_4 = disc_offsets(4)


@njit(cache=True, nogil=True)
def attach_counts(m, labels, Z, offsets, n_labels, behind):
    """Flush-ring counts of one region (local mask ``m`` over a crop of the label and depth grids): per label,
    the ring pixels (L1 distance <= 2, valid depth) lying between 5 cm in front of and ``behind`` m behind the
    depth of the region's nearest pixel; and the ring size."""
    ring = ring_l1(m, 2)
    H, W = m.shape
    counts = np.zeros(n_labels + 1, np.int64)
    total = 0
    for r in range(H):
        for c in range(W):
            if not ring[r, c] or math.isnan(Z[r, c]):
                continue
            total += 1
            zi = np.nan
            for t in range(len(offsets)):
                rr, cc = r + offsets[t, 0], c + offsets[t, 1]
                if 0 <= rr < H and 0 <= cc < W and m[rr, cc]:
                    zi = Z[rr, cc]
                    break
            zr = Z[r, c]
            if zr >= zi - 0.05 and zr <= zi + behind:
                counts[labels[r, c]] += 1
    return counts, total


@njit(cache=True, nogil=True)
def boundary_pixels(A, B, box, offsets):
    """Contour pixels of A minus B (within A's box x0, y0, x1, y1) whose nearest pixel of B minus A lies
    within the offsets' radius: (py, px, qy, qx)."""
    H, W = A.shape
    x0, y0, x1, y1 = box[0], box[1], box[2], box[3]
    n = (y1 - y0) * (x1 - x0)
    py = np.empty(n, np.int64)
    px = np.empty(n, np.int64)
    qy = np.empty(n, np.int64)
    qx = np.empty(n, np.int64)
    m = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            if not (A[y, x] and not B[y, x]):
                continue
            edge = False
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    yy, xx = y + dy, x + dx
                    if not (0 <= yy < H and 0 <= xx < W and A[yy, xx] and not B[yy, xx]):
                        edge = True
            if not edge:
                continue
            for t in range(len(offsets)):
                yy, xx = y + offsets[t, 0], x + offsets[t, 1]
                if 0 <= yy < H and 0 <= xx < W and B[yy, xx] and not A[yy, xx]:
                    py[m], px[m], qy[m], qx[m] = y, x, yy, xx
                    m += 1
                    break
    return py[:m], px[:m], qy[:m], qx[:m]
