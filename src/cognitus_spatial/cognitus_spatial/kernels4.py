"""Compiled kernels of srm-v4 (:mod:`srm4`): the passes srm-v4 changes.  srm-v3's kernels (:mod:`kernels`) stay as
they are and are reused wherever nothing changed.

The common thread is a surface's own slope.  On any plane, inverse depth is a linear function of the image
coordinates, so the second difference of 1/z along an image line is zero whatever the plane's inclination; scaled
back to metres it measures how far a sample departs from the plane its neighbours span.  srm-v3 tests depth
differences against fixed tolerances instead, which a floor seen at a grazing angle exceeds by perspective alone.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from .kernels import R_PLANE, REACH_3D, REACH_IMG, _find, median_sorted

FACES_DOWN = -0.5        # up-cosine of a normal below which a point faces down and bears nothing


# --------------------------------------------------------------------------- normals
@njit(cache=True, parallel=True, nogil=True)
def grid_normals4(Xs, X, ok, k, a, b, slope):
    """Unit normals as srm-v3 computes them (cross product of central differences over +-k grid steps of the
    smoothed points, oriented towards the camera).  The depth gate: with ``slope``, along the row and the column
    the second difference of 1/z over the centre and its two neighbours, in metres at the centre, stays within
    a + b z; without it, srm-v3's gate (each neighbour's depth within a + b z of the centre's).  Returns the
    normals (NaN where none) and the depth edges: pixels with all four neighbours valid whose gate failed."""
    H, W = ok.shape
    n = np.full((H, W, 3), np.nan)
    edge = np.zeros((H, W), np.bool_)
    for r in prange(k, H - k):
        for c in range(k, W - k):
            if not (ok[r, c] and ok[r, c + k] and ok[r, c - k] and ok[r + k, c] and ok[r - k, c]):
                continue
            z = X[r, c, 2]
            tol = a + b * z
            if slope:
                w0 = 2.0 / z
                failed = abs(1.0 / X[r, c + k, 2] - w0 + 1.0 / X[r, c - k, 2]) * z * z > tol or \
                    abs(1.0 / X[r + k, c, 2] - w0 + 1.0 / X[r - k, c, 2]) * z * z > tol
            else:
                failed = abs(X[r, c + k, 2] - z) > tol or abs(X[r, c - k, 2] - z) > tol or \
                    abs(X[r + k, c, 2] - z) > tol or abs(X[r - k, c, 2] - z) > tol
            if failed:
                edge[r, c] = True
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
            u0, u1, u2 = c0 / nn, c1 / nn, c2 / nn
            if u0 * X[r, c, 0] + u1 * X[r, c, 1] + u2 * X[r, c, 2] > 0:
                u0, u1, u2 = -u0, -u1, -u2
            n[r, c, 0] = u0
            n[r, c, 1] = u1
            n[r, c, 2] = u2
    return n, edge


# --------------------------------------------------------------------------- depth layers
@njit(cache=True, nogil=True)
def _continuous(Z, lab, r0, c0, r1, c1, dr, dc, a, b, slope):
    """Whether 4-neighbours (r0, c0) -> (r1, c1) = (r0 + dr, c0 + dc) of one region lie on one surface: their
    depths differ by <= a + b min(z) (srm-v3's test), or (with ``slope``) one of them continues the step from the
    pixel behind the other (planar continuation: the second difference of 1/z, in metres, within the same
    tolerance)."""
    H, W = Z.shape
    z0, z1 = Z[r0, c0], Z[r1, c1]
    if abs(z0 - z1) <= a + b * min(z0, z1):
        return True
    if not slope:
        return False
    k = lab[r0, c0]
    rb, cb = r0 - dr, c0 - dc
    if 0 <= rb < H and 0 <= cb < W and lab[rb, cb] == k:
        zb = Z[rb, cb]
        if abs(1.0 / z1 - 2.0 / z0 + 1.0 / zb) * z0 * z0 <= a + b * z0:
            return True
    rf, cf = r1 + dr, c1 + dc
    if 0 <= rf < H and 0 <= cf < W and lab[rf, cf] == k:
        zf = Z[rf, cf]
        if abs(1.0 / z0 - 2.0 / z1 + 1.0 / zf) * z1 * z1 <= a + b * z1:
            return True
    return False


@njit(cache=True, nogil=True)
def depth_layers4(lab, Z, n_regions, n_objects, min_share, a, b, slope):
    """Depth-layer core of every region (``lab`` = region id on valid depth, else 0), with slope-aware
    continuity when ``slope`` (:func:`_continuous`).  A structure surface (id > ``n_objects``) keeps srm-v3's rule:
    its components holding >= ``min_share`` of it, else the largest.  A detected object keeps its largest component and
    every other component whose depth interval overlaps the largest one's widened by a + b z: a patch of
    background or of a nearer occluder inside the mask is dropped whatever its share."""
    H, W = lab.shape
    parent = np.arange(H * W)
    for r in range(H):
        for c in range(W):
            k = lab[r, c]
            if k == 0:
                continue
            p = r * W + c
            if c + 1 < W and lab[r, c + 1] == k and _continuous(Z, lab, r, c, r, c + 1, 0, 1, a, b, slope):
                x, y = _find(parent, p), _find(parent, p + 1)
                if x != y:
                    parent[max(x, y)] = min(x, y)
            if r + 1 < H and lab[r + 1, c] == k and _continuous(Z, lab, r, c, r + 1, c, 1, 0, a, b, slope):
                x, y = _find(parent, p), _find(parent, p + W)
                if x != y:
                    parent[max(x, y)] = min(x, y)
    comp = -np.ones(H * W, np.int64)
    root_comp = -np.ones(H * W, np.int64)
    n_comp = 0
    comp_size = np.zeros(H * W, np.int64)
    comp_region = np.zeros(H * W, np.int64)
    comp_lo = np.full(H * W, np.inf)
    comp_hi = np.full(H * W, -np.inf)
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
            comp_lo[q] = min(comp_lo[q], Z[r, c])
            comp_hi[q] = max(comp_hi[q], Z[r, c])
            region_size[k] += 1
    best = -np.ones(n_regions + 1, np.int64)
    for q in range(n_comp):
        k = comp_region[q]
        if best[k] < 0 or comp_size[q] > comp_size[best[k]]:
            best[k] = q
    keep = np.zeros(n_comp, np.bool_)
    has_keep = np.zeros(n_regions + 1, np.bool_)
    for q in range(n_comp):
        k = comp_region[q]
        if k <= n_objects:
            d = best[k]
            slack = a + b * comp_hi[d]
            if comp_hi[q] >= comp_lo[d] - slack and comp_lo[q] <= comp_hi[d] + slack:
                keep[q] = True
        elif comp_size[q] >= min_share * region_size[k]:
            keep[q] = True
            has_keep[k] = True
    for k in range(n_objects + 1, n_regions + 1):
        if not has_keep[k] and best[k] >= 0:
            keep[best[k]] = True
    core = np.zeros((H, W), np.int64)
    for r in range(H):
        for c in range(W):
            q = comp[r * W + c]
            if q >= 0 and keep[q]:
                core[r, c] = lab[r, c]
    return core


# --------------------------------------------------------------------------- bottom-edge visibility
@njit(cache=True, nogil=True)
def _band_depth(Z, c, r_edge, r0, r1):
    """Depth of the surface just below an edge pixel, from grid rows r_edge + r0 .. r_edge + r1 of column c: the
    band's inverse depth fitted on a line in the row and carried up to the edge row (a floor's perspective
    continues it; a nearer occluder stays nearer); the band's median when fewer than two rows have depth or the
    line runs out of range.  NaN when no row has depth."""
    H = Z.shape[0]
    n = 0
    sx = 0.0
    sy = 0.0
    sxx = 0.0
    sxy = 0.0
    vals = np.empty(r1 - r0 + 1)
    for rr in range(r_edge + r0, min(H, r_edge + r1 + 1)):
        z = Z[rr, c]
        if math.isnan(z):
            continue
        t = float(rr - r_edge)
        w = 1.0 / z
        vals[n] = z
        n += 1
        sx += t
        sy += w
        sxx += t * t
        sxy += t * w
    if n == 0:
        return np.nan
    med = median_sorted(np.sort(vals[:n]))
    if n < 2:
        return med
    den = n * sxx - sx * sx
    if den <= 0.0:
        return med
    slope = (n * sxy - sx * sy) / den
    w_edge = (sy - slope * sx) / n                   # the line at t = 0, the edge row
    return 1.0 / w_edge if w_edge > 0.0 else med


@njit(cache=True, nogil=True)
def base_visibility_cols4(cols, low, labels, n_labels, Z, r0, r1, eps):
    """srm-v3's bottom-edge visibility (visible columns, occluding region per column or 0 / -1 when not occluded),
    with the surface below the edge carried up to the edge row along its own slope (:func:`_band_depth`) before it
    is compared with the edge: occluded when it is nearer than the edge (median of the edge pixel and the one above)
    by more than eps."""
    H = labels.shape[0]
    visible = 0
    occluder = -np.ones(len(cols), np.int64)
    for i in range(len(cols)):
        c, r = cols[i], low[i]
        if r + r0 > H - 1:
            continue
        zb = _band_depth(Z, c, r, r0, r1)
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
        if math.isnan(zb) or math.isnan(z0):
            visible += 1
            continue
        if zb < z0 - eps:
            counts = np.zeros(n_labels + 1, np.int64)
            for rr in range(r + r0, min(H, r + r1 + 1)):
                if not math.isnan(Z[rr, c]) and labels[rr, c] > 0:
                    counts[labels[rr, c]] += 1
            occluder[i] = np.argmax(counts) if counts.max() > 0 else 0
            continue
        visible += 1
    return visible, occluder


@njit(cache=True, nogil=True)
def lower_boundary_cols4(g, gy0, gx0, Z, X, r, f, rows0, rows1, eps):
    """srm-v3's lower boundary (bearing, hidden) per grid column of the object, with the surface below carried up
    to the edge along its own slope (:func:`_band_depth`) before the comparison."""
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
    vals = np.empty(3)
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
        zb = _band_depth(Z, C, R, rows0, rows1)
        hidden = not math.isnan(zb) and not math.isnan(z0) and zb < z0 - eps
        out[k, 1] = 1.0 if hidden else 0.0
        k += 1
    return out


# --------------------------------------------------------------------------- object point variants
@njit(cache=True, nogil=True)
def edge_cells(Z, ok, f, noise_a, noise_b, max_incidence_tan):
    """Mixed-pixel candidates on the grid: a cell some 8-neighbour of which differs in depth by more than
    3 sqrt(2) sigma(z) + z (2 px / f) tan(max incidence), what noise and a surface inclined up to the maximum
    incidence can explain between neighbours one grid step (2 px) apart."""
    H, W = ok.shape
    out = np.zeros((H, W), np.bool_)
    for r in range(H):
        for c in range(W):
            if not ok[r, c]:
                continue
            z = Z[r, c]
            s = noise_a + noise_b * z * z
            tol = 3.0 * math.sqrt(2.0) * s + z * (2.0 / f) * max_incidence_tan
            for dr in range(-1, 2):
                for dc in range(-1, 2):
                    rr, cc = r + dr, c + dc
                    if (dr or dc) and 0 <= rr < H and 0 <= cc < W and ok[rr, cc] and abs(Z[rr, cc] - z) > tol:
                        out[r, c] = True
    return out


@njit(cache=True, nogil=True)
def ring_owned(g, Z, inner, half, noise_a, noise_b, c0):
    """Ring ownership on one object's grid mask crop ``g`` (valid depth): a pixel of ``g`` outside ``inner`` (the
    mask eroded by the ring width) is kept when its depth lies within 3 sigma(z) + 2 s + c0 of the plane that the
    inner pixels within ``half`` cells span in inverse depth (least squares; s = the fit's residual spread in
    metres); with fewer than three inner pixels in its window it is kept.  Returns the kept mask."""
    hh, ww = g.shape
    out = g.copy()
    for r in range(hh):
        for c in range(ww):
            if not g[r, c] or inner[r, c]:
                continue
            n = 0
            su = 0.0
            sv = 0.0
            sw = 0.0
            suu = 0.0
            svv = 0.0
            suv = 0.0
            suw = 0.0
            svw = 0.0
            for rr in range(max(0, r - half), min(hh, r + half + 1)):
                for cc in range(max(0, c - half), min(ww, c + half + 1)):
                    if not inner[rr, cc]:
                        continue
                    u, v, w = float(cc - c), float(rr - r), 1.0 / Z[rr, cc]
                    n += 1
                    su += u
                    sv += v
                    sw += w
                    suu += u * u
                    svv += v * v
                    suv += u * v
                    suw += u * w
                    svw += v * w
            if n < 3:
                continue
            # normal equations of w = a0 + a1 u + a2 v; the pixel itself sits at u = v = 0
            fn = float(n)
            M = np.array([[fn, su, sv], [su, suu, suv], [sv, suv, svv]])
            y = np.array([sw, suw, svw])
            if abs(np.linalg.det(M)) < 1e-9:
                w0 = sw / fn
            else:
                w0 = np.linalg.solve(M, y)[0]
            if not w0 > 0.0:
                continue
            res = 0.0
            for rr in range(max(0, r - half), min(hh, r + half + 1)):
                for cc in range(max(0, c - half), min(ww, c + half + 1)):
                    if inner[rr, cc]:
                        dw = 1.0 / Z[rr, cc] - w0
                        res += dw * dw
            z_pred = 1.0 / w0
            spread = math.sqrt(res / fn) * z_pred * z_pred
            z = Z[r, c]
            if abs(z - z_pred) > 3.0 * (noise_a + noise_b * z * z) + 2.0 * spread + c0:
                out[r, c] = False
    return out


# --------------------------------------------------------------------------- contact with physical tops
@njit(cache=True)
def _bearing4(p, xy, h, P, nu, n3, has_normal, top_ok, upward_only, cos_phi, g_x0, g_y0, g_inv, g_nx, g_ny,
              g_order, g_start, g_end, memo):
    """srm-v3's bearing test with physical tops: a point facing up (within PHI) bears; otherwise it
    bears only as the true top of its region, which a point facing down, a point whose image neighbour above is a
    nearer surface (an occlusion cut, not an edge of the body) and every point of a wall or a thin region
    (``upward_only``) cannot be."""
    if memo[p] >= 0:
        return memo[p] == 1
    if nu[p] >= cos_phi:
        memo[p] = 1
        return True
    if upward_only or nu[p] < FACES_DOWN or not top_ok[p]:
        memo[p] = 0
        return False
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
def cover4(bxy, bh, brc, xy, h, P, nu, n3, has_normal, top_ok, upward_only, reach, cos_phi, pixel, r0, c0,
           n_x0, n_y0, n_inv, n_nx, n_ny, n_order, n_start, n_end,
           p_x0, p_y0, p_inv, p_nx, p_ny, p_order, p_start, p_end, memo):
    """srm-v3's contact count (``kernels._cover``) with :func:`_bearing4`."""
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
                if math.sqrt(dx * dx + dy * dy) <= reach[q] and _bearing4(
                        q, xy, h, P, nu, n3, has_normal, top_ok, upward_only, cos_phi, p_x0, p_y0, p_inv, p_nx,
                        p_ny, p_order, p_start, p_end, memo):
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
                        if math.sqrt(dx * dx + dy * dy) <= reach[q] and _bearing4(
                                q, xy, h, P, nu, n3, has_normal, top_ok, upward_only, cos_phi, p_x0, p_y0, p_inv,
                                p_nx, p_ny, p_order, p_start, p_end, memo):
                            hit = True
                            break
        if hit:
            covered += 1
    return covered


@njit(cache=True)
def tops_seen(rc, Z, eps):
    """Per point of a region (grid row, column): whether the image above it is not a nearer surface: the grid
    pixel one row up is farther, within eps of it, or has no depth.  A point under a nearer surface is a
    visibility cut, not the top edge of its body."""
    m = rc.shape[0]
    out = np.ones(m, np.bool_)
    for i in range(m):
        r, c = rc[i, 0], rc[i, 1]
        if r >= 1:
            za = Z[r - 1, c]
            if not math.isnan(za) and za < Z[r, c] - eps:
                out[i] = False
    return out


# --------------------------------------------------------------------------- occlusion
@njit(cache=True, nogil=True)
def _noise(z, profile, a, b):
    """Depth noise at z: the sensor profile's law a + b z^2, or srm-v3's structured-light model."""
    if profile:
        return a + b * z * z
    return 0.0012 + 0.0019 * (max(z, 0.4) - 0.4) ** 2


@njit(cache=True, nogil=True)
def boundary_counts4(py, px, qy, qx, A, B, z, valid, walk, snap, gap, k_sigma, profile_noise, noise_a, noise_b):
    """(valid comparisons, votes +1, votes -1) at the boundary pixels (py, px) of A minus B, each read along the
    line to its nearest pixel (qy, qx) of B minus A: srm-v3's comparison (``kernels.boundary_counts``: the largest
    depth step between consecutive valid samples within +-``snap`` px, else the shadow walk into A and into B),
    with the tolerance k_sigma times the combined noise of the profile's law a + b z^2 (``profile_noise``) or of
    srm-v3's model.  Comparing only across the two objects and their gap and along A's slope were
    measured against human occlusion labels on 2026-10-13 (NYUv2-OR, 654 frames): each lowered recall without a gain
    in precision, and both were removed."""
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
        za = np.nan
        zb = np.nan
        for t in range(ns):                      # the largest step within +-snap px
            tt = t - snap
            yy = int(np.rint(py[i] + tt * dy))
            xx = int(np.rint(px[i] + tt * dx))
            if 0 <= yy < H and 0 <= xx < W and valid[yy, xx]:
                zp[t] = z[yy, xx]
            else:
                zp[t] = np.nan
        best = -1.0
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
            for t in range(n_in):                 # the shadow walk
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
            if math.isnan(fa) or math.isnan(fb):
                continue
            za, zb = fa, fb
        sa = _noise(za, profile_noise, noise_a, noise_b)
        sb = _noise(zb, profile_noise, noise_a, noise_b)
        n_valid += 1
        tol = k_sigma * math.sqrt(sa * sa + sb * sb)
        diff = zb - za
        if diff > tol:
            plus += 1
        elif -diff > tol:
            minus += 1
    return n_valid, plus, minus
