"""Boundary depth test for ``occludes(i, j)`` between two detector masks (srm-v3).

Across a shared boundary, the object that continues behind the other is the
farther one.  With A' = i minus j and B' = j minus i (an overlap of two
predicted masks is treated as a gap), a *boundary pixel* is a contour pixel of
A' whose nearest B' pixel lies within 4 px (one mask-prototype cell).  At each
boundary pixel the depths z_A on i's side and z_B on j's side are read along
the line to that nearest B' pixel:

* **snap**: within +-4 px of the boundary pixel the comparison moves to the
  largest depth step between consecutive valid samples (an occlusion boundary
  *is* a depth step), and z_A, z_B are the samples just before and after it;
* **shadow walk**: where that band holds fewer than two valid samples, z_A is
  the first valid pixel of A' walking into i and z_B the first valid pixel of
  B' walking into j: up to 28 px into i (24 px, the width of a structured-light
  projector shadow, beyond the 4 px band), and into j from at most 9 px past
  the boundary, then up to 24 px.

The vote is +1 when z_B - z_A > tol, -1 when z_A - z_B > tol, else 0, with
tol = 3 sqrt(sigma(z_A)^2 + sigma(z_B)^2) from the structured-light noise
model.  occludes(i, j) holds when at least 10 boundary pixels have a valid
comparison and more than half of them vote +1.  The votes reproduce the frozen
reference of the method (``occ_lib.boundary_votes``, variant snap + walk)
exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from . import kernels

GAP = 4            # px: farthest gap across which two masks still share a boundary
MIN_VALID = 10     # boundary pixels with a valid comparison
K_SIGMA = 3.0
WALK = 24          # px: shadow walk
SNAP = 4           # px: snap band


@dataclass(frozen=True)
class BoundaryVotes:
    boundary: int          # boundary pixels of i facing j (with or without a valid comparison)
    valid: int             # boundary pixels with a valid depth comparison
    plus: int              # votes "i is nearer"
    minus: int             # votes "j is nearer"

    @property
    def occludes(self) -> bool:
        return self.valid >= MIN_VALID and self.plus > 0.5 * self.valid


NO_BOUNDARY = BoundaryVotes(0, 0, 0, 0)


class DepthImage:
    """Full-resolution depth (m) and its validity, shared by every pair of a frame."""

    def __init__(self, depth: np.ndarray):
        self.z = np.asarray(depth, np.float64)
        self.valid = np.isfinite(self.z) & (self.z > 0)
        self.H, self.W = self.z.shape


def mask_box(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    rows, cols = np.nonzero(mask.any(axis=1))[0], np.nonzero(mask.any(axis=0))[0]
    if rows.size == 0:
        return None
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def boxes_within(a, b, gap: int = GAP + 1) -> bool:
    """Whether two mask boxes are close enough for a shared boundary."""
    return not (a[2] + gap < b[0] or b[2] + gap < a[0] or a[3] + gap < b[1] or b[3] + gap < a[1])


def boundary_votes(img: DepthImage, A: np.ndarray, B: np.ndarray, box_a: Tuple[int, int, int, int],
                   box_b: Tuple[int, int, int, int], walk: int = WALK, snap: int = SNAP) -> BoundaryVotes:
    """Votes at the boundary pixels of A' facing B' (snap + shadow walk); ``box_a``, ``box_b`` are the mask boxes.

    A boundary pixel has a pixel of B' within the 4-pixel disc, so only A's box cut to B's box grown by 4 pixels is
    scanned: the same pixels in the same raster order as a scan of A's whole box."""
    r = int(np.abs(kernels.OFFSETS_4).max())
    cut = (max(box_a[0], box_b[0] - r), max(box_a[1], box_b[1] - r),
           min(box_a[2], box_b[2] + r), min(box_a[3], box_b[3] + r))
    if cut[2] <= cut[0] or cut[3] <= cut[1]:
        return NO_BOUNDARY
    py, px, qy, qx = kernels.boundary_pixels(A, B, np.asarray(cut, np.int64), kernels.OFFSETS_4)
    if len(py) == 0:
        return NO_BOUNDARY
    n_valid, plus, minus = kernels.boundary_counts(py, px, qy, qx, A, B, img.z, img.valid, walk, snap, GAP,
                                                   K_SIGMA)
    return BoundaryVotes(len(py), int(n_valid), int(plus), int(minus))
