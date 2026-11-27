"""What an object looks like wherever it stands: its colour and its size, for telling one object from another of its
kind (the object map, :mod:`object_map`: the same mug back on the table, or another one put there).

**Colour.**  The hue histogram of the object's mask: 12 bins of 30 degrees, each pixel shared between the two nearest
(so no bin edge splits one colour in two), and 3 bins for the pixels with too little colour to have a hue (dark,
grey, light), each pixel shared between the hue and the achromatic bins by its saturation and brightness; the
histogram sums to 1.  Hue stays when the light dims or brightens, which saturation and value do not; the mask is
eroded first (its edge takes in the background) and read on every second pixel.  Compared by the Hellinger distance
(:func:`colour_distance`: 0 alike, 1 nothing in common).  A mask of fewer than ``MIN_PIXELS`` read pixels gives none,
and so does a frame too dark to show colour (:func:`lit`): an unlit object reads as black, which it is not, and a
black object can only be told from an unlit one by the light of the scene around it.

**Size.**  Its width (the long side of the smallest rectangle around the plan-view hull of srm-v3/v4's points: the
side facing the camera, so it changes with the viewpoint; a solid object's depth is never seen whole from one side,
so it is not used) and its height along gravity (5 % to 95 % of its points: the same from every side).  *Whole* when
it is neither cut by the image's edge, nor hidden behind another object (the engine's occlusion), nor standing hidden
below the view, and depth was read over most of its mask (``WHOLE_DEPTH``: a part beyond the trusted range or with
no depth leaves the points short); otherwise both are lower bounds.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

HUE_BINS = 12
FOLLOW = 0.2                        # share of a new measurement in a kept size (and the object map's estimates)
BINS = HUE_BINS + 3                 # hues, then dark, grey, light
MIN_PIXELS = 40                     # read pixels (every second one of the eroded mask)
EDGE_PX = 2                         # a box this near the image's edge is cut
DARK_VALUE = 0.15                   # brightness below which a pixel shows no hue (the histogram's chroma weight is 0)
WHOLE_DEPTH = 0.6                   # share of the mask's grid points with depth for a size seen whole (the trimmed
                                    # rim keeps a complete reading of a mid-sized object near 0.8)


def colour_histogram(bgr: np.ndarray, mask: np.ndarray, bbox: Sequence[float]) -> np.ndarray:
    """The colour of the object ``mask`` (full image, bool) covers in ``bgr``, read inside ``bbox``: ``BINS``
    floats summing to 1, or an empty array when too little of it can be read."""
    px = mask_pixels(bgr, mask, bbox)
    if not len(px):
        return np.zeros(0, dtype=np.float32)
    hsv = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV_FULL).reshape(-1, 3).astype(np.float32) / 255.0
    return histogram(hsv[:, 0], hsv[:, 1], hsv[:, 2])


def mask_pixels(bgr: np.ndarray, mask: np.ndarray, bbox: Sequence[float]) -> np.ndarray:
    """The pixels (BGR, N x 3) an object's colour is read from: those of ``mask`` (full image, bool) inside ``bbox``,
    every second one, two pixels in from the mask's edge when enough remain; empty when fewer than ``MIN_PIXELS``."""
    h, w = mask.shape[:2]
    x0, y0 = max(0, int(bbox[0])), max(0, int(bbox[1]))
    x1, y1 = min(w, int(math.ceil(bbox[2])) + 1), min(h, int(math.ceil(bbox[3])) + 1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return np.zeros((0, 3), dtype=np.uint8)
    m = np.ascontiguousarray(mask[y0:y1:2, x0:x1:2], dtype=np.uint8)
    # two pixels in from the mask's edge; beyond the box is background (OpenCV would take it as mask by default)
    inner = cv2.erode(m, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if inner.sum() >= MIN_PIXELS:
        m = inner
    elif m.sum() < MIN_PIXELS:
        return np.zeros((0, 3), dtype=np.uint8)
    return np.ascontiguousarray(bgr[y0:y1:2, x0:x1:2])[m.astype(bool)]


def lit(bgr: np.ndarray) -> bool:
    """Whether the scene is lit enough to read colours: its median brightness (HSV value, on every eighth pixel)
    above :data:`DARK_VALUE`, where more than half of it shows a hue."""
    value = bgr[::8, ::8].max(axis=2)
    return float(np.median(value)) / 255.0 >= DARK_VALUE


def histogram(hue: np.ndarray, sat: np.ndarray, val: np.ndarray) -> np.ndarray:
    """The colour histogram of pixels given as hue, saturation and value in [0, 1]."""
    chroma = np.clip((sat - 0.15) / 0.20, 0.0, 1.0) * np.clip((val - 0.15) / 0.15, 0.0, 1.0)
    x = hue * HUE_BINS - 0.5                                         # bin centres at 15, 45, ... degrees
    lo = np.floor(x)
    frac = x - lo
    lo = lo.astype(int) % HUE_BINS
    out = np.bincount(lo, chroma * (1.0 - frac), BINS) + np.bincount((lo + 1) % HUE_BINS, chroma * frac, BINS)
    grey = 1.0 - chroma
    y = np.clip((val - 0.15) / 0.35, 0.0, 2.0 - 1e-6)                 # centres: value 0.15, 0.5, 0.85
    low = np.floor(y)
    f = y - low
    low = low.astype(int)
    out += np.bincount(HUE_BINS + low, grey * (1.0 - f), BINS) + np.bincount(HUE_BINS + low + 1, grey * f, BINS)
    total = out.sum()
    return (out / total).astype(np.float32) if total > 0 else np.zeros(0, dtype=np.float32)


def colour_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """The Hellinger distance of two colour histograms (0 alike, 1 nothing in common); NaN when either is missing."""
    if len(a) != BINS or len(b) != BINS:
        return math.nan
    bc = float(np.sum(np.sqrt(np.asarray(a, dtype=float) * np.asarray(b, dtype=float))))
    return math.sqrt(max(0.0, 1.0 - min(1.0, bc)))


def plan_width(hull: Optional[np.ndarray]) -> float:
    """The long side of the smallest rectangle around a plan-view hull (lateral, forward; m); NaN without one."""
    if hull is None or len(hull) < 3:
        return math.nan
    (_, _), (a, b), _ = cv2.minAreaRect(np.asarray(hull, dtype=np.float32))
    return float(max(a, b))


def cut_by_edge(bbox: Sequence[float], width: int, height: int) -> bool:
    x0, y0, x1, y1 = bbox
    return x0 <= EDGE_PX or y0 <= EDGE_PX or x1 >= width - 1 - EDGE_PX or y1 >= height - 1 - EDGE_PX


def extent(op, low: float, high: float, bbox: Sequence[float], width: int, height: int, hidden: bool,
           depth_share: float) -> Tuple[Tuple[float, float], bool]:
    """``((width, height), whole)`` of an srm-v3/v4 object: ``op`` its points (None: unknown), ``low``/``high`` its
    5 %/95 % heights along gravity, ``hidden`` whether another object hides part of it or its base is out of view,
    ``depth_share`` the share of its mask's grid points that have depth."""
    w = plan_width(op.hull) if op is not None else math.nan
    h = high - low if math.isfinite(low) and math.isfinite(high) else math.nan
    return (w, h), not (hidden or cut_by_edge(bbox, width, height) or depth_share < WHOLE_DEPTH)


def fold_size(kept, width: float, height: float, whole: bool, follow: float = FOLLOW) -> None:
    """One view's size (:func:`extent`) folded into ``kept``, which keeps ``width``, ``height`` and ``whole``: a view
    of the object whole follows a size seen whole slowly and replaces one that was not; a view of part of it only
    raises a size not seen whole (a lower bound) or gives the first one."""
    for name, value in (("width", width), ("height", height)):
        known = getattr(kept, name)
        if not math.isfinite(value):
            continue
        if whole and kept.whole and math.isfinite(known):
            setattr(kept, name, known + follow * (value - known))
        elif whole or not math.isfinite(known) or (not kept.whole and value > known):
            setattr(kept, name, value)
    if whole and math.isfinite(width) and math.isfinite(height):
        kept.whole = True
