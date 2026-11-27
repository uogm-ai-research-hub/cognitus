"""The coarse depth view of an image: the median depth of a grid of blocks, so that a reader without the image (the
object map, in the brain) can tell an object it did not see from one it could not see (hidden behind something
nearer, or where the camera measured nothing).

The view covers the whole image: block ``(r, c)`` holds the pixels ``[r H / rows, (r + 1) H / rows)`` by
``[c W / cols, (c + 1) W / cols)``.  Its value is the median of ``samples x samples`` depths read on a regular grid
inside the block (a sample, not every pixel: a few hundred microseconds per image on the robot), in millimetres; a
block where fewer than ``min_valid`` of the samples were measured holds 0.  32 x 24 blocks of uint16 are 1.5 KB.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

COLS, ROWS = 32, 24
SAMPLES = 5                     # per block side: 25 depths per block
MIN_VALID = 0.3                 # share of a block's samples that must be measured


def coarse_depth(depth_m: np.ndarray, cols: int = COLS, rows: int = ROWS, samples: int = SAMPLES,
                 min_valid: float = MIN_VALID) -> np.ndarray:
    """The view of a depth image in metres (NaN or <= 0 where not measured): ``rows x cols`` uint16 millimetres."""
    h, w = depth_m.shape[:2]
    ys = ((np.arange(rows * samples) + 0.5) * h / (rows * samples)).astype(int)
    xs = ((np.arange(cols * samples) + 0.5) * w / (cols * samples)).astype(int)
    d = np.asarray(depth_m, dtype=np.float32)[np.ix_(ys, xs)]
    d = d.reshape(rows, samples, cols, samples).transpose(0, 2, 1, 3).reshape(rows, cols, samples * samples)
    valid = np.isfinite(d) & (d > 0)
    n = valid.sum(axis=-1)
    ordered = np.sort(np.where(valid, d, np.inf), axis=-1)          # the measured ones first, in order
    median = np.take_along_axis(ordered, np.maximum(n - 1, 0)[..., None] // 2, axis=-1)[..., 0]
    mm = np.where(n >= max(1, int(np.ceil(min_valid * samples * samples))), median * 1000.0, 0.0)
    return np.clip(np.rint(mm), 0, np.iinfo(np.uint16).max).astype(np.uint16)


class DepthView:
    """A coarse depth view with the size of the image it was made from: the depth at a pixel, in metres."""

    def __init__(self, blocks: np.ndarray, width: int, height: int):
        self.blocks = np.asarray(blocks, dtype=np.uint16)
        self.width, self.height = int(width), int(height)

    @classmethod
    def of(cls, blocks: Optional[np.ndarray], width: int, height: int) -> Optional["DepthView"]:
        """The view, or None when there is none (or no image size to place it on)."""
        if blocks is None or np.size(blocks) == 0 or width <= 0 or height <= 0:
            return None
        return cls(blocks, width, height)

    def at(self, u, v) -> np.ndarray:
        """The depth (m) of the blocks holding pixels ``(u, v)`` (arrays alike); NaN outside the image or where the
        block was not measured."""
        u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        rows, cols = self.blocks.shape
        inside = (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
        r = np.clip((v * rows / self.height).astype(int), 0, rows - 1)
        c = np.clip((u * cols / self.width).astype(int), 0, cols - 1)
        mm = self.blocks[r, c].astype(float)
        return np.where(inside & (mm > 0), mm / 1000.0, np.nan)
