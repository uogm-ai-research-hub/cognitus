"""The camera's own image motion between consecutive frames, for the tracker.

A hand-held camera (the recorded NYU scenes) turns between two processed frames; every object then moves across the
image although nothing in the room moved, and the tracker's constant-velocity prediction misses it.  The dominant
image translation is estimated by phase correlation on a small grey image (about a millisecond) and handed to
:meth:`cognitus_spatial.tracking.ObjectTracker.update`, which moves every prediction by it.  A pure translation is
the right model for a turn of the camera; a weak correlation peak (a scene without texture, a large moving person)
gives no shift rather than a wrong one.

On the robot (stage 3) the base's odometry tells how far it turned: :class:`OdometryTurn` keeps the yaw over the last
seconds; the image shift of a turn of ``Δψ`` is ``fx·tan(Δψ)`` to the right for a turn to the left (where a distant
point goes), and the yaw rate tells when the robot turns too fast for a measurement (the colour and depth images are
taken a few milliseconds apart).
"""

from __future__ import annotations

import bisect
import math
from collections import deque
from typing import Deque, Optional, Tuple

import cv2
import numpy as np


class ImageShift:
    """Image translation of the camera from one frame to the next (pixels of the full image)."""

    def __init__(self, width: int = 160, min_response: float = 0.1, min_contrast: float = 4.0):
        self.width = width
        self.min_response = min_response
        self.min_contrast = min_contrast          # grey-level spread below which a view has nothing to correlate
        self._previous: Optional[np.ndarray] = None
        self._window: Optional[np.ndarray] = None
        self.known = False                        # the last shift was measured, not the "cannot tell" (0, 0)

    def reset(self) -> None:
        """A new world: the next frame has no predecessor."""
        self._previous = None

    def update(self, bgr: np.ndarray) -> Tuple[float, float]:
        """The shift ``(dx, dy)`` from the previous frame to ``bgr``: where a point of the previous frame now is,
        minus where it was.  ``(0, 0)`` for the first frame, a view without texture, and a correlation too weak to
        trust."""
        grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        height = max(1, round(grey.shape[0] * self.width / grey.shape[1]))
        small = cv2.resize(grey, (self.width, height), interpolation=cv2.INTER_AREA).astype(np.float32)
        previous, self._previous = self._previous, small
        self.known = False
        if previous is None or previous.shape != small.shape or min(float(previous.std()), float(small.std())) \
                < self.min_contrast:
            return 0.0, 0.0
        if self._window is None or self._window.shape != small.shape:
            self._window = cv2.createHanningWindow((small.shape[1], small.shape[0]), cv2.CV_32F)
        (dx, dy), response = cv2.phaseCorrelate(previous, small, self._window)
        if response < self.min_response:
            return 0.0, 0.0
        self.known = True
        scale = grey.shape[1] / self.width
        return float(dx * scale), float(dy * scale)


class OdometryTurn:
    """The base's yaw over the last ``keep_s`` seconds, from its odometry."""

    def __init__(self, keep_s: float = 5.0, max_gap_s: float = 0.15):
        self.keep_s, self.max_gap_s = keep_s, max_gap_s
        self._samples: Deque[Tuple[float, float, float]] = deque()      # (stamp, yaw, yaw rate)

    def add(self, stamp: float, yaw: float, rate: float) -> None:
        if self._samples and stamp <= self._samples[-1][0]:
            return
        self._samples.append((stamp, yaw, rate))
        while self._samples and stamp - self._samples[0][0] > self.keep_s:
            self._samples.popleft()

    def _at(self, stamp: float) -> Optional[Tuple[float, float, float]]:
        if not self._samples:
            return None
        stamps = [s[0] for s in self._samples]
        k = bisect.bisect_left(stamps, stamp)
        best = min((i for i in (k - 1, k) if 0 <= i < len(stamps)), key=lambda i: abs(stamps[i] - stamp))
        return self._samples[best] if abs(stamps[best] - stamp) <= self.max_gap_s else None

    def rate(self, stamp: float) -> Optional[float]:
        """The yaw rate (rad/s, + left) at ``stamp``, None without odometry then."""
        s = self._at(stamp)
        return None if s is None else s[2]

    def shift(self, since: float, stamp: float, fx: float) -> Optional[Tuple[float, float]]:
        """The image shift ``(dx, dy)`` of the turn between ``since`` and ``stamp`` (as :meth:`ImageShift.update`
        gives it), None when the odometry does not cover both."""
        a, b = self._at(since), self._at(stamp)
        if a is None or b is None:
            return None
        turned = math.atan2(math.sin(b[1] - a[1]), math.cos(b[1] - a[1]))
        return fx * math.tan(max(-1.2, min(1.2, turned))), 0.0
