"""Evidence behind the relations the robot states: accumulated over frames, in seconds, with hysteresis.

Per frame the relation engine decides every pair, and a jittery box can flip a decision near its threshold.  Each
``(subject, relation, object)`` keeps an evidence sum instead of a vote count:

* a frame in which both objects are in view adds evidence: a TRUE decision its margin over the engine's threshold in
  units of the measurement's noise (:data:`MARGINS`; at least ``MIN_TRUE``, at most ``MAX_STEP``; a relation without
  a measured value counts one), a FALSE decision ``-1``, an UNKNOWN one nothing.  A frame counts as the fraction
  ``Δt / VOTE_S`` of one vote, at most one, so frames that follow each other closely (and are correlated) do not
  count as independent looks; ``Δt`` is the time one frame stands for (the scene memory's median frame interval),
  also for a pair's first frame and for the first frame after a pair went unseen: a gap was not observed, so it
  adds no weight (one frame after a gap counting a full vote let a relation be stated on its second frame and two
  contrary frames reverse it);
* evidence fades with a half-life of ``HALF_LIFE_S`` between observations; a gap counts at most ``MAX_GAP_S``, so
  what holds an object (on, attached to, same surface, near, above) persists while it is out of view;
* evidence from one viewpoint has a ceiling (``VIEW_CAP``): looking longer from the same place repeats the same
  errors.  A new viewpoint (:class:`Viewpoint`: the camera has moved) banks it and adds its own, up to ``TOTAL_CAP``;
* relations that depend on the viewer (left of, in front of, occludes, overlap; :data:`VIEWER_DEPENDENT`) count only
  from the current viewpoint: their evidence starts again when the view changes or an end leaves the view (the scene
  memory no longer counts it visible: undetected past the visibility grace; a missed detection is no evidence either
  way);
* a relation is stated (stable) once its evidence reaches ``ENTER`` and until it falls below ``EXIT``: between the two
  nothing new is said (the abstention band), and a relation near its threshold does not flicker;
* a persistent change of the measured value (an object moved, an identity switched: ``CHANGE_FRAMES`` TRUE frames in
  a row more than ``CHANGE_SCALES`` noise units from the fused value) starts its evidence again.

The constants are the design's starting values, kept after the trial against the 5-of-8 vote on the demo replays
and synthetic moving-camera sequences.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

from .physical_relations import IOU, LAM, TAU_THETA
from .scene_geometry import EPS

VOTE_S = 1.0                # s: one full vote at most per second of observation
HALF_LIFE_S = 6.0           # s: evidence fades between observations ...
MAX_GAP_S = 2.0             # ... counting a gap of at most this much
MIN_TRUE = 0.25             # a TRUE decision adds at least this much ...
MAX_STEP = 2.0              # ... and at most this much per vote
VIEW_CAP = 4.0              # evidence one viewpoint can give
TOTAL_CAP = 8.0             # evidence all viewpoints together can give
ENTER = 2.5                 # stated once the evidence reaches this ...
EXIT = 1.0                  # ... and until it falls below this
CHANGE_SCALES = 3.0         # a measured value this many noise units from the fused one ...
CHANGE_FRAMES = 3           # ... in this many TRUE frames in a row is a change
FUSE = 0.3                  # weight of a new value in the fused one
ANNOUNCE_AGAIN_S = 60.0     # a relation that becomes stable again within this is not announced again
VIEW_MOVE_M = 0.3           # m: the median range of the objects changed this much: a new viewpoint

# label: (threshold, noise scale, sign) of the engine's measured value: margin = sign * (value - threshold) / scale
MARGINS = {
    "near": (LAM, 0.05, -1.0),                     # gap between the surfaces (m), at most LAM
    "above": (EPS, 0.05, 1.0), "below": (EPS, 0.05, 1.0),                 # height difference (m)
    "in_front_of": (EPS, 0.05, 1.0), "behind": (EPS, 0.05, 1.0),          # difference of ranges (m)
    "left_of": (math.degrees(TAU_THETA), 2.0, 1.0), "right_of": (math.degrees(TAU_THETA), 2.0, 1.0),   # bearing (deg)
    "occludes": (0.5, 0.15, 1.0), "occluded_by": (0.5, 0.15, 1.0),       # share of the boundary votes
    "overlap": (IOU, 0.1, 1.0),                    # box IoU
}
VIEWER_DEPENDENT = frozenset({"left_of", "right_of", "in_front_of", "behind", "occludes", "occluded_by", "overlap",
                              "overlap_refined"})


def margin(label: str, attributes: dict) -> Optional[float]:
    """The engine's measured value over its threshold in noise units (None without a value)."""
    spec = MARGINS.get(label)
    value = attributes.get("value") if attributes else None
    if spec is None or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    threshold, scale, sign = spec
    return sign * (value - threshold) / scale


@dataclass
class Channel:
    """The evidence of one ``(subject, relation, object)``."""

    label: str
    banked: float = 0.0             # from earlier viewpoints
    current: float = 0.0            # from the current viewpoint
    view: int = 0                   # the viewpoint ``current`` comes from
    seen_at: float = math.nan       # the last frame with both ends in view
    stable: bool = False
    attributes: dict = field(default_factory=dict)   # of the last TRUE decision
    value: float = math.nan         # the fused measured value
    far: int = 0                    # TRUE frames in a row far from it
    announced: float = -math.inf

    @property
    def evidence(self) -> float:
        return self.banked + self.current

    def expire(self) -> None:
        self.banked = self.current = 0.0
        self.stable = False
        self.value, self.far = math.nan, 0

    def observe(self, stamp: float, held: bool, attributes: Optional[dict], view: int, interval: float) -> bool:
        """One frame with both ends in view (``held``: the engine decided TRUE), standing for ``interval`` seconds of
        observation (the frame interval); True when it became stable."""
        first = math.isnan(self.seen_at)
        gap = 0.0 if first else max(0.0, stamp - self.seen_at)
        self.seen_at = stamp
        fade = 0.5 ** (min(gap, MAX_GAP_S) / HALF_LIFE_S)
        self.banked *= fade
        self.current *= fade
        if view != self.view:
            if self.label in VIEWER_DEPENDENT:
                self.expire()               # what holds from one place need not hold from the next
            else:
                self.banked = max(-TOTAL_CAP, min(TOTAL_CAP, self.banked + self.current))
                self.current = 0.0
            self.view = view
        weight = min(1.0, (interval if first else min(gap, interval)) / VOTE_S)   # never the length of a gap
        step = -weight
        if held:
            m = margin(self.label, attributes)
            step = weight * (1.0 if m is None else max(MIN_TRUE, min(MAX_STEP, m)))
            self.attributes = attributes or {}
            self._follow(attributes)
        self.current = max(-VIEW_CAP, min(VIEW_CAP, self.current + step))
        self.banked = max(-TOTAL_CAP - self.current, min(TOTAL_CAP - self.current, self.banked))
        was = self.stable
        if not self.stable and self.evidence >= ENTER:
            self.stable = True
        elif self.stable and self.evidence < EXIT:
            self.stable = False
        return self.stable and not was

    def _follow(self, attributes: Optional[dict]) -> None:
        """Fuse the measured value; a persistent jump away from it starts the evidence again."""
        spec = MARGINS.get(self.label)
        value = attributes.get("value") if attributes else None
        if spec is None or not isinstance(value, (int, float)) or not math.isfinite(value):
            return
        if math.isnan(self.value):
            self.value = float(value)
            return
        if abs(value - self.value) > CHANGE_SCALES * spec[1]:
            self.far += 1
            if self.far >= CHANGE_FRAMES:   # moved, or another object now: the old evidence is about something else
                self.expire()
                self.value = float(value)
            return
        self.far = 0
        self.value += FUSE * (float(value) - self.value)


class Viewpoint:
    """Whether the camera has moved: the objects' horizontal ranges (unchanged when it only turns) compared with
    those when the current viewpoint began."""

    def __init__(self):
        self.index = 0
        self._ranges: Dict[int, float] = {}

    def update(self, ranges: Dict[int, float]) -> int:
        """``ranges``: track id -> range measured in this frame; returns the viewpoint index."""
        moved = [abs(r - self._ranges[t]) for t, r in ranges.items() if t in self._ranges]
        if len(moved) >= 2 and sorted(moved)[len(moved) // 2] > VIEW_MOVE_M:
            self.index += 1
            self._ranges = {}
        for t, r in ranges.items():
            self._ranges.setdefault(t, r)
        return self.index


def salient_entry(channel: Channel, stamp: float, salient: Sequence[str]) -> bool:
    """A relation that just became stable is announced, unless it was within ``ANNOUNCE_AGAIN_S``."""
    if channel.label not in salient or stamp - channel.announced < ANNOUNCE_AGAIN_S:
        return False
    channel.announced = stamp
    return True
