"""Short-term scene memory built on top of tracked scene frames.

Per frame, the relation engine is exact but jittery: a box that shifts by a
few pixels can toggle ``left_of`` or ``on`` on and off.  Language should only
mention what is stable, so the memory keeps

* one :class:`ObjectRecord` per confirmed track (when it was first and last
  seen, where it was relative to the camera, how sure the detector was).  The
  record follows the track's label belief (a new committed label keeps the
  record and its whole history: first sighting, relation votes) and carries the
  name the robot says for the track (the tracker's naming engine), set once the
  track is named; a record without a name is measured and related like every
  other, but nothing is said about it.  When the name changes (``naming-v1``
  names a track after the kind it is committed to), the record takes the new
  name and keeps the old ones as aliases;
* the evidence behind every ``(subject, relation, object)`` triple
  (:mod:`evidence`): frames in which both objects are in view add the engine's
  margin over its threshold (TRUE) or take one vote away (FALSE), counted in
  seconds, fading, capped per viewpoint; a triple is *stable* once its
  evidence enters and until it falls below the exit level.  A frame in which
  the engine could not decide the triple (srm-v3 UNKNOWN) adds nothing either
  way.  Relations that depend on the viewer start again when the camera moves
  or an end leaves the view; what holds an object persists out of view.

An object counts as visible until it has gone undetected for the visibility
grace: at least ``min_visible_grace_s``, and ``grace_frames`` frame intervals
(the median of the recent ones), so a missed detection neither ends its
visibility nor changes what the brain says about the view, whatever the frame
rate (recorded scenes about 2 Hz, the live camera about 4 Hz).

What the robot saw is kept as spans: a span opens when an object is first
named (``appeared``) or comes back (``returned``), and closes once it has
been out of view for ``left_view_after_s`` (``left_view``, with when the span
started); a short gap does not end a span, so detector flicker writes nothing.
Each record also knows which other records of its kind (the name the robot
says for it: a "kitchen table" and a "cocktail table" are both tables) were in
view in the same frames (``seen_with``): two such records are certainly two
objects, while a record that never shared a frame with another of its kind may
be the same object seen twice.

It also keeps the estimate of where the robot is (:mod:`place`, from the
kinds of object remembered).

It emits :class:`SceneEvent` items the narrator and the episodic memory react
to, about named objects only: an object is named (``appeared``), comes back
after it had left view (``returned``), leaves view (``left_view``), is renamed
as something else (``relabelled``), a salient relation between two named
objects becomes stable, or the place the robot appears to be in is named or
changes (``place``).
"""

from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from .appearance import fold_size
from .physical_relations import SYMMETRIC as PHYSICAL_SYMMETRIC
from .depth_features import QualityFlag
from .evidence import VIEWER_DEPENDENT, Channel, Viewpoint, salient_entry
from .pipeline import SceneFrame, SceneObject, is_unknown
from .place import PlaceEstimate
from .relations import SYMMETRIC_PREDICATE_LABELS
from .vocabulary import vocabulary

SYMMETRIC = SYMMETRIC_PREDICATE_LABELS | PHYSICAL_SYMMETRIC

Triple = Tuple[int, str, int]

# Relations worth announcing on their own when they become stable.  The
# directional four hold between almost every pair and are only used to
# answer questions.
# ("behind" is "in front of" read the other way, one fact: said once, by its base label)
SALIENT_RELATIONS = frozenset({"on", "attached_to", "occludes", "in_front_of", "near_three_d", "near"})


@dataclass
class ObjectRecord:
    track_id: int
    name: Optional[str]                      # the name said (tracking), None until the track is named
    label: str
    first_seen: float
    last_seen: float
    confidence: float
    distance: float = float("nan")          # how far it is (srm-v3: horizontal range), when last measured
    position: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))   # optical frame, when last measured
    measured_at: float = float("nan")       # when distance and position were measured (they go stale in view
                                            # while depth is missing; the bearing never does)
    low_m: float = float("nan")             # height of its lowest / highest points along gravity, camera at 0
    high_m: float = float("nan")
    support: Optional[dict] = None          # srm-v3: what holds it, as last measured (holder = a record's track id)
    distance_ok: bool = True                # its depth spread allows one distance (not a thin or end-on object)
    sightings: int = 0
    visible: bool = True
    bbox: tuple = ()
    bearing_deg: float = float("nan")
    range_bearing_deg: float = float("nan")  # the bearing when ``distance`` was measured (the pair that places it)
    alternatives: Tuple[str, ...] = ()       # what else the object could be, by the tracker's evidence
    certainty: float = 1.0                   # share of the evidence behind ``label``
    could_be: Tuple[str, ...] = ()           # the kinds the robot may say it could also be (the naming engine's)
    aliases: List[str] = field(default_factory=list)   # earlier names, oldest first
    span_start: float = float("nan")         # when the current span in view started (NaN: no open span)
    seen_with: Set[int] = field(default_factory=set)   # records of the same kind in view in the same frames
    world: Optional[np.ndarray] = None       # x, y, z in the map when last measured, when the robot knows its pose
    width: float = float("nan")              # srm-v3/v4: its size from its points, m (:func:`appearance.fold_size`)
    height: float = float("nan")
    whole: bool = False                      # the size comes from a view of it whole (otherwise lower bounds)

    @property
    def has_position(self) -> bool:
        return bool(np.all(np.isfinite(self.position)))


@dataclass(frozen=True)
class SceneEvent:
    kind: str           # "appeared" | "returned" | "left_view" | "relabelled" | "relation" | "place"
    stamp: float        # left_view: the last time the object was seen
    subject: str
    relation: Optional[str] = None
    obj: Optional[str] = None           # the other object of a relation; the previous name when relabelled
    since: Optional[float] = None       # left_view: when the span in view started


class SceneMemory:
    def __init__(self, forget_after_s: float = 120.0, min_visible_grace_s: float = 1.0, grace_frames: float = 2.5,
                 left_view_after_s: float = 8.0):
        self.min_visible_grace_s = min_visible_grace_s
        self.grace_frames = grace_frames
        self.left_view_after_s = left_view_after_s
        self.forget_after_s = forget_after_s
        self.objects: Dict[int, ObjectRecord] = {}
        self._channels: Dict[Triple, Channel] = {}
        self._viewpoint = Viewpoint()
        self.place = PlaceEstimate()
        self.stamp = 0.0
        self.camera_height = float("nan")    # the camera above the floor, as last measured (srm-v3 with the floor seen)
        self._intervals: Deque[float] = deque(maxlen=10)    # recent frame intervals, for the visibility grace
        self._previous: Optional[float] = None

    @property
    def visible_grace_s(self) -> float:
        """How long an undetected object still counts as visible: a few frame intervals, at least the minimum."""
        if not self._intervals:
            return self.min_visible_grace_s
        return max(self.min_visible_grace_s, self.grace_frames * statistics.median(self._intervals))

    # ------------------------------------------------------------------ update
    def update(self, frame: SceneFrame) -> List[SceneEvent]:
        if self._previous is not None and 0.0 < frame.stamp - self._previous < 10.0:
            self._intervals.append(frame.stamp - self._previous)
        self._previous = frame.stamp
        self.stamp = frame.stamp
        events: List[SceneEvent] = []
        visible_ids: Set[int] = set()
        index_to_id: Dict[int, int] = {}

        for idx, obj in enumerate(frame.objects):
            if not (obj.confirmed and obj.track_id is not None):
                continue
            index_to_id[idx] = obj.track_id
            visible_ids.add(obj.track_id)
            rec = self.objects.get(obj.track_id)
            if rec is None:
                rec = ObjectRecord(obj.track_id, None, obj.label, frame.stamp, frame.stamp, obj.confidence)
                self.objects[obj.track_id] = rec
            rec.label = obj.label                # the committed label
            if rec.name is None:
                if obj.name:                     # named with this frame
                    rec.name, rec.span_start = obj.name, frame.stamp
                    events.append(SceneEvent("appeared", frame.stamp, rec.name))
            else:
                if obj.name and obj.name != rec.name:     # renamed (naming-v1: committed to another kind)
                    if rec.name not in rec.aliases:
                        rec.aliases.append(rec.name)
                    events.append(SceneEvent("relabelled", frame.stamp, obj.name, obj=rec.name))
                    rec.name = obj.name
                if math.isnan(rec.span_start):            # back after it had left view
                    rec.span_start = frame.stamp
                    events.append(SceneEvent("returned", frame.stamp, rec.name))
            self._refresh(rec, obj, frame.stamp)
        self._note_seen_together(visible_ids)
        self._note_support(frame, index_to_id)
        if math.isfinite(frame.camera_height_m):
            self.camera_height = float(frame.camera_height_m)

        grace = self.visible_grace_s
        for rec in self.objects.values():
            if rec.visible and rec.track_id not in visible_ids and frame.stamp - rec.last_seen > grace:
                rec.visible = False
            if not rec.visible and not math.isnan(rec.span_start) \
                    and frame.stamp - rec.last_seen > self.left_view_after_s:
                events.append(SceneEvent("left_view", rec.last_seen, rec.name, since=rec.span_start))
                rec.span_start = float("nan")
        forgotten = {t for t, r in self.objects.items()
                     if not r.visible and frame.stamp - r.last_seen > self.forget_after_s}
        for tid in forgotten:
            del self.objects[tid]
        if forgotten:
            for rec in self.objects.values():
                rec.seen_with -= forgotten

        events.extend(self._weigh(frame, index_to_id, visible_ids))
        spoken, window = vocabulary().spoken, self.place.config.window_s
        kinds = {spoken(r.label) for r in self.objects.values()
                 if r.visible or frame.stamp - r.last_seen <= window}
        if self.place.update(frame.stamp, kinds) and self.place.current:
            events.append(SceneEvent("place", frame.stamp, self.place.current))
        return events

    def _note_seen_together(self, visible_ids: Set[int]) -> None:
        by_kind: Dict[str, List[ObjectRecord]] = {}
        spoken = vocabulary().spoken
        for tid in visible_ids:
            rec = self.objects[tid]
            by_kind.setdefault(spoken(rec.label), []).append(rec)
        for group in by_kind.values():
            if len(group) > 1:
                ids = {r.track_id for r in group}
                for rec in group:
                    rec.seen_with |= ids - {rec.track_id}

    def _note_support(self, frame: SceneFrame, index_to_id: Dict[int, int]) -> None:
        """What holds each object seen in ``frame`` (srm-v3), the holder by its record's track id when it is one."""
        for idx, tid in index_to_id.items():
            s = frame.support[idx] if idx < len(frame.support) else None
            if s is None:
                self.objects[tid].support = None
                continue
            holder = index_to_id.get(s["holder"]) if s.get("holder") is not None else None
            self.objects[tid].support = dict(s, holder=holder)

    def height_above_floor(self, rec: ObjectRecord) -> Tuple[float, float]:
        """``(base, top)`` of ``rec`` above the floor, metres; NaN while the floor has not been measured."""
        return rec.low_m + self.camera_height, rec.high_m + self.camera_height

    def open_spans(self) -> List[ObjectRecord]:
        """Records whose span in view has not closed yet (for a session that ends now): named ones only."""
        return [r for r in self.objects.values() if not math.isnan(r.span_start)]

    def _refresh(self, rec: ObjectRecord, obj: SceneObject, stamp: float) -> None:
        rec.last_seen = stamp
        rec.visible = True
        rec.sightings += 1
        rec.bbox = tuple(obj.bbox)
        rec.bearing_deg = obj.bearing_deg
        rec.confidence = max(rec.confidence, obj.confidence)
        rec.alternatives, rec.certainty = tuple(obj.label_alternatives), float(obj.label_certainty)
        rec.could_be = tuple(obj.name_alternatives)
        if obj.world is not None and all(math.isfinite(v) for v in obj.world):
            rec.world = np.asarray(obj.world, dtype=float)       # kept when the next frames have no pose
        if obj.has_depth and np.all(np.isfinite(obj.position)):
            rec.distance = float(obj.distance)
            rec.position = np.asarray(obj.position, dtype=float)
            rec.measured_at, rec.range_bearing_deg = stamp, obj.bearing_deg
            rec.low_m, rec.high_m = float(obj.low_m), float(obj.high_m)
            rec.distance_ok = obj.features.q is not QualityFlag.NOISY
        fold_size(rec, *obj.extent_m, obj.extent_whole)

    def _weigh(self, frame: SceneFrame, index_to_id: Dict[int, int], visible: Set[int]) -> List[SceneEvent]:
        held: Dict[Triple, dict] = {}
        undecided: Set[Triple] = set()
        for edge in frame.relations:
            a, b = index_to_id.get(edge.src_idx), index_to_id.get(edge.dst_idx)
            if a is not None and b is not None:
                if edge.label in SYMMETRIC and b < a:
                    a, b = b, a       # symmetric edges are oriented by detection order, which changes per frame
                if is_unknown(edge):
                    undecided.add((a, edge.label, b))
                else:
                    held[(a, edge.label, b)] = edge.attributes
        view = self._viewpoint.update({t: r.distance for t, r in self.objects.items()
                                       if t in visible and r.measured_at == frame.stamp and math.isfinite(r.distance)})
        # the time one frame stands for; before any interval is known (a session's first frame) it counts nothing
        interval = statistics.median(self._intervals) if self._intervals else 0.0
        for triple in held:
            if triple not in self._channels:
                self._channels[triple] = Channel(triple[1], view=view)

        events = []
        for triple in list(self._channels):
            a, label, b = triple
            channel = self._channels[triple]
            if a not in self.objects or b not in self.objects:
                del self._channels[triple]
                continue
            if a not in visible or b not in visible:
                if label in VIEWER_DEPENDENT and not (self.objects[a].visible and self.objects[b].visible):
                    channel.expire()           # seen from here only: it ends when an end has left the view (one
                continue                       # missed detection is not leaving: the visibility grace)
            if triple in undecided:
                continue                       # the sensor could not decide: no evidence either way
            entered = channel.observe(frame.stamp, triple in held, held.get(triple), view, interval)
            if entered and salient_entry(channel, frame.stamp, SALIENT_RELATIONS) \
                    and self.objects[a].name and self.objects[b].name:
                events.append(SceneEvent("relation", frame.stamp, self.objects[a].name, label,
                                         self.objects[b].name))
            if label in VIEWER_DEPENDENT and not channel.stable and abs(channel.evidence) < 0.05 \
                    and triple not in held:
                del self._channels[triple]     # nothing left to remember about it; a relation the object map may
                                               # keep keeps its channel: evidence against it ends the kept one
        return events

    # ----------------------------------------------------------------- queries
    def find(self, name: str) -> Optional[ObjectRecord]:
        """The record called ``name`` now or earlier."""
        return next((r for r in self.objects.values()
                     if r.name is not None and (r.name == name or name in r.aliases)), None)

    def visible(self) -> List[ObjectRecord]:
        """The named records in view, nearest first: what the robot can speak about now."""
        return sorted((r for r in self.objects.values() if r.visible and r.name),
                      key=lambda r: (math.isnan(r.distance), r.distance))

    def recently_seen(self, within_s: float = 60.0) -> List[ObjectRecord]:
        """The named records out of view that were seen within ``within_s``, latest first."""
        return sorted((r for r in self.objects.values()
                       if not r.visible and r.name and self.stamp - r.last_seen <= within_s),
                      key=lambda r: self.stamp - r.last_seen)

    def holds(self, a: ObjectRecord, label: str, b: ObjectRecord) -> bool:
        """Whether ``(a, label, b)`` is a stable relation now."""
        key = (a.track_id, label, b.track_id)
        if label in SYMMETRIC and b.track_id < a.track_id:
            key = (b.track_id, label, a.track_id)
        channel = self._channels.get(key)
        return channel is not None and channel.stable

    def watch(self, triples: Iterable[Tuple[int, str, int]]) -> None:
        """Weigh these relations (track id, label, track id) from the next frame on although no frame has held them
        yet: what the object map keeps from an earlier session is measured not to hold by FALSE frames alone."""
        for a, label, b in triples:
            if label in SYMMETRIC and b < a:
                a, b = b, a
            if (a, label, b) not in self._channels and a in self.objects and b in self.objects:
                self._channels[(a, label, b)] = Channel(label, view=self._viewpoint.index)

    def refuted_relations(self) -> List[Tuple[int, str, int]]:
        """The relations the evidence holds against now (more measured FALSE than TRUE), as (track id, label, track
        id): what was measured not to hold, unlike a relation this session has not stated yet."""
        return [triple for triple, channel in self._channels.items() if channel.evidence < 0.0]

    def stable_relations(self, visible_only: bool = True) -> List[Tuple[ObjectRecord, str, ObjectRecord, dict]]:
        out = []
        for (a, label, b), channel in self._channels.items():
            if not channel.stable:
                continue
            ra, rb = self.objects[a], self.objects[b]
            if visible_only and not (ra.visible and rb.visible):
                continue
            out.append((ra, label, rb, channel.attributes))
        return out


def seen_together(records: Sequence[ObjectRecord]) -> List[ObjectRecord]:
    """The largest group of ``records`` (found greedily, in their order) in which every two were in view in the
    same frames: so many objects there certainly are.  Two records that never shared a frame may be one object whose
    track broke, and only one of them counts."""
    group: List[ObjectRecord] = []
    for rec in sorted(records, key=lambda r: (-len(r.seen_with), -r.last_seen)):
        if all(other.track_id in rec.seen_with for other in group):
            group.append(rec)
    chosen = {r.track_id for r in group}
    return [r for r in records if r.track_id in chosen]
