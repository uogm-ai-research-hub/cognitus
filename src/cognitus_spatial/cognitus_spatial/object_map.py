"""The objects of a place, kept in its map across visits: where each one is, whether it is still there, which object
it is (the same one back, another one of its kind put in its place, or the same one moved), what holds it and how it
relates to the others over time.

Pure (NumPy only).  The brain feeds it the scene graphs of the live camera that carry the camera's pose in the map
(:meth:`ObjectMap.observe`) and RTAB-Map's node poses (:meth:`ObjectMap.set_graph`); :mod:`object_store` keeps it on
disk.  People and animals are not kept: they move by themselves.

* **Anchored to the graph.**  RTAB-Map moves its nodes when it closes a loop, and moves a whole map into an older
  one's frame when it recognises the place.  An object is therefore kept relative to a graph node (the one nearest
  the camera when it was last measured): ``offset`` in that node's frame (x, y along its heading, z up).  Its
  position is the node's current pose applied to the offset; without a graph, or while its node is not in the graph,
  the last position stands.
* **Which object is it.**  Position and looks decide, the detector's name only votes: the detector may call one
  object by several names (a door "locker" most of the time and "door" now and then), so a name never splits one
  object in two.  A detection is the same object as a record when its position is within the 99 % gate of their
  uncertainties (the measurement's from the camera's depth noise law at its range, the bearing's error across it,
  the map pose's own error, half its half-width (a big object's centroid moves with the part in view) and half its
  depth spread (srm's NOISY objects have no single distance)), its colour alike (:mod:`appearance`: the Hellinger
  distance of the hue histograms within ``colour_gate``; no colour is read in a scene too dark to show it) and its
  height alike (within ``size_gate`` sigmas when both were seen whole; a height seen in part is a lower bound and
  rules a pair out only when it contradicts the other; the width depends on the side seen and rules nothing out).
  Among the records that pass, the one nearest in all of these together is taken, a name that is none of the
  record's costing ``label_cost``; best pairs first, a record of the map before a tentative one, one there before
  one found gone.  Two records ever detected in one frame that could be taken for one another are two objects,
  never merged.  A confirmed track keeps its record while it stays where the record is, whatever it is called;
  positions are fused by inverse variance, never below a floor that keeps one viewpoint's thousand frames from
  looking like certainty; colour and size follow slowly; the record's name is the one the detector gave it most.
* **Into the map.**  A detection that is no record starts a *tentative* object, kept in RAM only: it enters the
  map (and says nothing before) once seen ``confirm_sightings`` times over ``confirm_s``, and is forgotten when not
  seen for ``tentative_s`` (a detector's passing mistake leaves no record); one that turns out to be a record of the
  map is folded into it.
* **Still there?**  Only the depth camera can show that an object left: a record not detected is counted as
  missing only when the frame shows its place empty, that is, in the image away from its edges, big enough to be
  detected, beyond the near limit, nothing nearer in the way (the coarse depth view, :mod:`depth_view`, built from
  the depth the relation engine trusts), and the depth across its middle seen through, beyond its far side by the
  depth noise and ``free_margin`` (or another object, new since it was last seen, detected in its place).  A
  surface at its own depth is no evidence: the detector may have missed it or called it something else, and what
  lies flat on a surface cannot be told from the surface, so such an object is never said to be gone.  Nor is a
  place seen through evidence for an object whose place the depth reads through while it is detected there (an open
  frame, a doorway: a bed frame, a sawhorse, a chair seen past its rails): a record with ``see_through`` of its
  sightings read so (``through``, followed) is found gone only when another object takes its place.  Detected,
  its existence (log-odds) rises with the time seen; shown empty, it falls; below ``leave`` it is gone.  A gone
  record detected at its place again is *back* once seen as often as a new object must be.
* **Replaced, moved.**  A record found gone at whose place an object of its kind that is not it has appeared
  since it was last seen was *replaced* (another mug where the mug was).  A record found gone that looks like the
  one object of its kind that appeared elsewhere within ``moved_within_s`` (before or after) *moved*: one record,
  the new position.  Each leaving gives one event of these.  Two records of one object (made while the map was
  split, or by a track that broke) are folded together, the older keeping its identity.
* **Relations over time.**  What holds an object (the measured support of the frame: another object, the floor or
  a surface) is kept with when it was last measured.  The viewer-independent relations the scene memory's evidence
  makes stable are kept per pair (a symmetric one under the pair in id order) with when they began and were last
  confirmed; one ends when the pair is in view and the evidence holds against it (measured not to hold: more FALSE
  than TRUE; a session that has not stated it yet is no evidence), or when one of the pair is gone.  The scene
  memory weighs every open one between objects in view (:meth:`open_relations`), so FALSE frames alone end it.
  Viewer-dependent relations are never kept (decided).

Times are of two kinds: the frame's stamp (scene seconds) for rates, and the wall clock (``wall``, UTC seconds) for
what is kept, each kept time with whether the clock was trustworthy then.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from .appearance import BINS, FOLLOW, colour_distance, fold_size
from .evidence import VIEWER_DEPENDENT
from .memory import SYMMETRIC
from .physical_relations import MIRROR
from .track_naming import word_of
from .vocabulary import vocabulary

Triple = Tuple[int, str, int]
Point = Tuple[float, float, float]


@dataclass(frozen=True)
class ObjectMapConfig:
    gate: float = 9.21                  # chi-square of 2 degrees of freedom at 99 %: the horizontal gate
    height_gate: float = 3.0            # sigmas of the height difference allowed
    colour_gate: float = 0.5            # Hellinger distance beyond which two colours are two objects: one object's
    #                                     colour p99 0.45 on the recorded scenes; a dark scene reads no colour at all
    #                                     (appearance.lit); measured live: a glass (the floor through it) and a white
    #                                     cup 0.63-0.68, which 0.7 took for one object
    colour_sigma: float = 0.15          # one object's colour spread (its share of the score; measured p90 0.20)
    size_gate: float = 6.0              # sigmas of a height difference allowed (measured p99 2.7)
    size_sigma: float = 0.03            # m: a height's error, plus ...
    size_share: float = 0.12            # ... this share of it, plus twice the depth noise at its range
    depth_noise: Tuple[float, float] = (0.0011, 0.0016)    # the depth's std a + b z^2 (m); the brain gives the camera's
    bearing_sigma: float = 0.01         # rad: the error across the line of sight
    pose_sigma: float = 0.05            # m: the map pose's own error
    min_sigma: float = 0.03             # m: no fused position is surer than this ...
    spread_share: float = 0.25          # ... nor than this share of its half-width
    hit_rate: float = 1.5               # existence (log-odds) gained per second seen
    miss_rate: float = 0.7              # lost per second expected and not seen
    existence_new: float = 1.0
    existence_max: float = 4.0
    existence_min: float = -2.0
    leave: float = -1.0                 # below this an object is gone
    confirm_sightings: int = 4          # a new object enters the map after this many sightings ...
    confirm_s: float = 1.0              # ... spread over at least this long (s); until then it is tentative
    tentative_s: float = 5.0            # s: a tentative object not seen for this long is forgotten
    label_cost: float = 4.0             # added to the score of a detection whose name is not among the record's
    free_margin: float = 0.05           # m: depth this far beyond an object's far side shows the place empty
    see_through: float = 0.25           # share of its sightings whose place read empty: then empty is no evidence
    established: int = 5                # sightings that make an object one that can be said to have moved
    moved_within_s: float = 1800.0      # s: a look-alike appearing elsewhere this close in time to a leaving moved
    min_range: float = 0.3              # m: the camera's near limit (the far one is in the depth view)
    min_pixels: float = 24.0            # an object is expected only when it would look at least this big
    edge_share: float = 0.06            # nor in this share of the image at each edge (cut objects are missed)
    max_dt: float = 1.0                 # s: a frame after a gap counts for at most this much time
    follow: float = FOLLOW              # share of a new measurement in the size and height estimates
    colour_memory: float = 20.0         # frames of colour that the record's colour stands for at most
    compare_range: float = 2.0          # m: the range taken for the size noise when two records are compared
    resolve_step: float = 0.01          # m: a re-anchored position that moved less is not written again
    transient: Tuple[str, ...] = ("person.n.01", "animal.n.01")    # kinds that move by themselves: not kept


@dataclass
class Looks:
    """What an object looks like: its colour histogram (empty: unknown), width and height (m, NaN: unknown), and
    whether the size was seen whole (otherwise both are lower bounds)."""

    colour: np.ndarray
    width: float
    height: float
    whole: bool

    @classmethod
    def of(cls, o) -> "Looks":
        """The looks of a detected object (:class:`pipeline.SceneObject`)."""
        colour = np.asarray(o.colour, dtype=float)
        w, h = o.extent_m
        return cls(colour if colour.size == BINS else np.zeros(0), float(w), float(h), bool(o.extent_whole))


@dataclass
class MapObject:
    id: int
    label: str
    labels: Dict[str, float]            # the label evidence, pooled (seconds of sighting x certainty)
    position: np.ndarray                # x, y, z in the map, as last resolved
    var_xy: float                       # m^2, horizontal variance of the fused position
    var_z: float
    radius: float                       # m, half the horizontal size (the box at its depth)
    first_seen: float                   # wall clock
    last_seen: float
    node: int = -1                      # the RTAB-Map node it is anchored to (-1: none)
    offset: Point = (0.0, 0.0, 0.0)     # from that node, in its frame
    low: float = math.nan               # its lowest and highest points above the floor, m
    high: float = math.nan
    holder: int = -1                    # the object that holds it (-1: none, or not an object: see holder_kind)
    holder_kind: str = ""               # object | floor | surface | "" (never measured)
    holder_at: float = math.nan         # wall clock, when its support was last measured
    sightings: int = 0                  # frames it was detected in
    existence: float = 1.0              # log-odds of being there
    expected_at: float = math.nan       # wall clock, when its place was last in view
    gone_at: Optional[float] = None     # wall clock, when it was found gone (None: there)
    colour: Optional[np.ndarray] = None   # its colour histogram (empty: never read)
    colour_weight: float = 0.0          # frames of colour behind it
    width: float = math.nan             # m, from its points (see appearance)
    height: float = math.nan
    whole: bool = False                 # width and height come from a view of it whole (otherwise lower bounds)
    seen_clock_ok: bool = True          # the wall clock was trustworthy when it was last seen ...
    gone_clock_ok: bool = True          # ... and when it was found gone
    through: float = 0.0                # share (followed) of its sightings whose place the depth read empty
    name: Optional[str] = None          # the word said for it: its first named track's (tracking), None: unnamed
    alternatives: Tuple[str, ...] = field(default=(), init=False)   # other labels with a fifth of the evidence
    kinds: FrozenSet[str] = field(default=frozenset(), init=False, repr=False)   # spoken names of these labels
    returning: int = field(default=0, init=False, repr=False)   # found gone: sightings since (back at enough)
    seen_from: float = field(default=math.nan, init=False, repr=False)   # tentative: the frames (scene seconds) of
    seen_to: float = field(default=math.nan, init=False, repr=False)     # its first and its last sighting

    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=float)
        self.colour = np.zeros(0) if self.colour is None else np.asarray(self.colour, dtype=float)
        self.relabel()

    def relabel(self) -> None:
        """The label with the most evidence, and the others with at least a fifth of it, strongest first; the names
        said for them (a detection of a label said alike may be this object)."""
        total = sum(self.labels.values())
        if total <= 0:
            self.alternatives = ()
        else:
            ranked = sorted(self.labels.items(), key=lambda kv: -kv[1])
            self.label = ranked[0][0]
            self.alternatives = tuple(k for k, v in ranked[1:] if v / total >= 0.2)
        spoken = vocabulary().spoken
        self.kinds = frozenset(spoken(label) for label in (self.label, *self.alternatives))

    @property
    def gone(self) -> bool:
        return self.gone_at is not None

    @property
    def looks(self) -> Looks:
        return Looks(self.colour, self.width, self.height, self.whole)

    @property
    def certainty(self) -> float:
        total = sum(self.labels.values())
        return self.labels.get(self.label, 0.0) / total if total > 0 else 1.0


@dataclass
class Relation:
    first: float                        # wall clock, when it began
    last: float                         # when last confirmed
    ended: Optional[float] = None


@dataclass(frozen=True)
class ObjectEvent:
    kind: str                           # new | gone | back | moved | replaced
    id: int
    label: str
    position: Point
    previous: Optional[Point] = None    # moved: where it was
    other: Optional[int] = None         # replaced: the object now where it was


class PoseGraph:
    """RTAB-Map's optimised node poses in the map: x, y, z and the heading (RTAB-Map maps in 3 DoF here)."""

    def __init__(self, ids: Sequence[int] = (), poses: Optional[np.ndarray] = None):
        self.ids = np.asarray(ids, dtype=np.int64)
        self.poses = np.zeros((0, 4)) if poses is None else np.asarray(poses, dtype=float).reshape(-1, 4)
        self._index = {int(n): i for i, n in enumerate(self.ids)}

    def __len__(self) -> int:
        return len(self.ids)

    def pose(self, node: int) -> Optional[np.ndarray]:
        i = self._index.get(int(node))
        return None if i is None else self.poses[i]

    def nearest(self, x: float, y: float) -> Optional[int]:
        if not len(self.ids):
            return None
        d = (self.poses[:, 0] - x) ** 2 + (self.poses[:, 1] - y) ** 2
        return int(self.ids[int(np.argmin(d))])


def quaternion_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    return np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                     [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                     [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def kept_relation(label: str) -> bool:
    """A relation that holds whoever looks (not left of, in front of, occludes ...), by its base label ("below" is
    "above" read the other way: one fact, kept once)."""
    return label not in VIEWER_DEPENDENT and label not in MIRROR


def relation_key(a: int, label: str, b: int) -> Triple:
    """A symmetric relation is kept under its pair in id order, so it is one relation whichever end came first."""
    return (b, label, a) if label in SYMMETRIC and b < a else (a, label, b)


@dataclass
class _Seen:
    """One detection of the frame: its index, the object, its map position, the position's variance, its range from
    the camera and its looks."""

    index: int
    obj: object
    world: np.ndarray
    var: float
    range_m: float
    looks: Looks


class ObjectMap:
    """The objects of one place (``place``)."""

    def __init__(self, place: str, config: ObjectMapConfig = ObjectMapConfig()):
        self.place = place
        self.config = config
        self.objects: Dict[int, MapObject] = {}
        self.relations: Dict[Triple, Relation] = {}
        self.next_id = 1
        self.links: Dict[int, int] = {}                 # track id -> object id, for this session's tracks
        self.graph = PoseGraph()
        self.dirty: Set[int] = set()                    # objects changed since the store last wrote them
        self.dirty_relations: Set[Triple] = set()
        self.deleted: Set[int] = set()                  # objects merged into others since the store last wrote
        self.apart: Dict[int, Set[int]] = {}            # records ever seen in one frame with another of their kind:
        #                                                 two objects, never merged
        self.dirty_apart: Set[Tuple[int, int]] = set()  # pairs (smaller id first) new since the store last wrote
        self._stamp: Optional[float] = None             # the last frame's stamp
        self._replaced: Dict[int, int] = {}             # this frame: object id -> the id it was merged into
        self._frame_seen: Set[int] = set()              # this frame: the records detected (or matched to be)
        self._transient: Dict[str, bool] = {}           # label -> whether its kind moves by itself
        self.tentative: Dict[int, MapObject] = {}       # new objects not yet seen enough to be in the map (ids < 0)
        self._next_tentative = -1
        self._cache: Optional[tuple] = None             # this frame: the map's present records and their positions

    # ------------------------------------------------------------------ the graph
    def set_graph(self, graph: PoseGraph) -> None:
        """RTAB-Map's latest node poses: every record anchored to a node in it moves with that node."""
        self.graph = graph
        for obj in self.objects.values():
            if self._resolve(obj):
                self.dirty.add(obj.id)

    def _resolve(self, obj: MapObject) -> bool:
        """The record's position from its anchor; True when it moved by ``resolve_step`` or more."""
        pose = self.graph.pose(obj.node) if obj.node >= 0 else None
        if pose is None:
            return False
        x, y, z, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy, dz = obj.offset
        p = np.array([x + c * dx - s * dy, y + s * dx + c * dy, z + dz])
        moved = float(np.linalg.norm(p - obj.position)) >= self.config.resolve_step
        obj.position = p
        return moved

    def _anchor_to(self, obj: MapObject, node: Optional[int]) -> None:
        """``obj`` anchored to ``node`` (none: no node of the graph) at its present position."""
        pose = self.graph.pose(node) if node is not None and node >= 0 else None
        if pose is None:
            obj.node, obj.offset = -1, (0.0, 0.0, 0.0)
            return
        x, y, z, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = obj.position[0] - x, obj.position[1] - y
        obj.node, obj.offset = int(node), (c * dx + s * dy, -s * dx + c * dy, float(obj.position[2] - z))

    def _anchor(self, obj: MapObject, camera_xy: Tuple[float, float]) -> None:
        """Anchored to the node nearest the camera that measured it."""
        self._anchor_to(obj, self.graph.nearest(*camera_xy))

    # ------------------------------------------------------------------ one frame
    def observe(self, frame, wall: float, stable: Iterable[Triple] = (), camera_height: float = math.nan,
                clock_ok: bool = True, refuted: Iterable[Triple] = ()) -> List[ObjectEvent]:
        """One scene graph with the camera's pose in the map (``frame.camera_pose``; a frame without it changes
        nothing).  ``stable``: the scene memory's stable relations of this frame, as (track id, label, track id);
        ``refuted``: those its evidence holds against (:meth:`SceneMemory.refuted_relations`);
        ``camera_height``: the camera above the floor (heights above the floor), NaN when unknown; ``clock_ok``:
        whether ``wall`` is trustworthy."""
        if frame.camera_pose is None:
            return []
        cfg = self.config
        dt = 0.0 if self._stamp is None else min(cfg.max_dt, max(0.0, frame.stamp - self._stamp))
        self._stamp = frame.stamp
        self._replaced, self._frame_seen, self._cache = {}, set(), None
        pose = np.asarray(frame.camera_pose, dtype=float)
        cam_t, cam_R = pose[:3], quaternion_matrix(*pose[3:])
        events: List[ObjectEvent] = []

        confirmed: List[_Seen] = []
        glimpsed: List[_Seen] = []
        blind: List[tuple] = []                         # boxes of the frame's detections without a position
        for i, o in enumerate(frame.objects):
            if self._moves_by_itself(o.label):
                continue
            if o.world is None or not all(math.isfinite(v) for v in o.world):
                if o.bbox:
                    blind.append(tuple(o.bbox))
                continue
            w = np.asarray(o.world, dtype=float)
            r = float(np.linalg.norm(w - cam_t))
            item = _Seen(i, o, w, self._measurement_var(r, self._half_width(o, frame), o.features.sigma), r,
                         Looks.of(o))
            (confirmed if (o.confirmed and o.track_id is not None) else glimpsed).append(item)

        linked, unlinked = [], []
        for item in confirmed:                           # a track keeps its record while it is where the record is,
            oid = self.links.get(item.obj.track_id)      # whatever the detector calls it now
            obj = self._record(oid)
            if obj is not None and oid not in self._frame_seen and self._where(obj, item.world, item.var) is not None:
                linked.append((item, oid))
                self._frame_seen.add(oid)
            else:                                        # not linked yet, or its id now names another object
                unlinked.append(item)
        matches = self._associate(unlinked, set(self._frame_seen))
        self._frame_seen.update(oid for _, oid in matches if oid is not None)   # all of them seen in this frame
        seen: Dict[int, int] = {}                        # record id -> frame index of its detection
        for item, oid in linked + matches:
            obj = None if oid is None else self._record(self._final(oid))
            if obj is None:
                oid = self._create(item, frame, wall, camera_height, clock_ok)
            else:
                oid = self._update(obj, item, frame, dt, wall, cam_t, camera_height, clock_ok, events)
            self.links[item.obj.track_id] = oid
            named = self._record(self._final(oid))
            if named is not None and named.name is None and item.obj.name:   # the word of the track's name
                named.name = word_of(item.obj.name)
            seen[oid] = item.index
            self._frame_seen.add(oid)
        seen = {self._final(oid): i for oid, i in seen.items() if self._record(self._final(oid)) is not None}
        self._note_apart(seen)
        self._note_support(frame, {oid: i for oid, i in seen.items() if oid > 0}, wall)

        self._note_through([self.objects[oid] for oid in seen if oid in self.objects], cam_t, cam_R, frame)
        in_view, absent = self._absent(set(seen) | self._glimpsed(glimpsed, set(seen)), blind, cam_t, cam_R, frame)
        for oid in in_view:
            self.objects[oid].expected_at = wall
        for oid in absent:
            obj = self.objects.get(oid)
            if obj is None:
                continue                                # merged meanwhile (another one's move)
            self.dirty.add(obj.id)
            if obj.gone:
                obj.returning = 0                       # glimpsed again, then shown empty: not back
                continue
            obj.existence = max(cfg.existence_min, obj.existence - cfg.miss_rate * dt)
            if obj.existence < cfg.leave:
                events.append(self._leave(obj, wall, clock_ok))
        for oid in [t for t, o in self.tentative.items() if frame.stamp - o.seen_to > cfg.tentative_s]:
            self._drop_tentative(oid)
        self._note_relations(stable, refuted, {self._final(oid): i for oid, i in seen.items()
                                      if self._final(oid) in self.objects}, wall)
        return events

    def _record(self, oid: Optional[int]) -> Optional[MapObject]:
        """The record ``oid`` names: one of the map (ids from 1) or a tentative one (ids below 0)."""
        if oid is None:
            return None
        return self.objects.get(oid) if oid > 0 else self.tentative.get(oid)

    def _final(self, oid: int) -> int:
        """The id an object of this frame ended up as (merged into another, perhaps twice)."""
        while oid in self._replaced:
            oid = self._replaced[oid]
        return oid

    def _moves_by_itself(self, label: str) -> bool:
        if label not in self._transient:
            kinds = set(vocabulary().kinds(label))
            self._transient[label] = any(k in kinds for k in self.config.transient)
        return self._transient[label]

    def _note_apart(self, seen: Dict[int, int]) -> None:
        """Records detected in one frame in two places are two objects: kept apart when one could be taken for the
        other (said alike, or within each other's gate), so they are never merged.  Two that fill one volume (their
        centres nearer than half the smaller one's width, their heights overlapping) may be one object the detector
        found twice, under two names or in two pieces: nothing is decided about them."""
        records = [r for r in (self._record(oid) for oid in seen) if r is not None]
        for k, a in enumerate(records):
            for b in records[k + 1:]:
                if not self._one_volume(a, b) and (self._compatible(a, b.label) or self._compatible(b, a.label) or
                                                   self._where_records(a, b) is not None):
                    self._set_apart(a.id, b.id)

    @staticmethod
    def _one_volume(a: MapObject, b: MapObject) -> bool:
        apart_heights = all(math.isfinite(v) for v in (a.low, a.high, b.low, b.high)) and \
            (a.high < b.low or b.high < a.low)
        return not apart_heights and \
            float(np.hypot(*(a.position[:2] - b.position[:2]))) < min(a.radius, b.radius)

    def _set_apart(self, a: int, b: int) -> None:
        if b not in self.apart.get(a, set()):
            self.apart.setdefault(a, set()).add(b)
            self.apart.setdefault(b, set()).add(a)
            if a > 0 and b > 0:                          # a tentative one's pairs are kept once it is in the map
                self.dirty_apart.add((min(a, b), max(a, b)))

    # ------------------------------------------------------------------ is it the same object?
    def _half_width(self, o, frame) -> float:
        """Half the object's horizontal size, m: its box's width at its depth (NaN when unknown)."""
        if frame.intrinsics is None or not o.bbox:
            return math.nan
        depth = o.features.d_p50 if math.isfinite(o.features.d_p50) else math.nan
        return 0.5 * max(0.0, o.bbox[2] - o.bbox[0]) * depth / frame.intrinsics[0]

    def _depth_sigma(self, range_m: float) -> float:
        a, b = self.config.depth_noise
        return a + b * range_m * range_m

    def _measurement_var(self, range_m: float, radius: float, spread: float = math.nan) -> float:
        """A detection's horizontal position variance: the depth noise at its range, the bearing's error across it,
        the map pose's error, half its half-width and half its depth spread."""
        cfg = self.config
        across = cfg.bearing_sigma * range_m
        size = 0.5 * radius if math.isfinite(radius) else 0.0
        depth = 0.5 * spread if math.isfinite(spread) else 0.0
        return self._depth_sigma(range_m) ** 2 + across * across + cfg.pose_sigma ** 2 + size * size + depth * depth

    def _floor(self, obj: MapObject) -> float:
        cfg = self.config
        return max(cfg.min_sigma, cfg.spread_share * obj.radius) ** 2

    def _where(self, obj: MapObject, w: np.ndarray, var: float) -> Optional[float]:
        """The horizontal Mahalanobis distance squared of a position from the record's, or None outside the gate
        (horizontally, or in height).  In plain floats: it runs for every candidate of every detection."""
        cfg = self.config
        x, y, z = obj.position.tolist()
        dx, dy = x - float(w[0]), y - float(w[1])
        d2 = (dx * dx + dy * dy) / (obj.var_xy + var)
        if d2 > cfg.gate:
            return None
        dz = abs(z - float(w[2])) / math.sqrt(obj.var_z + var + obj.radius ** 2)
        return d2 if dz <= cfg.height_gate else None

    def _where_records(self, a: MapObject, b: MapObject) -> Optional[float]:
        """As :meth:`_where` for two records: each measured from its own map pose, so their relative pose error is
        added."""
        return self._where(a, b.position, b.var_xy + self.config.pose_sigma ** 2)

    def _looks_same(self, a: Looks, b: Looks, range_m: float) -> Optional[float]:
        """How unalike two looks are (a chi-square-like sum of the colour's and the height's normalised
        differences), or None when they cannot be one object: the colours further apart than the gate, or a height
        that contradicts the other (both whole and too different; a whole one below the other's lower bound; a part
        above the other whole)."""
        cfg = self.config
        d2 = 0.0
        h = colour_distance(a.colour, b.colour)
        if math.isfinite(h):
            if h > cfg.colour_gate:
                return None
            d2 += (h / cfg.colour_sigma) ** 2
        x, y = a.height, b.height
        if math.isfinite(x) and math.isfinite(y):
            noise = 2.0 * self._depth_sigma(range_m)
            sigma = math.sqrt(cfg.size_sigma ** 2 + (cfg.size_share * max(x, y)) ** 2 + noise ** 2)
            z = (y - x) / sigma
            if a.whole and b.whole:
                if abs(z) > cfg.size_gate:
                    return None
                d2 += z * z
            elif b.whole and z < -cfg.size_gate:        # b seen whole is below a's lower bound
                return None
            elif a.whole and z > cfg.size_gate:         # b seen in part is above a whole
                return None
        return d2

    def _match(self, obj: MapObject, item: _Seen) -> Optional[float]:
        """How unalike a detection and a record are (position, looks, and ``label_cost`` when the detection's name
        and alternatives are none of the record's), or None when they cannot be one object."""
        where = self._where(obj, item.world, item.var)
        if where is None:
            return None
        looks = self._looks_same(obj.looks, item.looks, item.range_m)
        if looks is None:
            return None
        o = item.obj
        return where + looks + (0.0 if self._compatible(obj, o.label, o.label_alternatives) else self.config.label_cost)

    def _compatible(self, obj: MapObject, label: str, alternatives: Sequence[str] = ()) -> bool:
        """Whether ``label`` (or one of ``alternatives``) is said like the record's label or one of its
        alternatives."""
        spoken = vocabulary().spoken
        return spoken(label) in obj.kinds or any(spoken(a) in obj.kinds for a in alternatives)

    def _associate(self, items: List[_Seen], taken: Set[int]):
        """Each detection with the record it is, by where it is and how it looks, its name only a vote (the
        detector may call one object by several names): best pairs first, a record of the map before a tentative
        one, a tentative one before one found gone; None for those that are none of them."""
        if not items:
            return []
        records = [o for o in [*self.objects.values(), *self.tentative.values()] if o.id not in taken]
        if not records:
            return [(item, None) for item in items]
        pos = np.array([r.position[:2] for r in records])
        var = np.array([r.var_xy for r in records])
        pairs = []
        for k, item in enumerate(items):
            d2 = ((pos - item.world[:2]) ** 2).sum(axis=1) / (var + item.var)
            for j in np.nonzero(d2 <= self.config.gate)[0]:
                obj = records[j]
                score = self._match(obj, item)
                if score is not None:
                    pairs.append((obj.gone, obj.id < 0, score, k, obj.id))
        pairs.sort()
        matched: Dict[int, int] = {}
        used: Set[int] = set(taken)
        for _, _, _, k, oid in pairs:
            if k not in matched and oid not in used:
                matched[k] = oid
                used.add(oid)
        return [(item, matched.get(k)) for k, item in enumerate(items)]

    def _glimpsed(self, items: List[_Seen], taken: Set[int]) -> Set[int]:
        """Records of the map an unconfirmed detection is (by the same test): not seen enough to be fused, but
        seen, so their place is not taken for empty."""
        out: Set[int] = set()
        for item in items:
            for obj in self._near_mapped(item.world, item.var):
                if obj.id not in taken and obj.id not in out and obj.id in self.objects \
                        and self._match(obj, item) is not None:
                    out.add(obj.id)
        return out

    def _near_mapped(self, xy, var: float) -> List[MapObject]:
        """The map's present records whose horizontal position may pass the gate with a position at ``xy`` of
        variance ``var``: one vectorised test over positions taken once a frame (those that change within it are
        the frame's own detections), wide enough for the exact test that follows."""
        if self._cache is None:
            records = [o for o in self.objects.values() if not o.gone]
            self._cache = (records, np.array([r.position[:2] for r in records]).reshape(-1, 2),
                           np.array([r.var_xy for r in records]))
        records, pos, var_xy = self._cache
        if not records:
            return []
        d2 = ((pos - np.asarray(xy[:2], dtype=float)) ** 2).sum(axis=1) / (var_xy + var)
        return [records[j] for j in np.nonzero(d2 <= 2.0 * self.config.gate)[0]]

    # ------------------------------------------------------------------ new and seen again
    def _create(self, item: _Seen, frame, wall: float, camera_height: float, clock_ok: bool) -> int:
        """A detection that is none of the records: a tentative object, in the map once seen enough (see
        :meth:`_update`); a detector's passing mistake is forgotten unsaid."""
        o = item.obj
        radius = self._half_width(o, frame)
        obj = MapObject(self._next_tentative, o.label, {o.label: 1e-3}, item.world.copy(), item.var, item.var,
                        radius if math.isfinite(radius) else 0.1, wall, wall, existence=self.config.existence_new,
                        seen_clock_ok=clock_ok)
        self._next_tentative -= 1
        self.tentative[obj.id] = obj
        obj.seen_from = obj.seen_to = frame.stamp
        self._heights(obj, o, camera_height, first=True)
        self._labels(obj, o, 0.0)
        self._look(obj, item.looks)
        obj.sightings, obj.expected_at = 1, wall
        return obj.id

    def _update(self, obj: MapObject, item: _Seen, frame, dt: float, wall: float, cam_t: np.ndarray,
                camera_height: float, clock_ok: bool, events: List[ObjectEvent]) -> int:
        """The record with one more detection; the id it has afterwards (it may have absorbed a duplicate, or been
        absorbed by an older record of the same object)."""
        cfg = self.config
        o, w, var = item.obj, item.world, item.var
        k = obj.var_xy / (obj.var_xy + var)
        obj.position[:2] += k * (w[:2] - obj.position[:2])
        obj.var_xy = max(self._floor(obj), obj.var_xy * var / (obj.var_xy + var))
        kz = obj.var_z / (obj.var_z + var)
        obj.position[2] += kz * (w[2] - obj.position[2])
        obj.var_z = max(cfg.min_sigma ** 2, obj.var_z * var / (obj.var_z + var))
        radius = self._half_width(o, frame)
        if math.isfinite(radius) and item.looks.whole:
            obj.radius += cfg.follow * (radius - obj.radius)
        self._heights(obj, o, camera_height)
        self._labels(obj, o, dt)
        self._look(obj, item.looks)
        obj.sightings += 1
        obj.last_seen = obj.expected_at = wall
        obj.seen_clock_ok = clock_ok
        obj.existence = min(cfg.existence_max, obj.existence + cfg.hit_rate * dt)
        if obj.gone:                                     # found gone, and detected at its place again: back once
            obj.returning += 1                           # seen as often as a new object must be
            if obj.returning >= cfg.confirm_sightings:
                obj.gone_at, obj.returning = None, 0
                obj.existence = max(obj.existence, cfg.existence_new)
                events.append(ObjectEvent("back", obj.id, obj.label, _point(obj.position)))
        self._anchor(obj, (cam_t[0], cam_t[1]))
        if obj.id > 0:
            self.dirty.add(obj.id)
            return self._absorb_duplicates(obj)
        obj.seen_to = frame.stamp
        oid = self._absorb_duplicates(obj)               # a tentative one that turns out to be a record of the map
        if oid == obj.id and obj.sightings >= cfg.confirm_sightings and \
                obj.seen_to - obj.seen_from >= cfg.confirm_s:
            oid = self._promote(obj, item.range_m, wall, events)
        return oid

    def _promote(self, obj: MapObject, range_m: float, wall: float, events: List[ObjectEvent]) -> int:
        """A tentative object seen enough: into the map under an id of its own, with its links and pairs (or, when
        it looks like a well-known object of its kind found gone lately, that object moved here); its id now."""
        old = obj.id
        del self.tentative[old]
        obj.id = self.next_id
        self.next_id += 1
        self.objects[obj.id] = obj
        self._replaced[old] = obj.id
        self._frame_seen.discard(old)
        self._frame_seen.add(obj.id)
        for track, oid in list(self.links.items()):
            if oid == old:
                self.links[track] = obj.id
        for other in self.apart.pop(old, set()):
            self.apart.get(other, set()).discard(old)
            self._set_apart(other, obj.id)
        self.dirty.add(obj.id)
        moved = self._moved_into(obj, range_m, wall)
        if moved is not None:                           # a gone one that looks like it: moved here
            events.append(moved)
            return moved.id
        events.append(ObjectEvent("new", obj.id, obj.label, _point(obj.position)))
        return obj.id

    def _drop_tentative(self, oid: int) -> None:
        """A tentative object not seen again: forgotten, with its links and pairs."""
        self.tentative.pop(oid, None)
        for other in self.apart.pop(oid, set()):
            self.apart.get(other, set()).discard(oid)
        for track in [t for t, i in self.links.items() if i == oid]:
            del self.links[track]

    def _look(self, obj: MapObject, looks: Looks) -> None:
        """The record's colour and size with one more measurement: the colour a running mean over its last
        ``colour_memory`` frames; the size from views of it whole once there is one (a part only raises a size
        never seen whole)."""
        cfg = self.config
        if looks.colour.size == BINS:
            if obj.colour.size != BINS:
                obj.colour, obj.colour_weight = looks.colour.astype(float).copy(), 1.0
            else:
                weight = min(obj.colour_weight, cfg.colour_memory)
                obj.colour = (weight * obj.colour + looks.colour) / (weight + 1.0)
                obj.colour_weight = weight + 1.0
        fold_size(obj, looks.width, looks.height, looks.whole, cfg.follow)

    def _heights(self, obj: MapObject, o, camera_height: float, first: bool = False) -> None:
        if not (math.isfinite(camera_height) and math.isfinite(o.low_m) and math.isfinite(o.high_m)):
            return
        low, high = camera_height + o.low_m, camera_height + o.high_m
        if first or not math.isfinite(obj.low):
            obj.low, obj.high = low, high
        else:
            r = self.config.follow
            obj.low += r * (low - obj.low)
            obj.high += r * (high - obj.high)

    def _labels(self, obj: MapObject, o, dt: float) -> None:
        """The label evidence pooled: the track's labels weighted by the time seen (a first sighting a little)."""
        weight = max(dt, 0.1)
        shares = {o.label: float(o.label_certainty)}
        rest = 1.0 - float(o.label_certainty)
        alternatives = [a for a in o.label_alternatives if a != o.label]
        for alt in alternatives:
            shares[alt] = rest / len(alternatives)
        for label, share in shares.items():
            obj.labels[label] = obj.labels.get(label, 0.0) + weight * share
        total = sum(obj.labels.values())
        if total > 600.0:                               # ten minutes of evidence: older sightings fade
            obj.labels = {k: v * 600.0 / total for k, v in obj.labels.items() if v * 600.0 / total > 0.05}
        obj.relabel()

    # ------------------------------------------------------------------ visibility
    def _absent(self, detected: Set[int], blind: List[tuple], cam_t: np.ndarray, cam_R: np.ndarray,
                frame) -> Tuple[List[int], List[int]]:
        """The map's records not detected whose place this frame shows (in the image away from its edges, big enough
        to be detected, beyond the near limit, nothing nearer in the way, no detection without a position over it),
        and of those the ones it shows empty: the depth at the object's middle seen through, beyond its far side by
        the depth noise and ``free_margin``, with nothing nearer measured beside it (left and right by a quarter of
        its width), or another object, first seen after it was last seen and never seen with it, detected in its place.
        A block the camera did not measure is no evidence either way (a glossy floor seen at a low angle sends the
        projector's pattern away from the camera).  A surface at the object's own depth is no evidence of absence: the
        detector may have missed it or called it something else, and depth cannot tell what lies flat on a surface
        from the surface."""
        objs = [o for o in self.objects.values() if (not o.gone or o.returning) and o.id not in detected]
        shown = self._shown(objs, cam_t, cam_R, frame)
        if shown is None:
            return [], []
        in_view, absent = [], []
        for o, e, f, uu, vv in zip(objs, *shown):
            if not e or any(x0 <= uu <= x1 and y0 <= vv <= y1 for x0, y0, x1, y1 in blind):
                continue
            in_view.append(o.id)
            if (f and o.through < self.config.see_through) or self._displaced(o, detected):
                absent.append(o.id)
        return in_view, absent

    def _note_through(self, detected: List[MapObject], cam_t: np.ndarray, cam_R: np.ndarray, frame) -> None:
        """For the records detected in this frame: whether their place reads empty all the same (``through``)."""
        shown = self._shown(detected, cam_t, cam_R, frame)
        if shown is None:
            return
        for o, e, f in zip(detected, shown[0], shown[1]):
            if e:
                o.through += self.config.follow * (float(f) - o.through)

    def _shown(self, objs: List[MapObject], cam_t: np.ndarray, cam_R: np.ndarray, frame):
        """``(in view, shown empty, u, v)`` arrays of ``objs`` in this frame (the tests of :meth:`_absent`), or None
        when the frame has no depth view or there is nothing to judge."""
        cfg = self.config
        view = _view_of(frame)
        if view is None or frame.intrinsics is None or not objs:
            return None
        fx, fy, cx, cy = frame.intrinsics
        pos = np.array([o.position for o in objs])
        radius = np.array([o.radius for o in objs])
        p = (pos - cam_t) @ cam_R                       # in the optical frame: x right, y down, z ahead
        z = p[:, 2]
        ok = z >= cfg.min_range + radius
        z = np.where(ok, z, 1.0)
        u, v = fx * p[:, 0] / z + cx, fy * p[:, 1] / z + cy
        mx, my = cfg.edge_share * frame.width, cfg.edge_share * frame.height
        ok &= (u >= mx) & (u <= frame.width - mx) & (v >= my) & (v <= frame.height - my)
        half = radius * fx / z                          # half the object's width in the image, px
        ok &= 2.0 * half >= cfg.min_pixels
        a, b = cfg.depth_noise
        noise = 3.0 * (a + b * z * z)
        rows = np.where(ok, v, -1.0)
        middle = view.at(np.where(ok, u, -1.0), rows)
        ok &= np.isfinite(middle) & (np.nan_to_num(middle, nan=-1.0) >= z - (noise + radius + cfg.min_sigma))
        beyond = z + noise + radius + cfg.free_margin
        empty = ok & (np.nan_to_num(middle, nan=-1.0) > beyond)   # seen through where it stood ...
        for side in (-1.0, 1.0):                                  # ... and nothing measured nearer beside it
            depth = view.at(np.where(ok, u + side * 0.5 * half, -1.0), rows)
            empty &= ~(np.isfinite(depth) & (np.nan_to_num(depth, nan=np.inf) <= beyond))
        return ok, empty, u, v

    def _displaced(self, obj: MapObject, detected: Set[int]) -> bool:
        """Another object of the map, first seen after ``obj`` was last seen and never seen with it, detected in
        this frame where ``obj`` was: something else was put in its place."""
        apart = self.apart.get(obj.id, set())
        for oid in detected:
            other = self.objects.get(oid)
            if other is not None and other.id != obj.id and other.id not in apart and \
                    other.first_seen > obj.last_seen and self._where_records(obj, other) is not None:
                return True
        return False

    # ------------------------------------------------------------------ gone, replaced, moved, duplicates
    def _leave(self, obj: MapObject, wall: float, clock_ok: bool) -> ObjectEvent:
        """``obj`` was expected and not seen for long enough: the one event of its leaving (replaced, moved or
        gone)."""
        cfg = self.config
        obj.gone_at, obj.gone_clock_ok = wall, clock_ok
        self.dirty.add(obj.id)
        for key, rel in self.relations.items():
            if rel.ended is None and obj.id in (key[0], key[2]):
                rel.ended = wall
                self.dirty_relations.add(key)
        for other in self.objects.values():
            if other.holder == obj.id and other.holder_kind == "object":
                other.holder, other.holder_kind = -1, ""
                self.dirty.add(other.id)
        later = [o for o in self.objects.values() if o.id != obj.id and not o.gone and o.first_seen > obj.last_seen
                 and self._compatible(o, obj.label)]
        here = [(d, o.id) for o in later for d in [self._where_records(obj, o)] if d is not None]
        if here:                                        # another of its kind where it was: put in its place
            return ObjectEvent("replaced", obj.id, obj.label, _point(obj.position), other=min(here)[1])
        alike = [o for o in later if o.id not in self.apart.get(obj.id, set())
                 and wall - o.first_seen <= cfg.moved_within_s
                 and self._looks_same(obj.looks, o.looks, cfg.compare_range) is not None]
        if len(alike) == 1 and obj.sightings >= cfg.established:
            return self._merge_moved(obj, alike[0])      # it appeared elsewhere: moved there
        return ObjectEvent("gone", obj.id, obj.label, _point(obj.position))

    def _moved_into(self, new: MapObject, range_m: float, wall: float) -> Optional[ObjectEvent]:
        """A new record that looks like a well-established one of its kind found gone within ``moved_within_s``:
        that one, moved here (the likest, then the one gone last)."""
        cfg = self.config
        gone = []
        apart = self.apart.get(new.id, set())          # seen together with it: another object, as in :meth:`_leave`
        for o in self.objects.values():
            if o.gone and o.id != new.id and o.id not in self._frame_seen and o.id not in apart and \
                    o.sightings >= cfg.established \
                    and wall - o.gone_at <= cfg.moved_within_s and self._compatible(o, new.label):
                d = self._looks_same(o.looks, new.looks, range_m)
                if d is not None:
                    gone.append((d, -o.gone_at, o.id))
        if not gone:
            return None
        return self._merge_moved(self.objects[min(gone)[2]], new)

    def _merge_moved(self, old: MapObject, new: MapObject) -> ObjectEvent:
        """``old`` (gone) takes ``new``'s place, position and state; ``new`` is deleted."""
        previous = _point(old.position)
        old.position, old.var_xy, old.var_z = new.position.copy(), new.var_xy, new.var_z
        old.node, old.offset, old.radius = new.node, new.offset, new.radius
        old.low, old.high = new.low, new.high
        old.holder, old.holder_kind, old.holder_at = new.holder, new.holder_kind, new.holder_at
        old.last_seen, old.expected_at = max(old.last_seen, new.last_seen), new.expected_at
        old.seen_clock_ok = new.seen_clock_ok
        old.existence, old.gone_at = max(new.existence, self.config.existence_new), None
        old.sightings += new.sightings
        old.name = old.name or new.name
        self._absorb_looks(old, new)
        for label, w in new.labels.items():
            old.labels[label] = old.labels.get(label, 0.0) + w
        old.relabel()
        self._replace(new.id, old.id)
        self.dirty.add(old.id)
        return ObjectEvent("moved", old.id, old.label, _point(old.position), previous)

    def _absorb_duplicates(self, obj: MapObject) -> int:
        """Another record of the map that this one now is (within the gate, its looks alike, never seen with it in
        one frame, not detected in this one; a name that differs costs ``label_cost``): one record of the two, under
        the older identity (a tentative one always gives way to one in the map); the id it has."""
        cfg = self.config
        taken = {obj.id} | self._frame_seen | self.apart.get(obj.id, set())
        best = None
        for other in self._near_mapped(obj.position, obj.var_xy + cfg.pose_sigma ** 2):
            if other.id in taken or other.id not in self.objects or other.gone:
                continue
            where = self._where_records(other, obj)
            if where is None:
                continue
            looks = self._looks_same(other.looks, obj.looks, cfg.compare_range)
            if looks is None:
                continue
            alike = self._compatible(other, obj.label, obj.alternatives) or \
                self._compatible(obj, other.label, other.alternatives)
            score = where + looks + (0.0 if alike else cfg.label_cost)
            if best is None or score < best[0]:
                best = (score, other)
        if best is None:
            return obj.id
        other = best[1]
        keep, drop = (other, obj) if obj.id < 0 or other.first_seen <= obj.first_seen else (obj, other)
        self._fuse_into(keep, drop)
        return keep.id

    def _fuse_into(self, keep: MapObject, drop: MapObject) -> None:
        """Two records of one object as one (``keep``): the positions by inverse variance, re-anchored to the node
        ``keep`` had (``drop``'s when ``keep`` had none in the graph)."""
        w = keep.var_xy / (keep.var_xy + drop.var_xy)  # the weight of drop's position: its variance is the other's
        keep.position = keep.position + w * (drop.position - keep.position)
        keep.var_xy = max(self._floor(keep), keep.var_xy * drop.var_xy / (keep.var_xy + drop.var_xy))
        keep.first_seen = min(keep.first_seen, drop.first_seen)
        if drop.last_seen > keep.last_seen:
            keep.last_seen, keep.seen_clock_ok = drop.last_seen, drop.seen_clock_ok
        if keep.gone and not drop.gone and drop.last_seen > keep.gone_at:   # seen since keep was found gone
            keep.gone_at, keep.returning = None, 0
        total = keep.sightings + drop.sightings
        if total:
            keep.through = (keep.through * keep.sightings + drop.through * drop.sightings) / total
        keep.sightings += drop.sightings
        keep.name = keep.name or drop.name
        keep.existence = max(keep.existence, drop.existence)
        self._absorb_looks(keep, drop)
        for label, value in drop.labels.items():
            keep.labels[label] = keep.labels.get(label, 0.0) + value
        keep.relabel()
        node = keep.node if self.graph.pose(keep.node) is not None else drop.node
        self._anchor_to(keep, node)
        self._replace(drop.id, keep.id)
        self.dirty.add(keep.id)

    @staticmethod
    def _absorb_looks(keep: MapObject, other: MapObject) -> None:
        """``keep``'s colour and size with ``other``'s (one object's two records)."""
        if other.colour.size == BINS:
            if keep.colour.size != BINS:
                keep.colour, keep.colour_weight = other.colour.copy(), other.colour_weight
            else:
                total = keep.colour_weight + other.colour_weight
                keep.colour = (keep.colour_weight * keep.colour + other.colour_weight * other.colour) / max(total, 1e-9)
                keep.colour_weight = total
        for name in ("width", "height"):
            mine, theirs = getattr(keep, name), getattr(other, name)
            if math.isfinite(theirs) and (not math.isfinite(mine) or (other.whole and not keep.whole)
                                          or (other.whole == keep.whole and theirs > mine)):
                setattr(keep, name, theirs)
        keep.whole = keep.whole or other.whole

    def _replace(self, old_id: int, new_id: int) -> None:
        """Every reference to ``old_id`` (links, holders, relations, pairs seen together) now to ``new_id``;
        ``old_id`` deleted (a tentative one was never stored)."""
        if old_id > 0:
            del self.objects[old_id]
            self.deleted.add(old_id)
            self.dirty.discard(old_id)
        else:
            del self.tentative[old_id]
        self._replaced[old_id] = new_id
        for other in self.apart.pop(old_id, set()):    # the store drops the deleted record's pairs
            self.apart.get(other, set()).discard(old_id)
            if other != new_id:
                self._set_apart(other, new_id)
        self.dirty_apart = {p for p in self.dirty_apart if old_id not in p}
        for track, oid in list(self.links.items()):
            if oid == old_id:
                self.links[track] = new_id
        for o in self.objects.values():
            if o.holder == old_id:
                o.holder = new_id
                self.dirty.add(o.id)
        for key in [k for k in self.relations if old_id in (k[0], k[2])]:
            rel = self.relations.pop(key)
            self.dirty_relations.add(key)
            a, label, b = (new_id if key[0] == old_id else key[0]), key[1], (new_id if key[2] == old_id else key[2])
            if a != b:
                new_key = relation_key(a, label, b)
                kept = self.relations.get(new_key)
                if kept is None or (kept.ended is not None and rel.ended is None):
                    self.relations[new_key] = rel
                    self.dirty_relations.add(new_key)

    # ------------------------------------------------------------------ support and relations
    def _note_support(self, frame, seen: Dict[int, int], wall: float) -> None:
        by_index = {i: oid for oid, i in seen.items()}
        for oid, i in seen.items():
            s = frame.support[i] if i < len(frame.support) else None
            if not s or not s.get("measured") or s.get("type") != "below":
                continue                                # the map keeps what an object stands on, not what holds it up
            kind = s.get("holder_kind", "")
            holder = by_index.get(s["holder"], -1) if kind == "object" and s.get("holder") is not None else -1
            if kind == "object" and holder < 0:
                continue                                # held by something not in the map: nothing to keep
            if kind == "object":
                top = frame.objects[s["holder"]].high_m
                if math.isfinite(top) and top > 0.0:
                    continue                            # its top is above the camera: the contact is not seen
            obj = self.objects[oid]
            obj.holder, obj.holder_kind, obj.holder_at = holder, kind, wall
            self.dirty.add(oid)

    def _note_relations(self, stable: Iterable[Triple], refuted: Iterable[Triple], seen: Dict[int, int],
                        wall: float) -> None:
        def kept(triples: Iterable[Triple]) -> Set[Triple]:
            out = set()
            for a_track, label, b_track in triples:
                a, b = self.links.get(a_track), self.links.get(b_track)
                if a in seen and b in seen and a != b and kept_relation(label):
                    out.add(relation_key(a, label, b))
            return out
        now, against = kept(stable), kept(refuted)
        for key in now:
            rel = self.relations.get(key)
            if rel is None or rel.ended is not None:
                self.relations[key] = Relation(wall, wall)
            else:
                rel.last = wall
            self.dirty_relations.add(key)
        for key, rel in self.relations.items():         # in view, and measured not to hold any more
            if rel.ended is None and key in against and key not in now:
                rel.ended = wall
                self.dirty_relations.add(key)

    # ------------------------------------------------------------------ reading and upkeep
    def present(self) -> List[MapObject]:
        return [o for o in self.objects.values() if not o.gone]

    def linked(self, track_id: int) -> Optional[MapObject]:
        return self.objects.get(self.links.get(track_id, -1))

    def open_relations(self) -> List[Triple]:
        """The kept relations still open between objects this session's tracks are linked to, as (track id, label,
        track id): the scene memory weighs them (:meth:`SceneMemory.watch`), so FALSE frames alone can end one."""
        track_of = {oid: track for track, oid in self.links.items()}
        return [(track_of[a], label, track_of[b]) for (a, label, b), rel in self.relations.items()
                if rel.ended is None and a in track_of and b in track_of]

    def holds(self, obj: MapObject) -> Optional[MapObject]:
        """The object that holds ``obj``, as last measured (None: none, or not an object)."""
        return self.objects.get(obj.holder) if obj.holder_kind == "object" else None

    def consolidate(self) -> int:
        """Fold together the records of one object (after two places were found to be one): records that are the
        same object by position and looks, never seen in one frame; the older keeps the identity.  How many were
        folded."""
        self._replaced, self._frame_seen, self._cache = {}, set(), None
        before = len(self.objects)
        for obj in sorted(self.present(), key=lambda o: o.first_seen):
            while obj.id in self.objects:                # oldest first: it keeps its identity
                count = len(self.objects)
                self._absorb_duplicates(obj)
                if len(self.objects) == count:
                    break
        return before - len(self.objects)

    def prune(self, before: float) -> int:
        """Records gone since before ``before`` (wall clock) deleted, with their relations and pairs (the store's
        retention, applied to the map held in RAM too); how many."""
        doomed = [oid for oid, o in self.objects.items() if o.gone and o.gone_at < before]
        for oid in doomed:
            del self.objects[oid]
            self.deleted.add(oid)
            self.dirty.discard(oid)
            for other in self.apart.pop(oid, set()):
                self.apart.get(other, set()).discard(oid)
            for key in [k for k in self.relations if oid in (k[0], k[2])]:
                del self.relations[key]
                self.dirty_relations.add(key)
            for o in self.objects.values():
                if o.holder == oid and o.holder_kind == "object":
                    o.holder, o.holder_kind = -1, ""
                    self.dirty.add(o.id)
            for track in [t for t, i in self.links.items() if i == oid]:
                del self.links[track]
        self.dirty_apart = {p for p in self.dirty_apart if p[0] in self.objects and p[1] in self.objects}
        return len(doomed)

    def end_session(self) -> None:
        """The tracks of this session end (a new world, Sleep): their links go, and so do the tentative objects."""
        for oid in list(self.tentative):
            self._drop_tentative(oid)
        self.links.clear()
        self._stamp = None


def _point(p) -> Point:
    return (float(p[0]), float(p[1]), float(p[2]))


def _view_of(frame):
    from .depth_view import DepthView
    return DepthView.of(frame.depth_view, frame.width, frame.height)
