"""Frame-to-frame identity and label belief for detected objects.

The relation engine works on a single frame, so the same chair is "object 3"
in one frame and "object 5" in the next.  Anything that talks about the scene
over time (narration, question answering, memory) needs a stable handle, so
this module assigns one:

* boxes are matched greedily against each track's constant-velocity
  prediction, scored by IoU plus a centre-distance term that keeps matches
  alive under fast camera motion;
* the camera's own motion is taken out: :meth:`ObjectTracker.update` takes the
  image shift since the previous frame (:mod:`ego_motion`, recorded scenes),
  which moves every prediction, so a turn of the camera does not break the
  tracks of objects that stood still;
* a match is refused when it is physically impossible for one object: when
  both ends have a measured centroid and it moved further than the camera's
  motion, the sensor's depth noise and a partial view can explain (along the
  line of sight and across it separately: a turn of the camera moves objects
  sideways, not in depth), or when the metric size changed by more than
  ``max_size_ratio`` between two full views (a box cut by the image border or
  overlapping another detection shows only part of the object, so its size
  says nothing).  Two neighbouring objects are therefore not merged into one
  track;
* a track is *confirmed* once it has ``min_hits`` matches and
  ``min_evidence`` worth of weighted detections, so a confident, measured
  object is confirmed quickly and a faint, depth-less one has to persist;
  it survives ``max_age_s`` seconds unmatched, which bridges short occlusions.

All limits are in a :class:`TrackingConfig`, whose sensor and motion terms
come from the sensor profile (``profiles.py``).

**Identity and label are separate.**  The identity is the track id.  The
label is a belief: every detection adds evidence for the label it was given,
weighted by how much it can be trusted (detector confidence, depth quality,
whether the box is cut by the image border).  The decision uses fading
evidence (old votes lose weight with a half-life, so the label can follow new
information); what else an object could be, and how certain its label is,
use all the evidence it has gathered.  Evidence is pooled by kind, the label's
basic-level name (``vocabulary.py``): "cocktail table", "coffee table"
and "kitchen table" all vote for a table, and the label shown is the leading
one of the committed kind.  An open-vocabulary detector can call one object a
"coffee machine" in some frames and a "kettle" in others; the track keeps both
as evidence and commits to a kind with hysteresis: a challenger takes over only
once its evidence exceeds the committed kind's by ``switch_ratio``.  Other
kinds with a sizeable share of the evidence are reported as alternatives, so
a person's word for one of them still finds the object.

**The name said is another decision, made by a versioned naming engine** (``TrackingConfig.naming_engine``, the
perception parameter of the same name; :data:`NAMING_ENGINES`), so a robot, a replay or an evaluation states which
method named its objects, and the older engine stays available as a baseline:

* ``naming-v2`` (default): hierarchical naming with a guaranteed error rate (:mod:`track_naming`,
  papers/05-hierarchical-object-naming).  From the frame a track is confirmed on, the robot names it with the most
  specific WordNet category that its sightings, each counting one and fading with the same half-life, support at the
  calibrated share ``name_share``, and keeps that first name (``chair#3``, ``furniture#1``).  A track the rule has not
  named has no name, and the robot says nothing about it.
* ``naming-v1``: the per-track label vote.  A confirmed track is named after the kind it is committed to, with a
  number (``table#3`` for a "cocktail table", see ``vocabulary.py``), so the name agrees with the label and stays when
  the label changes within one kind ("cocktail table" -> "coffee table"); when the tracker commits to another kind,
  the track takes that kind's name, and the other kinds of its alternatives are said as what it could also be.

Under either engine, the label and its kind stay what the tracker believes: they match the object to its memory and to
a person's words; the track id, and with it the object's history, does not change when the name does.

When the camera turns away and back, a new track would start for an object
already seen.  Without odometry the two views cannot be registered, so the
tracker re-acquires conservatively: a new track takes over the identity of a
confirmed track of the same kind that was lost at most ``reacquire_s`` ago,
provided no live track of that kind exists; it goes on with that track's name and the evidence behind it.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .depth_features import QualityFlag
from .pipeline import SceneFrame, SceneObject
from .track_naming import SILENT, Tree, category_tree, most_specific, said_word
from .vocabulary import vocabulary


@dataclass(frozen=True)
class TrackingConfig:
    """Limits of the tracker.  Units: seconds, metres, radians; evidence in confident measured sightings."""

    min_score: float = 0.3              # box match score (IoU + centre closeness) to accept a match
    same_label_bonus: float = 0.15      # added to the match score when the track was seen as the detection's kind
    velocity_smoothing: float = 0.6
    min_hits: int = 3
    min_evidence: float = 1.5           # weighted sightings before a track is confirmed
    max_age_s: float = 2.0
    reacquire_s: float = 6.0
    label_half_life_s: float = 4.0      # how fast old label evidence fades
    switch_ratio: float = 1.5           # a new kind must out-weigh the committed one by this factor
    alternative_share: float = 0.25     # evidence share from which another label is reported as possible
    # the name said (track_naming): the share a category must reach, certified by Learn-then-Test with this tracker on
    # ScanNet (papers/05-hierarchical-object-naming: at most 0.10 of a home's named tracks named wrongly in expectation,
    # with confidence 0.9)
    name_share: float = 0.78
    naming_engine: str = "naming-v2"    # the version of the name said (NAMING_ENGINES)
    # trust in one detection: depth quality, and a box cut by the image border showing only part of the object
    depth_trust: Tuple[Tuple[str, float], ...] = (("KNOWN", 1.0), ("NOISY", 0.7), ("UNKNOWN", 0.5))
    border_trust: float = 0.5
    border_margin: float = 0.01         # share of the image size that counts as touching the border
    # physical limits of one object between two matches
    max_size_ratio: float = 2.0         # metric width or height may change at most by this factor
    max_speed_mps: float = 1.0          # camera translation
    max_turn_rate_rps: float = 2.0      # camera rotation: an object at depth z moves by up to z * rate
    depth_noise: Tuple[float, float] = (0.0011, 0.0016)   # sensor depth std a + b * z^2, metres
    gate_sigmas: float = 3.0

    def trust(self, quality: QualityFlag) -> float:
        return dict(self.depth_trust)[quality.value]

    def reach(self, depth: float, elapsed_s: float, extent: float) -> Tuple[float, float]:
        """How far a centroid at ``depth`` can move in ``elapsed_s`` for an object ``extent`` metres across: along
        the line of sight (camera translation, depth noise) and across it (translation and rotation)."""
        a, b = self.depth_noise
        dt = max(0.0, elapsed_s)
        noise = self.gate_sigmas * (a + b * depth ** 2) + 0.5 * extent
        return (self.max_speed_mps * dt + noise,
                (self.max_speed_mps + self.max_turn_rate_rps * depth) * dt + noise)


def box_iou(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_scores(preds: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Every predicted box (rows) against every detection (columns): IoU, plus partial credit for centres closer
    than half the box diagonal."""
    p, b = preds[:, None, :], boxes[None, :, :]
    w = np.clip(np.minimum(p[..., 2], b[..., 2]) - np.maximum(p[..., 0], b[..., 0]), 0.0, None)
    h = np.clip(np.minimum(p[..., 3], b[..., 3]) - np.maximum(p[..., 1], b[..., 1]), 0.0, None)
    inter = w * h
    union = (p[..., 2] - p[..., 0]) * (p[..., 3] - p[..., 1]) + (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1]) \
        - inter
    iou = np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)
    gap = np.hypot((p[..., 0] + p[..., 2] - b[..., 0] - b[..., 2]) / 2,
                   (p[..., 1] + p[..., 3] - b[..., 1] - b[..., 3]) / 2)
    diag = np.maximum(np.hypot(p[..., 2] - p[..., 0], p[..., 3] - p[..., 1]), 1.0)
    return iou + 0.5 * np.clip(1.0 - gap / (0.5 * diag), 0.0, None)


@dataclass
class LabelBelief:
    """Weighted evidence for each label one object has been detected as, pooled by kind.

    The detector names one object finely and not always alike ("cocktail table", "coffee table", "table top" on
    the next frame): what is decided is the kind, the name said for the label (``vocabulary.py``), with the
    evidence of all its labels together; the label shown is the leading one of that kind.  ``evidence`` fades and
    decides; ``totals`` keeps everything and measures the uncertainty: an object called a coffee machine for a while
    and a kettle since remains possibly a coffee machine.
    """

    evidence: Dict[str, float] = field(default_factory=dict)
    totals: Dict[str, float] = field(default_factory=dict)
    committed_kind: Optional[str] = None
    stamp: Optional[float] = None

    def add(self, label: str, weight: float, stamp: float, half_life_s: float) -> None:
        if self.stamp is not None and stamp > self.stamp:
            fade = 0.5 ** ((stamp - self.stamp) / half_life_s)
            self.evidence = {k: v * fade for k, v in self.evidence.items()}
        self.evidence[label] = self.evidence.get(label, 0.0) + weight
        self.totals[label] = self.totals.get(label, 0.0) + weight
        self.stamp = stamp if self.stamp is None else max(self.stamp, stamp)

    @staticmethod
    def _pooled(weights: Dict[str, float]) -> Dict[str, float]:
        kind = vocabulary().spoken
        pooled: Dict[str, float] = {}
        for label, w in weights.items():
            pooled[kind(label)] = pooled.get(kind(label), 0.0) + w
        return pooled

    def _best_label(self, kind: str) -> str:
        """The label of ``kind`` with the most current evidence (all evidence when none is current)."""
        spoken = vocabulary().spoken
        labels = [k for k in self.totals if spoken(k) == kind]
        return max(labels, key=lambda k: (self.evidence.get(k, 0.0), self.totals[k]))

    @property
    def committed(self) -> Optional[str]:
        return None if self.committed_kind is None else self._best_label(self.committed_kind)

    @property
    def leader(self) -> str:
        pooled = self._pooled(self.evidence)
        return self._best_label(max(pooled, key=pooled.get))

    def share(self, label: str) -> float:
        """Share of all the evidence gathered that supports the kind of ``label``."""
        total = sum(self.totals.values())
        return self._pooled(self.totals).get(vocabulary().spoken(label), 0.0) / total if total > 0 else 0.0

    def settle(self, switch_ratio: float) -> bool:
        """Commit to the leading kind, with hysteresis; True if the committed kind changed."""
        pooled = self._pooled(self.evidence)
        lead = max(pooled, key=pooled.get)
        if self.committed_kind is None:
            self.committed_kind = lead
            return True
        if lead != self.committed_kind and pooled[lead] >= switch_ratio * pooled.get(self.committed_kind, 0.0):
            self.committed_kind = lead
            return True
        return False

    def alternatives(self, min_share: float) -> Tuple[str, ...]:
        """The leading label of every other kind with at least ``min_share`` of the evidence, likeliest first."""
        pooled = self._pooled(self.totals)
        total = sum(pooled.values())
        others = [k for k in pooled if k != self.committed_kind and total > 0 and pooled[k] / total >= min_share]
        return tuple(self._best_label(k) for k in sorted(others, key=pooled.get, reverse=True))


@dataclass
class Track:
    track_id: int
    bbox: np.ndarray
    last_stamp: float
    belief: LabelBelief = field(default_factory=LabelBelief)
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4))
    hits: int = 1
    confirmed: bool = False
    naming: Any = None                                          # the naming engine's state (NamingEngine.start)
    name: Optional[str] = None                                  # the name said, with a number (None: nothing said)
    position: Optional[np.ndarray] = None                       # last measured 3D centroid
    position_stamp: float = 0.0
    size: Optional[np.ndarray] = None                           # smoothed metric width, height (full views)
    offset: np.ndarray = field(default_factory=lambda: np.zeros(2))   # the camera's image offset at last match

    @property
    def label(self) -> str:
        return self.belief.committed or self.belief.leader

    @property
    def kind(self) -> str:
        return vocabulary().spoken(self.label)

    def knows(self, label: str) -> bool:
        """Whether the track was detected as ``label``'s kind before."""
        kind = vocabulary().spoken(label)
        return any(vocabulary().spoken(k) == kind for k in self.belief.evidence)

    def predict(self, stamp: float, offset: Optional[np.ndarray] = None) -> np.ndarray:
        """The box at ``stamp``: its own motion, plus the camera's image motion since it was last matched."""
        moved = self.bbox + self.velocity * (stamp - self.last_stamp)
        if offset is None:
            return moved
        dx, dy = offset - self.offset
        return moved + np.array([dx, dy, dx, dy])


@dataclass
class TrackName:
    """The name rule's evidence for one track (:mod:`track_naming`): each sighting's label counting one, fading with
    the label half-life; and the name once said (a node of the category tree, :data:`SILENT` before)."""

    belief: LabelBelief = field(default_factory=LabelBelief)
    node: int = SILENT

    def decide(self, tree: Tree, prior: float, threshold: float) -> int:
        """The name at a frame the robot may name the track in: the one said before, else the most specific category
        whose smoothed share reaches ``threshold``, kept from now on; :data:`SILENT` when none does."""
        if self.node == SILENT:
            nodes, weights, total = tree.pool(self.belief.evidence)
            self.node = int(most_specific(tree, nodes, weights / (total + prior), np.array([threshold]))[0])
        return self.node


class NamingEngine:
    """One version of how the tracker names its confirmed tracks (``TrackingConfig.naming_engine``)."""

    name = ""
    title = ""
    reference = ""

    def start(self) -> Any:
        """A new track's naming state."""
        raise NotImplementedError

    def sighting(self, track: Track, label: str, config: TrackingConfig) -> None:
        """One detection of ``track`` as ``label``, in every frame it is matched in, confirmed or not."""

    def name_track(self, track: Track, config: TrackingConfig, counters: Dict[str, int]) -> Optional[str]:
        """The name of the confirmed ``track`` in this frame, numbered from ``counters``; None: nothing is said."""
        raise NotImplementedError

    def could_be(self, track: Track, alternatives: Tuple[str, ...]) -> Tuple[str, ...]:
        """The kinds the robot may say the object could also be, given the tracker's alternative labels."""
        return ()


class LabelVote(NamingEngine):
    """``naming-v1``: the name of the committed kind, one per kind the track has been committed to."""

    name = "naming-v1"
    title = "Per-track label vote"
    reference = "platform engineering (the naming of COGNITUS before naming-v2; baseline)"

    def start(self) -> Dict[str, str]:
        return {}

    def name_track(self, track: Track, config: TrackingConfig, counters: Dict[str, int]) -> Optional[str]:
        names, kind = track.naming, track.kind
        if kind not in names:
            counters[kind] += 1
            names[kind] = f"{kind}#{counters[kind]}"
        return names[kind]

    def could_be(self, track: Track, alternatives: Tuple[str, ...]) -> Tuple[str, ...]:
        spoken = vocabulary().spoken
        return tuple(k for k in dict.fromkeys(spoken(a) for a in alternatives) if k != track.kind)


class HierarchicalNaming(NamingEngine):
    """``naming-v2``: the most specific category the faded sightings support at ``name_share``, said once and kept."""

    name = "naming-v2"
    title = "Hierarchical object naming with a guaranteed error rate"
    reference = ("E. Arslan, N. Islam, W. Puech, M. Ihsan, Risk-Controlled Hierarchical Object Naming for "
                 "Trustworthy Open-Vocabulary Perception")

    def start(self) -> TrackName:
        return TrackName()

    def sighting(self, track: Track, label: str, config: TrackingConfig) -> None:
        track.naming.belief.add(label, 1.0, track.last_stamp, config.label_half_life_s)

    def name_track(self, track: Track, config: TrackingConfig, counters: Dict[str, int]) -> Optional[str]:
        if track.name is not None:
            return track.name
        tree = category_tree()
        node = track.naming.decide(tree, config.min_evidence, config.name_share)
        if node == SILENT:
            return None
        word = said_word(tree.nodes[node], tree, vocabulary())
        counters[word] += 1
        return f"{word}#{counters[word]}"


NAMING_ENGINES: Dict[str, NamingEngine] = {e.name: e for e in (LabelVote(), HierarchicalNaming())}
LATEST_NAMING = "naming-v2"


def naming_engine(name: str = LATEST_NAMING) -> NamingEngine:
    if name not in NAMING_ENGINES:
        raise KeyError(f"unknown naming engine {name!r}; available: {sorted(NAMING_ENGINES)}")
    return NAMING_ENGINES[name]


def touches_border(bbox, width: int, height: int, config: TrackingConfig) -> bool:
    x0, y0, x1, y1 = bbox
    mx, my = config.border_margin * width, config.border_margin * height
    return width > 0 and height > 0 and (x0 <= mx or y0 <= my or x1 >= width - mx or y1 >= height - my)


def evidence_weight(obj: SceneObject, width: int, height: int, config: TrackingConfig) -> float:
    """How much one detection says about what an object is."""
    cut = touches_border(obj.bbox, width, height, config)
    return obj.confidence * config.trust(obj.features.q) * (config.border_trust if cut else 1.0)


def partial_views(frame: SceneFrame, config: TrackingConfig) -> List[bool]:
    """Per detection: whether it shows only part of its object (cut by the image border, or overlapping another
    detection), so its metric size says nothing about the object's size."""
    boxes = np.asarray([o.bbox for o in frame.objects], dtype=float).reshape(-1, 4)
    w = np.clip(np.minimum(boxes[:, None, 2], boxes[None, :, 2]) - np.maximum(boxes[:, None, 0], boxes[None, :, 0]),
                0.0, None)
    h = np.clip(np.minimum(boxes[:, None, 3], boxes[None, :, 3]) - np.maximum(boxes[:, None, 1], boxes[None, :, 1]),
                0.0, None)
    overlap = (w * h) > 0
    np.fill_diagonal(overlap, False)
    return [touches_border(o.bbox, frame.width, frame.height, config) or bool(overlap[i].any())
            for i, o in enumerate(frame.objects)]


def measured_position(obj: SceneObject) -> Optional[np.ndarray]:
    p = obj.position
    return np.asarray(p, dtype=float) if obj.has_depth and np.all(np.isfinite(p)) else None


def measured_size(obj: SceneObject) -> Optional[np.ndarray]:
    size = np.asarray(obj.size_m, dtype=float)
    return size if np.all(np.isfinite(size)) and np.all(size > 0) else None


class ObjectTracker:
    def __init__(self, config: Optional[TrackingConfig] = None):
        self.config = config or TrackingConfig()
        self.tracks: Dict[int, Track] = {}
        self._lost: Dict[int, Track] = {}      # confirmed tracks that left view, for re-acquisition
        self._next_id = 1
        self.naming = naming_engine(self.config.naming_engine)
        self._name_counters: Dict[str, int] = defaultdict(int)   # names given per word said
        self._offset = np.zeros(2)             # the camera's cumulative image motion

    def update(self, frame: SceneFrame, shift: Optional[Tuple[float, float]] = None) -> SceneFrame:
        """Assign ``track_id``, ``name``, ``label``, its alternatives and ``confirmed`` to every object in place.

        ``shift`` is the image motion of the camera since the previous frame (pixels, :mod:`ego_motion`), or None
        when it is not known; the time taken is ``frame.timing_ms["track"]``."""
        started = time.perf_counter()
        cfg, stamp = self.config, frame.stamp
        if shift is not None:
            self._offset = self._offset + np.asarray(shift, dtype=float)
        for tid in [t for t, tr in self.tracks.items() if stamp - tr.last_stamp > cfg.max_age_s]:
            tr = self.tracks.pop(tid)
            if tr.confirmed:
                self._lost[tid] = tr
        self._lost = {t: tr for t, tr in self._lost.items() if stamp - tr.last_stamp <= cfg.reacquire_s}

        partial = partial_views(frame, cfg)
        sizes = [measured_size(o) for o in frame.objects]
        places = [measured_position(o) for o in frame.objects]
        track_ids = list(self.tracks)
        candidates = []
        if frame.objects and track_ids:
            preds = np.asarray([self.tracks[t].predict(stamp, self._offset) for t in track_ids])
            scores = match_scores(preds, np.asarray([o.bbox for o in frame.objects], dtype=float))
            for ti, oi in zip(*np.nonzero(scores + cfg.same_label_bonus >= cfg.min_score)):
                tid, obj = track_ids[ti], frame.objects[oi]
                score = float(scores[ti, oi]) + (cfg.same_label_bonus if self.tracks[tid].knows(obj.label) else 0.0)
                if score >= cfg.min_score and self._plausible(self.tracks[tid], sizes[oi], places[oi], partial[oi],
                                                              stamp):
                    candidates.append((score, int(oi), tid))
        candidates.sort(reverse=True)
        used_obj, used_trk = set(), set()
        for _, oi, tid in candidates:
            if oi in used_obj or tid in used_trk:
                continue
            used_obj.add(oi)
            used_trk.add(tid)
            self._match(self.tracks[tid], frame.objects[oi], frame, partial[oi])
            self._annotate(frame.objects[oi], self.tracks[tid])

        for oi, obj in enumerate(frame.objects):
            if oi in used_obj:
                continue
            tr = Track(self._next_id, np.asarray(obj.bbox, dtype=float), stamp, offset=self._offset.copy(),
                       naming=self.naming.start())
            self._next_id += 1
            self._observe(tr, obj, frame, partial[oi])
            self.tracks[tr.track_id] = tr
            self._annotate(obj, tr)
        frame.timing_ms["track"] = (time.perf_counter() - started) * 1000.0
        return frame

    def _plausible(self, tr: Track, size: Optional[np.ndarray], where: Optional[np.ndarray], partial: bool,
                   stamp: float) -> bool:
        """False if the detection cannot be the track's object: it moved or resized impossibly."""
        cfg = self.config
        if not partial and size is not None and tr.size is not None and \
                float(np.max(np.maximum(size / tr.size, tr.size / size))) > cfg.max_size_ratio:
            return False
        if where is None or tr.position is None:
            return True
        extent = float(np.max(tr.size)) if tr.size is not None else 0.0
        along_max, across_max = cfg.reach(float(where[2]), stamp - tr.position_stamp, extent)
        delta = where - tr.position
        norm = float(np.linalg.norm(tr.position))
        sight = tr.position / norm if norm > 0 else np.array([0.0, 0.0, 1.0])
        along = float(np.dot(delta, sight))
        across = float(np.linalg.norm(delta - along * sight))
        return abs(along) <= along_max and across <= across_max

    def _observe(self, tr: Track, obj: SceneObject, frame: SceneFrame, partial: bool) -> None:
        cfg = self.config
        tr.belief.add(obj.label, evidence_weight(obj, frame.width, frame.height, cfg), frame.stamp,
                      cfg.label_half_life_s)
        where = measured_position(obj)
        if where is not None:
            tr.position, tr.position_stamp = where, frame.stamp
        size = measured_size(obj)
        if size is not None and not partial:              # a partial view says nothing about the object's size
            a = cfg.velocity_smoothing
            tr.size = size if tr.size is None else a * tr.size + (1 - a) * size

    def _match(self, tr: Track, obj: SceneObject, frame: SceneFrame, partial: bool) -> None:
        new = np.asarray(obj.bbox, dtype=float)
        dt = frame.stamp - tr.last_stamp
        if dt > 0:
            a = self.config.velocity_smoothing
            moved_by_camera = tr.predict(tr.last_stamp, self._offset) - tr.bbox     # the camera's share
            tr.velocity = a * tr.velocity + (1 - a) * (new - tr.bbox - moved_by_camera) / dt
        tr.bbox, tr.last_stamp, tr.offset = new, frame.stamp, self._offset.copy()
        self._observe(tr, obj, frame, partial)
        tr.hits += 1

    def _annotate(self, obj: SceneObject, tr: Track) -> None:
        cfg = self.config
        seen_as = obj.label                     # the detection's own label: the naming engine's sighting
        tr.confirmed = tr.confirmed or (tr.hits >= cfg.min_hits
                                        and sum(tr.belief.evidence.values()) >= cfg.min_evidence)
        obj.confirmed = tr.confirmed
        obj.track_id = tr.track_id
        if not obj.confirmed:
            self.naming.sighting(tr, seen_as, cfg)
            obj.name, obj.label_alternatives, obj.label_certainty, obj.name_alternatives = None, (), 1.0, ()
            return
        first = tr.belief.committed is None     # confirmed with this frame
        tr.belief.settle(cfg.switch_ratio)
        if first:
            self._reacquire(tr)
        self.naming.sighting(tr, seen_as, cfg)
        tr.name = self.naming.name_track(tr, cfg, self._name_counters)
        obj.track_id = tr.track_id
        obj.label = tr.label
        obj.name = tr.name
        obj.label_alternatives = tr.belief.alternatives(cfg.alternative_share)
        obj.label_certainty = tr.belief.share(tr.label)
        obj.name_alternatives = self.naming.could_be(tr, obj.label_alternatives) if tr.name else ()

    def _reacquire(self, tr: Track) -> None:
        """Give a newly confirmed track the identity of a recently lost one of its kind, with its name and the
        evidence behind it (the new track's own sightings before stay with the identity it gives up)."""
        kind = tr.kind
        if any(t.confirmed and t.kind == kind and t is not tr for t in self.tracks.values()):
            return
        lost = [t for t in self._lost.values() if t.kind == kind]
        if not lost:
            return
        old = max(lost, key=lambda t: t.last_stamp)
        del self._lost[old.track_id]
        del self.tracks[tr.track_id]
        tr.track_id, tr.naming, tr.name = old.track_id, old.naming, old.name
        self.tracks[tr.track_id] = tr
