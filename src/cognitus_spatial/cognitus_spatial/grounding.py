"""On-demand search for objects a person asks about, in what the robot saw recently.

Continuous perception uses the prompt-free detector (thousands of built-in
names).  When a question names something not in view or in recent memory
("is there a coffee maker?"), the brain asks for a *search*:

1. the perception side keeps a short buffer of recent keyframes, each with
   the scene frame computed for it (the prompt-free detections' labels,
   confidences and boxes, the objects and their relations); the box engines
   srm-v1 / srm-v2 also keep the depth image as it was received;
2. each queried phrase is matched by meaning to the detector's labels
   (:class:`~cognitus_spatial.naming.NameMatcher`: "coffee maker" is the
   detector's "coffee machine", and "table" also stands for its "kitchen
   table" and "side table"); a phrase that names a kind of object the
   detector has no label for is not found;
3. frames are searched newest first; the first frame with a detection of one
   of the matched labels wins (the most confident one);
4. the found object is measured by the same relation engine as every other
   detection, together with the objects of that frame: with srm-v3 it is one
   of the frame's objects, already reasoned about with all of them (object
   points, support, the thirteen relations), so its measurements and
   relations are read from the stored frame; with srm-v1 / srm-v2 its box gets
   the depth descriptor and the box predicates.

The result says what was found, how long ago that view was, and how it
relates to the named objects around it, or, if nothing matched, what similar
things the search did see.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Callable, Collection, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .depth_features import DepthFeatureExtractor, DepthFeatures
from .language import voiced_in_frame
from .pipeline import SceneFrame, SpatialPipeline, is_unknown, received_depth
from .relations import compute_relations


@dataclass
class Keyframe:
    stamp: float
    frame: SceneFrame                          # the view's scene frame; its detections carry no masks
    depth_raw: Optional[np.ndarray] = None     # srm-v1 / srm-v2: the depth image as received (16UC1 stays uint16)
    depth_scale: float = 0.001

    def depth_m(self) -> np.ndarray:
        """The depth in metres, as perception computed it from ``depth_raw``."""
        return received_depth(self.depth_raw, self.depth_scale)


@dataclass
class Found:
    query: str
    label: str                       # the phrase it was detected as
    confidence: float
    bbox: Tuple[float, float, float, float]
    features: DepthFeatures
    bearing_deg: float
    stamp: float                     # when that view was captured
    relations: List[Tuple[str, int]] = field(default_factory=list)  # (label, the other object's track), found is
    #                                                                  the subject; with every confirmed object
    range_m: float = float("nan")    # srm-v3: horizontal distance, and heights along gravity (camera at 0)
    low_m: float = float("nan")
    high_m: float = float("nan")
    track_id: Optional[int] = None   # the track of the detection in that view (None: none)
    colour_names: Tuple[float, ...] = ()   # its colour in that view (``SceneObject.colour_names``)
    extent_m: Tuple[float, float] = (float("nan"), float("nan"))   # srm-v3/v4: its width and height from its points
    extent_whole: bool = False                                     # and whether it was seen whole
    name: Optional[str] = None       # the name said for its track in that view (``SceneObject.name``; None: none)

    @property
    def distance(self) -> float:
        """How far it was (srm-v3: horizontal range; else the median depth), NaN without depth."""
        return self.range_m if math.isfinite(self.range_m) else self.features.d_p50


@dataclass
class SearchResult:
    queries: List[str]
    found: List[Found]
    similar: List[Found]             # other context classes seen in the searched frames
    frames_searched: int
    elapsed_s: float = 0.0
    matched: Dict[str, List[str]] = field(default_factory=dict)   # query -> the detector labels its name means, the
    #                                                                 closest first (none: it names no label)


class KeyframeBuffer:
    """The last ``seconds`` of perception, one frame every ``every_s``."""

    def __init__(self, seconds: float = 20.0, every_s: float = 0.7):
        self.every_s = every_s
        self.frames: Deque[Keyframe] = deque(maxlen=max(1, int(math.ceil(seconds / every_s))))

    def wants(self, stamp: float) -> bool:
        """Whether a frame of time ``stamp`` would be kept: ``every_s`` has passed since the last one kept."""
        return not self.frames or stamp - self.frames[-1].stamp >= self.every_s

    def offer(self, stamp: float, frame: SceneFrame, depth_raw: Optional[np.ndarray] = None,
              depth_scale: float = 0.001) -> None:
        """Keep ``frame`` (without its masks) if ``every_s`` has passed; ``depth_raw``, the received depth image, only
        for the box engines, which measure a found box on it."""
        if not self.wants(stamp):
            return
        light = replace(frame, detections=[replace(d, mask=None) for d in frame.detections])
        self.frames.append(Keyframe(stamp, light, depth_raw, depth_scale))


class ObjectFinder:
    """Searches recent keyframes for the names a person asked for, through the detector's labels.

    ``match`` maps a phrase to the detector labels that name it (empty: none); ``release`` frees what matching
    loaded (the text encoder) once a search is done.
    """

    def __init__(self, match: Callable[[str], Sequence[str]], pipeline: SpatialPipeline,
                 release: Optional[Callable[[], None]] = None):
        self.match = match
        self.pipeline = pipeline        # the perception chain (relation engine, camera intrinsics)
        self.release = release

    def search(self, queries: Sequence[str], keyframes: Sequence[Keyframe]) -> SearchResult:
        queries = [q.strip().lower() for q in queries if q.strip()]
        try:
            named = {q: list(self.match(q)) for q in queries}
        finally:
            if self.release is not None:
                self.release()
        labels = {q: {label.strip().lower() for label in found} for q, found in named.items()}
        matched = {q: found for q, found in named.items() if found}
        frames = list(keyframes)
        seen = [[(d.label.strip().lower(), d.confidence) for d in kf.frame.detections] for kf in frames]
        hits, searched = newest_hits(labels, seen)
        depth: Dict[int, Optional[np.ndarray]] = {}

        def measure(k: int, query: str, n: int) -> Found:     # the box engines measure on the view's depth image
            if n not in depth and self.pipeline.physical is None:
                depth[n] = frames[n].depth_m()
            return self.measure(k, query, frames[n], depth.get(n))

        found = [measure(k, q, n) for q, (n, k) in sorted(hits.items(), key=lambda h: (-h[1][0], h[0]))]
        similar: List[Found] = []
        if frames and any(labels.values()):          # what the newest view showed besides the names searched for
            wanted = set().union(*labels.values())
            similar = [measure(k, "", len(frames) - 1) for k, (kind, _) in enumerate(seen[-1]) if kind not in wanted]
        return SearchResult(queries, found, similar, searched, matched=matched)

    def measure(self, k: int, query: str, kf: Keyframe, depth_m: Optional[np.ndarray] = None) -> Found:
        """Detection ``k`` of the keyframe's frame measured with the perception chain, as a search finds it for
        ``query``; ``depth_m``: the box engines' depth in metres (read from the keyframe when not given)."""
        if self.pipeline.physical is not None:
            return self._measure_physical(k, query, kf)
        if depth_m is None:
            depth_m = kf.depth_m()
        det = kf.frame.detections[k]
        cfg = self.pipeline.config
        extractor = DepthFeatureExtractor(cfg)
        K = extractor.get_intrinsics(depth_m.shape)
        features = extractor.extract(depth_m, det.bbox)
        bearing = math.degrees(math.atan2(0.5 * (det.bbox[0] + det.bbox[2]) - K[0, 2], K[0, 0]))
        others = [o for o in kf.frame.objects if o.confirmed and o.track_id is not None
                  and tuple(o.bbox) != tuple(det.bbox)]
        relations: List[Tuple[str, int]] = []
        if others:
            feats = [features] + [o.features for o in others]
            boxes = [det.bbox] + [o.bbox for o in others]
            for edge in compute_relations(feats, boxes, cfg):
                if edge.src_idx == 0:
                    relations.append((edge.label, others[edge.dst_idx - 1].track_id))
                elif edge.dst_idx == 0 and edge.label in ("near_refined", "overlap_refined", "near_three_d",
                                                           "coplanar"):
                    relations.append((edge.label, others[edge.src_idx - 1].track_id))
        obj = kf.frame.objects[k] if k < len(kf.frame.objects) else None
        return Found(query, det.label, det.confidence, det.bbox, features, bearing, kf.stamp, relations,
                     track_id=None if obj is None else obj.track_id,
                     colour_names=() if obj is None else obj.colour_names, name=None if obj is None else obj.name)

    @staticmethod
    def _measure_physical(k: int, query: str, kf: Keyframe) -> Found:
        """srm-v3: detection ``k`` is object ``k`` of the stored frame, measured and related with all of them; its
        relations as they may be said (the voice guards of the scene memory's, :func:`language.voiced_in_frame`)."""
        frame, det = kf.frame, kf.frame.detections[k]
        tracks = {i: o.track_id for i, o in enumerate(frame.objects) if o.confirmed and o.track_id is not None}
        relations: List[Tuple[str, int]] = []
        for e in frame.relations:
            if is_unknown(e):
                continue
            if e.src_idx == k and e.dst_idx in tracks:
                label = voiced_in_frame(frame, e.label, k, e.dst_idx)
                if label is not None:
                    relations.append((label, tracks[e.dst_idx]))
            elif e.dst_idx == k and e.src_idx in tracks and e.label in ("near", "overlap", "coplanar"):
                relations.append((e.label, tracks[e.src_idx]))
        obj = frame.objects[k]
        return Found(query, det.label, det.confidence, det.bbox, obj.features, obj.bearing_deg, kf.stamp, relations,
                     obj.range_m, obj.low_m, obj.high_m, obj.track_id, obj.colour_names, obj.extent_m,
                     obj.extent_whole, obj.name)


def newest_hits(labels: Mapping[str, Collection[str]],
                frames: Sequence[Sequence[Tuple[str, float]]]) -> Tuple[Dict[str, Tuple[int, int]], int]:
    """Where the search finds each query: ``labels`` the detector labels each query names (lower case), ``frames``
    the kept views oldest first, each its detections as (label in lower case, confidence).  Newest view first, the
    first view with a detection of one of a query's labels gives its hit, the most confident such detection:
    query -> (view, detection).  With the number of views searched: until every query was found, all of them when no
    query names a label (nothing in the views can be it)."""
    remaining = {q for q, named in labels.items() if named}
    hits: Dict[str, Tuple[int, int]] = {}
    searched = 0 if remaining else len(frames)
    for n in range(len(frames) - 1, -1, -1):
        if not remaining:
            break
        searched += 1
        kinds = frames[n]
        for q in sorted(remaining):
            hit = max((k for k, (kind, _) in enumerate(kinds) if kind in labels[q]), key=lambda k: kinds[k][1],
                      default=None)
            if hit is not None:
                hits[q] = (n, hit)
                remaining.discard(q)
    return hits, searched


def search_record(t: float, result: SearchResult, origin: float = 0.0) -> dict:
    """A search as a session-log record; times are relative to ``origin``."""
    def hit(f: Found) -> dict:
        d = f.features
        return {"query": f.query, "label": f.label, "confidence": round(f.confidence, 3),
                "bbox": [round(float(v), 1) for v in f.bbox], "captured": round(f.stamp - origin, 3),
                "distance": None if not math.isfinite(f.distance) else round(float(f.distance), 2),
                "position": [None if not math.isfinite(v) else round(float(v), 3) for v in d.p_3d],
                "bearing_deg": round(f.bearing_deg, 1) if math.isfinite(f.bearing_deg) else None,
                "relations": [list(r) for r in f.relations]}
    return {"t": round(t, 3), "queries": result.queries, "frames_searched": result.frames_searched,
            "elapsed_s": round(result.elapsed_s, 3), "found": [hit(f) for f in result.found],
            "similar": [hit(f) for f in result.similar]}

