"""The perception chain for one registered RGB-D frame.

Stages:

1. detect objects, and keep an object the detector found twice in one frame once (the same kind or a part and
   its whole on the same pixels: :func:`detection.one_per_object`); detections the caller already has (the parity
   fixture) are taken as they are;
2. with srm-v1 / srm-v2: summarise the depth inside every box as a
   :class:`DepthFeatures` descriptor (percentile band, dispersion, valid
   ratio, 3D centroid, quality flag) and evaluate the typed predicates on
   every ordered pair;
3. with srm-v3 or srm-v4: reason on the instance masks (:func:`srm3.analyse`, :func:`srm4.analyse`); the
   descriptor of every object is read from its object points, relations
   carry their state (UNKNOWN edges are kept, marked ``state: unknown``),
   and every object gets its support edge (holder, type, measured or
   inferred).  The part of srm-v3 that reads only the depth (gravity, grid,
   structure) runs on a worker thread while the detector runs.

The result is a :class:`SceneFrame`: the typed scene graph of that instant.
The outlines of the objects' masks, which only the screen draws, are added
for the objects the tracker confirmed (:meth:`SpatialPipeline.outline`).
"""

from __future__ import annotations

import base64
import math
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .appearance import colour_histogram, extent, lit
from .colour_names import ColourNames
from .config import SpatialConfig
from .depth_features import DepthFeatureExtractor, DepthFeatures, QualityFlag
from .depth_view import coarse_depth
from .detection import Detection, Detector, non_object_category, one_per_object
from .physical_relations import TRUE, UNKNOWN
from .relations import RelationEdge, compute_relations
from .scene_geometry import ObjectPoints
from . import srm3, srm4
from .srm3 import PhysicalConfig


@dataclass
class SceneObject:
    """One detected object with its depth descriptor and (once tracked) identity."""

    label: str
    confidence: float
    bbox: tuple
    features: DepthFeatures
    track_id: Optional[int] = None
    name: Optional[str] = None
    confirmed: bool = False
    bearing_deg: float = float("nan")  # horizontal angle from straight ahead, + = right (srm-v3: about the gravity
                                       # vertical; else of the box centre from the optical axis)
    label_alternatives: Tuple[str, ...] = ()   # other labels with a sizeable share of the tracked evidence
    label_certainty: float = 1.0               # share of the tracked evidence that supports ``label``
    size_m: Tuple[float, float] = (float("nan"), float("nan"))   # metric width, height of the box at its depth
    contour: Tuple[float, ...] = ()            # instance-mask outline x0, y0, x1, y1 ... in pixels; () without a mask
    range_m: float = float("nan")              # srm-v3: horizontal distance from the camera (straight-line without
                                               # gravity), metres
    low_m: float = float("nan")                # srm-v3: height of the lowest points (5 %) along gravity, camera at 0
    high_m: float = float("nan")               # srm-v3: height of the highest points (95 %), camera at 0
    world: Optional[Tuple[float, float, float]] = None   # the centroid in the map, when the camera's pose there is
                                                         # known (stage 3: perception reads it from TF)
    # srm-v3/v4: what it looks like (:mod:`appearance`): its colour histogram (empty: unknown), its width and height
    # from its points, and whether it was seen whole (otherwise both are lower bounds)
    colour: Tuple[float, ...] = ()
    extent_m: Tuple[float, float] = (float("nan"), float("nan"))
    extent_whole: bool = False
    # its colour in the eleven basic colour terms (:mod:`colour_names`), read over its mask in a lit frame (empty:
    # not read): the colour a question's colour word is checked against
    colour_names: Tuple[float, ...] = ()
    # the kinds the naming engine lets the robot say it could also be (naming-v1; always empty under naming-v2)
    name_alternatives: Tuple[str, ...] = ()

    @property
    def has_depth(self) -> bool:
        return self.features.q is not QualityFlag.UNKNOWN

    @property
    def distance(self) -> float:
        """How far the object is, metres (NaN without depth): srm-v3's horizontal range, which a ground robot travels
        and which its in-front-of relation compares; the median depth along the optical axis for srm-v1/v2.  The
        tracker keeps using the optical-frame position."""
        return self.range_m if math.isfinite(self.range_m) else self.features.d_p50

    @property
    def position(self) -> np.ndarray:
        """3D centroid in the camera optical frame (x right, y down, z forward)."""
        return self.features.p_3d

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "name": self.name,
            "label": self.label,
            "confidence": round(self.confidence, 3),
            "bbox": [round(float(v), 1) for v in self.bbox],
            "confirmed": self.confirmed,
            "label_alternatives": list(self.label_alternatives),
            "label_certainty": round(self.label_certainty, 3),
            "size_m": [None if math.isnan(v) else round(v, 3) for v in self.size_m],
            "bearing_deg": None if math.isnan(self.bearing_deg) else round(self.bearing_deg, 1),
            "depth": self.features.to_dict(),
            "contour": [round(float(v), 1) for v in self.contour],
            "range_m": _rounded(self.range_m), "low_m": _rounded(self.low_m), "high_m": _rounded(self.high_m),
            **({"world": [round(float(v), 3) for v in self.world]} if self.world is not None else {}),
            **({"colour": [round(float(v), 4) for v in self.colour]} if self.colour else {}),
            "extent_m": [_rounded(v) for v in self.extent_m], "extent_whole": self.extent_whole,
            **({"colour_names": [round(float(v), 4) for v in self.colour_names]} if self.colour_names else {}),
            **({"name_alternatives": list(self.name_alternatives)} if self.name_alternatives else {}),
        }


@dataclass
class SceneFrame:
    """The typed scene graph of one frame."""

    stamp: float
    width: int
    height: int
    objects: List[SceneObject] = field(default_factory=list)
    relations: List[RelationEdge] = field(default_factory=list)
    timing_ms: Dict[str, float] = field(default_factory=dict)
    engine: str = ""
    support: List[Optional[dict]] = field(default_factory=list)   # srm-v3: per object, see :func:`support_record`
    gravity: str = ""                # srm-v3: where "up" came from: mount | depth | none (none: no vertical relation)
    dropped: int = 0                 # srm-v3: object detections without a single mask pixel
    context: List[dict] = field(default_factory=list)   # detections that are not objects, see :func:`context_tag`
    detections: List[Detection] = field(default_factory=list, repr=False)   # behind ``objects``; not logged
    camera_height_m: float = float("nan")   # srm-v3: the camera's height above the measured floor (NaN: none seen)
    intrinsics: Optional[Tuple[float, float, float, float]] = None   # fx, fy, cx, cy of the colour image, pixels
    # stage 3, when the motion stack knows where the camera is: its optical frame in the map at the frame's time
    # (x, y, z, qx, qy, qz, qw) and the coarse depth view (:mod:`depth_view`), for the object map's visibility test
    camera_pose: Optional[Tuple[float, ...]] = None
    depth_view: Optional[np.ndarray] = field(default=None, repr=False)

    def to_dict(self) -> dict:
        return {
            "stamp": self.stamp,
            "size": [self.width, self.height],
            "engine": self.engine,
            "objects": [o.to_dict() for o in self.objects],
            "relations": [{"src": e.src_idx, "dst": e.dst_idx, "label": e.label,
                           "attributes": _plain(e.attributes)} for e in self.relations],
            "support": self.support,
            "gravity": self.gravity,
            "dropped": self.dropped,
            "context": self.context,
            "camera_height_m": _rounded(self.camera_height_m),
            "timing_ms": {k: round(v, 2) for k, v in self.timing_ms.items()},
            "intrinsics": None if self.intrinsics is None else [round(float(v), 3) for v in self.intrinsics],
            "camera_pose": None if self.camera_pose is None else [round(float(v), 5) for v in self.camera_pose],
            "depth_view": None if self.depth_view is None else {
                "rows": int(self.depth_view.shape[0]), "cols": int(self.depth_view.shape[1]),
                "mm": base64.b64encode(np.ascontiguousarray(self.depth_view, dtype="<u2").tobytes()).decode()},
        }


def place_in_world(frame: "SceneFrame", translation: Sequence[float], rotation: Sequence[float]) -> None:
    """Give every object with a measured centroid its place in the map: ``translation`` (x, y, z) and ``rotation``
    (quaternion x, y, z, w) of the camera's optical frame in the map, at the frame's time (stage 3, from TF); the
    frame keeps the camera's pose."""
    frame.camera_pose = tuple(float(v) for v in translation) + tuple(float(v) for v in rotation)
    x, y, z, w = (float(v) for v in rotation)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    t = np.asarray(translation, dtype=float)
    for obj in frame.objects:
        p = np.asarray(obj.position, dtype=float)
        if p.shape == (3,) and np.all(np.isfinite(p)):
            obj.world = tuple(float(v) for v in R @ p + t)


def _rounded(value: float, digits: int = 3) -> Optional[float]:
    return None if not math.isfinite(value) else round(float(value), digits)


def frame_from_dict(record: dict) -> "SceneFrame":
    """Rebuild a :class:`SceneFrame` from :meth:`SceneFrame.to_dict` output (e.g. a session log)."""
    nan = float("nan")
    objects = []
    for o in record["objects"]:
        d = o["depth"]
        features = DepthFeatures(
            d_p10=nan if d["d_p10"] is None else d["d_p10"], d_p50=nan if d["d_p50"] is None else d["d_p50"],
            d_p90=nan if d["d_p90"] is None else d["d_p90"], sigma=nan if d["sigma"] is None else d["sigma"],
            rho=d["rho"] or 0.0, p_3d=np.array([nan if v is None else v for v in d["p_3d"]], dtype=float),
            q=QualityFlag(d["q"]), n_valid=d.get("n_valid", 0))
        bearing = o.get("bearing_deg")
        objects.append(SceneObject(o["label"], o["confidence"], tuple(o["bbox"]), features, o["track_id"],
                                   o["name"], o["confirmed"], nan if bearing is None else bearing,
                                   tuple(o.get("label_alternatives", ())), o.get("label_certainty", 1.0),
                                   tuple(nan if v is None else v for v in o.get("size_m", (None, None))),
                                   tuple(o.get("contour", ())), *(nan if o.get(k) is None else o[k]
                                                                  for k in ("range_m", "low_m", "high_m")),
                                   tuple(o["world"]) if o.get("world") else None,
                                   colour=tuple(o.get("colour", ())),
                                   extent_m=tuple(nan if v is None else v for v in o.get("extent_m", (None, None))),
                                   extent_whole=bool(o.get("extent_whole", False)),
                                   colour_names=tuple(o.get("colour_names", ())),
                                   name_alternatives=tuple(o.get("name_alternatives", ()))))
    relations = [RelationEdge(r["src"], r["dst"], r["label"], r.get("attributes", {})) for r in record["relations"]]
    size = record.get("size", [0, 0])
    height = record.get("camera_height_m")
    view = record.get("depth_view")
    return SceneFrame(record.get("t", record.get("stamp", 0.0)), size[0], size[1], objects, relations,
                      record.get("timing_ms", {}), record.get("engine", ""), record.get("support", []),
                      record.get("gravity", ""), record.get("dropped", 0), record.get("context", []),
                      camera_height_m=nan if height is None else height,
                      intrinsics=tuple(record["intrinsics"]) if record.get("intrinsics") else None,
                      camera_pose=tuple(record["camera_pose"]) if record.get("camera_pose") else None,
                      depth_view=None if not view else np.frombuffer(base64.b64decode(view["mm"]), dtype="<u2")
                      .reshape(view["rows"], view["cols"]).astype(np.uint16))


def mask_contour(mask: np.ndarray, max_points: int = 48, step: int = 2) -> Tuple[float, ...]:
    """Outline of an instance mask for display: the largest external part, simplified to at most ``max_points``
    vertices, as flat ``x0, y0, x1, y1 ...`` in pixels of the mask; ``()`` when no polygon remains.

    Traced on every ``step``-th pixel (a vertex lies within ``step`` pixels of the mask) and simplified with
    Douglas-Peucker at 0.5 % of the perimeter, the tolerance doubled until the vertex budget holds. Display only:
    no relation decision reads it.
    """
    parts = cv2.findContours(np.ascontiguousarray(mask[::step, ::step], dtype=np.uint8), cv2.RETR_EXTERNAL,
                             cv2.CHAIN_APPROX_SIMPLE)[-2]          # [-2]: OpenCV 3 and 4 return signatures
    if not parts:
        return ()
    part = max(parts, key=cv2.contourArea)
    epsilon = 0.005 * cv2.arcLength(part, True) or 1.0
    poly = cv2.approxPolyDP(part, epsilon, True)
    while len(poly) > max_points:
        epsilon *= 2.0
        poly = cv2.approxPolyDP(part, epsilon, True)
    if len(poly) < 3:
        return ()
    return tuple(round(float(v) * step, 1) for v in poly.reshape(-1))


def context_tag(det: Detection, category: str, shape: Tuple[int, int]) -> dict:
    """A detection that is not an object (a place, the floor, a material ...): what it was called, its category,
    the detector's confidence and the share of the image it covers (mask, else box)."""
    h, w = shape
    if det.mask is not None:
        coverage = float(det.mask.mean())
    else:
        x0, y0, x1, y1 = det.bbox
        coverage = max(0.0, x1 - x0) * max(0.0, y1 - y0) / float(h * w)
    return {"label": det.label, "category": category, "confidence": round(float(det.confidence), 3),
            "coverage": round(coverage, 3)}


def is_unknown(edge: RelationEdge) -> bool:
    """An srm-v3 edge the sensor could not decide (kept in the graph, never voiced or voted on)."""
    return edge.attributes.get("state") == "unknown"


THIN_RATIO = 3.0        # a depth spread this many times an object's width: its points are not one surface
THIN_FLOOR_M = 0.05


def features_from_points(op: Optional[ObjectPoints], mask_points: int) -> DepthFeatures:
    """The depth descriptor of an srm-v3 object, read from its object points (UNKNOWN below 20 points).  NOISY when
    the depth spread is far larger than the object's width (a thin object whose mask takes in the background, or a
    long one seen end on): no single distance describes it."""
    nan = float("nan")
    if op is None:
        return DepthFeatures(nan, nan, nan, nan, 0.0, np.full(3, nan), QualityFlag.UNKNOWN, 0)
    z = op.P[:, 2]
    p10, p50, p90 = (float(v) for v in np.percentile(z, (10, 50, 90)))
    x02, x98 = np.percentile(op.P[:, 0], (2, 98))
    thin = p90 - p10 > THIN_RATIO * max(float(x98 - x02), THIN_FLOOR_M)
    return DepthFeatures(p10, p50, p90, (p90 - p10) / 2, min(1.0, len(z) / max(1, mask_points)),
                         np.median(op.P, axis=0), QualityFlag.NOISY if thin else QualityFlag.KNOWN, len(z))


def egocentric(op: Optional[ObjectPoints], box_bearing_deg: float) -> Tuple[float, float, float, float]:
    """``(range_m, bearing_deg, low_m, high_m)`` of an srm-v3 object in the gravity frame: the median horizontal
    range and bearing, and the 5 % / 95 % heights along gravity (camera at 0); without gravity the straight-line
    distance of the median point and the box bearing."""
    nan = float("nan")
    if op is None:
        return nan, box_bearing_deg, nan, nan
    if op.hrng.size == 0:
        return float(np.linalg.norm(np.median(op.P, axis=0))), box_bearing_deg, nan, nan
    low, high = np.percentile(op.h, (5, 95))
    return float(np.median(op.hrng)), math.degrees(op.tc), float(low), float(high)


def support_record(edge, n_objects: int, ground: set) -> Optional[dict]:
    """An object's support edge for the scene graph: ``holder`` is the object index it rests on or hangs from,
    else None with ``holder_kind`` floor / surface (a structure surface no object owns) / hidden / none."""
    if edge is None:
        return None
    h = edge.holder
    if 1 <= h <= n_objects:
        kind, holder = "object", h - 1
    elif h in ground:
        kind, holder = "floor", None
    elif h > n_objects:
        kind, holder = "surface", None
    else:
        kind, holder = ("hidden" if h < 0 else "none"), None
    return {"holder": holder, "holder_kind": kind, "type": edge.type, "measured": edge.measured,
            "evidence": edge.evidence}


def _plain(attrs: dict) -> dict:
    out = {}
    for key, value in attrs.items():
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        if isinstance(value, float):
            value = None if math.isnan(value) else round(value, 4)
        out[key] = value if isinstance(value, (int, float, str, type(None))) else str(value)
    return out


def metric_size(bbox: Sequence[float], features: DepthFeatures, fx: float, fy: float) -> Tuple[float, float]:
    """Width and height in metres that the box spans at the object's median depth (NaN without depth)."""
    z = features.d_p50
    if features.q is QualityFlag.UNKNOWN or not math.isfinite(z):
        return (float("nan"), float("nan"))
    return ((bbox[2] - bbox[0]) * z / fx, (bbox[3] - bbox[1]) * z / fy)


def depth_to_metres(depth: np.ndarray, scale: float = 0.001) -> np.ndarray:
    """Convert a raw depth image to float metres with ``NaN`` for missing samples.

    ``16UC1`` images (Kinect, ORBBEC) carry millimetres, so the default scale
    is ``0.001``; ``32FC1`` images are already metres and pass ``scale=1``.
    """
    metres = depth.astype(np.float32) * np.float32(scale)
    metres[~np.isfinite(metres) | (metres <= 0)] = np.nan
    return metres


def received_depth(raw: np.ndarray, scale: float) -> np.ndarray:
    """A depth image as received, in metres: ``32FC1`` is metres already, ``16UC1`` is ``raw * scale``."""
    return depth_to_metres(raw, 1.0 if raw.dtype.kind == "f" else scale)


_geometry_worker: Optional[ThreadPoolExecutor] = None


def _in_background(fn, *args) -> Future:
    """Run ``fn(*args)`` on the one worker thread of the depth-only stages."""
    global _geometry_worker
    if _geometry_worker is None:
        _geometry_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="srm3-geometry")
    return _geometry_worker.submit(fn, *args)


class SpatialPipeline:
    """Detector + depth descriptor + relation engine, with fixed configuration."""

    def __init__(self, config: SpatialConfig, detector: Optional[Detector] = None,
                 physical: Optional[PhysicalConfig] = None, engine: str = "",
                 colour_names: Optional[ColourNames] = None):
        self.config = config
        self.detector = detector
        self.physical = physical            # set: srm-v3 or srm-v4 (instance masks required)
        self.engine = engine
        self.colour_names = colour_names    # the colour-name table (None: colour names are not read)
        self._reasoner = srm4 if engine == "srm-v4" else srm3     # analyse / frame_geometry of the physical engine
        self._extractor = DepthFeatureExtractor(config)

    def camera_matrix(self, shape: Tuple[int, int]) -> np.ndarray:
        """The 3 x 3 intrinsics of images of ``shape`` (H, W): the pinned ones, or the profile's guess."""
        return self._extractor.get_intrinsics(shape)

    def set_intrinsics(self, camera_matrix: Sequence[float]) -> bool:
        """Pin intrinsics from a row-major 3x3 camera matrix (``CameraInfo.k``); True if they changed."""
        k = [float(v) for v in camera_matrix]
        intrinsics = (k[0], k[4], k[2], k[5])
        if intrinsics == self.config.intrinsics:
            return False
        self.config = replace(self.config, intrinsics=intrinsics)
        self._extractor = DepthFeatureExtractor(self.config)
        return True

    def process(self, bgr: np.ndarray, depth_m: np.ndarray, stamp: float = 0.0,
                detections: Optional[List[Detection]] = None) -> SceneFrame:
        timing: Dict[str, float] = {}
        t0 = time.perf_counter()
        geometry = None
        if detections is None:
            if self.detector is None:
                raise ValueError("no detector configured and no detections supplied")
            if self.physical is not None:        # the depth-only stages need no mask: run them meanwhile
                geometry = _in_background(self._reasoner.frame_geometry, depth_m,
                                          self.camera_matrix(depth_m.shape[:2]), self.physical)
            detections = self.detector(bgr)
            fresh = True
        else:
            fresh = False                        # supplied detections (the parity fixture) are taken as they are
        shape = depth_m.shape[:2]
        tags = [(d, non_object_category(d.label)) for d in detections]
        context = [context_tag(d, c, shape) for d, c in tags if c is not None]
        detections = [d for d, c in tags if c is None]
        if fresh:
            detections = one_per_object(detections)
        t1 = time.perf_counter()
        if self.physical is not None:
            frame = self._process_physical(depth_m, stamp, detections, (t1 - t0) * 1e3, geometry)
            frame.context = context
            return frame
        boxes = [d.bbox for d in detections]
        features = self._extractor.extract_batch(depth_m, boxes)
        t2 = time.perf_counter()
        relations = compute_relations(features, boxes, self.config)
        t3 = time.perf_counter()
        timing["detect"] = (t1 - t0) * 1e3
        timing["depth"] = (t2 - t1) * 1e3
        timing["relations"] = (t3 - t2) * 1e3
        height, width = depth_m.shape[:2]
        K = self.camera_matrix((height, width))
        objects = [SceneObject(d.label, d.confidence, d.bbox, f,
                               bearing_deg=math.degrees(math.atan2(0.5 * (d.bbox[0] + d.bbox[2]) - K[0, 2], K[0, 0])),
                               size_m=metric_size(d.bbox, f, K[0, 0], K[1, 1]))
                   for d, f in zip(detections, features)]
        return SceneFrame(stamp, width, height, objects, relations, timing, self.engine, context=context,
                          detections=list(detections))

    def appearance(self, frame: SceneFrame, bgr: np.ndarray) -> None:
        """srm-v3/v4: the colour of every confirmed object (after tracking: :mod:`appearance`), which the object map
        reads to tell one object from another; none in a scene too dark to show colour."""
        if self.physical is None or not lit(bgr):
            return
        for obj, det in zip(frame.objects, frame.detections):
            if obj.confirmed and not obj.colour:
                obj.colour = tuple(float(v) for v in colour_histogram(bgr, det.mask, det.bbox))

    def name_colours(self, frame: SceneFrame, bgr: np.ndarray, every: bool = False) -> None:
        """The colour names of every confirmed object (after tracking: :mod:`colour_names`), and with ``every`` of
        every detection (a keyframe, which the named search reads), over its mask; none without the colour-name table,
        in a scene too dark to show colour, or for a detection without a mask."""
        if self.colour_names is None or not lit(bgr):
            return
        for obj, det in zip(frame.objects, frame.detections):
            if (every or (obj.confirmed and obj.track_id is not None)) and det.mask is not None:
                shares = self.colour_names.shares(bgr, det.mask, det.bbox)
                if len(shares):
                    obj.colour_names = tuple(float(v) for v in shares)

    def trusted_range(self) -> Optional[Tuple[float, float]]:
        """The depth range the relation engine reads (srm-v3/v4: the profile's), None for all the depth there is."""
        return getattr(self.physical, "depth_range", None)

    def outline(self, frame: SceneFrame) -> None:
        """srm-v3: the mask outline of every confirmed object (after tracking), for the screen."""
        if self.physical is None:
            return
        for obj, det in zip(frame.objects, frame.detections):
            if obj.confirmed and not obj.contour:
                obj.contour = mask_contour(det.mask)

    def finish(self, frame: SceneFrame, bgr: np.ndarray, depth_m: np.ndarray,
               pose: Optional[Tuple[Sequence[float], Sequence[float]]] = None, keyframe: bool = False) -> None:
        """A tracked frame made ready for the brain: the camera's intrinsics; with the camera's pose in the map
        (``pose``: translation, quaternion x y z w of the optical frame), the objects' places there, the coarse depth
        view and the confirmed objects' colours, which only the object map reads; the colour names of the confirmed
        objects, and of every detection of a ``keyframe``; the confirmed objects' outlines.  The live perception and
        the offline harnesses of the papers both call it, so they finish a frame alike."""
        K = self.camera_matrix(depth_m.shape[:2])
        frame.intrinsics = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
        if pose is not None:
            place_in_world(frame, *pose)
        if frame.camera_pose is not None:
            frame.depth_view = coarse_depth(srm3.apply_range(depth_m, self.trusted_range()))
            self.appearance(frame, bgr)
        self.name_colours(frame, bgr, keyframe)
        self.outline(frame)

    def _process_physical(self, depth_m: np.ndarray, stamp: float, detections: List[Detection],
                          detect_ms: float, geometry: Optional[Future] = None) -> SceneFrame:
        if any(d.mask is None for d in detections):
            raise ValueError("srm-v3 reasons on instance masks: use a detector with a segmentation head")
        height, width = depth_m.shape[:2]
        if any(d.mask.shape != (height, width) for d in detections):
            raise ValueError(f"instance masks must have the depth image's size {height}x{width} (register depth to "
                             f"colour first)")
        kept = [d for d in detections if d.mask.any()]
        K = self.camera_matrix((height, width))
        waited = time.perf_counter()
        ready = geometry.result() if geometry is not None else None
        waited = (time.perf_counter() - waited) * 1e3
        scene = self._reasoner.analyse(depth_m, K, [d.mask for d in kept], [d.bbox for d in kept], self.physical,
                                       ready)
        objects = []
        for d, op in zip(kept, scene.objects):
            f = features_from_points(op, int(d.mask[::2, ::2].sum()))
            box_bearing = math.degrees(math.atan2(0.5 * (d.bbox[0] + d.bbox[2]) - K[0, 2], K[0, 0]))
            range_m, bearing, low, high = egocentric(op, box_bearing)
            objects.append(SceneObject(d.label, d.confidence, d.bbox, f, bearing_deg=bearing,
                                       size_m=metric_size(d.bbox, f, K[0, 0], K[1, 1]),
                                       range_m=range_m, low_m=low, high_m=high))
        relations = [RelationEdge(i, j, label, {"value": v}) for i, j, label, v in scene.relations.edges(TRUE)]
        relations += [RelationEdge(i, j, label, {"state": "unknown"})
                      for i, j, label, _ in scene.relations.edges(UNKNOWN)]
        ground = scene.forest.ground if scene.forest else set()
        support = [support_record(scene.forest.edges.get(i + 1) if scene.forest else None, len(kept), ground)
                   for i in range(len(kept))]
        hidden = {i for i, j, label, _ in scene.relations.edges(TRUE) if label == "occluded_by"} \
            | {j for i, j, label, _ in scene.relations.edges(TRUE) if label == "occludes"} \
            | {k for k, s in enumerate(support) if s is not None and s["holder_kind"] == "hidden"}
        for k, (obj, d, op) in enumerate(zip(objects, kept, scene.objects)):
            obj.extent_m, obj.extent_whole = extent(op, obj.low_m, obj.high_m, d.bbox, width, height, k in hidden,
                                                    obj.features.rho)
        prefix = "srm4_" if self._reasoner is srm4 else "srm3_"
        timing = {"detect": detect_ms, **{f"{prefix}{k}": v for k, v in scene.timing_ms.items()}}
        if geometry is not None:
            timing[f"{prefix}geometry_wait"] = waited   # how long the depth-only stages outlasted the detector
        timing["depth"] = sum(scene.timing_ms.get(k, 0.0) for k in ("gravity", "grid", "objects"))
        timing["relations"] = sum(v for k, v in scene.timing_ms.items() if k not in ("gravity", "grid", "objects"))
        plane = scene.forest.plane if scene.forest else None
        return SceneFrame(stamp, width, height, objects, relations, timing, self.engine, support,
                          scene.gravity_source, len(detections) - len(kept), detections=kept,
                          camera_height_m=-float(plane[1]) if plane is not None else float("nan"))
