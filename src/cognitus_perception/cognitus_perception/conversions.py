"""Conversions between ROS messages and the ROS-free ``cognitus_spatial`` types.

Images are decoded with NumPy directly from ``sensor_msgs/Image`` so the
package does not depend on ``cv_bridge`` (whose binary NumPy ABI regularly
disagrees with the PyTorch wheels the detector needs).
"""

from __future__ import annotations

import array
import math
from typing import Dict

import numpy as np
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point

from cognitus_msgs.msg import ContextTag, ObjectObservation, SceneGraph, SpatialRelation, SupportEdge
from cognitus_spatial import DepthFeatures, QualityFlag, RelationEdge, SceneFrame, SceneObject
from cognitus_spatial.compact import PHYSICAL_ENGINES, compact, expand
from cognitus_spatial.pipeline import is_unknown

_NAN = float("nan")

# The measurement that decided each relation, read from the edge attributes.
_VALUE_KEY: Dict[str, str] = {
    "near_refined": "d_3d", "near_three_d": "d_3d", "overlap_refined": "iou",
    "occludes": "iou", "occluded_by": "iou", "coplanar": "d_p50_delta", "on_refined": "d_delta",
}


def relation_value(edge: RelationEdge) -> float:
    """Metres or IoU behind an edge; for depth ordering, the gap between the two bands."""
    a = edge.attributes
    if "value" in a or is_unknown(edge):                  # srm-v3 edges carry their deciding value
        return _f(a.get("value"))
    if edge.label == "in_front_of":
        return _f(a["d_p10_j"] - a["d_p90_i"])
    if edge.label == "behind":
        return _f(a["d_p10_i"] - a["d_p90_j"])
    key = _VALUE_KEY.get(edge.label)
    return _f(a.get(key)) if key else _NAN


def stamp_to_sec(stamp: Time) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def sec_to_stamp(t: float) -> Time:
    sec = int(math.floor(t))
    return Time(sec=sec, nanosec=int(round((t - sec) * 1e9)) % 1_000_000_000)


def image_to_bgr(msg) -> np.ndarray:
    """``bgr8`` / ``rgb8`` / ``bgra8`` / ``rgba8`` / ``mono8`` → ``(H, W, 3)`` BGR uint8."""
    channels = {"bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4, "mono8": 1}[msg.encoding]
    buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    img = buf[:, : msg.width * channels].reshape(msg.height, msg.width, channels)
    if msg.encoding == "rgb8":
        return img[:, :, ::-1].copy()
    if msg.encoding == "rgba8":
        return img[:, :, 2::-1].copy()
    if msg.encoding == "bgra8":
        return img[:, :, :3].copy()
    if msg.encoding == "mono8":
        return np.repeat(img, 3, axis=2)
    return img.copy()


def depth_image_to_array(msg) -> np.ndarray:
    """``16UC1`` (millimetres) or ``32FC1`` (metres) → raw 2D array, as published."""
    dtype = {"16UC1": np.uint16, "mono16": np.uint16, "32FC1": np.float32}[msg.encoding]
    dtype = np.dtype(dtype).newbyteorder(">" if msg.is_bigendian else "<")
    item = dtype.itemsize
    buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    return buf[:, : msg.width * item].copy().view(dtype).reshape(msg.height, msg.width)


def bgr_to_image(bgr: np.ndarray, header):
    from sensor_msgs.msg import Image
    msg = Image(header=header, height=bgr.shape[0], width=bgr.shape[1], encoding="bgr8",
                is_bigendian=0, step=bgr.shape[1] * 3)
    # an array.array('B') is taken as it is; bytes are checked element by element on Foxy (~0.2 s per image)
    msg.data = array.array("B", np.ascontiguousarray(bgr).tobytes())
    return msg


def _f(x) -> float:
    return float(x) if x is not None and math.isfinite(float(x)) else _NAN


def object_to_msg(obj: SceneObject) -> ObjectObservation:
    f = obj.features
    p = f.p_3d
    return ObjectObservation(
        track_id=obj.track_id or 0, name=obj.name or "", label=obj.label,
        label_alternatives=list(obj.label_alternatives), label_certainty=float(obj.label_certainty),
        confidence=float(obj.confidence), confirmed=bool(obj.confirmed),
        bbox=[float(v) for v in obj.bbox], bearing_deg=_f(obj.bearing_deg), depth_quality=f.q.value,
        depth_p10=_f(f.d_p10), depth_p50=_f(f.d_p50), depth_p90=_f(f.d_p90),
        depth_sigma=_f(f.sigma), valid_ratio=_f(f.rho),
        position=Point(x=_f(p[0]), y=_f(p[1]), z=_f(p[2])),
        contour=[float(v) for v in obj.contour],
        range_m=_f(obj.range_m), low_m=_f(obj.low_m), high_m=_f(obj.high_m),
        world=[float(v) for v in obj.world] if obj.world is not None else [],
        colour=[float(v) for v in obj.colour], width_m=_f(obj.extent_m[0]), height_m=_f(obj.extent_m[1]),
        extent_whole=bool(obj.extent_whole), colour_names=[float(v) for v in obj.colour_names],
        name_alternatives=list(obj.name_alternatives),
    )


def msg_to_object(o: ObjectObservation) -> SceneObject:
    features = DepthFeatures(
        d_p10=o.depth_p10, d_p50=o.depth_p50, d_p90=o.depth_p90, sigma=o.depth_sigma,
        rho=o.valid_ratio, p_3d=np.array([o.position.x, o.position.y, o.position.z]),
        q=QualityFlag(o.depth_quality))
    return SceneObject(o.label, o.confidence, tuple(o.bbox), features, o.track_id or None, o.name or None,
                       o.confirmed, o.bearing_deg, tuple(o.label_alternatives), o.label_certainty,
                       contour=tuple(round(float(v), 1) for v in o.contour), range_m=o.range_m, low_m=o.low_m,
                       high_m=o.high_m, world=tuple(float(v) for v in o.world) if len(o.world) == 3 else None,
                       colour=tuple(float(v) for v in o.colour), extent_m=(o.width_m, o.height_m),
                       extent_whole=o.extent_whole, colour_names=tuple(float(v) for v in o.colour_names),
                       name_alternatives=tuple(o.name_alternatives))


def frame_to_msg(frame: SceneFrame, header, engine: str = "") -> SceneGraph:
    """The scene graph message; a physical engine's edges that the reader rebuilds are left out
    (:mod:`cognitus_spatial.compact`)."""
    msg = SceneGraph(header=header, engine=engine)
    msg.objects = [object_to_msg(obj) for obj in frame.objects]
    edges = frame.relations
    if engine in PHYSICAL_ENGINES:
        edges = compact(edges, len(frame.objects), frame.support, frame.gravity)
    for edge in edges:
        msg.relations.append(SpatialRelation(subject=edge.src_idx, object=edge.dst_idx, relation=edge.label,
                                             value=relation_value(edge), unknown=is_unknown(edge)))
    for i, s in enumerate(frame.support):
        if s is not None:
            msg.support.append(SupportEdge(subject=i, holder=-1 if s["holder"] is None else s["holder"],
                                           holder_kind=s["holder_kind"], type=s["type"], measured=s["measured"],
                                           evidence=s["evidence"]))
    msg.context = [ContextTag(label=c["label"], category=c["category"], confidence=float(c["confidence"]),
                              coverage=float(c["coverage"])) for c in frame.context]
    msg.gravity = frame.gravity
    msg.camera_height_m = _f(frame.camera_height_m)
    msg.detect_ms = float(frame.timing_ms.get("detect", _NAN))
    msg.depth_ms = float(frame.timing_ms.get("depth", _NAN))
    msg.relations_ms = float(frame.timing_ms.get("relations", _NAN))
    msg.width, msg.height = int(frame.width), int(frame.height)
    if frame.intrinsics is not None:
        msg.intrinsics = [float(v) for v in frame.intrinsics]
    if frame.camera_pose is not None:
        msg.camera_pose = [float(v) for v in frame.camera_pose]
    if frame.depth_view is not None:
        msg.depth_view_rows, msg.depth_view_cols = (int(n) for n in frame.depth_view.shape)
        # an array.array is taken as it is (a list is checked element by element)
        msg.depth_view = array.array("H", np.ascontiguousarray(frame.depth_view, dtype=np.uint16).tobytes())
    return msg


def msg_to_frame(msg: SceneGraph) -> SceneFrame:
    objects = [msg_to_object(o) for o in msg.objects]
    relations = [RelationEdge(r.subject, r.object, r.relation,
                              {"state": "unknown"} if r.unknown else {"value": r.value}) for r in msg.relations]
    timing = {"detect": msg.detect_ms, "depth": msg.depth_ms, "relations": msg.relations_ms}
    support = [None] * len(objects)
    for e in msg.support:
        if e.subject < len(support):
            support[e.subject] = {"holder": None if e.holder < 0 else e.holder, "holder_kind": e.holder_kind,
                                  "type": e.type, "measured": e.measured, "evidence": e.evidence}
    context = [{"label": c.label, "category": c.category, "confidence": round(float(c.confidence), 3),
                "coverage": round(float(c.coverage), 3)} for c in msg.context]
    if msg.engine in PHYSICAL_ENGINES:
        relations = expand(relations, len(objects), support, msg.gravity)
    view = None
    if msg.depth_view_rows and msg.depth_view_cols and len(msg.depth_view) == msg.depth_view_rows * msg.depth_view_cols:
        view = np.asarray(msg.depth_view, dtype=np.uint16).reshape(msg.depth_view_rows, msg.depth_view_cols)
    return SceneFrame(stamp_to_sec(msg.header.stamp), int(msg.width), int(msg.height), objects, relations, timing,
                      msg.engine, support if msg.support else [], msg.gravity, context=context,
                      camera_height_m=msg.camera_height_m,
                      intrinsics=tuple(float(v) for v in msg.intrinsics) if len(msg.intrinsics) == 4 else None,
                      camera_pose=tuple(float(v) for v in msg.camera_pose) if len(msg.camera_pose) == 7 else None,
                      depth_view=view)
