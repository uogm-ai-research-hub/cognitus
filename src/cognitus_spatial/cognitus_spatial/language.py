"""Turn the scene memory into short factual statements a small LLM can use.

A small language model is reliable when it is handed a few precise facts and
asked to phrase them; it is unreliable when asked to infer geometry.  So all
geometry is resolved here, deterministically, and the model only sees text
such as::

    - cup#1: 1.4 m from me, slightly to my left, at table height (0.8 m above the floor); next to kettle#1, 0.2 m
      between them
    - cup#1 is on dining table#1

Every number is a measurement: the distance is srm-v3's horizontal range, the direction its bearing about the
gravity vertical, the height is above the measured floor, and a number between two objects is the relation engine's
own measured value (the gap between their surfaces, the difference of their ranges), never one recomputed from
centroids.  A distance that is stale (the object is in view but its depth went missing) or ambiguous (a thin
object, or a long one seen end on) is not given.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from .memory import ObjectRecord, SceneMemory
from .vocabulary import vocabulary

# Only measured facts are phrased.  ``on`` and ``attached_to`` come from srm-v3's measured support edges (an
# inferred support edge makes them UNKNOWN, and UNKNOWN is never voiced); the image-plane ``on_refined`` of
# srm-v1 / srm-v2 is not support and is not voiced as such.
RELATION_PHRASES = {
    "on": "is on",
    "seems_on": "seems to be on",          # a measured "on" whose holder hides the object's base (voice guard)
    "attached_to": "is attached to",
    "occludes": "is partly hiding",
    "in_front_of": "is in front of",
    "behind": "is behind",
    "near_three_d": "is within half a metre of",
    "near": "is within half a metre of",
    "left_of": "is to the left of",
    "right_of": "is to the right of",
    "above": "is above",
    "below": "is below",
    "occluded_by": "is partly hidden by",
}

# The same fact read from the other object's side.
INVERSE = {
    "left_of": "right_of", "right_of": "left_of", "above": "below", "below": "above",
    "in_front_of": "behind", "behind": "in_front_of", "occludes": "occluded_by", "occluded_by": "occludes",
    "near_three_d": "near_three_d", "coplanar": "coplanar", "near_refined": "near_refined",
    "overlap_refined": "overlap_refined", "near": "near", "overlap": "overlap",
}

# Order of preference when two objects satisfy several relations: the first
# listed is the one reported for that pair.
_PAIR_PRIORITY = ("on", "attached_to", "occludes", "in_front_of", "behind", "near_three_d", "near",
                  "left_of", "right_of", "above", "below")
_DEPTH_ORDER = {"in_front_of", "behind", "occludes"}
_SIDEWAYS = {"left_of", "right_of"}
_DIRECTIONAL = {"left_of", "right_of", "above", "below"}

def is_informative(a: ObjectRecord, label: str, b: ObjectRecord) -> bool:
    """Whether a stable relation is worth saying out loud.

    The relation itself is never altered; this only decides what the robot
    talks about.  Two objects of the same kind ("the chair is near the
    chair") are left out, and depth ordering needs the two objects to share
    image columns.
    """
    if label not in RELATION_PHRASES or vocabulary().same_kind(a.label, b.label):
        return False
    if label in _DEPTH_ORDER and not _horizontally_overlapping(a, b):
        return False
    return True


# The measured value an engine stores on an edge: ``value`` (srm-v3, and every edge that came through a ROS
# message), else the srm-v1 / srm-v2 attribute behind the relation.
_VALUE_KEY = {
    "near_refined": "d_3d", "near_three_d": "d_3d", "overlap_refined": "iou",
    "occludes": "iou", "occluded_by": "iou", "coplanar": "d_p50_delta", "on_refined": "d_delta",
}
NEAR_LABELS = ("near", "near_three_d", "near_refined")
STALE_S = 1.5           # a distance measured longer ago than this, of an object still in view, is not given


def measured_value(label: str, attributes: Optional[dict]) -> Optional[float]:
    """The value the relation engine measured for an edge (NaN and missing: None)."""
    if not attributes:
        return None
    value = attributes.get("value", attributes.get(_VALUE_KEY.get(label, ""), None))
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def bearing_phrase(angle: float) -> str:
    """Egocentric direction for a horizontal angle in degrees (+ = right)."""
    if abs(angle) < 8:
        return "straight ahead of me"
    side = "right" if angle > 0 else "left"
    return f"slightly to my {side}" if abs(angle) < 22 else f"on my {side}"


def floor_height_phrase(base: float, top: float, camera_height: float = float("nan")) -> Optional[str]:
    """Where an object is up and down, from its height above the measured floor ("at table height (0.8 m above the
    floor)"); None while the floor has not been measured.  "On the floor" needs a measured contact and is said only
    when asked where something is."""
    if not (math.isfinite(base) and math.isfinite(top)):
        return None
    middle = (base + top) / 2
    if top < 0.35:
        band = "low, near the floor"
    elif middle < 1.2:
        band = "at table height"
    else:
        band = "above me" if math.isfinite(camera_height) and base > camera_height else "high up"
    return f"{band} ({max(middle, 0.0):.1f} m above the floor)"


def describe_object(rec: ObjectRecord, now: Optional[float] = None, camera_height: float = float("nan")) -> str:
    """One object as a fact line: distance (srm-v3's horizontal range), direction (its bearing), height above the
    floor.  ``now`` (the memory's time) adds when an object out of view was last seen, and leaves out a distance
    that went stale while it stayed in view."""
    parts = []
    stale = now is not None and rec.visible and not now - rec.measured_at <= STALE_S
    if not rec.has_position:
        parts.append("distance not measurable (too close or too far)")
    elif not rec.distance_ok:
        parts.append("distance unclear (it spans a range of depths)")
    elif not stale:
        parts.append(f"{rec.distance:.1f} m from me")
    if math.isfinite(rec.bearing_deg):
        parts.append(bearing_phrase(rec.bearing_deg))
    height = floor_height_phrase(rec.low_m + camera_height, rec.high_m + camera_height, camera_height)
    if height and not stale:
        parts.append(height)
    text = f"{rec.name}: {', '.join(parts) or 'where it is was not measured'}"
    if rec.could_be:                 # what else the naming engine lets the robot say it could be (naming-v1)
        text += f"; could also be a {' or a '.join(rec.could_be)}"
    if now is not None and not rec.visible:
        text += f"; when I last saw it, {now - rec.last_seen:.0f} s ago"
    return text


def _horizontally_overlapping(a: ObjectRecord, b: ObjectRecord) -> bool:
    if not (a.bbox and b.bbox):
        return False
    return min(a.bbox[2], b.bbox[2]) - max(a.bbox[0], b.bbox[0]) > 0


def separation(a: ObjectRecord, b: ObjectRecord) -> float:
    """Metric distance between two 3D centroids (NaN if either lacks depth)."""
    if not (a.has_position and b.has_position):
        return float("nan")
    return float(np.linalg.norm(a.position - b.position))


def same_holder(a: ObjectRecord, b: ObjectRecord) -> bool:
    """Whether two objects rest on, or hang from, the same object (a measured support edge each; the floor is not
    counted as a holder)."""
    sa, sb = a.support, b.support
    return bool(sa and sb and sa.get("measured") and sb.get("measured") and sa.get("holder_kind") == "object"
                and sa.get("holder") is not None and sa.get("holder") == sb.get("holder"))


def voiced(memory: SceneMemory, a: ObjectRecord, label: str, b: ObjectRecord) -> Optional[str]:
    """How a stable relation may be said out loud, or None when it must not be.  Voice guards: the relation itself
    is unchanged (the screen shows it), only what the robot says is held back.

    * attached to: only with depth evidence (flush mounting), not from the image ring around the object alone;
    * on: not when the holder's top surface is above the camera, from where the contact cannot be seen; hedged
      ("seems to be on") when the holder hides part of the object;
    * left of / right of: not between stacked objects or objects on the same holder.
    """
    if label == "attached_to":
        s = a.support
        depth = bool(s and s.get("type") == "behind" and s.get("evidence") == "depth"
                     and s.get("holder") == b.track_id)
        return label if depth else None
    if label == "on":
        if math.isfinite(b.high_m) and b.high_m > 0.0:
            return None
        return "seems_on" if memory.holds(b, "occludes", a) else label
    if label in _SIDEWAYS and (memory.holds(a, "on", b) or memory.holds(b, "on", a) or same_holder(a, b)):
        return None
    return label


def voiced_in_frame(frame, label: str, a: int, b: int) -> Optional[str]:
    """:func:`voiced` for objects ``a`` and ``b`` of one measured frame (a search's stored view): the same voice
    guards, from that frame's heights, support records and edges."""
    def holds(x: int, rel: str, y: int) -> bool:
        return any(e.src_idx == x and e.dst_idx == y and e.label == rel and e.attributes.get("state") != "unknown"
                   for e in frame.relations)

    def support(i: int) -> Optional[dict]:
        return frame.support[i] if i < len(frame.support) else None
    if label == "attached_to":
        s = support(a)
        return label if s and s.get("type") == "behind" and s.get("evidence") == "depth" and s.get("holder") == b \
            else None
    if label == "on":
        high = frame.objects[b].high_m
        if math.isfinite(high) and high > 0.0:
            return None
        return "seems_on" if holds(b, "occludes", a) else label
    if label in _SIDEWAYS:
        sa, sb = support(a), support(b)
        same = bool(sa and sb and sa.get("measured") and sb.get("measured") and sa.get("holder_kind") == "object"
                    and sa.get("holder") is not None and sa.get("holder") == sb.get("holder"))
        if same or holds(a, "on", b) or holds(b, "on", a):
            return None
    return label


def spoken_relations(memory: SceneMemory,
                     visible_only: bool = True) -> List[Tuple[ObjectRecord, str, ObjectRecord, dict]]:
    """The stable relations between named objects (the robot says nothing about an object it has not named)."""
    return [r for r in memory.stable_relations(visible_only) if r[0].name and r[2].name]


def select_relations(memory: SceneMemory, limit: int = 8, directional_within_m: float = 1.5,
                     voice: bool = False) -> List[Tuple[ObjectRecord, str, ObjectRecord, dict]]:
    """Pick at most one relation per object pair, the most informative one.

    Uninformative relations are dropped (see :func:`is_informative`): "the
    lamp is behind the cup" is true for objects at opposite ends of the room
    and tells a listener nothing.  The four directional relations hold for
    almost every pair, so they are kept only for objects closer to each other
    than ``directional_within_m``.  Depth relations come first, then pairs
    closer to the camera.  With ``voice`` (what the robot may say) the voice
    guards apply (:func:`voiced`): a relation held back gives way to the next
    one of the pair.
    """
    best = {}
    for a, label, b, attrs in spoken_relations(memory):
        if label not in _PAIR_PRIORITY or not is_informative(a, label, b):
            continue
        if voice:
            label = voiced(memory, a, label, b)
            if label is None:
                continue
        if label in _DIRECTIONAL and not separation(a, b) < directional_within_m:
            continue
        key = tuple(sorted((a.track_id, b.track_id)))
        rank = _PAIR_PRIORITY.index("on" if label == "seems_on" else label)
        if key not in best or rank < best[key][0]:
            best[key] = (rank, (a, label, b, attrs))

    def order(item):
        a, label, b, _ = item[1]
        da = a.distance if math.isfinite(a.distance) else 99.0
        db = b.distance if math.isfinite(b.distance) else 99.0
        return (label in _DIRECTIONAL, da + db)

    return [v[1] for v in sorted(best.values(), key=order)[:limit]]


def relation_from(subject: ObjectRecord, a: ObjectRecord, label: str, b: ObjectRecord,
                  attributes: Optional[dict] = None) -> Optional[str]:
    """A stable relation phrased with ``subject`` first ("the trash can is right of the table")."""
    if a is subject:
        return relation_sentence(a, label, b, attributes)
    inverse = INVERSE.get(label)
    if inverse is None or inverse not in RELATION_PHRASES:
        return None              # "on" has no spoken inverse worth adding ("carries")
    return relation_sentence(b, inverse, a, attributes)


def relation_sentence(a: ObjectRecord, label: str, b: ObjectRecord, attributes: Optional[dict] = None) -> str:
    """A stable relation as a fact line, with the engine's measured value where it is a distance: the gap between
    the surfaces of near objects, the difference of the ranges of objects one behind the other."""
    text = f"{a.name} {RELATION_PHRASES[label]} {b.name}"
    value = measured_value(label, attributes)
    if value is None:
        return text
    if label in ("in_front_of", "behind") and abs(value) >= 0.1:
        text += f", {abs(value):.1f} m {'closer to me' if label == 'in_front_of' else 'further back'}"
    elif label in NEAR_LABELS:
        text += f" ({value:.1f} m between them)"
    return text


def measured_neighbours(rec: ObjectRecord, memory: SceneMemory) -> List[Tuple[ObjectRecord, float]]:
    """The objects in view a stable near relation joins to ``rec``, with the engine's measured gap, nearest first."""
    gaps = {}
    for a, label, b, attrs in spoken_relations(memory):
        if label not in NEAR_LABELS or rec not in (a, b):
            continue
        other, value = (b if a is rec else a), measured_value(label, attrs)
        if value is not None and not vocabulary().same_kind(other.label, rec.label) and value < gaps.get(other.name, (None, math.inf))[1]:
            gaps[other.name] = (other, value)
    return sorted(gaps.values(), key=lambda p: p[1])


def place_sentence(memory: SceneMemory) -> Optional[str]:
    """Where the robot appears to be, as a hedged statement (a classification from the objects seen, not a
    measurement)."""
    place = memory.place
    if not place.current:
        return None
    sure = "fairly sure" if place.certainty >= 0.7 else ("not sure" if place.certainty >= 0.4 else "unsure")
    text = f"this looks like a {place.current} ({sure}, judged from the objects I have seen)"
    if place.alternatives:
        text += f"; it could also be a {' or a '.join(place.alternatives)}"
    return text


def scene_facts(memory: SceneMemory, max_objects: int = 8, recent_window_s: float = 60.0,
                max_recent: int = 5, with_relations: bool = True) -> str:
    """The fact block given to the language model, nearest object first.

    Narration uses a short block (fewer objects, no relation list) because
    on a CPU the prompt length dominates the model's latency.
    """
    visible = memory.visible()
    lines = []
    where = place_sentence(memory)
    if where:
        lines.append(f"WHERE I AM: {where}")
    if max_objects > 0:                      # 0: the objects are given elsewhere (an answer decided in code)
        lines.append("IN VIEW NOW, nearest first (distance from my camera):")
        if not visible:
            lines.append("- nothing I recognise")
    for rec in visible[:max_objects]:
        line = f"- {describe_object(rec, memory.stamp, memory.camera_height)}"
        near = measured_neighbours(rec, memory)
        if near:
            line += f"; next to {near[0][0].name}, {near[0][1]:.1f} m between them"
        lines.append(line)
    relations = select_relations(memory, voice=True) if with_relations else []
    if relations:
        lines.append("SPATIAL RELATIONS (measured):")
        lines.extend(f"- {relation_sentence(a, label, b, attrs)}" for a, label, b, attrs in relations)
    recent = memory.recently_seen(recent_window_s)[:max_recent]
    if recent:
        lines.append("SEEN EARLIER, NOW OUT OF VIEW:")
        lines.extend(f"- {describe_object(r, memory.stamp, memory.camera_height)}" for r in recent)
    return "\n".join(lines)



# relations measured in depth: their measured gap is shown, and a pair has one of them at most
DEPTH_RELATIONS = frozenset({"on", "attached_to", "occludes", "in_front_of", "behind", "near_three_d", "near"})
STABLE_SHOWN = 6


def view_facts(memory: SceneMemory) -> Tuple:
    """What the memory holds, without its measured values: the objects in view, the stable relations among them
    and the place.  A robot standing still keeps the same facts."""
    names = tuple(sorted(r.name for r in memory.visible()))
    relations = tuple(sorted((a.name, label, b.name) for a, label, b, _ in spoken_relations(memory)))
    return names, relations, memory.place.current or None


def memory_view(memory: SceneMemory, limit: int = STABLE_SHOWN) -> dict:
    """The scene memory as the screen and the live record show it: the objects in view with their distance,
    every stable relation among them, the ``limit`` most informative ones with their measured gap (``stable``), the
    depth relation of each pair (``pairs``) and the place estimate."""
    def gap(label: str, attrs: dict) -> Optional[float]:
        value = measured_value(label, attrs) if label in DEPTH_RELATIONS - {"occludes"} else None
        return None if value is None else round(abs(value), 3)

    pairs = {}
    for a, label, b, _ in spoken_relations(memory):
        if label in DEPTH_RELATIONS:
            pairs.setdefault("|".join(sorted((a.name, b.name))), label)
    place = memory.place
    return {
        "objects": [{"name": r.name, "label": r.label,
                     "distance_m": round(float(r.distance), 2) if math.isfinite(r.distance) else None}
                    for r in sorted(memory.visible(), key=lambda r: r.name)],
        "relations": [list(rel) for rel in view_facts(memory)[1]],
        "stable": [{"a": a.label, "a_name": a.name, "label": label, "b": b.label, "b_name": b.name,
                    "value_m": gap(label, attrs), "depth": label in DEPTH_RELATIONS}
                   for a, label, b, attrs in select_relations(memory, limit=limit)],
        "pairs": pairs,
        "place": None if not place.current else {
            "label": place.current, "certainty": round(place.certainty, 3), "alternatives": list(place.alternatives)},
    }
