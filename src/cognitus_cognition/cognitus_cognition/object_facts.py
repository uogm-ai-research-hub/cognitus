"""What the robot says from the object map of the place it is in (:mod:`cognitus_spatial.object_map`): a record as a
fact line for an answer ("the cup, from my map of this place: last seen yesterday at 3:20 pm, on the dining table,
3.2 m from me behind me on my left"), and a change it noticed as a sentence said as it is ("The cup that was on the
dining table isn't there any more.") and as the episode remembered.

A record is said by the word of its name (``MapObject.name``: the calibrated name of the track it was first seen
named as, :mod:`cognitus_spatial.track_naming`); the map's records without one are not spoken about.  Only what the
map measured is said: where an object was is given relative to what held it and to where the robot is
now; when, by the wall clock only when it was trustworthy both then (kept with the record) and now
(:func:`clock.when`); an object found gone is said to be gone from where it was, with when it was last seen and when
its place was seen without it.  No sentence holds the
word "stop" (speech recognition hears the robot's own voice while its wheels are on).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

from cognitus_spatial.language import bearing_phrase

from .clock import when

Pose = Tuple[float, float, float]


def target_name(obj) -> str:
    """The name a record goes by in plans and in the robot's state: its word and its map id ("cup#m3")."""
    return f"{obj.name}#m{obj.id}"


def holder_phrase(obj, objects) -> Optional[str]:
    """What held the record, as last measured: "on the dining table", "on the floor"; None when nothing was, or
    when what held it has no name."""
    holder = objects.holds(obj)
    if holder is not None:
        return f"on the {holder.name}" if holder.name else None
    if obj.holder_kind == "floor":
        return "on the floor"
    return None


def direction_from(pose: Optional[Pose], position) -> Optional[str]:
    """Where a point of the map is from the robot at ``pose``: "3.2 m from me, on my left", "behind me on my right";
    None without a pose."""
    if pose is None:
        return None
    dx, dy = float(position[0]) - pose[0], float(position[1]) - pose[1]
    distance = math.hypot(dx, dy)
    if distance < 0.3:
        return "right here"
    angle = math.degrees(math.atan2(dy, dx) - pose[2])
    angle = (angle + 180.0) % 360.0 - 180.0                         # + left of the heading
    if abs(angle) <= 90.0:
        where = bearing_phrase(-angle)                              # bearing_phrase takes + right
    else:
        where = f"behind me on my {'left' if angle > 0 else 'right'}" if abs(angle) < 165.0 else "behind me"
    return f"{distance:.1f} m from me, {where}"


def map_line(obj, objects, now: float, clock_ok: bool, pose: Optional[Pose], called: Optional[str] = None) -> str:
    """One record as a fact line for an answer; ``now`` the wall clock (``clock_ok``: trustworthy now), ``called``
    the person's word for it."""
    name = called or obj.name
    seen = when(obj.last_seen, obj.seen_clock_ok, now, clock_ok)
    held = holder_phrase(obj, objects)
    if obj.gone:
        was = f"it was {held}" if held else "it was here"
        looked = when(obj.gone_at, obj.gone_clock_ok, now, clock_ok)
        return (f"- the {name}, from my map of this place: {was} when I last saw it, {seen}; when I looked there "
                f"{looked}, it was not there any more")
    parts = [f"last seen {seen}"]
    if held:
        parts.append(held)
    where = direction_from(pose, obj.position)
    if where:
        parts.append(where)
    return f"- the {name}, from my map of this place: " + ", ".join(parts)


def change_sentences(kind: str, obj, objects) -> Tuple[Optional[str], str]:
    """A change the map noticed: (what the robot says, or None when it is not said; the episode's text)."""
    name = obj.name
    held = holder_phrase(obj, objects) if objects.holds(obj) is not None else None   # held by an object: "on the table"
    if kind == "gone":
        said = f"The {name} that was {held} isn't there any more." if held else \
            f"The {name} I saw here before isn't there any more."
        return said, f"the {name} was no longer {held}" if held else f"the {name} was no longer where it had been"
    if kind == "moved":
        said = f"The {name} has been moved; it's {held} now." if held else \
            f"The {name} has been moved since I last saw it."
        return said, f"the {name} had been moved; it was now {held}" if held else f"the {name} had been moved"
    if kind == "replaced":
        said = f"That's a different {name} from the one that was here before."
        return said, f"a different {name} was where the other one had been"
    if kind == "back":
        return None, f"the {name} was back{' ' + held if held else ''}"
    return None, f"the {name} was first seen here"


def choose(records, pose: Optional[Pose]):
    """Records to talk about, nearest the robot first when it knows where it is, else the most recently seen."""
    if pose is not None:
        return sorted(records, key=lambda o: (o.gone, math.hypot(o.position[0] - pose[0], o.position[1] - pose[1])))
    return sorted(records, key=lambda o: (o.gone, -o.last_seen))
