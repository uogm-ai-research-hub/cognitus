"""The robot's places: RTAB-Map's maps as the places the robot knows, which one it is in, and whether it was carried.

RTAB-Map keeps every map in one database (``mapping.py``).  Each start of the motion stack begins a new map (a map
id); maps joined by a recognised loop closure share one optimised graph.  A **place** is a set of map ids:

* the graph the robot is in holds a node of a place's map: the robot is in that place (the current map joins it);
* it holds nodes of two places: they were one place all along; the older keeps its id, the other's id becomes an
  alias of it, so whatever was filed under it (memories, the watched objects) follows;
* the current map has joined no place ``recognise_s`` after its first node: the place is new.  A robot that cannot
  recognise places (no camera: RTAB-Map recognises by sight) knows every start as a new place.

A node's map is known from the node ids RTAB-Map gives each map: they only grow, and a map's nodes are allocated
together, so each map is a range of node ids (:class:`PlaceRegistry`, kept in ``places.json``).

:class:`LiftDetector` tells from the IMU that the robot was lifted and carried, and when it is set down: the place
manager then holds the wheels, and lets RTAB-Map start a new map where the robot was set down, which joins the place
it knows as soon as it is recognised.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

RECOGNISING, KNOWN, NEW, MOVED = "recognising", "known", "new", "moved"


@dataclass
class PlaceRecord:
    id: str
    maps: List[int]
    created: float
    last_seen: float
    name: str = ""
    explored: bool = False
    aliases: List[str] = field(default_factory=list)


class PlaceRegistry:
    """The places and the node ranges of RTAB-Map's maps, in one JSON file written atomically."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path is not None else None
        self.places: Dict[str, PlaceRecord] = {}
        self.ranges: Dict[int, Tuple[int, int]] = {}       # map id -> first and last node id seen
        self.next_number = 1
        self.forgotten = 0                                 # the brain's count of "forget everything" last applied
        self.dirty = False                                 # changed since saved (the node saves it now and then)
        if self.path is not None and self.path.is_file():
            self._read()

    # ------------------------------------------------------------ file
    def _read(self) -> None:
        data = json.loads(self.path.read_text())
        self.places = {p["id"]: PlaceRecord(**p) for p in data.get("places", [])}
        self.ranges = {int(k): (int(v[0]), int(v[1])) for k, v in data.get("ranges", {}).items()}
        self.next_number = int(data.get("next_number", len(self.places) + 1))
        self.forgotten = int(data.get("forgotten", 0))

    def save(self) -> None:
        if self.path is None:
            return
        data = {"places": [asdict(p) for p in self.places.values()],
                "ranges": {str(k): list(v) for k, v in sorted(self.ranges.items())},
                "next_number": self.next_number, "forgotten": self.forgotten}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(data, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(self.path)
        self.dirty = False

    # ------------------------------------------------------------ maps
    def note_node(self, node_id: int, map_id: int) -> None:
        first, last = self.ranges.get(map_id, (node_id, node_id))
        extent = (min(first, node_id), max(last, node_id))
        if self.ranges.get(map_id) != extent:
            self.ranges[map_id], self.dirty = extent, True

    def map_of(self, node_id: int) -> Optional[int]:
        for map_id, (first, last) in self.ranges.items():
            if first <= node_id <= last:
                return map_id
        return None

    def places_of(self, maps: Iterable[int]) -> List[PlaceRecord]:
        maps = set(maps)
        return sorted((p for p in self.places.values() if maps & set(p.maps)), key=lambda p: p.created)

    # ------------------------------------------------------------ places
    def create(self, map_id: int, now: float) -> PlaceRecord:
        place = PlaceRecord(f"place-{self.next_number}", [map_id], now, now)
        self.next_number += 1
        self.places[place.id] = place
        self.dirty = True
        return place

    def merge(self, places: Sequence[PlaceRecord], maps: Iterable[int], now: float) -> PlaceRecord:
        """``places`` (oldest first) found to be one: the oldest keeps its id, the others become its aliases."""
        keep = places[0]
        for other in places[1:]:
            keep.maps = sorted(set(keep.maps) | set(other.maps))
            keep.explored = keep.explored or other.explored
            keep.name = keep.name or other.name
            keep.aliases = sorted(set(keep.aliases) | {other.id} | set(other.aliases))
            del self.places[other.id]
        merged = sorted(set(keep.maps) | set(maps))
        self.dirty = self.dirty or len(places) > 1 or merged != keep.maps
        keep.maps, keep.last_seen = merged, now
        return keep

    def rename(self, place_id: str, name: str) -> bool:
        place = self.places.get(place_id)
        if place is None:
            return False
        place.name = " ".join(name.split())
        self.dirty = True
        return True

    def mark_explored(self, place_id: str) -> None:
        if place_id in self.places and not self.places[place_id].explored:
            self.places[place_id].explored, self.dirty = True, True

    def forget_explored(self, forgotten: int) -> bool:
        """The brain forgot everything (its count ``forgotten`` differs from the one applied last; a count that went
        back, a damaged memory file started again, counts too): no place stays explored, so the next Activate
        explores again what the object maps no longer hold.  True when that changed the registry."""
        if forgotten == self.forgotten:
            return False
        self.forgotten, self.dirty = forgotten, True
        for place in self.places.values():
            place.explored = False
        return True

    def forget_all(self) -> None:
        """Every place forgotten; the numbering goes on, so no new place takes the id of a forgotten one."""
        self.places.clear()
        self.ranges.clear()
        self.dirty = True


@dataclass(frozen=True)
class PlaceState:
    state: str                      # RECOGNISING | KNOWN | NEW | MOVED
    place: Optional[PlaceRecord]
    aliases: Tuple[str, ...] = ()   # the place's aliases at that moment (the record itself changes in place)

    @property
    def id(self) -> str:
        return self.place.id if self.place is not None and self.state in (KNOWN, NEW) else ""


class PlaceTracker:
    """Which place the robot is in, from RTAB-Map's graph (:meth:`on_graph`), the clock (:meth:`tick`) and being
    carried (:meth:`lifted`, :meth:`set_down`)."""

    def __init__(self, registry: PlaceRegistry, recognise_s: float = 10.0, can_recognise: bool = True):
        self.registry = registry
        self.recognise_s = recognise_s
        self.can_recognise = can_recognise
        self.state = RECOGNISING
        self.place: Optional[PlaceRecord] = None
        self.map_id: Optional[int] = None           # the map being made now
        self.map_started = math.nan                 # when its first node was seen
        self._before_lift: Optional[int] = None     # the map made before the robot was carried

    def current(self) -> PlaceState:
        return PlaceState(self.state, self.place, tuple(self.place.aliases) if self.place is not None else ())

    def on_graph(self, current_map: int, node_ids: Iterable[int], new_nodes: Iterable[Tuple[int, int]],
                 now: float) -> bool:
        """RTAB-Map's graph: ``current_map`` (the map of its newest node), the ids of the graph's nodes, and the
        new nodes as ``(node id, map id)``; True when the state changed."""
        for node_id, map_id in new_nodes:
            self.registry.note_node(node_id, map_id)
        if self.state == MOVED or (self._before_lift is not None and current_map <= self._before_lift):
            return False                            # carried, or the map from before has not ended yet
        self._before_lift = None
        before = self.current()
        if current_map != self.map_id:              # a new map: the motion stack started, or after being carried
            self.map_id, self.map_started = current_map, now
            self.state, self.place = RECOGNISING, None
        maps = {current_map} | {m for m in (self.registry.map_of(n) for n in node_ids) if m is not None}
        hits = self.registry.places_of(maps)
        if hits:
            self.place = self.registry.merge(hits, maps, now)
            self.state = KNOWN if (len(hits) > 1 or self.state != NEW or self._joined_older(maps)) else NEW
        else:
            self._maybe_new(now)
        return self._changed(before)

    def _joined_older(self, maps: set) -> bool:
        """Whether the graph holds a map made before the current one (the place was recognised)."""
        return any(m < self.map_id for m in maps)

    def tick(self, now: float) -> bool:
        before = self.current()
        if self.state == RECOGNISING and self.map_id is not None:
            self._maybe_new(now)
        if self.place is not None and self.state in (KNOWN, NEW):
            self.place.last_seen = now
        return self._changed(before)

    def _maybe_new(self, now: float) -> None:
        if self.state == RECOGNISING and (not self.can_recognise or now - self.map_started >= self.recognise_s):
            self.place, self.state = self.registry.create(self.map_id, now), NEW

    def lifted(self) -> bool:
        before = self.current()
        if self.state != MOVED:
            self._before_lift = self.map_id
            self.state, self.place = MOVED, None
        return self._changed(before)

    def set_down(self, new_map: bool = True) -> bool:
        """Set down after being carried: the next map RTAB-Map starts is where the robot is now (``new_map``: one
        was asked for; else the current map goes on, to be recognised again)."""
        before = self.current()
        if self.state == MOVED:
            self.state, self.map_id = RECOGNISING, None
            if not new_map:
                self._before_lift = None
        return self._changed(before)

    def forget_all(self) -> None:
        self.registry.forget_all()
        self.state, self.place, self.map_id, self._before_lift = RECOGNISING, None, None, None

    def _changed(self, before: PlaceState) -> bool:
        """Whether the place said changed: its state, its id, or the places found to be it (a known place can take
        in another one while the robot stays in it: the brain must hear it to merge their memories)."""
        now = self.current()
        if (now.state, now.id, now.aliases) != (before.state, before.id, before.aliases):
            self.registry.save()
            return True
        return False


@dataclass
class LiftDetector:
    """Lifted or set down, from the IMU's specific force in the base frame (m/s^2, gravity included: about (0, 0,
    9.8) standing on the floor) and its turn rate (rad/s).  Lifted: the force leaves gravity's size or the base
    tilts, for ``hold_s``; set down: level, at gravity's size and still for ``settle_s``.  Brief bumps of driving
    over a threshold last less than ``hold_s``."""

    gravity: float = 9.81
    lift_force: float = 2.0          # m/s^2 away from gravity's size
    lift_tilt_deg: float = 20.0
    hold_s: float = 0.3
    settle_force: float = 0.6
    settle_tilt_deg: float = 8.0
    settle_rate: float = 0.15        # rad/s
    settle_s: float = 2.0
    smooth_s: float = 0.1            # the force is smoothed over this (vibration)

    def __post_init__(self):
        self.lifted = False
        self._force: Optional[Tuple[float, float, float]] = None
        self._last = math.nan
        self._since = math.nan       # when the current candidate condition began

    def feed(self, t: float, force: Sequence[float], rate: float) -> Optional[str]:
        """One IMU sample at ``t``; ``"lifted"`` or ``"set_down"`` when that happened, else None."""
        dt = 0.0 if math.isnan(self._last) else max(0.0, t - self._last)
        self._last = t
        k = 1.0 if self._force is None else min(1.0, dt / self.smooth_s)
        prev = self._force or tuple(force)
        self._force = tuple(p + k * (f - p) for p, f in zip(prev, force))
        size = math.sqrt(sum(f * f for f in self._force))
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, self._force[2] / size)))) if size > 1e-6 else 180.0
        if not self.lifted:
            candidate = abs(size - self.gravity) > self.lift_force or tilt > self.lift_tilt_deg
            needed, event = self.hold_s, "lifted"
        else:
            candidate = (abs(size - self.gravity) < self.settle_force and tilt < self.settle_tilt_deg
                         and abs(rate) < self.settle_rate)
            needed, event = self.settle_s, "set_down"
        if not candidate:
            self._since = math.nan
            return None
        if math.isnan(self._since):
            self._since = t
        if t - self._since >= needed:
            self.lifted, self._since = not self.lifted, math.nan
            return event
        return None

