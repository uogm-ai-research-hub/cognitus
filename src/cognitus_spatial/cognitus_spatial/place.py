"""Where the robot is: a room estimate from the kinds of object it has seen, judged slowly.

A kitchen is told by its fridge, stove and sink more than by any one picture.  ``data/place_objects.tsv`` lists, for
every frame of NYU Depth V2's labelled set, the room (NYU's scene type) and the kinds of object the robot's own
detector reports there (``tools/vocabulary/build_places.py``).  From it, :class:`RoomModel` gives each room the
probability of the kinds now remembered (in view, or seen in the last ``window_s``), as a naive-Bayes posterior over
the kinds seen.  How often a kind appears in a room is an m-estimate: the room's own count, pulled towards the kind's
frequency over all rooms with the weight of ``m`` frames, so a room with few frames gains nothing from kinds it has
no record of (with a plain add-k count, a room of 10 frames would win on every kind it never saw).  The kinds of one
room are not independent, so their summed evidence is scaled by ``temper / sqrt(kinds)``: the order of the rooms is
unchanged, and the probabilities are calibrated on NYU.  Rooms with fewer
than ``min_room_frames`` frames are not named.

:class:`PlaceEstimate` turns that into a slow judgement:

* it needs ``min_kinds`` kinds the model knows before it names anything;
* the decision is taken at most every ``decide_every_s``, so it is not a per-frame flicker;
* a room is named once its probability reaches ``min_probability``, and the named room changes only when another
  one's probability exceeds it by ``switch_ratio`` (hysteresis, as for object labels);
* other rooms with at least ``alternative_share`` probability are kept as what it could also be.

The detector's own place tags ("kitchen", "biology laboratory") stay in the frame's context tags and the logs, but
do not decide: on the demo scenes they named the wrong room almost every time (2026-10-08).

The result is a classification, not a measurement: language states it as "looks like", with how sure it is and what
else it could be.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

DATA = Path(__file__).with_name("data") / "place_objects.tsv"


@dataclass(frozen=True)
class PlaceConfig:
    window_s: float = 60.0          # kinds seen this recently count, with those in view
    min_kinds: int = 3              # kinds the model knows before a room is named
    min_probability: float = 0.5    # probability a room needs to be named: likelier than not
    switch_ratio: float = 1.5       # another room must be this much likelier to take over
    alternative_share: float = 0.15  # probability another room needs to be mentioned
    decide_every_s: float = 5.0     # the named room is decided at most this often
    m: float = 3.0                  # frames' weight of a kind's overall frequency in its frequency per room
    temper: float = 1.0             # the kinds' summed log ratios are scaled by temper / sqrt(kinds seen)
    min_room_frames: int = 10       # rooms with fewer frames in the data are not named
    uniform_prior: bool = True      # every room alike before the objects (the data's room mix is NYU's, not a home's)


def spoken_room(scene_type: str) -> str:
    """NYU's scene type as said: "living_room" -> "living room" (and its "excercise" -> "exercise")."""
    return scene_type.replace("_", " ").replace("excercise", "exercise")


class RoomModel:
    """Counts of the kinds of object seen per room."""

    def __init__(self, frames: Sequence[tuple], config: PlaceConfig = PlaceConfig()):
        self.frames = list(frames)                      # (scene, room, frozenset of kinds)
        self.config = config

    @classmethod
    def read(cls, path: Path = DATA, config: PlaceConfig = PlaceConfig()) -> "RoomModel":
        frames = []
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip() and not line.startswith("#"):
                    scene, room, kinds = (line.split("\t") + ["", "", ""])[:3]
                    frames.append((scene, room, frozenset(k for k in kinds.split("|") if k)))
        return cls(frames, config)

    def counts(self, exclude_scene: str = ""):
        """``(frames per room, frames per room and kind, kinds seen anywhere)``, without the frames of
        ``exclude_scene`` and of every scene of the same NYU recording (``kitchen_0010`` leaves out ``kitchen_0010*``)."""
        per_room: Dict[str, int] = {}
        per_kind: Dict[str, Dict[str, int]] = {}
        known = set()
        for scene, room, kinds in self.frames:
            if exclude_scene and scene.startswith(exclude_scene.rstrip("abcdefghijklmnopqrstuvwxyz")):
                continue
            per_room[room] = per_room.get(room, 0) + 1
            row = per_kind.setdefault(room, {})
            for k in kinds:
                row[k] = row.get(k, 0) + 1
            known |= kinds
        rooms = {r: n for r, n in per_room.items() if n >= self.config.min_room_frames}
        return rooms, per_kind, known

    def posterior(self, kinds: Iterable[str], exclude_scene: str = "") -> Dict[str, float]:
        """Probability of each room given the kinds of object seen ({} when no kind is known)."""
        rooms, per_kind, known = self._cached(exclude_scene)
        seen = self._in_data(kinds, known)
        if not seen or not rooms:
            return {}
        m = self.config.m
        overall = self._overall(exclude_scene)
        # the kinds of one room are not independent evidence: their sum would make any guess near-certain; scaled by
        # the square root of their number, the probabilities are about as sure as the guesses prove right on NYU
        scale = self.config.temper / math.sqrt(len(seen))
        scores = {}
        for room, n in rooms.items():
            prior = 1.0 / len(rooms) if self.config.uniform_prior else n / sum(rooms.values())
            row = per_kind.get(room, {})
            # each kind: how much likelier in this room than anywhere (the m-estimate over the overall frequency)
            evidence = sum(math.log(((row.get(k, 0) + m * overall[k]) / (n + m)) / overall[k]) for k in seen)
            scores[room] = math.log(prior) + scale * evidence
        top = max(scores.values())
        weights = {r: math.exp(s - top) for r, s in scores.items()}
        z = sum(weights.values())
        return {spoken_room(r): w / z for r, w in sorted(weights.items(), key=lambda kv: -kv[1])}

    def _frames(self, exclude_scene: str) -> Dict[str, int]:
        """Frames per room, every room (also those too small to be named)."""
        cache = self.__dict__.setdefault("_frames_cache", {})
        if exclude_scene not in cache:
            frames: Dict[str, int] = {}
            for scene, room, _ in self.frames:
                if not (exclude_scene and scene.startswith(exclude_scene.rstrip("abcdefghijklmnopqrstuvwxyz"))):
                    frames[room] = frames.get(room, 0) + 1
            cache[exclude_scene] = frames
        return cache[exclude_scene]

    def _overall(self, exclude_scene: str) -> Dict[str, float]:
        """Share of all frames in which each kind is seen (add-one), over every room."""
        cache = self.__dict__.setdefault("_overall_cache", {})
        if exclude_scene not in cache:
            _, per_kind, known = self._cached(exclude_scene)
            total = sum(self._frames(exclude_scene).values())
            seen = {k: sum(row.get(k, 0) for row in per_kind.values()) for k in known}
            cache[exclude_scene] = {k: (c + 1.0) / (total + 2.0) for k, c in seen.items()}
        return cache[exclude_scene]

    def known(self, kinds: Iterable[str]) -> List[str]:
        return self._in_data(kinds, self._cached("")[2])

    @staticmethod
    def _in_data(kinds: Iterable[str], known: set) -> List[str]:
        """The kinds as the data names them: another detector's name is looked up in the object vocabulary ("a
        refrigerator" is the data's "fridge"); a kind the data has no name for is left out."""
        from .vocabulary import KIND, SAME, vocabulary

        out = set()
        for k in set(kinds):
            if k in known:
                out.add(k)
                continue
            hits = vocabulary().match(k, sorted(known)) or []
            out.update(label for label, how in hits if how in (SAME, KIND))
        return sorted(out)

    def _cached(self, exclude_scene: str):
        cache = self.__dict__.setdefault("_cache", {})
        if exclude_scene not in cache:
            cache[exclude_scene] = self.counts(exclude_scene)
        return cache[exclude_scene]


_LOCK = threading.Lock()
_SHARED: Optional[RoomModel] = None


def room_model() -> RoomModel:
    """The room statistics, read once per process."""
    global _SHARED
    with _LOCK:
        if _SHARED is None:
            _SHARED = RoomModel.read()
        return _SHARED


class PlaceEstimate:
    def __init__(self, config: Optional[PlaceConfig] = None, model: Optional[RoomModel] = None):
        self.config = config or PlaceConfig()
        self.model = model
        self.probabilities: Dict[str, float] = {}
        self.current: Optional[str] = None
        self._decided: Optional[float] = None

    def update(self, stamp: float, kinds: Iterable[str]) -> bool:
        """The kinds of object remembered now; returns True when the named room changed."""
        cfg = self.config
        if self._decided is not None and stamp - self._decided < cfg.decide_every_s:
            return False
        model = self.model or room_model()
        kinds = list(kinds)
        if len(model.known(kinds)) < cfg.min_kinds:
            return False
        self._decided = stamp
        self.probabilities = model.posterior(kinds)
        if not self.probabilities:
            return False
        best = next(iter(self.probabilities))
        p = self.probabilities
        if self.current is not None and best != self.current and p[best] < cfg.switch_ratio * p.get(self.current, 0.0):
            return False
        chosen = best if p[best] >= cfg.min_probability else self.current
        changed = chosen != self.current
        self.current = chosen
        return changed

    @property
    def certainty(self) -> float:
        """The probability of the named room (0 without one)."""
        return self.probabilities.get(self.current, 0.0) if self.current else 0.0

    @property
    def alternatives(self) -> List[str]:
        """Other rooms with a sizeable probability, likeliest first (at most two)."""
        return [r for r, p in self.probabilities.items()
                if r != self.current and p >= self.config.alternative_share][:2]
