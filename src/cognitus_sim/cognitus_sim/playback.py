"""The dataset player's state machine: which scene, where in it, and which frame is due (pure, clock passed in).

States: ``stopped`` (at the start of the scene, nothing playing), ``playing``, ``paused``.  Every start from
``stopped`` (a load, Play after Stop or after the end, a loop) begins a new *run*: a new world for the stack, which
the player announces with a scene reset.  A scene that ends without loop goes back to ``stopped``.

With ``min_period`` (one period of perception's rate) a frame due sooner than that after the last frame sent is
skipped, so only frames perception will process are decoded and sent: the same frames its own rate gate keeps.
Every frame of the timeline is still *shown* as it falls due (:attr:`Step.shown`), for people watching the scene at
its own rate (the Console's camera view), when the caller wakes for each (``next_due(..., every_frame=True)``).
"""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from .library import Scene

COMMANDS = ("load", "play", "pause", "stop", "loop")


@dataclass
class Step:
    frame: Optional[int] = None     # the frame to publish now (the newest one due; late frames are skipped)
    shown: Optional[int] = None     # the newest frame of the timeline due now, sent or not
    restarted: bool = False         # a loop started the scene again (a new run)
    finished: bool = False          # the scene ended without loop


@dataclass
class Outcome:
    ok: bool
    message: str = ""
    restarted: bool = False         # the command started a new run


class Playback:
    """Where the playback of one scene is; ``now`` is any monotonic clock in seconds."""

    def __init__(self, min_period: float = 0.0):
        self.times: List[float] = []
        self.state = "stopped"
        self.loop = False
        self.run = 0
        self.min_period = min_period    # s: frames due sooner than this after the last one sent are skipped
        self._origin = 0.0              # clock time of scene position 0 while playing
        self._offset = 0.0              # scene position while paused
        self._next = 0                  # index of the next frame to publish
        self._gate = -math.inf          # scene position from which the next frame is sent
        self.last_frame: Optional[int] = None

    @property
    def duration(self) -> float:
        return self.times[-1] if self.times else 0.0

    def load(self, times: Sequence[float]) -> None:
        self.stop()
        self.times = list(times)

    def position(self, now: float) -> float:
        if self.state == "playing":
            return min(max(now - self._origin, 0.0), self.duration)
        return self._offset if self.state == "paused" else 0.0

    def play(self, now: float) -> bool:
        """Start (a new run, True) or resume; nothing when already playing or no scene is loaded."""
        if not self.times or self.state == "playing":
            return False
        if self.state == "paused":
            self._origin = now - self._offset
            self.state = "playing"
            return False
        self._begin(now)
        return True

    def pause(self, now: float) -> None:
        if self.state == "playing":
            self._offset = self.position(now)
            self.state = "paused"

    def stop(self) -> None:
        self.state = "stopped"
        self._offset = 0.0
        self._next = 0
        self._gate = -math.inf
        self.last_frame = None

    def _begin(self, now: float) -> None:
        self.run += 1
        self.state = "playing"
        self._origin = now
        self._offset = 0.0
        self._next = 0
        self._gate = -math.inf
        self.last_frame = None

    def next_due(self, now: float, every_frame: bool = False) -> Optional[float]:
        """Seconds from ``now`` until :meth:`step` has something to do (the next frame to send, or with
        ``every_frame`` the next one to show; or the end); None while not playing."""
        if self.state != "playing":
            return None
        k = self._next if every_frame else bisect_left(self.times, self._gate, self._next)   # not skipped
        due = self.times[k] if k < len(self.times) else self.duration
        return max(0.0, due - (now - self._origin))

    def step(self, now: float) -> Step:
        """The frame due at ``now``; the end of the scene (loop or stop) once its last frame went out."""
        if self.state != "playing":
            return Step()
        elapsed = now - self._origin
        step = Step()
        if self._next < len(self.times) and elapsed >= self.times[self._next]:
            k = self._next
            while k + 1 < len(self.times) and self.times[k + 1] <= elapsed:
                k += 1                          # fell behind: skip to the frame that is due now
            self._next = k + 1
            step.shown = k
            if self.times[k] >= self._gate:     # else too soon after the last frame sent for perception
                self._gate = self.times[k] + self.min_period
                self.last_frame = step.frame = k
        if self._next >= len(self.times) and elapsed >= self.duration:
            if self.loop:
                self._begin(now)
                step.restarted = True
            else:
                self.stop()
                step.finished = True
        return step


class DatasetPlayer:
    """The commands of ``/cognitus/dataset/command`` over a library of scenes; the node only does the I/O."""

    def __init__(self, scenes: Sequence[Scene], min_period: float = 0.0):
        self.library: Dict[str, Scene] = {s.id: s for s in scenes}
        self.scene: Optional[Scene] = None
        self.playback = Playback(min_period)

    def load(self, scene: Scene, now: float) -> Outcome:
        """Load ``scene`` (from the library or given directly) and play it from the start."""
        self.scene = scene
        self.playback.load(scene.times())
        self.playback.play(now)
        return Outcome(True, restarted=True)

    def command(self, command: str, scene_id: str, loop: bool, now: float) -> Outcome:
        if command not in COMMANDS:
            return Outcome(False, f"unknown command {command!r} ({', '.join(COMMANDS)})")
        if command == "loop":
            self.playback.loop = bool(loop)
            return Outcome(True)
        if command == "load":
            scene = self.library.get(scene_id)
            if scene is None:
                return Outcome(False, f"no scene {scene_id!r} on this robot")
            return self.load(scene, now)
        if self.scene is None:
            return Outcome(False, "no scene loaded")
        if command == "play":
            return Outcome(True, restarted=self.playback.play(now))
        if command == "pause":
            self.playback.pause(now)
            return Outcome(True)
        self.playback.stop()
        return Outcome(True)

    def status(self, now: float) -> dict:
        """``/cognitus/dataset/status`` (without the stamp, which the node adds)."""
        p, s = self.playback, self.scene
        return {"scene": s.id if s else None, "title": s.title if s else None, "room": s.room if s else None,
                "source": s.source if s else None, "sensor": s.sensor if s else None,
                "scenario": str(s.scenario) if s else None, "sequence": str(s.sequence) if s else None,
                "playback_rate": s.playback_rate if s else None,
                "state": p.state, "t": round(p.position(now), 3), "duration_s": round(p.duration, 3) if s else None,
                "loop": p.loop, "run": p.run, "frame": p.last_frame, "frames": len(p.times)}

    def library_message(self) -> dict:
        """``/cognitus/dataset/library``: the scenes this robot can play."""
        return {"scenes": [s.to_dict() for s in sorted(self.library.values(), key=lambda s: s.id)]}
