"""Which session the recorder on the robot writes, decided from the stack's announcements (pure, no ROS).

On the robot the recorder runs for the whole uptime and keeps one session per piece of work:

* **Dataset runs** (a recorded scene played into perception): one session per scene, ``<sessions>/<scene>/``.  A
  run is written to ``<sessions>/.<scene>.partial`` and swapped in when it reaches its end, so a new complete run of
  the same scene replaces the previous one.  A run stopped before its end is kept only when the scene has no
  session yet (``complete`` false in its meta); a run cut short (another scene loaded, the input switched, a
  shutdown) is discarded, and a run first seen after its start (a recorder started again, the input switched back
  mid-run) is never complete, so a half session never takes the place of a good one.  A run is followed on
  ``/cognitus/dataset/status``: ``(scene, run)`` names it, ``state`` tells when it stops.
* **Live runs** (perception reads the robot's camera) keep no pictures: one light record per Activate, and per
  switch to the camera after activation, in ``<live>/<YYYYmmdd-HHMMSS>/`` (a sparse summary of the scene and the
  text of what was said and asked, :mod:`cognitus_sim.live_log`), closed when the input changes.
* **Recording** (the Console's Record toggle, live only): while it is on, a full session with the camera images is
  written to ``<sessions>/live-<YYYYmmdd-HHMMSS>/``, so a live demo can become a video; it ends when the toggle goes
  off or the input leaves the camera, or by itself (time limit, low disk space, a disk error), and then the toggle
  must be set again (:meth:`RunTracker.recording_stopped`).

:class:`RunTracker` turns the announcements into :class:`Action` s; the node does the file work.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

END_MARGIN_S = 1.0       # a dataset run whose position came this close to its end counts as complete
START_MARGIN_S = 1.0     # ... and one first seen this close to its start was seen from it (its status comes at 2 Hz)

OPEN_DATASET = "open_dataset"   # start writing a dataset run (``status`` carries the scene)
OPEN_LIVE = "open_live"         # start a live session
FINISH = "finish"               # the dataset run is complete: swap it in once the robot has finished speaking
STOPPED = "stopped"             # the dataset run was stopped before its end: keep it only if the scene has none
END = "end"                     # the dataset run is complete: swap it in now (a new run follows)
DISCARD = "discard"             # the dataset run was cut short: drop it
CLOSE = "close"                 # the light live record is over
OPEN_RECORDING = "open_recording"     # start a full live session with images (Record on)
CLOSE_RECORDING = "close_recording"   # the full live session is over (Record off, or the input changed)


@dataclass(frozen=True)
class Action:
    kind: str
    status: Optional[Dict[str, Any]] = None


def session_name(scene: str) -> str:
    """The folder of a scene's session (the scene id, kept to safe characters)."""
    name = "".join(c if c.isalnum() or c in "_.-" else "_" for c in scene).strip("._")
    return name or "scene"


class RunTracker:
    """The session in progress: ``("dataset", (scene, run))``, ``("live", None)`` or ``None``."""

    def __init__(self) -> None:
        self.input: Optional[str] = None         # what perception reads (None: not announced yet)
        self.activated = False
        self.current: Optional[Tuple[str, Any]] = None
        self.recording = False                   # a full live session is being written
        self.record_wanted = False               # the Console's Record toggle
        self._near_end = False                   # the dataset run in progress reached its end
        self._from_start = False                 # ... and was followed from its start

    def _leave(self) -> List[Action]:
        """Actions that end the session in progress because something else starts."""
        if self.current is None:
            return []
        kind = self.current[0]
        self.current = None
        if kind == "live":
            return [Action(CLOSE)]
        return [Action(END if self._near_end and self._from_start else DISCARD)]

    def on_status(self, status: Dict[str, Any]) -> List[Action]:
        """``/cognitus/dataset/status``."""
        state, scene = status.get("state"), status.get("scene")
        key = (scene, status.get("run"))
        if self.current is not None and self.current == ("dataset", key):
            duration = float(status.get("duration_s") or 0.0)
            if duration and float(status.get("t") or 0.0) >= duration - END_MARGIN_S:
                self._near_end = True
            if state == "stopped":
                self.current = None
                return [Action(FINISH if self._near_end and self._from_start else STOPPED)]
            return []
        if state not in ("playing", "paused") or not scene or self.input not in (None, "dataset"):
            return []
        actions = self._leave()
        self.current, self._near_end = ("dataset", key), False
        self._from_start = float(status.get("t") or 0.0) <= START_MARGIN_S
        return actions + [Action(OPEN_DATASET, status)]

    def on_input(self, name: str) -> List[Action]:
        """``/cognitus/input/active``: perception reads ``name`` from now on."""
        if name == self.input:
            return []
        self.input = name
        actions: List[Action] = []
        kind = "live" if name == "camera" else "dataset"     # the session kind this input is recorded as
        if self.current is not None and self.current[0] != kind:
            actions = self._leave()
        if name == "camera" and self.activated and self.current is None:
            self.current = ("live", None)
            actions.append(Action(OPEN_LIVE))
        return actions + self._recording_actions()

    def on_record(self, on: bool) -> List[Action]:
        """The Console's Record toggle (``/cognitus/console/record``)."""
        self.record_wanted = bool(on)
        return self._recording_actions()

    def recording_stopped(self) -> None:
        """The recording ended by itself or could not start (time limit, disk space, a disk error): nothing is
        recorded again until the toggle is set again."""
        self.recording = self.record_wanted = False

    def _recording_actions(self) -> List[Action]:
        want = self.record_wanted and self.input == "camera"
        if want == self.recording:
            return []
        self.recording = want
        return [Action(OPEN_RECORDING if want else CLOSE_RECORDING)]

    def on_activate(self) -> List[Action]:
        """The robot woke (the screen's Activate or "Hey Kogi"): a live session starts when perception reads the
        camera."""
        self.activated = True
        if self.input != "camera":
            return []
        actions = self._leave()
        self.current = ("live", None)
        return actions + [Action(OPEN_LIVE)]

    def on_shutdown(self) -> List[Action]:
        """The recorder stops: a dataset run in progress is incomplete unless it reached its end; a recording is
        kept as far as it got."""
        actions = self._leave()
        if self.recording:
            self.recording = False
            actions.append(Action(CLOSE_RECORDING))
        return actions
