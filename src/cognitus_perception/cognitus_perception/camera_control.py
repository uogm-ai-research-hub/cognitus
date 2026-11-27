"""When the robot's camera runs: only while it is perception's input (pure Python, no ROS).

The camera (the ORBBEC driver plus depth registration) holds memory and CPU the recorded scenes do not need, so the
camera supervisor starts its launch file when perception reads the live camera and stops it when another input is
chosen.  :class:`CameraControl` holds the rule; the node feeds it events (the input in use, whether a depth camera
is present, registered frames arriving, the launch process ending) and carries out the actions it plans:

* ``start``: start the camera's launch file (in its own process group);
* ``interrupt``, ``terminate``, ``kill``: stop it, SIGINT first, then SIGTERM and SIGKILL after their grace times
  (:func:`signal_group`: the SIGINT to the launch alone, which passes it on once to what it started).

Its state (``/cognitus/camera/state``) is one of ``unavailable`` (no camera launch configured, no depth camera found,
or the hardware report not there yet), ``off``, ``starting`` (launched, no registered frame yet), ``on`` and
``failed`` (the launch ended by itself, or no frame arrived within ``start_timeout_s``; tried again while the camera
stays the input, after ``RETRY_S`` doubling at each failure in a row up to its bound, at once when the hardware
report finds the camera again or the input is switched to it again), each with a ``reason``.

The camera's process group outlives a supervisor that is killed outright (out of memory, SIGKILL) and would keep the
device busy for the respawned one: the supervisor records the group in a file (:func:`record_group`) and a new
supervisor stops a group it finds there first (:func:`reap_orphan`).
"""

from __future__ import annotations

import os
import signal
import time
from typing import List, Optional, Tuple

UNAVAILABLE, OFF, STARTING, ON, FAILED = "unavailable", "off", "starting", "on", "failed"
RETRY_S = (30.0, 300.0)         # a failed camera is tried again after this, doubling at each failure in a row, at most
                                # this (a camera plugged back, a driver's passing fault: no Console needed)
STOP_STEPS = ("interrupt", "terminate", "kill")


def record_group(path: str, pgid: int) -> None:
    """Remember the camera's process group, so a supervisor that replaces this one can stop it."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write(str(pgid))


def forget_group(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def signal_group(pgid: int, sig: int) -> None:
    """``sig`` to the process group a launch leads: SIGINT to the launch alone while it runs (it passes the stop on
    to everything it started, once; sent to the whole group as well, every node had it twice, and the second cut
    the camera driver's own shutdown short), or to the whole group when the launch has gone; SIGTERM and SIGKILL to
    the whole group (what lingers).  Raises ProcessLookupError when no process of the group is left."""
    if sig == signal.SIGINT and _running(pgid):
        os.kill(pgid, sig)
        return
    os.killpg(pgid, sig)


def _running(pid: int) -> bool:
    """Whether process ``pid`` runs (exited and not yet reaped counts as gone)."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def _leader_command(pgid: int) -> Optional[str]:
    """The command line of the group's leader; None when the leader has exited (the rest of the group may live on)."""
    try:
        with open(f"/proc/{pgid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return None


def reap_orphan(path: str, marker: str = "launch", grace: Tuple[float, float] = (10.0, 5.0)) -> Optional[int]:
    """Stop the camera process group a previous supervisor left behind; returns its id, or None if there was none.

    The group id comes from ``path`` (written by :func:`record_group`), which is removed.  A group whose leader still
    runs is stopped only if the leader's command line contains ``marker`` (a recycled process id is left alone); a
    group whose leader has exited is the orphan itself (a process group cannot be created again while members of it
    remain).  SIGINT first, then SIGTERM and SIGKILL after the grace times.
    """
    try:
        with open(path) as f:
            pgid = int(f.read().strip())
    except (OSError, ValueError):
        return None
    forget_group(path)
    if pgid <= 1 or not _group_alive(pgid):
        return None
    command = _leader_command(pgid)
    if command is not None and marker not in command:
        return None
    for sig, wait_s in ((signal.SIGINT, grace[0]), (signal.SIGTERM, grace[1]), (signal.SIGKILL, 1.0)):
        try:
            signal_group(pgid, sig)
        except ProcessLookupError:
            return pgid
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            if not _group_alive(pgid):
                return pgid
            time.sleep(0.05)
    return pgid


def depth_camera_found(report: dict) -> bool:
    """A depth camera in the hardware report of ``/cognitus/platform``."""
    return any(isinstance(c, dict) and c.get("role") == "depth" for c in report.get("cameras") or [])


class CameraControl:
    def __init__(self, launch: str, start_timeout_s: float = 30.0, stop_grace_s: float = 10.0,
                 kill_grace_s: float = 5.0) -> None:
        self.launch = launch
        self.start_timeout_s = start_timeout_s
        self.grace = (stop_grace_s, kill_grace_s)
        self.input: Optional[str] = None
        self.present: Optional[bool] = None       # a depth camera found (None: no hardware report yet)
        self.running = False                       # the launch process exists
        self._started_at = 0.0
        self._frames = False                       # a registered frame arrived since the start
        self._stop_step = -1                       # index into STOP_STEPS of the last stop signal (-1: none)
        self._stop_at = 0.0
        self._failure: Optional[str] = None
        self._failures = 0                         # in a row, since the camera last delivered
        self._retry_at: Optional[float] = None     # when a failed camera is tried again (set once it is stopped)

    # -- events
    def input_announced(self, name: Optional[str]) -> None:
        if name != "camera":
            self._failure, self._failures = None, 0    # the next switch to the camera tries again at once
        self.input = name

    def device(self, present: bool) -> None:
        if present and self.present is False:
            self._failure = None                   # the camera is back (plugged in again): tried at once
        self.present = bool(present)

    def frame(self) -> None:
        if self.running and self._stop_step < 0:
            self._frames, self._failures = True, 0

    def exited(self, code: Optional[int]) -> None:
        """The launch process ended (by itself, or after a stop signal)."""
        if self.running and self._stop_step < 0 and self.input == "camera":
            self._fail(f"the camera launch exited (code {code})")
        self.running, self._frames, self._stop_step = False, False, -1

    def _fail(self, why: str) -> None:
        self._failures += 1
        self._failure, self._retry_at = why, None

    def retry_in(self) -> float:
        """How long after a failure the camera is tried again (the failures in a row so far)."""
        return min(RETRY_S[1], RETRY_S[0] * 2 ** max(0, self._failures - 1))

    # -- decisions
    def unavailable_reason(self) -> Optional[str]:
        if not self.launch:
            return "no camera driver on this robot"
        if self.present is None:
            return "waiting for the hardware report"
        if not self.present:
            return "no depth camera found"
        return None

    def wanted(self) -> bool:
        return self.input == "camera" and self.unavailable_reason() is None and self._failure is None

    def plan(self, now: float) -> List[str]:
        """The actions to carry out now, in order."""
        if not self.running:
            if self._failure is not None and self.input == "camera":
                if self._retry_at is None:
                    self._retry_at = now + self.retry_in()
                elif now >= self._retry_at:
                    self._failure, self._retry_at = None, None
            if self.wanted():
                self.running, self._started_at, self._frames, self._stop_step = True, now, False, -1
                return ["start"]
            return []
        if self._stop_step < 0:
            if self.wanted() and not self._frames and now - self._started_at > self.start_timeout_s:
                self._fail(f"no camera frames within {self.start_timeout_s:g} s")
            if self.wanted():
                return []
            self._stop_step, self._stop_at = 0, now
            return [STOP_STEPS[0]]
        if self._stop_step < len(STOP_STEPS) - 1 and now - self._stop_at > self.grace[self._stop_step]:
            self._stop_step, self._stop_at = self._stop_step + 1, now
            return [STOP_STEPS[self._stop_step]]
        return []

    def state(self) -> dict:
        """``/cognitus/camera/state``: ``{"state", "reason"}``."""
        if self.running and self._stop_step < 0:
            return {"state": ON, "reason": None} if self._frames else {"state": STARTING, "reason": None}
        if self._failure is not None:
            again = f"; trying again in {self.retry_in():g} s" if self.input == "camera" else ""
            return {"state": FAILED, "reason": self._failure + again}
        if self.running:
            return {"state": OFF, "reason": "stopping"}
        reason = self.unavailable_reason()
        if reason is not None:
            return {"state": UNAVAILABLE, "reason": reason}
        return {"state": OFF, "reason": "runs only while the live camera is the input"}
