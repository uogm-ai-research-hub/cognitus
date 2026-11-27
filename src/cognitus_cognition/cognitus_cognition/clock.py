"""The robot's sense of time for its memories: whether the wall clock can be trusted, and how to say when.

A memory from this session is placed with the scene clock ("two minutes ago").  A memory from an earlier session
needs the wall clock, which on a robot without network time can be wrong after a boot; so every episode records
whether the clock was synchronised (:class:`ClockTrust`), and a clock time is spoken only when it was then and is
now ("yesterday at 3:20 pm"); otherwise the robot says the memory is from an earlier session.
"""

from __future__ import annotations

import os
import subprocess
import time
from datetime import datetime, timedelta
from typing import Callable, Optional

SYNC_FLAG = "/run/systemd/timesync/synchronized"     # written by systemd-timesyncd once it has synchronised
EARLIEST_TRUSTED = 1767225600.0                      # 2026-01-01 UTC: a clock before this was never set


class ClockTrust:
    """Whether the wall clock is synchronised to network time (checked at most once a minute)."""

    def __init__(self, check_every_s: float = 60.0, flag: str = SYNC_FLAG, wall: Callable[[], float] = time.time,
                 monotonic: Callable[[], float] = time.monotonic, ask_timedatectl: bool = True):
        self.check_every_s = check_every_s
        self.flag = flag
        self.wall = wall
        self.monotonic = monotonic
        self.ask_timedatectl = ask_timedatectl
        self._checked_at = -float("inf")
        self._trusted = False

    def __call__(self) -> bool:
        now = self.monotonic()
        if now - self._checked_at >= self.check_every_s:
            self._checked_at = now
            self._trusted = self.wall() >= EARLIEST_TRUSTED and (os.path.exists(self.flag) or self._timedatectl())
        return self._trusted

    def _timedatectl(self) -> bool:
        if not self.ask_timedatectl:
            return False
        try:
            out = subprocess.run(["timedatectl", "show", "-p", "NTPSynchronized", "--value"], capture_output=True,
                                 text=True, timeout=2.0)
        except (OSError, subprocess.SubprocessError):
            return False
        return out.stdout.strip() == "yes"


def ago(seconds: float) -> str:
    """``seconds`` back, as said: "just now", "40 seconds ago", "a minute ago", "3 hours ago"."""
    s = max(0.0, seconds)
    if s < 10:
        return "just now"
    if s < 60:
        return f"{int(round(s, -1)) if s >= 15 else int(s)} seconds ago"
    minutes = int(s // 60)
    if minutes < 60:
        return "a minute ago" if minutes == 1 else f"{minutes} minutes ago"
    hours = int(s // 3600)
    return "about an hour ago" if hours == 1 else f"{hours} hours ago"


def clock_text(moment: datetime) -> str:
    hour = moment.hour % 12 or 12
    return f"{hour}:{moment.minute:02d} {'am' if moment.hour < 12 else 'pm'}"


def when(then_wall: float, then_ok: bool, now_wall: float, now_ok: bool, scene_dt: Optional[float] = None) -> str:
    """When a memory is from: ``scene_dt`` (seconds back on the scene clock) for this session; otherwise the wall
    clock, said as a clock time only when it was synchronised both then and now."""
    if scene_dt is not None:
        return ago(scene_dt)
    if not (then_ok and now_ok):
        return "in an earlier session"
    if now_wall - then_wall < 3600:
        return ago(now_wall - then_wall)
    then, now = datetime.fromtimestamp(then_wall), datetime.fromtimestamp(now_wall)
    if then.date() == now.date():
        return f"today at {clock_text(then)}"
    if then.date() == (now - timedelta(days=1)).date():
        return f"yesterday at {clock_text(then)}"
    return f"on {then:%A} at {clock_text(then)}"


def duration(seconds: float) -> str:
    """How long something lasted, as said: "a few seconds", "about 40 seconds", "about 3 minutes", "about 2 hours"."""
    s = max(0.0, seconds)
    if s < 10:
        return "a few seconds"
    if s < 60:
        return f"about {int(round(s, -1))} seconds"
    if s < 3600:
        minutes = int(round(s / 60))
        return "about a minute" if minutes == 1 else f"about {minutes} minutes"
    hours = int(round(s / 3600))
    return "about an hour" if hours == 1 else f"about {hours} hours"
