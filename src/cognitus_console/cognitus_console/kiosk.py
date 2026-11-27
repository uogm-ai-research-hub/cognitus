"""The robot screen: the COGNITUS Console in cog, and the screen's power (``scripts/kiosk.sh`` runs it).

cog draws the Console on the display directly (DRM) and holds the display while it runs, so nothing else can switch it
off.  When the robot has been asleep (not activated, ``GET /api/screen``) and the screen untouched for ``--off-after``
seconds (five minutes by default), cog is closed and the display blanked through the framebuffer
(``/dev/fb0``, the video group), which turns the panel's signal off.  A touch, or the robot activated from any
browser, turns it on again: the display is unblanked and cog started anew (it shows the page in a few seconds).
Touches are read from every input device that reports them (``BTN_TOUCH``; the input group), beside cog, which reads
them too.  Standard library only: it runs before and apart from the ROS 2 environment.
"""

from __future__ import annotations

import argparse
import errno
import fcntl
import glob
import json
import os
import select
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import List, Optional

FBIOBLANK = 0x4611                      # linux/fb.h
FB_BLANK_UNBLANK, FB_BLANK_POWERDOWN = 0, 4
BTN_TOUCH = 330                         # linux/input-event-codes.h
POLL_S = 2.0                            # how often the robot's state is asked while the screen is on
WAKE_POLL_S = 1.0                       # and while it is off (an activation from another browser turns it on)


def log(text: str) -> None:
    print(f"kiosk: {text}", flush=True)


def touch_devices() -> List[str]:
    """Input devices with BTN_TOUCH among their keys (the sysfs bitmap: hex words, most significant first)."""
    found = []
    for path in sorted(glob.glob("/sys/class/input/event*/device/capabilities/key")):
        bits = 0
        with open(path) as f:
            for word in f.read().split():
                bits = (bits << (8 * 8)) | int(word, 16)
        if bits >> BTN_TOUCH & 1:
            found.append(os.path.join("/dev/input", path.split("/")[4]))
    return found


class Touches:
    """Whether the screen was touched since the last look (any event of a touch device counts)."""

    def __init__(self) -> None:
        self.fds = []
        for device in touch_devices():
            try:
                self.fds.append(os.open(device, os.O_RDONLY | os.O_NONBLOCK))
            except OSError as e:
                log(f"cannot read {device}: {e.strerror}")
        if not self.fds:
            log("no touch device: only an activation turns the screen on again")

    def wait(self, timeout: float) -> bool:
        """Wait up to ``timeout`` seconds; True when a touch came (its events are drained)."""
        if not self.fds:
            time.sleep(timeout)
            return False
        ready, _, _ = select.select(self.fds, [], [], timeout)
        for fd in ready:
            try:
                while os.read(fd, 4096):
                    pass
            except BlockingIOError:
                pass
        return bool(ready)


def robot(state_url: str) -> Optional[dict]:
    """The Console's ``/api/screen``, or None when the Console does not answer (the screen then stays as it is)."""
    try:
        with urllib.request.urlopen(state_url, timeout=2) as r:
            return json.loads(r.read())
    except (urllib.error.URLError, OSError, ValueError):
        return None


def blank(off: bool) -> bool:
    """Switch the display's signal off or on through the framebuffer; it refuses (EBUSY) while cog holds the display,
    so a few tries cover the moment cog takes to let go."""
    for _ in range(10):
        try:
            fd = os.open("/dev/fb0", os.O_RDWR)
            try:
                fcntl.ioctl(fd, FBIOBLANK, FB_BLANK_POWERDOWN if off else FB_BLANK_UNBLANK)
                return True
            finally:
                os.close(fd)
        except OSError as e:
            if e.errno != errno.EBUSY:
                log(f"cannot {'blank' if off else 'unblank'} the display: {e.strerror}")
                return False
            time.sleep(0.3)
    log("the display stayed busy: not blanked")
    return False


def wait_for_console(url: str, tries: int = 150) -> None:
    for _ in range(tries):
        try:
            urllib.request.urlopen(url.split("?")[0], timeout=2).close()
            return
        except (urllib.error.URLError, OSError):
            time.sleep(2)


def close(cog: subprocess.Popen) -> None:
    cog.terminate()
    try:
        cog.wait(timeout=5)
    except subprocess.TimeoutExpired:
        cog.kill()
        cog.wait()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("url", help="the Console page (the robot layout)")
    ap.add_argument("--off-after", type=float, default=300.0,
                    help="seconds asleep and untouched before the screen turns off")
    a = ap.parse_args(argv)
    state_url = a.url.split("?")[0].rstrip("/") + "/api/screen"
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))      # stopped by systemd: the finally below runs
    wait_for_console(a.url)
    touches = Touches()
    blanked = False
    try:
        while True:
            cog = subprocess.Popen(["cog", "--platform=drm", a.url])
            touched_at = time.monotonic()
            while cog.poll() is None:
                if touches.wait(POLL_S):
                    touched_at = time.monotonic()
                state = robot(state_url)
                untouched = time.monotonic() - touched_at
                if (state is not None and not state["activated"] and state["asleep_s"] is not None
                        and state["asleep_s"] >= a.off_after and untouched >= a.off_after):
                    break
            else:
                log(f"cog ended ({cog.returncode})")
                return cog.returncode or 1
            log(f"robot asleep {state['asleep_s']:.0f} s, screen untouched {untouched:.0f} s: screen off")
            close(cog)
            blanked = blank(True)
            while True:
                if touches.wait(WAKE_POLL_S):
                    log("touched: screen on")
                    break
                state = robot(state_url)
                if state is not None and state["activated"]:
                    log("robot activated: screen on")
                    break
            blank(False)
            blanked = False
    finally:
        if blanked:
            blank(False)


if __name__ == "__main__":
    sys.exit(main())
