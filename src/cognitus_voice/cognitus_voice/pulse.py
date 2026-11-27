"""The robot's sound devices as the voice nodes use them.

``scripts/run_stack.sh`` puts PulseAudio's WebRTC echo canceller between the robot's speaker and its microphone
(:func:`load_canceller`: :data:`EC_SINK`, :data:`EC_SOURCE`), points the nodes at it (``PULSE_SINK``,
``PULSE_SOURCE``) and names the devices it wraps (``COGNITUS_SPEAKER_MASTER``, ``COGNITUS_MIC_MASTER``).  The
canceller's module unloads with the sound server and with either master device: a USB microphone dropping out, or
the screen's HDMI output, which goes for a moment when the display changes hands (the Console's Desktop button and
back).  The nodes then fall back to the masters (:func:`fall_back`), without echo cancellation, instead of going deaf
or mute, and use the canceller again once it is back (:func:`changed`; the speech node loads it again when both
masters are there).  A stream open on the canceller's source is moved by PulseAudio to the default source, which may
be another microphone, with no error: the speech node follows the sound server's events (:class:`Events`) instead of
waiting for one.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from typing import Callable

EC_SOURCE = "kogi_mic_ec"
EC_SINK = "kogi_speaker_ec"
_DEVICES = {"sources": ("PULSE_SOURCE", EC_SOURCE, "COGNITUS_MIC_MASTER"),
            "sinks": ("PULSE_SINK", EC_SINK, "COGNITUS_SPEAKER_MASTER")}
# The WebRTC canceller takes the robot's own voice down by about 23 dB with drift compensation
# off (13.7 dB with it); its gain controls and noise suppression stay off (the speech node cleans the audio itself)
EC_ARGS = "analog_gain_control=0 digital_gain_control=0 noise_suppression=0 drift_compensation=0"


def listed(kind: str, name: str) -> bool:
    """Whether the sound server lists a ``kind`` ("sources" | "sinks") called ``name`` (False without pactl)."""
    try:
        out = subprocess.run(["pactl", "list", "short", kind], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return any(line.split("\t")[1:2] == [name] for line in out.splitlines())


def fall_back(kind: str) -> str:
    """When this process uses the echo-cancelled ``kind`` ("sources" | "sinks") and the sound server no longer has
    it, use its master from now on; the master's name, or "" when nothing changed."""
    variable, cancelled, master_variable = _DEVICES[kind]
    master = os.environ.get(master_variable, "")
    if os.environ.get(variable) != cancelled or not master or listed(kind, cancelled):
        return ""
    os.environ[variable] = master
    return master


def load_canceller(source_master: str, sink_master: str) -> bool:
    """Load the echo canceller between ``sink_master`` and ``source_master`` unless it is loaded; whether it is
    there afterwards (not without both masters, nor without pactl)."""
    if listed("sources", EC_SOURCE):
        return True
    if not (source_master and sink_master and listed("sources", source_master) and listed("sinks", sink_master)):
        return False
    try:
        subprocess.run(["pactl", "load-module", "module-echo-cancel", "aec_method=webrtc", "use_master_format=1",
                        f'aec_args="{EC_ARGS}"', f"source_master={source_master}", f"sink_master={sink_master}",
                        f"source_name={EC_SOURCE}", f"sink_name={EC_SINK}"], capture_output=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return listed("sources", EC_SOURCE)


def changed(kind: str, reload: bool = False) -> str:
    """After a change on the sound server, for this process's ``kind`` ("sources" | "sinks"): "gone" when it used
    the echo-cancelled device and that is gone (it uses the master from now on), "back" when it uses the canceller
    again, there again or loaded again with ``reload`` (in the same call that fell back when only the canceller went:
    its module's removal comes as one burst of events, and nothing follows it); "" otherwise."""
    gone = "gone" if fall_back(kind) else ""
    variable, cancelled, master_variable = _DEVICES[kind]
    master = os.environ.get(master_variable, "")
    if not master or os.environ.get(variable) != master:
        return gone
    if reload:
        load_canceller(os.environ.get("COGNITUS_MIC_MASTER", ""), os.environ.get("COGNITUS_SPEAKER_MASTER", ""))
    if not listed(kind, cancelled):
        return gone
    os.environ[variable] = cancelled
    return "back"


class Events:
    """Calls ``on_change`` for each source, sink or module the sound server adds or removes (``pactl subscribe``,
    started again while the sound server restarts), on a thread of its own until :meth:`close`."""

    def __init__(self, on_change: Callable[[], None]):
        self.on_change = on_change
        self._closing = threading.Event()
        self._process = None
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while not self._closing.is_set():
            try:
                self._process = subprocess.Popen(["pactl", "subscribe"], stdout=subprocess.PIPE, text=True)
                for line in self._process.stdout:
                    if ("'new'" in line or "'remove'" in line) and \
                            any(f" on {what} " in line for what in ("source", "sink", "module")):
                        self.on_change()
            except OSError:
                return                                  # no pactl: nothing to follow
            if self._closing.wait(2.0):                 # the sound server went: follow it once it is back
                return
            self.on_change()

    def close(self) -> None:
        self._closing.set()
        if self._process is not None:
            self._process.terminate()


def main(argv=None) -> int:
    """``python -m cognitus_voice.pulse load SOURCE_MASTER SINK_MASTER``: load the canceller (exit 0 when it is
    there)."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 3 or args[0] != "load":
        print(main.__doc__, file=sys.stderr)
        return 2
    return 0 if load_canceller(args[1], args[2]) else 1


if __name__ == "__main__":
    sys.exit(main())
