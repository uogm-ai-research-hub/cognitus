"""Text-to-speech with Piper, plus the robot voice effect.

Piper runs fully offline on the CPU (and on the Jetson's ARM cores) in well
under real time.  Speech comes from the official Piper binary (release
``2023.11.14-2``, the C++ program with its own ONNX Runtime and espeak-ng), not
from the Python package, so the same code runs on the robot's Python 3.8 and in
the x86 image.  Each :class:`Speaker` keeps ONE Piper process with its voice
loaded and feeds it one JSON line per sentence, so a sentence costs synthesis
time only, never a model load; a sentence said in fixed words can be kept
(``keep``), so saying it again costs nothing.

The binary is found at ``$COGNITUS_PIPER_BIN`` when that is set, otherwise at
``<voice folder>/bin/piper`` (``models/piper/bin/piper``, where the installer
unpacks the release).

The effect is applied to Piper's output rather than baked into a voice so the
same voice can sound natural or robotic by configuration:

* ``none``    – Piper output unchanged;
* ``subtle``  – a short metallic comb filter and band shaping; reads as
  "synthetic" while staying fully intelligible;
* ``classic`` – adds ring modulation for the familiar robot timbre.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import wave
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import IO, List, Optional

import numpy as np
from scipy.signal import butter, firwin, lfilter, resample_poly, sosfilt

PIPER_BIN_ENV = "COGNITUS_PIPER_BIN"
PIPER_RELEASE = "2023.11.14-2"
SYNTHESIS_TIMEOUT_S = 60.0        # a sentence that takes longer means Piper hangs: it is killed and restarted
# A long sentence is synthesised in parts cut at its commas, so its first words sound once they are made: on the
# robot, with perception on the CPU, a 15-word list ("I see a bed, a doll, ...") took 2.3-2.5 s to synthesise
# before any sound (live trial 2026-10-09), its first four words a fraction of that; the rest is made while the
# first part plays (synthesis runs at about half of real time there).  The first part closes at FIRST_WORDS, the
# later ones at LATER_WORDS (fewer joins, each a pause the comma has anyway).
FIRST_WORDS = 4
LATER_WORDS = 8


def parts(text: str) -> List[str]:
    """``text`` as it is synthesised: whole, or cut after commas and semicolons into parts of at least
    :data:`FIRST_WORDS` words (the first) and :data:`LATER_WORDS` (the rest); the parts joined by spaces give the
    text back."""
    pieces = [p for p in re.split(r"(?<=[,;])\s+", " ".join(text.split())) if p]
    out: List[str] = []
    for piece in pieces:
        enough = FIRST_WORDS if len(out) == 1 else LATER_WORDS    # the part being filled: the first, or a later one
        if out and len(out[-1].split()) < enough:
            out[-1] = f"{out[-1]} {piece}"
        else:
            out.append(piece)
    if len(out) > 1 and len(out[-1].split()) < 3:            # a short tail joins the part before it
        out[-2:] = [f"{out[-2]} {out[-1]}"]
    return out or [text]


@dataclass
class Audio:
    samples: np.ndarray       # float32 mono in [-1, 1]
    sample_rate: int

    @property
    def duration_s(self) -> float:
        return len(self.samples) / float(self.sample_rate)

    def write_wav(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        pcm = (np.clip(self.samples, -1.0, 1.0) * 32767).astype("<i2")
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(self.sample_rate)
            wav.writeframes(pcm.tobytes())


def piper_binary(voice_path: str) -> Path:
    """Where the Piper binary for this voice is expected (see the module docstring)."""
    configured = os.environ.get(PIPER_BIN_ENV)
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(voice_path).expanduser().resolve().parent / "bin" / "piper"


class Speaker:
    """A Piper voice (one persistent Piper process, started lazily) with an optional robot effect.

    Thread-safe: concurrent :meth:`synthesize` calls are served one after the other by the same process.  Sentences
    synthesised with ``keep`` are kept, least recently said dropped first, up to ``cache_bytes`` of audio.
    """

    def __init__(self, voice_path: str, effect: str = "subtle", length_scale: float = 1.0,
                 sentence_pause_s: float = 0.25, cache_bytes: int = 0):
        if effect not in ("none", "subtle", "classic"):
            raise ValueError(f"unknown effect {effect!r}")
        self.voice_path = voice_path
        self.effect = effect
        self.length_scale = length_scale
        self.sentence_pause_s = sentence_pause_s
        self.sample_rate = 22050
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._workdir: Optional[Path] = None
        self._log: Optional[IO[bytes]] = None
        self._stop: Optional[weakref.finalize] = None
        self._count = 0
        self.cache_bytes = cache_bytes
        self._kept: "OrderedDict[str, Audio]" = OrderedDict()

    def load(self) -> None:
        """Starts the Piper process (once); raises ``FileNotFoundError`` when the binary or the voice is missing."""
        with self._lock:
            self._start()

    def close(self) -> None:
        """Stops the Piper process; the next :meth:`synthesize` starts a new one."""
        with self._lock:
            self._shutdown()

    def synthesize(self, text: str, keep: bool = False) -> Audio:
        """``text`` spoken; ``keep``: a sentence said in fixed words, kept for the next time it is said."""
        text = " ".join(text.split())          # one request per line: line breaks inside a sentence become spaces
        with self._lock:
            kept = self._kept.get(text)
            if kept is not None:
                self._kept.move_to_end(text)
                return kept
            self._start()
            if not text:
                return Audio(np.zeros(0, np.float32), self.sample_rate)
            samples, rate = self._request(text)
        audio = Audio(robot_effect(samples, rate, self.effect), rate)
        if keep and audio.samples.nbytes <= self.cache_bytes:
            with self._lock:
                self._kept[text] = audio
                while sum(a.samples.nbytes for a in self._kept.values()) > self.cache_bytes:
                    self._kept.popitem(last=False)
        return audio

    # -- the Piper process (called with the lock held) --

    def _start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._shutdown()
        binary = piper_binary(self.voice_path)
        voice = Path(self.voice_path).expanduser().resolve()
        config = Path(f"{voice}.json")
        if not (binary.is_file() and os.access(binary, os.X_OK)):
            raise FileNotFoundError(
                f"Piper binary not found at {binary}: unpack the official release (rhasspy/piper {PIPER_RELEASE}, "
                f"piper_linux_<arch>.tar.gz) into {voice.parent / 'bin'} or set {PIPER_BIN_ENV}")
        for path in (voice, config):
            if not path.is_file():
                raise FileNotFoundError(f"Piper voice file missing: {path} (the voice needs both .onnx and "
                                        f".onnx.json; scripts/download_models.sh fetches them)")
        self.sample_rate = int(json.loads(config.read_text())["audio"]["sample_rate"])
        self._workdir = Path(tempfile.mkdtemp(prefix="cognitus-piper-"))
        self._log = open(self._workdir / "piper.log", "wb")
        self._proc = subprocess.Popen(
            [str(binary), "--model", str(voice), "--config", str(config), "--json-input",
             "--length_scale", repr(float(self.length_scale)),
             "--sentence_silence", repr(float(self.sentence_pause_s))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log, cwd=str(self._workdir))
        self._stop = weakref.finalize(self, _stop_process, self._proc, self._log, self._workdir)

    def _shutdown(self) -> None:
        if self._stop is not None:
            self._stop()
        self._proc = self._workdir = self._log = self._stop = None

    def _request(self, text: str):
        out = self._workdir / f"speech_{self._count:06d}.wav"
        self._count += 1
        watchdog = threading.Timer(SYNTHESIS_TIMEOUT_S, self._proc.kill)
        watchdog.start()
        try:
            self._proc.stdin.write((json.dumps({"text": text, "output_file": str(out)}) + "\n").encode())
            self._proc.stdin.flush()
            reply = self._proc.stdout.readline().decode(errors="replace").strip()
        except (BrokenPipeError, OSError):
            reply = ""
        finally:
            watchdog.cancel()
        if reply != str(out) or not out.is_file():
            error = self._failure(text)
            self._shutdown()                       # the next sentence starts a fresh process
            raise RuntimeError(error)
        audio = load_wav(out)
        out.unlink()
        samples = audio.samples
        # Piper puts the sentence pause after the last sentence too; speech ends with the last word.
        pause = int(self.sentence_pause_s * audio.sample_rate)
        if 0 < pause <= samples.size and not np.any(samples[-pause:]):
            samples = samples[:-pause]
        return samples, audio.sample_rate

    def _failure(self, text: str) -> str:
        try:
            code = self._proc.wait(timeout=1)      # a process that closed its output is about to exit
        except subprocess.TimeoutExpired:
            code = None
        log = (self._workdir / "piper.log").read_text(errors="replace").strip().splitlines()[-5:]
        state = f"exited with code {code}" if code is not None else "gave no answer"
        return f"Piper {state} while speaking {text!r} ({self.voice_path})" + (": " + " | ".join(log) if log else "")


def _stop_process(proc: subprocess.Popen, log: IO[bytes], workdir: Path) -> None:
    try:
        proc.stdin.close()                         # end of input: Piper finishes and exits
        proc.wait(timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        proc.kill()
        proc.wait()
    proc.stdout.close()
    log.close()
    shutil.rmtree(workdir, ignore_errors=True)


def robot_effect(x: np.ndarray, rate: int, effect: str) -> np.ndarray:
    if effect == "none" or x.size == 0:
        return x
    # Band shaping: drop rumble and the top octave, as a small speaker would.
    y = sosfilt(butter(2, [140, 6500], btype="bandpass", fs=rate, output="sos"), x)
    # Metallic resonance: feedback comb at ~180 Hz (5.5 ms).
    delay = int(0.0055 * rate)
    b = np.zeros(delay + 1)
    b[0] = 1.0
    a = np.zeros(delay + 1)
    a[0], a[delay] = 1.0, -0.38
    y = 0.75 * y + 0.25 * lfilter(b, a, y)
    if effect == "classic":
        t = np.arange(y.size) / rate
        y = 0.55 * y + 0.45 * y * np.sin(2 * np.pi * 55.0 * t)
    peak = float(np.max(np.abs(y))) or 1.0
    return (0.9 * y / peak).astype(np.float32)


def resample(samples: np.ndarray, rate_in: int, rate_out: int) -> np.ndarray:
    g = gcd(int(rate_in), int(rate_out))
    return resample_poly(samples, rate_out // g, rate_in // g).astype(np.float32)


class StreamResampler:
    """:func:`resample` of a stream fed in blocks: every output sample is the one ``resample_poly`` gives for the whole
    stream (the same windowed-sinc filter, centred on it), computed once the input it needs has arrived, so block
    edges add nothing (each block resampled on its own would be faded in and out by the filter's zero padding).  The
    output lags the input by half the filter (0.6 ms from 48 kHz)."""

    def __init__(self, rate_in: int, rate_out: int):
        g = gcd(int(rate_in), int(rate_out))
        self.up, self.down = int(rate_out) // g, int(rate_in) // g
        if self.up == self.down:
            return
        self.half = 10 * max(self.up, self.down)                    # resample_poly's filter: its length and window
        h = firwin(2 * self.half + 1, 1.0 / max(self.up, self.down), window=("kaiser", 5.0)) * self.up
        self.h = np.append(h, 0.0).astype(np.float32)               # index -1: a tap outside the filter
        self.taps = -(-(2 * self.half + 1) // self.up) + 1         # input samples one output sample can touch
        lead = -(-self.half // self.up) + 1
        self._x = np.zeros(lead, np.float32)                        # input from index self._x0 on (silence before 0)
        self._x0 = -lead
        self._m = 0                                                 # next output sample

    def feed(self, samples: np.ndarray) -> np.ndarray:
        if self.up == self.down:
            return np.asarray(samples, np.float32)
        self._x = np.concatenate([self._x, np.asarray(samples, np.float32)])
        have = self._x0 + len(self._x)                              # input samples received
        end = (have * self.up - 1 - self.half) // self.down + 1     # outputs whose input has all arrived
        if end <= self._m:
            return np.zeros(0, np.float32)
        m = np.arange(self._m, end)
        centre = m * self.down + self.half                          # in the upsampled stream
        first = -(-(centre - 2 * self.half) // self.up)             # first input sample under the filter
        i = first[:, None] + np.arange(self.taps)
        k = centre[:, None] - i * self.up                           # filter tap that meets input sample i
        k = np.where((k >= 0) & (k <= 2 * self.half), k, -1)
        out = (self.h[k] * self._x[np.clip(i - self._x0, 0, len(self._x) - 1)]).sum(axis=1)
        self._m = end
        keep = int(-(-(self._m * self.down - self.half) // self.up)) - self._x0   # first input the next output needs
        if keep > 0:
            self._x, self._x0 = self._x[keep:], self._x0 + keep
        return out.astype(np.float32)


def load_wav(path: Path) -> Audio:
    with wave.open(str(path), "rb") as wav:
        raw = wav.readframes(wav.getnframes())
        rate = wav.getframerate()
    return Audio(np.frombuffer(raw, "<i2").astype(np.float32) / 32767.0, rate)
