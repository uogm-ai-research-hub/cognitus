"""Voice-activity detection for the microphone stream: speech-band level against a tracked noise floor.

A fixed level threshold does not carry from one microphone to the next: on the LIMO Pro's USB microphone the
background and a voice differ by a few dB only, far below any level that would suit a louder microphone.  The
detector therefore measures each block in the speech band (100-4000 Hz, which also drops mains hum and the
high-pitched whine of cheap USB sound cards) and calls it speech when it stands ``margin_db`` above the noise floor.
The floor follows the quiet blocks: down quickly, up slowly; an utterance that never pauses (a fan, a vacuum
cleaner) is cut at ``max_utterance_s`` and its quietest block becomes the new floor, so steady noise stops counting
as speech.  Silero VAD was measured in its place and not adopted: after its cuts small.en heard more words wrong in
eight of nine conditions (a speaker's recording, clean and with household noises added); it
stays with that trial, outside this package.
"""

from __future__ import annotations

from collections import deque
from typing import Optional, Tuple

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

SPEECH_BAND_HZ = (100.0, 4000.0)
FLOOR_DOWN = 0.3          # per quiet block: the floor drops quickly to a quieter background
FLOOR_UP = 0.02           # per quiet block: and rises slowly (about 2.5 s at 50 ms blocks)


class VoiceActivity:
    """Cuts a stream of mono float32 blocks into utterances.

    :meth:`feed` returns ``("start", None)`` when speech begins, ``("end", samples)`` when it ends after
    ``silence_s`` of quiet (the samples include ``pre_roll_s`` before the first voiced block), ``("drop", None)``
    when an utterance in progress is abandoned because listening stopped, and ``(None, None)`` otherwise.  With
    ``lead_s``, up to that much of the room before the pre-roll comes first (for a noise suppressor to learn from);
    ``lead`` is how many samples of it the last utterance has.
    """

    def __init__(self, rate: int, min_level: float = 0.002, margin_db: float = 6.0, silence_s: float = 0.8,
                 max_utterance_s: float = 15.0, pre_roll_s: float = 0.3, calibration_s: float = 0.5,
                 lead_s: float = 0.0):
        self.rate = int(rate)
        self.min_level = float(min_level)
        self.margin = 10.0 ** (float(margin_db) / 20.0)
        self.silence_s = float(silence_s)
        self.max_utterance_s = float(max_utterance_s)
        self.pre_roll_s = float(pre_roll_s) + float(lead_s)
        self._core = int(float(pre_roll_s) * self.rate)
        self.lead = 0
        self.calibration_s = float(calibration_s)
        self._sos = butter(4, SPEECH_BAND_HZ, btype="bandpass", fs=self.rate, output="sos")
        self._zi: Optional[np.ndarray] = None
        self.floor: Optional[float] = None
        self._calibrated_s = 0.0
        self._pre_roll: deque = deque()
        self._pre_roll_len = 0
        self._voiced = False
        self._silent_for = 0.0
        self._buffer: list = []
        self._length_s = 0.0
        self._quietest = float("inf")

    @property
    def calibrated(self) -> bool:
        return self._calibrated_s >= self.calibration_s

    @property
    def threshold(self) -> float:
        return max(self.min_level, (self.floor or 0.0) * self.margin)

    def describe(self) -> str:
        return f"noise floor {self.floor:.4f}, speech above {self.threshold:.4f} (speech-band RMS)"

    def level(self, block: np.ndarray) -> float:
        """RMS of the block in the speech band (the filter state carries over from the previous block)."""
        if self._zi is None:
            self._zi = sosfilt_zi(self._sos) * 0.0
        filtered, self._zi = sosfilt(self._sos, block.astype(np.float64), zi=self._zi)
        return float(np.sqrt(np.mean(filtered ** 2))) if filtered.size else 0.0

    def feed(self, block: np.ndarray, listening: bool = True) -> Tuple[Optional[str], Optional[np.ndarray]]:
        level = self.level(block)
        duration = len(block) / float(self.rate)
        if not listening:                      # the robot is talking: its own voice is neither speech nor background
            self._pre_roll.clear()
            self._pre_roll_len = 0
            return ("drop", None) if self._finish() is not None else (None, None)
        if not self.calibrated:
            self._calibrated_s += duration
            self.floor = level if self.floor is None else min(self.floor, level)
            return None, None
        if level >= self.threshold:
            event = None
            if not self._voiced:
                self._voiced, self._buffer, self._length_s = True, list(self._pre_roll), self._pre_roll_len / self.rate
                self.lead = max(0, self._pre_roll_len - self._core)
                self._quietest = float("inf")
                self._pre_roll.clear()
                self._pre_roll_len = 0
                event = "start"
            self._silent_for = 0.0
        else:
            event = None
            if self._voiced:
                self._silent_for += duration
            else:
                self.floor += (FLOOR_DOWN if level < self.floor else FLOOR_UP) * (level - self.floor)
        if not self._voiced:
            self._remember(block)
            return event, None
        self._buffer.append(block.copy())
        self._length_s += duration
        self._quietest = min(self._quietest, level)
        if self._length_s >= self.max_utterance_s:          # never paused: steady noise, not a person
            self.floor = max(self.floor, self._quietest)
            return "end", self._finish()
        if self._silent_for >= self.silence_s:
            return "end", self._finish()
        return event, None

    def _remember(self, block: np.ndarray) -> None:
        self._pre_roll.append(block.copy())
        self._pre_roll_len += len(block)
        while self._pre_roll and self._pre_roll_len - len(self._pre_roll[0]) >= self.pre_roll_s * self.rate:
            self._pre_roll_len -= len(self._pre_roll.popleft())

    def _finish(self) -> Optional[np.ndarray]:
        """Ends the utterance in progress; returns its samples, or None when there was none."""
        if not self._voiced:
            return None
        samples = np.concatenate(self._buffer) if self._buffer else np.zeros(0, np.float32)
        self._voiced, self._silent_for, self._buffer, self._length_s = False, 0.0, [], 0.0
        return samples.astype(np.float32)

