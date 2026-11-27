"""Words heard on the microphone stream by small models on the CPU, as they are said: "stop" while the robot may
move or speaks (Brain v2's listening).

This is how always-on assistants hear a word (Alexa, Google, Home Assistant): a model of about 50,000 numbers per
word reads the microphone stream in 80 ms frames through openWakeWord's runtime (its melspectrogram and Google's
speech embedding, then our classifier over the last 1.28 s), on the CPU only (0.11 s of CPU per second of audio on
the robot), and says so as the word ends, without waiting for the utterance to end and be transcribed.  "stop" needs
no second check: a false stop is the safe side.

The classifiers are trained offline (Piper's 904 speakers and Gemini voices in many
accents, openWakeWord's negative data and recipe) and kept in ``models/wakeword/``; the two feature models are
openWakeWord's own release files (``models/manifest.json``, ``models/openwakeword/``).  Only "stop" is in use: the
"Hey Kogi" model trained on synthetic voices caught 6 of a speaker's 12 wake phrases, speech recognition 12;
waking stays with speech recognition.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np

RATE = 16000
FRAME = 1280                 # 80 ms: openWakeWord's frame
REFRACTORY_S = 1.5           # one word is one detection, however many frames score above the threshold


@dataclass(frozen=True)
class Detection:
    word: str                # the model's name: "stop"
    score: float
    at_s: float              # where the word ended, in seconds of the audio fed so far


class WakeWords:
    """``feed`` 16 kHz mono float audio in blocks of any size; detections come back as their words end.
    ``model``: a factory for openWakeWord's ``Model`` (replaced in tests)."""

    def __init__(self, folder: str, features: str, threshold: float = 0.5, words=("stop",),
                 model: Optional[Callable[..., object]] = None):
        paths = [os.path.join(folder, f"{w}.onnx") for w in words]
        paths_features = [os.path.join(features, f) for f in ("melspectrogram.onnx", "embedding_model.onnx")]
        missing = [p for p in paths + paths_features if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(f"wake-word models missing: {', '.join(missing)}")
        if model is None:
            from openwakeword.model import Model as model
        self.model = model(wakeword_models=paths, inference_framework="onnx", melspec_model_path=paths_features[0],
                           embedding_model_path=paths_features[1])
        self.words = tuple(words)
        self.threshold = float(threshold)
        self._pending = np.zeros(0, np.int16)
        self._fed = 0                              # samples fed so far
        self._last: Dict[str, float] = {}          # word -> when it was last detected (s)

    def feed(self, samples: np.ndarray) -> List[Detection]:
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
        self._pending = np.concatenate([self._pending, pcm])
        found = []
        while len(self._pending) >= FRAME:
            frame, self._pending = self._pending[:FRAME], self._pending[FRAME:]
            self._fed += FRAME
            scores = self.model.predict(frame)
            now = self._fed / RATE
            for word in self.words:
                score = float(scores.get(word, 0.0))
                if score >= self.threshold and now - self._last.get(word, -1e9) > REFRACTORY_S:
                    self._last[word] = now
                    found.append(Detection(word, score, now))
        return found

    def reset(self) -> None:
        """Forget the audio fed so far (the robot spoke, or the stream restarted): the next word is a new one, however
        soon it comes in the audio fed (the refractory period keeps one word from being reported twice, and a word
        before the reset is not this one)."""
        self.model.reset()
        self._pending = np.zeros(0, np.int16)
        self._last.clear()
