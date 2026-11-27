"""Noise suppression and gain before speech recognition: WebRTC's audio processing (``webrtc-noise-gain``).

The suppressor learns the background as it runs, so each utterance is cleaned together with ``lead`` samples of the
room just before it (the voice-activity detector keeps them as a longer pre-roll); they are dropped afterwards.
The automatic gain brings a quiet or distant voice to ``gain_dbfs`` below full scale.  RNNoise was the other
candidate; its Python wrapper brings matplotlib and an FFmpeg audio library along, so it is not used.
"""

from __future__ import annotations

import numpy as np

RATE = 16000
CHUNK = RATE // 100          # the processor takes 10 ms of 16-bit audio at a time
LEAD_S = 1.0                 # s of room before the utterance, from which the suppressor learns the noise


class NoiseCleaner:
    def __init__(self, suppression: int, gain_dbfs: int):
        """``suppression``: 0 (off) to 4 (strongest); ``gain_dbfs``: 0 (off) or the target level, 1-31 dB below
        full scale."""
        from webrtc_noise_gain import AudioProcessor
        self._processor = lambda: AudioProcessor(int(gain_dbfs), int(suppression))   # noqa: E731

    def clean(self, samples: np.ndarray, lead: int = 0) -> np.ndarray:
        """``samples`` (16 kHz mono float32) cleaned, without their first ``lead`` samples."""
        processor = self._processor()
        pcm = (np.clip(np.asarray(samples, np.float32), -1.0, 1.0) * 32767.0).astype(np.int16)
        pcm = np.concatenate([pcm, np.zeros(-len(pcm) % CHUNK, np.int16)])
        out = b"".join(processor.Process10ms(pcm[i:i + CHUNK].tobytes()).audio for i in range(0, len(pcm), CHUNK))
        cleaned = np.frombuffer(out, np.int16).astype(np.float32) / 32767.0
        return cleaned[lead:len(samples)]
