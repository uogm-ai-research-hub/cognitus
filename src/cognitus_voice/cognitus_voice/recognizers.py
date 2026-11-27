"""Speech recognition: faster-whisper, ``transcribe(samples, full) -> Heard`` on 16 kHz mono float32 audio.

``model`` is a CTranslate2 folder; it runs on the GPU in float16 when CTranslate2 was built with CUDA and sees one
(``device`` auto; the robot's installer builds it so: the CPU, saturated by perception and motion, took 5-6 s a
sentence), else int8 on the CPU; ``compute_type`` another CTranslate2 type (int8_float16 holds a large model's weights
in half the memory of float16).  A full decoding is a beam search biased towards the object names and the wake phrase
(hotwords); a light one is greedy and only long enough for the wake phrase.  small.en was chosen by measurement over
larger Whisper models, Moonshine v2 and NVIDIA's Canary and Parakeet; the contestants stay
with the trial that measured them, outside this package.

What Whisper writes comes with its own probability that the audio held no speech: over noise it writes words too
(its prompt, "COGNITUS", over household noise; names over a stranger's speech), and those are not taken for speech
(:attr:`Heard.speech`, ``NO_SPEECH``).
"""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from typing import Sequence

import numpy as np

RATE = 16000
# Tokens a transcript may have: a 15 s utterance needs about 60; a recogniser stuck in a loop ("light, light, ...",
# seen after steady noise) stops here instead of decoding for a minute.
MAX_TOKENS = 96
# Tokens of a light decoding: "Hey Kogi," and a word or two before it take up to about 10.
WAKE_TOKENS = 16
# Whisper's no-speech probability above which what it wrote is not speech.  Measured on the robot (2026-10-10):
# in the light decoding, a speaker's 12 recorded wake sentences and 28
# other sentences at 2 m scored 0.003-0.065; its prompt's "COGNITUS" written over 20 minutes of household noise
# (DEMAND: 78 false wakes an hour) 0.55-0.66; its wake words over 5.4 h of LibriSpeech that never says them 0.33-0.49.
# At 0.2 all 12 wakes were caught and none of the false ones.  In the full decoding, 2,382 LibriSpeech utterances
# (up to 15 s) scored at most 0.16 (none lost), and all 115 sounds cut from the household noise more than 0.2.
NO_SPEECH = 0.2


@dataclass(frozen=True)
class Heard:
    text: str                   # what Whisper wrote ("" for nothing)
    no_speech: float            # its probability that the audio held no speech (its segments' highest; 1 for none)
    complete: bool = True       # it read the audio to its end (not cut by its token cap)

    @property
    def speech(self) -> str:
        """The text, when Whisper itself takes the audio for speech; "" otherwise."""
        return self.text if self.no_speech <= NO_SPEECH else ""


class Whisper:
    def __init__(self, model: str, threads: int, hotwords: Sequence[str], wake_words: str, device: str = "auto",
                 compute_type: str = "auto"):
        # ctranslate2 imports torch when it is installed, only to convert models; blocking it keeps 0.3 GB of
        # torch and CUDA libraries out of this process (measured on the robot)
        sys.modules.setdefault("torch", None)
        import ctranslate2
        from faster_whisper import WhisperModel
        if device == "auto":
            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        self.device = device
        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "int8"
        self.model = WhisperModel(model, device=device, compute_type=compute_type, cpu_threads=threads)
        self.hotwords = ", ".join([wake_words] + list(hotwords))
        self.wake_words = wake_words
        list(self.model.transcribe(np.zeros(RATE, np.float32), language="en", beam_size=1)[0])  # warm-up
        # loading reads the whole model file into buffers it frees at once, but the C allocator keeps them: give them
        # back (large-v3-turbo: 2.3 GB resident after loading, 0.6 GB after this; measured on the robot)
        if sys.platform.startswith("linux"):
            ctypes.CDLL("libc.so.6").malloc_trim(0)

    def transcribe(self, samples: np.ndarray, full: bool) -> Heard:
        """Full: beam search biased towards the object names; light: greedy, only far enough for the wake
        phrase, without the temperature fallback's re-decoding."""
        if full:
            # one pass, no temperature fallback: on a speaker's 45 read sentences it changed no word (84 errors in
            # 280 either way), while on babble it decoded up to six times (10 s against 2.5 s, 2026-10-09)
            cap = MAX_TOKENS
            segments, _ = self.model.transcribe(samples, language="en", beam_size=5, temperature=0.0, vad_filter=True,
                                                hotwords=self.hotwords, condition_on_previous_text=False,
                                                max_new_tokens=cap)
        else:
            cap = WAKE_TOKENS
            segments, _ = self.model.transcribe(samples, language="en", beam_size=1, temperature=0.0,
                                                vad_filter=True, hotwords=self.wake_words,
                                                condition_on_previous_text=False, without_timestamps=True,
                                                max_new_tokens=cap)
        segments = list(segments)
        return Heard(" ".join(s.text.strip() for s in segments).strip(),
                     max((float(s.no_speech_prob) for s in segments), default=1.0),
                     all(len(s.tokens) < cap for s in segments))
