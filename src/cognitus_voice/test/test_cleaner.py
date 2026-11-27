"""The noise cleaner learns from the room before an utterance: the band-level detector keeps it before its pre-roll,
and the cleaner drops it after learning (a small stand-in for ``webrtc-noise-gain``)."""

import sys
import types

import numpy as np

from cognitus_voice import cleaner, vad


def package(monkeypatch, name, **attrs):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def test_the_band_level_detector_keeps_the_room_before_its_pre_roll():
    rate, block = 16000, 800
    activity = vad.VoiceActivity(rate, pre_roll_s=0.3, lead_s=0.5)
    quiet, loud = np.full(block, 0.001, np.float32), np.sin(np.arange(block) * 0.3).astype(np.float32)
    for _ in range(30):
        activity.feed(quiet)
    assert activity.feed(loud)[0] == "start"
    assert activity.lead == int(0.5 * rate)


def test_the_cleaner_processes_10_ms_chunks_and_drops_the_room_it_learnt_from(monkeypatch):
    chunks = []

    class Processor:
        def __init__(self, gain, suppression):
            self.settings = (gain, suppression)

        def Process10ms(self, audio):
            chunks.append(len(audio))
            return types.SimpleNamespace(audio=audio, is_speech=False)

    package(monkeypatch, "webrtc_noise_gain", AudioProcessor=Processor)
    samples = np.linspace(-0.5, 0.5, 1000).astype(np.float32)
    out = cleaner.NoiseCleaner(2, 31).clean(samples, lead=200)
    assert set(chunks) == {2 * cleaner.CHUNK} and len(chunks) == 7          # the last chunk padded with silence
    assert len(out) == 800 and np.allclose(out, samples[200:], atol=1e-4)
