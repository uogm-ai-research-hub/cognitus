"""The activation sound: the same every time, about 3.4 s, never clipped, ending in silence."""

import numpy as np

from cognitus_voice.chime import activation_chime


def test_the_activation_sound_is_short_soft_and_ends_in_silence():
    a, b = activation_chime(16000), activation_chime(16000)
    assert np.array_equal(a.samples, b.samples)
    assert 3.3 < a.duration_s < 3.5 and a.sample_rate == 16000
    assert np.abs(a.samples).max() <= 0.71
    assert np.abs(a.samples[-100:]).max() < 1e-3
