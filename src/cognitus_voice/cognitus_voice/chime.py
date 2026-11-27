"""The activation sound: a rising A-major shimmer of soft bells over a swell of air, resolving into a bright chord.

Synthesised here (no audio file) and played by the TTS node the moment Activate is pressed, before the robot
introduces itself: the robot's speaker starts at once, where the screen's browser needs seconds to open a sound
stream.  Pitches stay above ~200 Hz (the LIMO Pro's small speaker plays no deep notes); about 3.4 s long.
"""

from __future__ import annotations

import numpy as np

from .speech import Audio

FLOOR = 1e-4            # exponential ramps start and end here (as Web Audio's do)


def _envelope(n: int, rate: int, t0: float, attack: float, hold: float, release: float, peak: float) -> np.ndarray:
    """Exponential attack to ``peak``, a hold, an exponential release; zero outside."""
    t = np.arange(n) / rate - t0
    env = np.zeros(n)
    up = (t >= 0) & (t < attack)
    env[up] = FLOOR * (peak / FLOOR) ** (t[up] / attack)
    env[(t >= attack) & (t < attack + hold)] = peak
    down = (t >= attack + hold) & (t < attack + hold + release)
    env[down] = peak * (FLOOR / peak) ** ((t[down] - attack - hold) / release)
    return env


def _tone(n: int, rate: int, freq: float, triangle: bool = False) -> np.ndarray:
    phase = 2 * np.pi * freq * np.arange(n) / rate
    if triangle:
        return (2 / np.pi) * np.arcsin(np.sin(phase))
    return np.sin(phase)


def _lowpass(x: np.ndarray, rate: int, cutoff) -> np.ndarray:
    """One-pole low-pass; ``cutoff`` a number or one value per sample."""
    a = 1 - np.exp(-2 * np.pi * np.broadcast_to(np.asarray(cutoff, float), x.shape) / rate)
    y = np.empty_like(x)
    acc = 0.0
    for i in range(len(x)):
        acc += a[i] * (x[i] - acc)
        y[i] = acc
    return y


def _reverb(x: np.ndarray, rate: int, seconds: float, mix: float, rng: np.random.Generator) -> np.ndarray:
    """A small hall: the signal convolved with decaying noise."""
    m = int(rate * seconds)
    ir = rng.uniform(-1, 1, m) * (1 - np.arange(m) / m) ** 3.2
    size = 1 << int(np.ceil(np.log2(len(x) + m)))
    wet = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(ir, size), size)[:len(x)]
    return x + mix * wet / (np.abs(wet).max() + 1e-9) * np.abs(x).max()


def activation_chime(rate: int = 44100, seconds: float = 3.4, level: float = 0.7) -> Audio:
    rng = np.random.default_rng(7)               # the same sound every time
    n = int(rate * seconds)
    x = np.zeros(n)
    t0 = 0.03
    for f, d in ((220.0, -5), (329.63, 5), (440.0, -5)):                       # a warm pad underneath
        x += _envelope(n, rate, t0, 0.45, 0.8, 1.9, 0.06) * _tone(n, rate, f * 2 ** (d / 1200), triangle=True)
    noise = rng.uniform(-1, 1, n)                                              # air that opens up
    t = np.arange(n) / rate
    sweep = np.where(t < t0 + 1.0, 300 * (3200 / 300) ** np.clip((t - t0) / 1.0, 0, 1), 3200)
    air = _lowpass(noise, rate, sweep) - _lowpass(noise, rate, sweep / 6)
    x += _envelope(n, rate, t0, 0.9, 0.0, 0.9, 0.12) * air
    for k, f in enumerate((440.0, 554.37, 659.26, 880.0, 1108.73, 1318.51)):    # the rising bells
        at = t0 + 0.1 + k * 0.1
        x += _envelope(n, rate, at, 0.01, 0.03, 1.3 + k * 0.1, 0.15) * _tone(n, rate, f)
        x += _envelope(n, rate, at, 0.006, 0.0, 0.45, 0.035) * _tone(n, rate, f * 2.01)
    for f, d in ((440.0, -4), (554.37, 4), (659.26, -4), (880.0, 4)):          # the resolving chord
        x += _envelope(n, rate, t0 + 0.8, 0.3, 0.5, 1.6, 0.05) * _tone(n, rate, f * 2 ** (d / 1200))
    x = _reverb(x, rate, 2.2, 0.45, rng)
    fade = np.ones(n)
    tail = int(0.4 * rate)
    fade[-tail:] = np.linspace(1, 0, tail) ** 2                                # ends in silence, never cut
    x *= fade
    x *= level / (np.abs(x).max() + 1e-9)
    return Audio(x.astype(np.float32), rate)
