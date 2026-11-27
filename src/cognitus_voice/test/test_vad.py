"""VoiceActivity on synthetic microphone streams: a steady background, a voice-band burst, a high whine, a fan."""

import numpy as np

from cognitus_voice.vad import VoiceActivity

RATE = 48000
BLOCK = int(0.05 * RATE)


def background(seconds, rms=0.002, seed=0):
    return np.random.default_rng(seed).normal(0.0, rms, int(seconds * RATE)).astype(np.float32)


def tone(seconds, freq, amplitude):
    t = np.arange(int(seconds * RATE)) / RATE
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def run(vad, signal, listening=None):
    """Feeds the signal block by block; returns the events as (time of the block, event, utterance length in s)."""
    events = []
    for i in range(0, len(signal) - BLOCK + 1, BLOCK):
        on = True if listening is None else listening(i / RATE)
        event, samples = vad.feed(signal[i:i + BLOCK], listening=on)
        if event:
            events.append((round(i / RATE, 2), event, None if samples is None else len(samples) / RATE))
    return events


def test_a_voice_a_few_db_above_the_background_is_one_utterance_with_its_onset():
    signal = background(4.0)
    signal[int(1.0 * RATE):int(2.0 * RATE)] += tone(1.0, 500, 0.008)      # about 9 dB above the band floor
    vad = VoiceActivity(RATE, silence_s=0.8, pre_roll_s=0.3)
    events = run(vad, signal)
    assert [e[1] for e in events] == ["start", "end"]
    assert abs(events[0][0] - 1.0) <= 0.05
    assert 0.0 < vad.floor < 0.003
    assert abs(events[1][2] - (0.3 + 1.0 + 0.8)) <= 0.1                    # pre-roll + voice + the closing pause


def test_the_background_alone_and_a_loud_whine_above_the_speech_band_are_not_speech():
    signal = background(5.0) + tone(5.0, 18600, 0.05)
    assert run(VoiceActivity(RATE), signal) == []


def test_while_the_robot_talks_nothing_is_heard_and_an_utterance_in_progress_is_dropped():
    signal = background(5.0)
    signal[int(1.0 * RATE):int(4.0 * RATE)] += tone(3.0, 500, 0.02)
    vad = VoiceActivity(RATE)
    events = run(vad, signal, listening=lambda t: t < 1.5)               # the robot starts speaking at 1.5 s
    assert [e[1] for e in events] == ["start", "drop"]
    assert vad.floor < 0.003                                             # its voice did not raise the floor


def test_steady_noise_is_cut_once_and_then_becomes_the_floor():
    vad = VoiceActivity(RATE, max_utterance_s=3.0)
    assert run(vad, background(1.0)) == []
    quiet_floor = vad.floor
    events = run(vad, background(10.0, rms=0.006, seed=1))                  # a fan switches on
    assert [e[1] for e in events] == ["start", "end"]
    assert abs(events[1][2] - 3.0) <= 0.4
    assert vad.floor > 2.5 * quiet_floor
