"""Transcripts a recogniser loop produced are told from speech."""

import pytest

pytest.importorskip("rclpy")

from cognitus_voice.stt_node import repetitive  # noqa: E402


def test_a_looping_transcript_is_dropped_and_speech_is_kept():
    assert repetitive(", ".join(["light"] * 60))
    assert not repetitive("Hey Kogi, what is next to the microwave?")
    assert not repetitive("the cup the cup")                      # short repeats are speech
