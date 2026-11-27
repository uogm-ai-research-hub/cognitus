"""Words heard in 80 ms frames: a detection as the word ends, one however many frames score, again after a pause."""

import numpy as np
import pytest

from cognitus_voice.wakeword import FRAME, RATE, WakeWords


class Scripted:
    """openWakeWord's Model as far as WakeWords uses it: the scores of each frame, in order."""

    def __init__(self, scores, **kwargs):
        self.scores, self.frames, self.kwargs = list(scores), [], kwargs

    def predict(self, frame):
        self.frames.append(frame)
        return self.scores.pop(0) if self.scores else {}

    def reset(self):
        self.frames.clear()


def make(tmp_path, scores):
    for name in ("stop", "melspectrogram", "embedding_model"):
        (tmp_path / f"{name}.onnx").write_bytes(b"")
    built = {}

    def model(**kwargs):
        built["model"] = Scripted(scores, **kwargs)
        return built["model"]
    return WakeWords(str(tmp_path), str(tmp_path), model=model), built


def test_frames_of_80_ms_are_fed_and_a_word_is_detected_once_then_again_after_a_pause(tmp_path):
    high = {"stop": 0.9}
    words, built = make(tmp_path, [{}, high, high, high] + [{}] * 18 + [{"stop": 0.8}])
    assert built["model"].kwargs["wakeword_models"][0].endswith("stop.onnx")
    assert built["model"].kwargs["melspec_model_path"].endswith("melspectrogram.onnx")
    assert words.feed(np.zeros(FRAME // 2, np.float32)) == []            # half a frame: nothing yet
    found = words.feed(np.full(FRAME * 22 + FRAME // 2, 0.1, np.float32))
    assert [(d.word, round(d.at_s, 2)) for d in found] == [("stop", 0.16), ("stop", 1.84)]
    assert all(len(f) == FRAME and f.dtype == np.int16 for f in built["model"].frames)


def test_a_word_right_after_a_reset_is_a_new_one(tmp_path):
    high = {"stop": 0.9}
    words, _ = make(tmp_path, [high, {}, high])
    assert len(words.feed(np.zeros(FRAME, np.float32))) == 1
    words.reset()                                                    # the feed paused (the gate closed)
    words.feed(np.zeros(FRAME, np.float32))
    assert len(words.feed(np.zeros(FRAME, np.float32))) == 1         # 0.16 s of audio later, yet reported


def test_missing_models_are_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="stop.onnx"):
        WakeWords(str(tmp_path), str(tmp_path), model=lambda **k: None)


def test_the_rate_is_openwakewords():
    assert RATE == 16000 and FRAME == 1280
