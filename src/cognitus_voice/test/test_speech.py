"""Speaker drives one persistent Piper process; a small fake ``piper`` stands in for the binary.

The fake follows the binary's ``--json-input`` protocol: one JSON line in, the WAV written to ``output_file``, its path
printed on one line.  Each sentence becomes ``100 * len(text)`` samples of a constant tone followed by
``--sentence_silence`` seconds of zeros, so a result's length shows which request it answers.  ``CRASH`` in the text
makes it exit, ``HANG`` makes it stop answering.  The last test runs the real binary when it is installed.
"""

import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from cognitus_voice import speech
from cognitus_voice.speech import Speaker, load_wav

RATE = 16000
FAKE = '''#!{python}
import json, os, sys, time, wave
args = sys.argv[1:]
opt = lambda name: args[args.index(name) + 1]
assert "--json-input" in args and os.path.isfile(opt("--model")) and os.path.isfile(opt("--config"))
with open(os.environ["FAKE_PIPER_STARTS"], "a") as log:
    log.write(json.dumps(args) + "\\n")
silence = int(float(opt("--sentence_silence")) * {rate})
for line in sys.stdin:
    request = json.loads(line)
    text = request["text"]
    if "CRASH" in text:
        sys.stderr.write("fake piper: crashed on purpose\\n")
        sys.exit(3)
    if "HANG" in text:
        time.sleep(30)
    pcm = b"\\x00\\x10" * (100 * len(text)) + b"\\x00\\x00" * silence
    with wave.open(request["output_file"], "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate({rate}); w.writeframes(pcm)
    print(request["output_file"], flush=True)
'''


@pytest.fixture
def voice(tmp_path, monkeypatch):
    """A voice folder with a fake binary at ``bin/piper``; returns the voice path."""
    (tmp_path / "bin").mkdir()
    fake = tmp_path / "bin" / "piper"
    fake.write_text(FAKE.format(python=sys.executable, rate=RATE))
    fake.chmod(0o755)
    model = tmp_path / "voice.onnx"
    model.write_bytes(b"onnx")
    Path(f"{model}.json").write_text(json.dumps({"audio": {"sample_rate": RATE}}))
    monkeypatch.setenv("FAKE_PIPER_STARTS", str(tmp_path / "starts.log"))
    monkeypatch.delenv(speech.PIPER_BIN_ENV, raising=False)
    return model


def starts(model: Path):
    log = model.parent / "starts.log"
    return [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []


def test_one_process_serves_every_sentence_and_trims_the_last_pause(voice):
    speaker = Speaker(str(voice), "none", length_scale=1.1, sentence_pause_s=0.25)
    texts = ["Hello.", "I can see a cup on the table.", "Ready."]
    audios = [speaker.synthesize(t) for t in texts]
    assert [a.samples.size for a in audios] == [100 * len(t) for t in texts]
    assert all(a.sample_rate == RATE for a in audios)
    assert np.allclose(audios[0].samples, 0x1000 / 32767.0)
    args = starts(voice)
    assert len(args) == 1                                          # the voice is loaded once
    assert args[0][args[0].index("--length_scale") + 1] == "1.1"
    assert not list(speaker._workdir.glob("*.wav"))                # answered WAVs are removed
    speaker.close()


def test_a_sentence_in_fixed_words_is_synthesised_once_and_kept(voice):
    speaker = Speaker(str(voice), "none", cache_bytes=10_000)
    first = speaker.synthesize("I'm listening.", keep=True)
    speaker.close()                                            # a kept sentence needs no Piper at all
    assert speaker.synthesize("I'm listening.", keep=True) is first and len(starts(voice)) == 1
    assert speaker.synthesize("Where is it?") is not speaker.synthesize("Where is it?")   # not kept: said afresh
    long = speaker.synthesize("x" * 60, keep=True)               # 24 kB of audio: over the budget, not kept
    assert speaker.synthesize("x" * 60, keep=True) is not long
    speaker.synthesize("a" * 20, keep=True)                      # 8 kB: the oldest kept sentence (5.6 kB) goes
    assert speaker.synthesize("I'm listening.", keep=True) is not first
    speaker.close()


def test_line_breaks_are_spoken_as_one_request(voice):
    audio = Speaker(str(voice), "none").synthesize("first part\nsecond   part")
    assert audio.samples.size == 100 * len("first part second part")


def test_empty_text_gives_empty_audio(voice):
    audio = Speaker(str(voice), "none").synthesize("  \n ")
    assert audio.samples.size == 0 and audio.sample_rate == RATE and audio.duration_s == 0.0


def test_robot_effect_is_applied(voice):
    audio = Speaker(str(voice), "subtle").synthesize("a sentence long enough to filter")
    assert audio.samples.dtype == np.float32 and 0.0 < np.max(np.abs(audio.samples)) <= 0.9 + 1e-6


def test_concurrent_callers_get_their_own_answers(voice):
    speaker = Speaker(str(voice), "none")
    results, errors = {}, []

    def talk(i):
        try:
            for j in range(5):
                text = "x" * (1 + i * 5 + j)
                results[text] = speaker.synthesize(text).samples.size
        except Exception as exc:  # surfaced by the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=talk, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(results) == 40 and all(n == 100 * len(text) for text, n in results.items())
    assert len(starts(voice)) == 1


def test_crash_raises_with_piper_message_and_next_sentence_restarts(voice):
    speaker = Speaker(str(voice), "none")
    speaker.synthesize("warm up")
    with pytest.raises(RuntimeError, match="exited with code 3.*crashed on purpose"):
        speaker.synthesize("CRASH now")
    assert speaker.synthesize("again").samples.size == 500
    assert len(starts(voice)) == 2


def test_hung_piper_is_killed_after_the_timeout(voice, monkeypatch):
    monkeypatch.setattr(speech, "SYNTHESIS_TIMEOUT_S", 0.5)
    speaker = Speaker(str(voice), "none")
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="Piper"):
        speaker.synthesize("HANG")
    assert time.monotonic() - t0 < 10
    assert speaker.synthesize("fine").samples.size == 400


def test_close_stops_the_process_and_removes_its_folder(voice):
    speaker = Speaker(str(voice), "none")
    speaker.load()
    proc, workdir = speaker._proc, speaker._workdir
    speaker.close()
    assert proc.poll() is not None and not workdir.exists()


def test_missing_binary_is_a_clear_error(voice):
    (voice.parent / "bin" / "piper").unlink()
    with pytest.raises(FileNotFoundError, match="Piper binary not found .*bin.*COGNITUS_PIPER_BIN"):
        Speaker(str(voice)).synthesize("hello")


def test_missing_voice_is_a_clear_error(voice):
    Path(f"{voice}.json").unlink()
    with pytest.raises(FileNotFoundError, match=r"voice file missing: .*voice\.onnx\.json"):
        Speaker(str(voice)).load()


def test_binary_from_environment(voice, tmp_path, monkeypatch):
    elsewhere = tmp_path / "opt" / "piper"
    elsewhere.parent.mkdir()
    (voice.parent / "bin" / "piper").rename(elsewhere)
    monkeypatch.setenv(speech.PIPER_BIN_ENV, str(elsewhere))
    assert Speaker(str(voice), "none").synthesize("hi").samples.size == 200


REPO = Path(__file__).resolve().parents[3]
REAL_VOICE = REPO / "models" / "piper" / "en_US-ryan-medium.onnx"


@pytest.mark.parametrize("rate_in", [48000, 44100, 16000])
def test_a_stream_resampled_in_blocks_is_the_whole_signal_resampled(rate_in):
    rng = np.random.default_rng(0)
    signal = rng.standard_normal(rate_in // 2).astype(np.float32)
    stream, out, at = speech.StreamResampler(rate_in, RATE), [], 0
    for size in rng.integers(1, 3000, 60):                       # blocks of any size, a single sample too
        out.append(stream.feed(signal[at:at + size]))
        at += size
    streamed, whole = np.concatenate(out), speech.resample(signal, rate_in, RATE)
    assert len(whole) - 10 <= len(streamed) <= len(whole)     # all but the last 0.6 ms (the filter's lag)
    assert np.allclose(streamed, whole[:len(streamed)], atol=1e-5)


@pytest.mark.skipif(not (os.environ.get(speech.PIPER_BIN_ENV) or (REAL_VOICE.parent / "bin" / "piper").is_file())
                    or not REAL_VOICE.is_file(), reason="Piper binary or ryan-medium voice not installed")
def test_real_piper(tmp_path):
    speaker = Speaker(str(REAL_VOICE), "subtle")
    audio = speaker.synthesize("I can see a cup on the table. It is next to the bowl.")
    assert audio.sample_rate == 22050 and 2.0 < audio.duration_s < 8.0
    audio.write_wav(tmp_path / "s.wav")
    assert load_wav(tmp_path / "s.wav").samples.size == audio.samples.size
    speaker.close()


def test_a_long_sentence_is_cut_at_its_commas_into_a_short_first_part_and_longer_ones():
    said = "I see a bed, a doll, a pot, a door with a handle, and a bookshelf with a pot."
    assert speech.parts(said) == ["I see a bed,", "a doll, a pot, a door with a handle,", "and a bookshelf with a pot."]
    assert " ".join(speech.parts(said)) == said
    assert speech.parts("Yes, I see it.") == ["Yes, I see it."]                  # nothing short stands alone
    assert speech.parts("It costs 1,000 pounds, they say.") == ["It costs 1,000 pounds, they say."]
    assert speech.parts("The cup is on the table.") == ["The cup is on the table."]
