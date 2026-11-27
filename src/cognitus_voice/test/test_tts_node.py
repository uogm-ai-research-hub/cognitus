"""The voice keeps what it says in fixed words, prepares the wake and goodbye replies while idle, never
synthesises a comment it would drop for a person speaking, and a Sleep cuts the sound playing within a block, the
playing thread alone touching the sound device; with ROS, Piper and the sound device replaced by small stand-ins."""

import importlib
import sys
import threading
import time
import types

import numpy as np
import pytest

from cognitus_cognition.conversation import GOODBYE_REPLIES, PERSON_SPEAKING_MAX_S, WAKE_REPLIES
from cognitus_voice.speech import Audio


class Message:
    def __init__(self, data=None, **fields):
        self.data = data
        self.__dict__.update(fields)


class Node:
    def __init__(self, name):
        self.params, self.subs = {}, {}

    def declare_parameter(self, name, default):
        self.params[name] = "none" if name == "output" else default

    def get_parameter(self, name):
        return types.SimpleNamespace(value=self.params[name])

    def create_publisher(self, kind, topic, qos):
        return types.SimpleNamespace(publish=lambda msg: None)

    def create_subscription(self, kind, topic, callback, qos):
        self.subs[topic] = callback

    def get_clock(self):
        return types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=lambda: 0))

    def get_logger(self):
        log = lambda text: None  # noqa: E731
        return types.SimpleNamespace(info=log, warning=log, error=log)


class Speaker:
    """Piper: records every synthesis and whether it was to be kept."""

    def __init__(self, voice, effect, cache_bytes=0):
        self.made = []

    def load(self):
        pass

    def synthesize(self, text, keep=False):
        self.made.append((text, keep))
        return Audio(np.zeros(16, np.float32), 16000)


@pytest.fixture
def tts(monkeypatch):
    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)

    kind = lambda name: type(name, (Message,), {})  # noqa: E731
    module("rclpy", ok=lambda: True)
    module("rclpy.node", Node=Node)
    module("rclpy.qos", QoSProfile=lambda **kw: kw, DurabilityPolicy=types.SimpleNamespace(TRANSIENT_LOCAL=1),
           ReliabilityPolicy=types.SimpleNamespace(RELIABLE=1))
    for name in ("std_msgs", "cognitus_msgs"):
        module(name)
    module("std_msgs.msg", Bool=kind("Bool"), Empty=kind("Empty"), String=kind("String"))
    module("cognitus_msgs.msg", SpeechAudio=kind("SpeechAudio"), Utterance=kind("Utterance"))
    monkeypatch.delitem(sys.modules, "cognitus_voice.tts_node", raising=False)
    node_module = importlib.import_module("cognitus_voice.tts_node")
    monkeypatch.setattr(node_module, "Speaker", Speaker)
    yield node_module.TTSNode()
    sys.modules.pop("cognitus_voice.tts_node", None)


def test_wake_and_goodbye_replies_are_prepared_and_kept(tts):
    end = time.monotonic() + 3.0
    while time.monotonic() < end and len(tts.speaker.made) < 1 + len(WAKE_REPLIES + GOODBYE_REPLIES):
        time.sleep(0.01)
    assert tts.speaker.made[1:] == [(text, True) for text in WAKE_REPLIES + GOODBYE_REPLIES]


def say(tts, kind, text):
    tts._on_utterance(sys.modules["cognitus_msgs.msg"].Utterance(kind=kind, text=text, refs=[]))


def wait_for(condition, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end and not condition():
        time.sleep(0.01)
    return condition()


def test_fixed_words_are_kept_and_a_comment_over_a_person_is_never_synthesised(tts):
    time.sleep(0.2)                                      # the replies are prepared
    before = len(tts.speaker.made)
    tts._on_person(types.SimpleNamespace(data=True))
    say(tts, "narration", "A cup stands on the table.")  # dropped before any synthesis
    say(tts, "answer", "It is on the table.")
    say(tts, "reply", "Yes? I'm all ears.")
    assert wait_for(lambda: len(tts.speaker.made) == before + 2)
    assert tts.speaker.made[before:] == [("It is on the table.", False), ("Yes? I'm all ears.", True)]
    tts._person -= PERSON_SPEAKING_MAX_S + 1.0               # its end never came: no longer taken for speech
    say(tts, "narration", "A cup stands on the table.")
    assert wait_for(lambda: len(tts.speaker.made) == before + 3)


class Recorder:
    def __init__(self):
        self.sent = []

    def publish(self, msg):
        self.sent.append(msg)


def test_the_next_sentence_is_made_while_one_sounds_and_a_cut_drops_what_was_made(tts):
    time.sleep(0.2)
    made = []
    tts.speaker.synthesize = lambda text, keep=False: (made.append(text), Audio(np.zeros(8000, np.float32), 16000))[1]
    tts.audio_pub, tts.speaking_pub = Recorder(), Recorder()
    say(tts, "answer", "The cup is on the table.")
    say(tts, "answer", "It is next to the bowl.")
    assert wait_for(lambda: len(tts.audio_pub.sent) == 1 and len(made) == 2)     # made while the first sounds
    assert [m.data for m in tts.speaking_pub.sent] == [True, True]                # the floor held between them
    assert wait_for(lambda: len(tts.audio_pub.sent) == 2)
    assert wait_for(lambda: [m.data for m in tts.speaking_pub.sent][-1] is False)
    say(tts, "answer", "Let me look around.")
    say(tts, "answer", "I see a chair.")
    assert wait_for(lambda: len(tts.audio_pub.sent) == 3 and len(made) == 4)
    tts._on_cut_in(None)                                  # "Hey Kogi" over it: what was made is dropped too
    time.sleep(0.8)
    assert [m.text for m in tts.audio_pub.sent][-1] == "Let me look around." and tts._pending == 0


def test_a_long_sentence_sounds_part_by_part_and_holds_the_floor_until_its_last_part(tts):
    time.sleep(0.2)
    made = []
    tts.speaker.synthesize = lambda text, keep=False: (made.append(text), Audio(np.zeros(4000, np.float32), 16000))[1]
    tts.audio_pub, tts.speaking_pub = Recorder(), Recorder()
    say(tts, "answer", "I see a bed, a doll, a pot, a door with a handle, and a bookshelf with a pot.")
    assert wait_for(lambda: [m.data for m in tts.speaking_pub.sent][-1:] == [False])
    assert made == ["I see a bed,", "a doll, a pot, a door with a handle,", "and a bookshelf with a pot."]
    assert [m.text for m in tts.audio_pub.sent] == made                  # each part announced as it sounds
    assert [m.data for m in tts.speaking_pub.sent] == [True, False] and tts._pending == 0


def test_everything_the_loudspeaker_plays_is_announced_to_speech_recognition(tts, tmp_path):
    time.sleep(0.2)
    tts.speaker.synthesize = lambda text, keep=False: Audio(np.zeros(1600, np.float32), 16000)
    tts.audio_pub, tts.sounding_pub = Recorder(), Recorder()
    wav = tmp_path / "question.wav"
    Audio(np.zeros(3200, np.float32), 16000).write_wav(wav)
    tts._ask(sys.modules["cognitus_voice.tts_node"].Question(str(wav), "Where is the cup?"))   # a simulated question
    tts._ask(Audio(np.zeros(800, np.float32), 16000))                                          # the activation sound
    say(tts, "answer", "It is on the table.")
    assert wait_for(lambda: len(tts.sounding_pub.sent) == 3)
    assert [(m.kind, m.text, m.duration_s) for m in tts.sounding_pub.sent] == [
        ("question", "Where is the cup?", 0.2), ("sound", "(the activation sound)", 0.05),
        ("answer", "It is on the table.", 0.1)]
    assert [m.text for m in tts.audio_pub.sent] == ["It is on the table."]     # the robot's speech: its sentence only


def played_in_thread(tts, seconds):
    """``_play`` of ``seconds`` of sound on another thread, as the worker plays; the time it took."""
    took = []
    audio = Audio(np.zeros(int(16000 * seconds), np.float32), 16000)

    def play():
        start = time.monotonic()
        tts._play(audio)
        took.append(time.monotonic() - start)

    thread = threading.Thread(target=play)
    thread.start()
    return thread, took


def test_a_sleep_cuts_the_sound_playing_within_a_block(tts):
    thread, took = played_in_thread(tts, 3.0)
    time.sleep(0.2)
    tts._on_deactivate(None)
    thread.join(1.0)
    assert not thread.is_alive() and took[0] < 0.5


class Stream:
    """A sound device stream that records which thread did what to it."""

    log: list = []

    def __init__(self, **kwargs):
        self.log.append(("open", threading.get_ident()))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.log.append(("close", threading.get_ident()))

    def write(self, block):
        time.sleep(len(block) / 48000)

    def abort(self):
        self.log.append(("abort", threading.get_ident()))


def test_the_playing_thread_alone_opens_cuts_and_closes_the_sound_stream(tts, monkeypatch):
    calls = []
    device = types.ModuleType("sounddevice")
    device.query_devices = lambda dev, kind: {"default_samplerate": 48000}
    device.OutputStream = Stream
    device.stop = lambda: calls.append("stop")           # the cross-thread stop that hung PortAudio
    monkeypatch.setitem(sys.modules, "sounddevice", device)
    tts.output, Stream.log = "speaker", []
    thread, took = played_in_thread(tts, 3.0)
    time.sleep(0.2)
    tts._on_deactivate(None)
    thread.join(1.0)
    assert not thread.is_alive() and took[0] < 0.5 and calls == []
    assert [what for what, _ in Stream.log] == ["open", "abort", "close"]
    assert len({who for _, who in Stream.log}) == 1 and Stream.log[0][1] != threading.get_ident()
