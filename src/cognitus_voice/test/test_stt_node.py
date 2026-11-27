"""Speech recognition spends its full decoding where the words matter, drops talk that waited too long, hears "stop"
and lets a person cut the robot short, with ROS, the microphone and the recogniser replaced by small stand-ins."""

import importlib
import json
import sys
import time
import types

import numpy as np
import pytest

from cognitus_voice.recognizers import Heard

SAID = {0.1: "Hey Kogi, where is the cup?", 0.2: "Nice weather today, isn't it?", 0.3: "Kogi stop",
        0.4: "I'm turning toward the chair now. Stop!", 0.5: "toaster, toaster, toaster, toaster, toaster",
        0.6: "COGNITUS", 0.7: "Stop"}
NO_SPEECH = {0.6: 0.6, 0.7: 0.5}   # Whisper writing its prompt over noise, and a "stop" it doubts (said in noise)


class Message:
    def __init__(self, data=None, **fields):
        self.data = data
        self.__dict__.update(fields)


class Publisher:
    def __init__(self):
        self.sent = []

    def publish(self, msg):
        self.sent.append(msg.data)


class Node:
    def __init__(self, name):
        self.params, self.subs, self.pubs, self.publishers = {}, {}, {}, {}

    def declare_parameter(self, name, default):
        # no microphone; no cleaner (its own test below sets one): the stand-in recogniser reads the samples as given
        self.params[name] = {"microphone": False, "noise_suppression": 0, "auto_gain_dbfs": 0}.get(name, default)

    def get_parameter(self, name):
        return types.SimpleNamespace(value=self.params[name])

    def create_publisher(self, kind, topic, qos):
        return self.pubs.setdefault(topic, Publisher())

    def create_subscription(self, kind, topic, callback, qos):
        self.subs[topic] = callback

    def create_timer(self, period, callback):
        return None

    def count_publishers(self, topic):
        return self.publishers.get(topic, 1)

    logged: list = []

    def get_logger(self):
        log = self.logged.append
        return types.SimpleNamespace(info=log, warning=log, error=log)


class Model:
    """faster-whisper: a full decoding (beam search) writes the whole sentence, a light one its first words."""

    calls: list = []

    def __init__(self, path, **kwargs):
        pass

    def transcribe(self, samples, **options):
        key = round(float(samples[0]), 3)
        text = SAID.get(key, "")
        if text:
            Model.calls.append("full" if options["beam_size"] > 1 else "light")
        words = text.split()
        cut = options["beam_size"] == 1 and len(words) > 3          # a light decoding reads the first words only
        text = " ".join(words[:3]) if cut else text
        tokens = [0] * (options["max_new_tokens"] if cut else len(words))
        return ([types.SimpleNamespace(text=text, tokens=tokens, no_speech_prob=NO_SPEECH.get(key, 0.01))]
                if text else []), None


@pytest.fixture
def stt(monkeypatch):
    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)

    kind = lambda name: type(name, (Message,), {})  # noqa: E731
    module("rclpy", ok=lambda: True)
    module("rclpy.node", Node=Node)
    module("rclpy.qos", DurabilityPolicy=types.SimpleNamespace(TRANSIENT_LOCAL=1),
           ReliabilityPolicy=types.SimpleNamespace(RELIABLE=1), QoSProfile=lambda **k: k)
    module("std_msgs")
    module("std_msgs.msg", Bool=kind("Bool"), Empty=kind("Empty"), String=kind("String"))
    module("cognitus_msgs")
    module("cognitus_msgs.msg", SpeechAudio=kind("SpeechAudio"))
    module("faster_whisper", WhisperModel=Model)
    monkeypatch.setitem(sys.modules, "torch", None)              # the node blocks torch; undone afterwards
    monkeypatch.delitem(sys.modules, "cognitus_voice.stt_node", raising=False)
    node_module = importlib.import_module("cognitus_voice.stt_node")
    Model.calls = []
    node = node_module.STTNode()
    node.subs["/cognitus/robot/active"](Message(True))       # activated: the microphone's words are decoded
    node.module = node_module
    yield node
    sys.modules.pop("cognitus_voice.stt_node", None)


ROBOT_SAYS = "Let me have a look around the room."


def say(node, said, ago=0.0, topic="/cognitus/heard", over_robot=""):
    """An utterance heard ``ago`` s ago; ``over_robot``: what the robot was saying meanwhile."""
    node._jobs.put((node.pubs[topic], np.full(16000, said, np.float32), time.monotonic() - ago, 0, over_robot))


def wait_for(condition, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end and not condition():
        time.sleep(0.01)
    return condition()


def test_outside_a_conversation_only_an_utterance_with_the_wake_phrase_is_decoded_fully(stt):
    heard = stt.pubs["/cognitus/heard"].sent
    say(stt, 0.2)
    assert wait_for(lambda: len(heard) == 1)
    assert heard == ["Nice weather today,"] and Model.calls == ["light"]
    say(stt, 0.1)
    assert wait_for(lambda: len(heard) == 2)
    assert heard[1] == "Hey Kogi, where is the cup?" and Model.calls == ["light", "light", "full"]


def test_words_whisper_writes_over_what_it_takes_for_no_speech_are_not_heard(stt):
    heard = stt.pubs["/cognitus/heard"].sent
    stt.subs["/cognitus/robot/active"](Message(False))      # asleep: its prompt's "COGNITUS" over noise wakes nothing
    say(stt, 0.6)
    say(stt, 0.1)                                            # (a marker: the wake phrase said)
    assert wait_for(lambda: len(heard) == 1) and heard == ["Hey Kogi, where is the cup?"]


def test_a_stop_whisper_doubts_is_still_a_stop_while_the_robot_may_move_but_no_sentence(stt):
    stops, heard = stt.pubs["/cognitus/motion/stop"].sent, stt.pubs["/cognitus/heard"].sent
    stt.subs["/cognitus/motion/governor"](Message(json.dumps({"enabled": True, "active": True})))
    say(stt, 0.7)
    say(stt, 0.2)                                            # (a marker: read to its end while moving)
    assert wait_for(lambda: len(heard) == 1) and stops == [True] and heard == ["Nice weather today, isn't it?"]


def test_in_a_conversation_and_while_onboarding_asks_every_word_is_decoded(stt):
    heard = stt.pubs["/cognitus/heard"].sent
    stt.subs["/cognitus/conversation"](Message(json.dumps({"awake": True, "wake_phrase": "Hey Kogi"})))
    say(stt, 0.2)
    assert wait_for(lambda: len(heard) == 1) and Model.calls == ["full"]
    stt.subs["/cognitus/conversation"](Message(json.dumps({"awake": False, "wake_phrase": "Hey Kogi"})))
    stt.subs["/cognitus/onboarding/state"](Message(json.dumps({"phase": "onboarding", "question": {"step": "name"}})))
    say(stt, 0.2)
    assert wait_for(lambda: len(heard) == 2) and Model.calls == ["full", "full"]


def test_talk_that_waited_too_long_is_dropped_but_a_simulated_question_never(stt):
    say(stt, 0.2, ago=stt.module.STALE_S + 1)
    say(stt, 0.1, ago=stt.module.STALE_S + 1, topic="/cognitus/question")
    assert wait_for(lambda: stt.pubs["/cognitus/question"].sent)
    assert stt.pubs["/cognitus/question"].sent == ["Hey Kogi, where is the cup?"]
    assert not stt.pubs["/cognitus/heard"].sent and Model.calls == ["full"]


class Recogniser:
    """A recogniser recording what it is given."""

    def __init__(self):
        self.given = []

    def transcribe(self, samples, full):
        self.given.append((len(samples), full))
        return Heard(SAID.get(round(float(samples[0]), 3), ""), 0.01)


def test_a_cleaner_learns_from_the_room_before_the_utterance_which_is_then_dropped(stt):
    heard = stt.pubs["/cognitus/heard"].sent
    cleaned = []
    stt.cleaner = type("Cleaner", (), {"clean": lambda self, s, lead: cleaned.append((len(s), lead)) or s[lead:]})()
    stt.recognizer = Recogniser()
    room = np.zeros(4000, np.float32)
    stt._jobs.put((stt.heard_pub, np.concatenate([room, np.full(16000, 0.2, np.float32)]), time.monotonic(), 4000,
                   False))
    assert wait_for(lambda: len(heard) == 1) and cleaned == [(20000, 4000)]
    assert stt.recognizer.given == [(16000, False)]      # the utterance alone, read lightly (it has no wake phrase)


def test_stop_is_heard_while_the_robot_may_move_even_over_its_own_voice_and_stops_it_first(stt):
    stops, heard = stt.pubs["/cognitus/motion/stop"].sent, stt.pubs["/cognitus/heard"].sent
    say(stt, 0.3)                                            # motion is off: "Kogi stop" is only a sentence
    assert wait_for(lambda: len(heard) == 1) and stops == []
    governor = stt.subs["/cognitus/motion/governor"]
    governor(Message(json.dumps({"enabled": True, "active": True, "reason": "moving"})))
    say(stt, 0.3)                                            # with or without the name
    assert wait_for(lambda: len(heard) == 2) and stops == [True]
    say(stt, 0.4, over_robot=ROBOT_SAYS)                     # heard over the robot's own voice
    assert wait_for(lambda: len(stops) == 2)
    say(stt, 0.3, ago=stt.module.STALE_S + 1)                # waited too long: a late stop still stops the robot
    assert wait_for(lambda: len(stops) == 3)
    time.sleep(0.1)
    assert len(heard) == 2                                   # checked for "stop" only, never passed on as speech
    governor(Message(json.dumps({"enabled": True, "active": False, "reason": "not activated"})))
    say(stt, 0.3)
    assert wait_for(lambda: len(heard) == 3) and len(stops) == 3


def test_the_microphone_stays_open_while_the_robot_speaks_only_when_it_may_move(stt):
    stt._speaking = True
    assert stt._robot_audible()                              # deaf to itself as before ...
    stt.subs["/cognitus/motion/governor"](Message(json.dumps({"enabled": True, "active": True})))
    assert stt._motion_on                                    # ... but the listening loop keeps listening now


def test_over_the_robot_only_the_wake_phrase_or_stop_cuts_in_and_only_with_its_voice_cancelled(stt):
    heard, cuts = stt.pubs["/cognitus/heard"].sent, stt.pubs["/cognitus/speech/stop"].sent
    stt.subs["/cognitus/conversation"](Message(json.dumps({"awake": True})))
    say(stt, 0.1, over_robot=ROBOT_SAYS)               # the robot's voice not cancelled: it may be the robot itself
    say(stt, 0.2)                                      # (a marker: everything before it was handled)
    assert wait_for(lambda: len(heard) == 1) and heard == ["Nice weather today, isn't it?"] and cuts == []
    stt.echo_cancelled = True
    Model.calls.clear()
    say(stt, 0.2, over_robot=ROBOT_SAYS)               # a sentence over the robot: read lightly, not taken
    say(stt, 0.1, over_robot=ROBOT_SAYS)               # the wake phrase over the robot: it cuts in, and is taken
    assert wait_for(lambda: len(heard) == 2) and heard[1] == "Hey Kogi, where is the cup?" and len(cuts) == 1
    assert Model.calls == ["light", "light", "full"]
    say(stt, 0.3, over_robot="Kogi can stop and look.")   # "Kogi stop": the robot's own words through the canceller
    say(stt, 0.2)
    assert wait_for(lambda: len(heard) == 3) and len(cuts) == 1
    say(stt, 0.3, over_robot=ROBOT_SAYS)               # "Kogi stop" over another sentence: a person
    assert wait_for(lambda: len(heard) == 4) and len(cuts) == 2


class Microphone:
    """sounddevice at 48 kHz: ``blocks`` blocks of silence, ``before(k)`` called before block k, then the node closes."""

    def __init__(self, node, blocks, before):
        self.node, self.blocks, self.before, self.read_blocks = node, blocks, before, 0

    def query_devices(self, device, kind):
        return {"default_samplerate": 48000.0, "name": "a test microphone"}

    def InputStream(self, **kwargs):  # noqa: N802 (sounddevice's name)
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, frames):
        self.before(self.read_blocks)
        self.read_blocks += 1
        if self.read_blocks == self.blocks:
            self.node._closing.set()
        return np.zeros((frames, 1), np.float32), False


def test_the_stop_model_hears_16_khz_while_the_robot_may_move_or_speaks_with_its_voice_cancelled(stt, monkeypatch):
    fed, stops, cuts = [], stt.pubs["/cognitus/motion/stop"].sent, stt.pubs["/cognitus/speech/stop"].sent
    stt.stop_words = type("StopWords", (), {
        "feed": lambda self, samples: fed.append(len(samples)) or (["stop"] if len(fed) == 4 else []),
        "reset": lambda self: fed.append("reset")})()
    governor = stt.subs["/cognitus/motion/governor"]
    steps = {2: lambda: governor(Message(json.dumps({"enabled": True, "active": True}))),
             5: lambda: governor(Message(json.dumps({"enabled": True, "active": False}))),
             6: lambda: setattr(stt, "_speaking", True),                   # the robot speaks, its voice not cancelled
             8: lambda: (setattr(stt, "echo_cancelled", True),            # ... and cancelled, a sentence sounding
                         stt.subs["/cognitus/speaker/sounding"](Message(text=ROBOT_SAYS, duration_s=5.0)))}
    monkeypatch.setitem(sys.modules, "sounddevice", Microphone(stt, 10, lambda k: steps.get(k, lambda: None)()))
    stt._listen_loop()
    # idle: nothing; moving (blocks 2-4): from a fresh start, 50 ms at 16 kHz a block (less the filter's 0.6 ms lag
    # at first); not moving, speaking uncancelled: nothing; speaking cancelled (blocks 8-9): from a fresh start again
    assert fed == ["reset", 790, 800, 800, "reset", 790, 800]
    assert stops == [True] and cuts == []              # "stop" while moving and silent: the wheels stop, nothing to cut


def test_echo_cancelled_the_robot_is_over_a_voice_only_while_a_sentence_sounds(stt):
    stt.echo_cancelled = True
    stt.subs["/cognitus/speaking"](Message(True))            # the floor claimed: synthesis, silence
    assert not stt._robot_audible()
    stt.subs["/cognitus/speaker/sounding"](Message(text=ROBOT_SAYS, duration_s=2.0))
    assert stt._robot_audible() and stt._sounding_text == ROBOT_SAYS
    stt.subs["/cognitus/speaking"](Message(False))           # drained: a quick reply now is a person's
    assert not stt._robot_audible()
    stt.echo_cancelled = False                               # without the canceller: deaf until the guard is over
    assert stt._robot_audible()


class ScriptedVoice:
    """The voice-activity detector as the listening loop uses it: one event per block, an utterance at the end."""

    lead, calibrated = 0, True

    def __init__(self, *args, **kwargs):
        self.events = ["start", None, None, None, "end"]

    def feed(self, block, listening=True):
        event = self.events.pop(0) if self.events else None
        return event, (np.full(16000, 0.2, np.float32) if event == "end" else None)

    def describe(self):
        return "scripted"


def test_a_voice_that_starts_over_the_robot_is_said_to_be_a_person_only_once_the_robot_is_quiet(stt, monkeypatch):
    persons = stt.pubs["/cognitus/person_speaking"].sent
    monkeypatch.setattr(stt.module, "VoiceActivity", ScriptedVoice)
    stt.echo_cancelled = True
    stt.subs["/cognitus/speaking"](Message(True))
    stt.subs["/cognitus/speaker/sounding"](Message(text=ROBOT_SAYS, duration_s=2.0))
    quiet = {2: lambda: stt.subs["/cognitus/speaking"](Message(False))}   # the robot stops in block 2
    seen = []
    monkeypatch.setitem(sys.modules, "sounddevice", Microphone(stt, 6, lambda k: (seen.append(list(persons)),
                                                                                    quiet.get(k, lambda: None)())))
    stt._listen_loop()
    assert seen[1] == [] and persons == [True, False]      # not while it sounded; once it was quiet, and the end
    job = stt._jobs.queue[-1] if not stt._jobs.empty() else None
    assert job is None or job[4] == ROBOT_SAYS              # the utterance carries what the robot said over it


def test_a_governor_that_dies_without_its_last_word_leaves_no_motion(stt):
    stt.subs["/cognitus/motion/governor"](Message(json.dumps({"enabled": True, "active": True})))
    assert stt._motion_on
    stt.publishers["/cognitus/motion/governor"] = 0
    stt._governor_alive()
    assert not stt._motion_on


def test_asleep_only_the_wake_phrase_is_heard_and_nothing_else_is_kept(stt):
    heard = stt.pubs["/cognitus/heard"].sent
    stt.subs["/cognitus/robot/active"](Message(False))           # Sleep
    del stt.logged[:]
    say(stt, 0.2)                                                # "Nice weather today,": looked at, dropped
    assert wait_for(lambda: Model.calls == ["light"]) and wait_for(lambda: stt._jobs.empty())
    time.sleep(0.1)
    assert not any("Nice weather" in str(line) for line in stt.logged)       # what was not for it is not kept
    say(stt, 0.2, topic="/cognitus/question")                    # a simulated question still is decoded
    assert wait_for(lambda: len(stt.pubs["/cognitus/question"].sent) == 1)
    say(stt, 0.1)                                                # "Hey Kogi, ...": it goes on, and wakes the robot
    assert wait_for(lambda: len(heard) == 1)
    assert heard == ["Hey Kogi, where is the cup?"] and Model.calls == ["light", "full", "light", "full"]


def test_the_recognisers_hint_words_over_noise_are_no_sentence(stt):
    repetitive = sys.modules["cognitus_voice.stt_node"].repetitive
    hints = {"cup", "toaster", "laptop", "handbag", "paper towel"}
    for loop in ("toaster, toaster, toaster, toaster, toaster", "laptop, handbag, cup, cup, paper towel, toaster",
                 "light, light, light, light, light, light, light, on"):
        assert repetitive(loop, hints), loop
    for said in ("a cup, a bowl and a plate", "keys, phone, wallet", "Hey Kogi, where is the cup?", "no, no, I said cup"):
        assert not repetitive(said, hints), said


def test_while_the_robot_may_move_noise_and_babble_loops_cost_one_light_decoding(stt):
    stt.subs["/cognitus/motion/governor"](Message(json.dumps({"enabled": True, "active": True, "reason": "moving"})))
    Model.calls.clear()
    say(stt, 0.9)                                            # motor noise: the recogniser finds nothing in it
    say(stt, 0.5)                                            # babble: its own loop over the hint words
    say(stt, 0.4)                                            # speech: read to its end, its late "stop" found
    assert wait_for(lambda: len(stt.pubs["/cognitus/motion/stop"].sent) == 1)
    assert Model.calls == ["light", "light", "full"]


def test_a_change_of_the_sound_servers_devices_reopens_the_microphone_on_what_is_there(stt, monkeypatch):
    changes = iter(["", "gone", "back"])
    monkeypatch.setattr(stt.module.pulse, "changed", lambda kind, reload=False: next(changes))
    monkeypatch.setenv("PULSE_SOURCE", "alsa_input.usb")
    stt.echo_cancelled = True
    stt._audio_changed.set()
    stt._audio_change()                                             # nothing that concerns it: the stream stays
    assert not stt._audio_changed.is_set() and stt.echo_cancelled
    with pytest.raises(stt.module._Reopen):
        stt._audio_change()                                         # the canceller went: half duplex on the master
    assert not stt.echo_cancelled
    monkeypatch.setenv("PULSE_SOURCE", "kogi_mic_ec")
    with pytest.raises(stt.module._Reopen):
        stt._audio_change()                                         # loaded again: listened on, full duplex
    assert stt.echo_cancelled and "back" in stt.logged[-1]
