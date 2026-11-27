"""Turns spoken questions into text for the brain.

Two inputs, one recogniser (:mod:`.recognizers`: faster-whisper, on the GPU when it can):

* ``microphone`` (robot): a voice-activity detector (:mod:`.vad`: speech-band
  level against the tracked noise floor) cuts the microphone stream into
  utterances; each one is transcribed when the speaker pauses and goes to ``/cognitus/heard``, where the brain
  decides whether it was addressed (the wake phrase "Hey Kogi", :mod:`cognitus_cognition.conversation`).
  Optionally WebRTC's noise suppression and gain clean each utterance first (:mod:`.cleaner`).
* ``/cognitus/question_audio`` (simulation): a WAV file path, published by the
  scenario player when a simulated person has finished asking.

The recogniser is biased towards common indoor object names (``hotwords``),
so they come out as the detector spells them.  Its full decoding is spent
only where the words matter: while a conversation is open
(``/cognitus/conversation``) or onboarding asks (``/cognitus/onboarding/state``),
and for every simulated question.  Otherwise only the wake phrase matters: an
utterance is decoded lightly (greedy, a few tokens, no fallback) and decoded
fully only when that finds the wake phrase; small.en's light decoding caught
12 of a speaker's 12 wake phrases, a wake-word model trained on synthetic
voices 6.  Asleep (``/cognitus/robot/active`` false) the
light decoding looks for the wake phrase alone, which wakes the robot; nothing
else heard then is kept or logged.  An utterance still
waiting after ``STALE_S`` (talk queued up behind a long decode) is dropped.
Listening pauses while ``/cognitus/speaking`` is ``True`` and for
``echo_guard_s`` after it (the end of the sentence still in the sound
server's buffer and the room), so the robot never hears itself, unless the microphone is echo-cancelled
(``COGNITUS_ECHO_CANCELLED=1``: scripts/run_stack.sh loads PulseAudio's WebRTC echo canceller, which takes the robot's
own voice down by about 23 dB): then it listens while the robot speaks, and an utterance over the robot that holds the
wake phrase or "stop" cuts the robot's sentence (``/cognitus/speech/stop``, barge-in) and is taken as said.

"Stop" is the one word heard whatever else happens, and acted on here, next to the microphone: while the robot is
activated and its motion governor runs (``/cognitus/motion/governor``, latched JSON: ``enabled`` and ``active``),
listening never pauses, and any utterance whose words hold "stop" (with or without "Kogi", :func:`is_stop`) latches
the governor's stop on ``/cognitus/motion/stop`` at once, before the brain sees it.  A small "stop" model
(``stop_model``, :mod:`.wakeword`, openWakeWord's runtime on the CPU) hears the word itself in 80 ms frames while the
robot may move, or speaks with its voice cancelled, a second path that stops the wheels (and cuts the robot's
sentence) without waiting for the utterance to end and be transcribed.  An utterance heard while the
robot spoke mixes its own voice: it is only checked for "stop", never passed on as something a person said (the
robot's own "stop" stops it too: the safe side), and so is one that waited past ``STALE_S`` (a late stop still stops
the robot).  Meanwhile an utterance the light decoding could not read to its end is decoded again to its end: a
"stop" late in a long sentence is past what it reads.  What Whisper writes over audio it takes for no speech (its
prompt copied over noise, names over a stranger's voice: :data:`.recognizers.NO_SPEECH`, measured) is not heard at
all.  Transcripts go to
``/cognitus/question`` (a simulated person always asks); ``/cognitus/person_speaking`` follows the voice
activity, so the brain does not start talking over a person.
"""

from __future__ import annotations

import json
import os
import queue
import re
import signal
import threading
import time

from typing import Collection

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, Empty, String

from cognitus_msgs.msg import SpeechAudio

from cognitus_cognition.conversation import FULL_NAME, WAKE_PHRASE, is_stop, split_wake
from cognitus_spatial import INDOOR_VOCABULARY

from . import pulse
from .cleaner import LEAD_S, NoiseCleaner
from .recognizers import RATE, Whisper
from .speech import StreamResampler, load_wav, resample
from .vad import VoiceActivity
from .wakeword import WakeWords

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
STALE_S = 10.0          # s: a microphone utterance not decoded by then is dropped
OUTPUT_LATENCY_S = 0.5  # s: a sentence sounds this much after its playback started at most (the sink's buffering);
                        # the speech node's speaking=False, sent once the sound has drained, ends it at its true end
RETRY_MAX_S = 30.0      # s: the longest wait before the microphone is opened again after an error


class _Reopen(Exception):
    """The microphone's stream is opened again on the device now in use."""


def own_echo(heard: str, saying: str) -> bool:
    """Whether ``heard`` is mostly the robot's own sentence ``saying`` (what was transcribed over its voice): two
    thirds of its words or more are in that sentence."""
    words = re.findall(r"[a-z']+", heard.lower())
    mine = set(re.findall(r"[a-z']+", saying.lower()))
    return bool(words) and sum(w in mine for w in words) * 3 >= 2 * len(words)


def repetitive(text: str, hints: Collection[str] = ()) -> bool:
    """A recogniser loop rather than speech: eight words or more, half of them the same word; or a list of three
    items or more with one of its ``hints`` (the object names it is biased towards) again, which is the recogniser
    writing its hint words over noise ("toaster, toaster, toaster", "laptop, cup, cup, toaster", seen in the live
    trial of 2026-10-09), not something a person says ("no, no, I said cup" is)."""
    words = re.findall(r"[a-z']+", text.lower())
    if len(words) >= 8 and max(words.count(w) for w in set(words)) * 2 >= len(words):
        return True
    items = [item.strip(" .!?").lower() for item in text.split(",")]
    return len(items) >= 3 and any(items.count(item) > 1 for item in set(items) if item in hints)


class STTNode(Node):
    def __init__(self):
        super().__init__("stt")
        self.declare_parameter("model", "/models/whisper/small.en")   # faster-whisper's model folder, or a name
        self.declare_parameter("device", "auto")          # auto (the GPU when it can) | cuda | cpu
        self.declare_parameter("compute_type", "auto")    # auto (float16 GPU, int8 CPU) | int8_float16 | ...
        self.declare_parameter("microphone", True)
        self.declare_parameter("vad_margin_db", 6.0)      # speech stands this far above the noise floor
        self.declare_parameter("vad_min_level", 0.002)    # speech-band RMS that never counts as speech
        self.declare_parameter("vad_silence_s", 0.8)     # pause that ends an utterance
        self.declare_parameter("echo_guard_s", 0.4)       # deaf time after the robot has spoken
        self.declare_parameter("hint_words", [""])        # empty = common indoor object names
        self.declare_parameter("input_device", "")        # sounddevice name or index; empty = system default
        self.declare_parameter("max_utterance_s", 15.0)   # cut an utterance that never pauses (steady noise)
        self.declare_parameter("cpu_threads", 4)
        self.declare_parameter("stop_model", "")          # folder of stop.onnx (cognitus_voice.wakeword); empty = none
        self.declare_parameter("stop_features", "")       # folder of openWakeWord's two feature models
        self.declare_parameter("stop_threshold", 0.5)     # the stop model's score that counts as "stop"
        self.declare_parameter("noise_suppression", 2)    # WebRTC noise suppression 1-4; 0 = off (voice.yaml: why)
        self.declare_parameter("auto_gain_dbfs", 6)       # WebRTC gain towards this many dB below full scale; 0 = off
        g = lambda name: self.get_parameter(name).value  # noqa: E731
        words = [w for w in g("hint_words") if w] or list(INDOOR_VOCABULARY)
        self.hints = {w.lower() for w in words}            # what a recogniser loop over noise repeats
        self.wake_words = f"{WAKE_PHRASE}, {FULL_NAME.upper()}"       # the wake phrase and the name, as spelt
        self.recognizer = Whisper(g("model"), g("cpu_threads"), words, self.wake_words, g("device"), g("compute_type"))
        self.stop_words = None
        if g("stop_model"):
            try:
                self.stop_words = WakeWords(g("stop_model"), g("stop_features"), g("stop_threshold"), words=("stop",))
            except (OSError, ImportError) as exc:   # models not fetched, openwakeword not installed: transcripts only
                self.get_logger().warning(f"no stop model ({exc}); \"stop\" is heard in transcripts only")
        self.echo_cancelled = os.environ.get("COGNITUS_ECHO_CANCELLED") == "1"
        self._sounding_until = 0.0        # monotonic time the sentence playing now ends at the latest
        self._sounding_text = ""          # that sentence
        self.cleaner = None
        if g("noise_suppression") or g("auto_gain_dbfs"):
            try:
                self.cleaner = NoiseCleaner(g("noise_suppression"), g("auto_gain_dbfs"))
            except ImportError as exc:    # webrtc-noise-gain not installed: utterances go to recognition as heard
                self.get_logger().warning(f"no noise suppression ({exc})")
        self.vad = {"margin_db": g("vad_margin_db"), "min_level": g("vad_min_level"),
                    "silence_s": g("vad_silence_s"), "max_utterance_s": g("max_utterance_s")}
        self.echo_guard_s = g("echo_guard_s")
        self.input_device = g("input_device")
        self._conversation_open = False          # the brain takes sentences without the wake phrase
        self._onboarding_asks = False            # onboarding waits for an answer
        self._motion_on = False                  # activated with the governor running: "stop" is always heard
        self._robot_active = False               # between Activate and Sleep (the brain latches it): asleep, an
                                                 # utterance is decoded only far enough to find "Hey Kogi" (it
                                                 # wakes the robot), and nothing else heard is kept or logged

        self.question_pub = self.create_publisher(String, "/cognitus/question", 10)
        self.heard_pub = self.create_publisher(String, "/cognitus/heard", 10)
        self.timing_pub = self.create_publisher(String, "/cognitus/heard/timing", 10)   # for the turn's latency
        self.person_pub = self.create_publisher(Bool, "/cognitus/person_speaking", 10)
        self.stop_pub = self.create_publisher(Bool, "/cognitus/motion/stop", 10)
        self.speech_stop_pub = self.create_publisher(Empty, "/cognitus/speech/stop", 10)   # barge-in
        self.create_subscription(String, "/cognitus/motion/governor", self._on_governor, LATCHED)
        self.create_timer(1.0, self._governor_alive)
        self.create_subscription(String, "/cognitus/question_audio", self._on_audio_file, 10)
        self.create_subscription(Bool, "/cognitus/speaking", self._on_speaking, LATCHED)
        self.create_subscription(SpeechAudio, "/cognitus/speaker/sounding", self._on_sounding, 10)
        self.create_subscription(String, "/cognitus/conversation", self._on_conversation, LATCHED)
        self.create_subscription(String, "/cognitus/onboarding/state", self._on_onboarding, LATCHED)
        self.create_subscription(Bool, "/cognitus/robot/active", self._on_active, LATCHED)
        self._speaking = False
        self._quiet_since = 0.0           # monotonic time the robot stopped speaking
        # (out, samples at 16 kHz, monotonic time heard, samples of the room before the utterance): the
        # microphone's utterances and simulated questions
        self._jobs: "queue.Queue[tuple]" = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()
        self._closing = threading.Event()
        self._listener = threading.Thread(target=self._listen, daemon=True)
        # the sound server's devices come and go (a screen hand-over takes the canceller's speaker for a moment): the
        # listening loop looks at what changed (:meth:`_audio_change`)
        self._audio_changed = threading.Event()
        self._audio_events = (pulse.Events(self._audio_changed.set)
                              if g("microphone") and os.environ.get("COGNITUS_MIC_MASTER") else None)
        # said before the microphone opens: sounddevice points stderr at /dev/null while PortAudio starts, and a line
        # logged by this thread meanwhile is lost
        self.get_logger().info(f"stt ready: whisper {g('model')} on {self.recognizer.device}, "
                               f"microphone={g('microphone')}, stop model {'on' if self.stop_words else 'off'}, "
                               f"echo cancelled {'yes' if self.echo_cancelled else 'no'}, "
                               f"noise suppression {'on' if self.cleaner else 'off'}")
        if g("microphone"):
            self._listener.start()

    def _on_speaking(self, msg: Bool) -> None:
        if self._speaking and not msg.data:
            self._quiet_since = time.monotonic()
            self._sounding_until = 0.0            # done or cut: nothing sounds any more
        self._speaking = msg.data

    def _on_sounding(self, msg: SpeechAudio) -> None:
        """The loudspeaker starts to play (the speech node says so as its playback starts): a sentence or a part of it,
        the activation sound or a simulated question, each in the microphone until it ends."""
        self._sounding_until = time.monotonic() + float(msg.duration_s) + OUTPUT_LATENCY_S
        self._sounding_text = msg.text

    def _robot_audible(self) -> bool:
        """Whether the robot's own voice may be in the microphone now.  Echo-cancelled: only while a sentence
        actually sounds (the canceller takes its echo and the echo's tail; the floor the robot claims while it
        synthesises is silence, so a quick reply after it is a person's).  Otherwise from the floor claim to
        ``echo_guard_s`` after the robot went quiet."""
        if self.echo_cancelled:
            return self._speaking and time.monotonic() < self._sounding_until
        return self._speaking or time.monotonic() - self._quiet_since < self.echo_guard_s

    def _governor_alive(self) -> None:
        """A governor that went away without its last word (a crash) leaves no motion behind it."""
        if self._motion_on and self.count_publishers("/cognitus/motion/governor") == 0:
            self._motion_on = False

    def _on_governor(self, msg: String) -> None:
        try:
            state = json.loads(msg.data)
            self._motion_on = bool(state.get("enabled")) and bool(state.get("active"))
        except (ValueError, AttributeError):
            pass

    def _on_active(self, msg: Bool) -> None:
        self._robot_active = bool(msg.data)

    def _on_conversation(self, msg: String) -> None:
        try:
            self._conversation_open = bool(json.loads(msg.data).get("awake"))
        except (ValueError, AttributeError):
            pass

    def _on_onboarding(self, msg: String) -> None:
        try:
            state = json.loads(msg.data)
            self._onboarding_asks = state.get("question") is not None or state.get("phase") == "onboarding"
        except (ValueError, AttributeError):
            pass

    def _on_audio_file(self, msg: String) -> None:
        try:
            audio = load_wav(msg.data)
        except Exception as exc:  # a missing or unreadable file must not take speech recognition down
            self.get_logger().error(f"cannot read {msg.data}: {exc}")
            return
        samples = resample(audio.samples, audio.sample_rate, RATE)
        self._jobs.put((self.question_pub, samples, time.monotonic(), 0, False))

    def _listen(self) -> None:
        """The listening loop, opened again after an error (a sound server restarting, a USB microphone dropping
        out) with a wait that doubles up to ``RETRY_MAX_S``; the echo-cancelled source, gone with its module, gives
        way to the microphone it wrapped (``COGNITUS_MIC_MASTER``), without echo cancellation, until it is back
        (:meth:`_audio_change`)."""
        wait = 1.0
        while rclpy.ok() and not self._closing.is_set():
            opened = time.monotonic()
            try:
                self._listen_loop()
                return                                # closing
            except _Reopen:                           # the echo-cancelled microphone went or came back: at once
                wait = 0.0
            except Exception as exc:  # no microphone, or the device refused the stream
                self.get_logger().error(f"microphone unavailable ({exc}); trying again in {wait:.0f} s (questions "
                                        f"can still be typed on /cognitus/question)")
                if time.monotonic() - opened > RETRY_MAX_S:
                    wait = 1.0                        # it had been listening: try again soon
                self._fall_back_to_master()
            if self._closing.wait(wait):
                return
            wait = min(max(2.0 * wait, 1.0), RETRY_MAX_S)
            try:
                import sounddevice
                sounddevice._terminate()              # PortAudio lists the devices again (sounddevice's FAQ)
                sounddevice._initialize()
            except Exception:  # the next attempt reports what is wrong
                pass

    def _audio_change(self) -> None:
        """The sound server added or removed a device: an echo-cancelled microphone gone (PulseAudio moved the stream
        to its default source, maybe another microphone, without an error) is left for the one it wrapped, and once
        both its devices are back the canceller is loaded again and listened on; the stream opens again on it."""
        self._audio_changed.clear()
        change = pulse.changed("sources", reload=True)
        if not change:
            return
        self.echo_cancelled = change == "back"
        self.get_logger().warning(f"echo-cancelled microphone {change}: listening on {os.environ['PULSE_SOURCE']}"
                                  + (" without it" if change == "gone" else ""))
        raise _Reopen()

    def _fall_back_to_master(self) -> None:
        """The echo-cancelled source is gone: listen on the microphone it wrapped from now on, half duplex as
        without the canceller (:mod:`.pulse`)."""
        master = pulse.fall_back("sources")
        if master:
            self.echo_cancelled = False
            self.get_logger().warning(f"echo-cancelled microphone gone: listening on {master} without it")

    def _listen_loop(self) -> None:
        import sounddevice
        device = int(self.input_device) if self.input_device.isdigit() else (self.input_device or None)
        rate = int(sounddevice.query_devices(device, "input")["default_samplerate"])   # open at the native rate
        block = int(0.05 * rate)
        v, lead_s = self.vad, LEAD_S if self.cleaner is not None else 0.0
        vad = VoiceActivity(rate, v["min_level"], v["margin_db"], v["silence_s"], v["max_utterance_s"], lead_s=lead_s)
        with sounddevice.InputStream(device=device, samplerate=rate, channels=1, dtype="float32",
                                     blocksize=block) as stream:
            self.get_logger().info(f"listening on {sounddevice.query_devices(device, 'input')['name']} at {rate} Hz")
            reported, over_robot, to_stop_model = False, "", None
            in_speech, announced = False, False
            while rclpy.ok() and not self._closing.is_set():
                if self._audio_changed.is_set():
                    self._audio_change()
                chunk, _ = stream.read(block)
                robot = self._robot_audible()
                # the stop model listens while the robot may move, and while it speaks with its own voice cancelled
                # (without the canceller it would hear the robot's own "stop")
                if self.stop_words is not None and (self._motion_on or (robot and self.echo_cancelled)):
                    if to_stop_model is None:         # (again): the stream from here on, nothing stale before it
                        to_stop_model = StreamResampler(rate, RATE)
                        self.stop_words.reset()
                    if self.stop_words.feed(to_stop_model.feed(chunk[:, 0])):
                        self._stop_heard(robot)
                else:
                    to_stop_model = None
                event, utterance = vad.feed(chunk[:, 0],
                                            listening=not robot or self._motion_on or self.echo_cancelled)
                if event == "start":
                    over_robot = ""
                saying = self._sounding_text if self.echo_cancelled else "(the robot's voice)"
                if robot and saying not in over_robot:            # what the robot said during this utterance
                    over_robot = f"{over_robot} {saying}".strip()
                if vad.calibrated and not reported:
                    reported = True
                    self.get_logger().info(f"microphone ready: {vad.describe()}")
                # a person speaking holds the robot's own words back: said once a voice is heard while the robot is
                # quiet (a voice that starts over the robot's own may be its echo; said if it goes on after it)
                if event == "start":
                    in_speech = True
                elif event in ("end", "drop"):
                    if announced:
                        self.person_pub.publish(Bool(data=False))
                    in_speech, announced = False, False
                if in_speech and not announced and not robot:
                    announced = True
                    self.person_pub.publish(Bool(data=True))
                if utterance is not None:       # with the room before it, when a cleaner learns the noise from it
                    self._jobs.put((self.heard_pub, resample(utterance, rate, RATE), time.monotonic(),
                                    vad.lead * RATE // rate, over_robot))
                    over_robot = ""

    def _stop_heard(self, robot: bool) -> None:
        """The stop model heard "stop": the wheels stop while the robot may move (whoever said it: a false stop is the
        safe side), and the robot's sentence is cut while it speaks with its voice cancelled, unless that sentence
        says "stop" itself (its own word, heard through the canceller)."""
        if self._motion_on:
            self.stop_pub.publish(Bool(data=True))
        cut = robot and self.echo_cancelled and not is_stop(self._sounding_text)
        if cut:
            self.speech_stop_pub.publish(Empty())
        self.get_logger().info("stop heard by the stop model" + (" (motion stopped)" if self._motion_on else "")
                               + (" (speech cut)" if cut else ""))

    def close(self) -> None:
        """Closes the microphone stream before the process exits (an open capture stream at exit aborts it)."""
        self._closing.set()
        if self._audio_events is not None:
            self._audio_events.close()
        if self._listener.is_alive():
            self._listener.join(timeout=2.0)                 # a repeated stop signal is ignored by now (main)

    def _worker(self) -> None:
        while rclpy.ok():
            out, samples, heard_at, lead, over_robot = self._jobs.get()
            microphone = out is self.heard_pub
            asleep = microphone and not self._robot_active
            stale = microphone and time.monotonic() - heard_at > STALE_S
            if stale and not self._motion_on:
                self.get_logger().info(f"dropped an utterance heard {time.monotonic() - heard_at:.0f} s ago")
                continue
            started = time.perf_counter()
            try:
                if self.cleaner is not None and microphone:
                    samples = self.cleaner.clean(samples, lead)
                else:
                    samples = samples[lead:]
                if len(samples) < int(0.4 * RATE):
                    continue
                # every word where the words matter (a conversation, onboarding, a simulated question); otherwise a
                # light decoding first, which finds the wake phrase and a "stop" said at the start.  While the robot
                # may move, speech it could not read to its end is read to its end too (a "stop" late in a sentence,
                # over the robot's own voice as well), but not a short one it read whole, a sound it finds nothing in
                # (motor noise) nor its own loop over babble: a full decoding of every sound while the wheels turned
                # took 13-14 s on the loaded robot and held real speech back (live trial, 2026-10-09)
                full = not asleep and (not microphone
                                       or ((self._conversation_open or self._onboarding_asks) and not over_robot))
                # ``raw``: every word Whisper wrote, which "stop" is looked for in (a "stop" it doubts is still a
                # stop: the safe side); ``text``: those words only when it takes the audio for speech
                stopped = False
                if full:
                    heard = self.recognizer.transcribe(samples, True)
                    raw, text = heard.text, heard.speech
                else:
                    light = self.recognizer.transcribe(samples, False)
                    raw, text = light.text, light.speech
                    moving = microphone and self._motion_on
                    if moving and is_stop(raw):                        # the wheels first, before more decoding
                        stopped = True
                        self.stop_pub.publish(Bool(data=True))
                        self.get_logger().info(f'stop heard: "{raw}" ({time.perf_counter() - started:.1f} s)')
                    # the request after the wake phrase; or, while the robot may move, the rest of a sentence the
                    # light decoding did not read to its end (a short one it read whole needs nothing more)
                    if split_wake(text)[0] or \
                            (moving and raw and not light.complete and not repetitive(raw, self.hints)):
                        heard = self.recognizer.transcribe(samples, True)
                        raw, text = heard.text, heard.speech
            except Exception as exc:  # keep listening after a failed transcription
                self.get_logger().error(f"transcription failed: {exc}")
                continue
            stop = microphone and is_stop(raw)
            if stop and self._motion_on and not stopped:   # whoever said it, the robot itself too: the safe side
                self.stop_pub.publish(Bool(data=True))         # first: the wheels stop before anything else
                self.get_logger().info(f'stop heard: "{raw}" ({time.perf_counter() - started:.1f} s)')
            if not text or (asleep and not split_wake(text)[0]):
                continue                          # asleep: only the wake phrase is heard; nothing else is kept
            if over_robot and microphone and self.echo_cancelled and (stop or split_wake(text)[0]):
                if own_echo(text, over_robot):        # the robot's own sentence heard through the canceller
                    self.get_logger().info(f'own voice over the canceller: "{text}"')
                else:
                    self.speech_stop_pub.publish(Empty())      # barge-in: the person cut the robot's sentence
                    self.get_logger().info(f'barge-in: "{text}"')
                    over_robot = ""                            # with the robot's voice cancelled: a person's words
            if over_robot or stale:      # the robot's own voice in it, or too late to answer: only its "stop" counts
                continue
            if repetitive(text, self.hints):
                self.get_logger().info(f'dropped a looping transcript "{text[:40]}..." '
                                       f'({time.perf_counter() - started:.1f} s)')
                continue
            self.get_logger().info(f'heard "{text}" ({time.perf_counter() - started:.1f} s)')
            if microphone:       # first, so the brain has it when the sentence comes: when it ended, when it was read
                now = time.time()
                self.timing_pub.publish(String(data=json.dumps({
                    "text": text, "utterance_end": now - (time.monotonic() - heard_at), "text_at": now,
                    "pause_s": self.vad["silence_s"]})))
            out.publish(String(data=text))



def main(args=None) -> None:
    rclpy.init(args=args)
    node = STTNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:                                    # raised by a callback the stop overtook (it published
        if rclpy.ok():                                   # after the context was shut down): the stop's, no fault
            raise
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)    # the stop is under way: a repeated signal (a launch
        signal.signal(signal.SIGTERM, signal.SIG_IGN)   # passes on one its group already had) must not cut it
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
