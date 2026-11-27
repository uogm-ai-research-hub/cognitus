"""Speaks the brain's utterances.

``/cognitus/utterance`` in, audio out.  On the robot the audio goes to the
default sound device; in simulation there is no speaker, so the node writes
each utterance to ``save_dir`` and waits out its duration, which keeps the
timing of the conversation identical to a real one.

From the moment an utterance arrives until everything asked for has played (or was dropped)
``/cognitus/speaking`` is ``True``: the brain does not start a new sentence and the speech recogniser knows the
robot holds the floor.  Synthesis runs one part ahead of playback, so the next part of a reply is made while the one
before it sounds and no silence of synthesis falls between them; a long sentence is synthesised in parts cut at its
commas (:func:`.speech.parts`), each announced on ``/cognitus/speech_audio`` as it starts to sound, so its first words
do not wait for the whole sentence.  Everything the loudspeaker plays (a sentence's part, the activation sound, a
simulated question) is also announced on ``/cognitus/speaker/sounding`` as it starts, with its length: speech
recognition knows its own loudspeaker is in the microphone until it ends, also with the robot's voice echo-cancelled
(the canceller leaves a residual that must not be taken for a person).

With recorded scenes the simulated person's questions (``/cognitus/sim/question``,
their WAV) are played on the speaker too, so people around the robot hear the
conversation; the recogniser does not take them as a person's words and takes the question from the
file, as without a speaker.  A comment or description that arrives while a
person is speaking (``/cognitus/person_speaking``) is dropped, before it is
synthesised and again after: the robot never talks over a question.

What the robot says in fixed words (acknowledgements, the introduction, the
onboarding questions) is synthesised once and kept (``speech_cache_mb``); the
wake and goodbye replies are prepared while the node is idle after start, so
"I'm listening" follows the wake phrase at once.

The Console's Activate button (``/cognitus/console/activate``) plays the
activation sound (:mod:`.chime`), queued as a sentence is (nothing waits while the robot sleeps), so the
robot's introduction, asked for after it, follows it; its Sleep button (``/cognitus/console/deactivate``)
cuts the sentence being spoken and drops the queue, and so does a person who cuts in with the wake phrase or "stop"
(``/cognitus/speech/stop``, from speech recognition: barge-in) or a tap on the Console's Ask.  The sound stream is opened, written,
cut and closed by the one thread that plays (Sleep only raises a counter it reads between
blocks of 50 ms): PortAudio stopped from another thread while a stream played hung in
closing it, and the robot stayed mute until restarted.
"""

from __future__ import annotations

import json
import os
import queue
import signal
import threading
import time
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, Empty, String

from cognitus_cognition.conversation import GOODBYE_REPLIES, PERSON_SPEAKING_MAX_S, WAKE_REPLIES
from cognitus_msgs.msg import SpeechAudio, Utterance

from . import pulse
from .chime import activation_chime
from .speech import Audio, Speaker, load_wav, parts, resample

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
UNPROMPTED = frozenset({"overview", "narration"})   # said on the robot's own initiative
BLOCK_S = 0.05                                       # sound written in blocks this long: a cut stops within one
FIXED = frozenset({"reply", "introduction", "onboarding"})   # said in fixed words: synthesised once and kept
CHIME_TEXT = "(the activation sound)"                # what the activation sound is called on /cognitus/speaker/sounding


class Question(NamedTuple):
    """A simulated person's question played on the speaker: its WAV and its words."""

    wav: str
    text: str


class TTSNode(Node):
    def __init__(self):
        super().__init__("tts")
        self.declare_parameter("voice_model", "/models/piper/en_US-ryan-medium.onnx")
        self.declare_parameter("effect", "subtle")
        self.declare_parameter("output", "speaker")     # speaker | none
        self.declare_parameter("save_dir", "")
        self.declare_parameter("output_device", "")     # sounddevice name or index; empty = system default
        self.declare_parameter("speech_cache_mb", 16.0)  # audio of sentences said in fixed words, kept
        g = lambda name: self.get_parameter(name).value  # noqa: E731
        self.speaker = Speaker(g("voice_model"), g("effect"), cache_bytes=int(g("speech_cache_mb") * 1e6))
        self.output = g("output")
        self.save_dir = Path(g("save_dir")) if g("save_dir") else None
        self.device = _device(g("output_device"))
        self.speaker.load()
        self.speaker.synthesize("Ready.")  # warm-up

        # latched: a node that starts late, and every listener after this node respawned mid-sentence, gets the
        # robot's real state (quiet from the start), so no flag stays up for a sentence that will never end
        self.speaking_pub = self.create_publisher(Bool, "/cognitus/speaking", LATCHED)
        self.speaking_pub.publish(Bool(data=False))
        self.audio_pub = self.create_publisher(SpeechAudio, "/cognitus/speech_audio", 10)
        self.sounding_pub = self.create_publisher(SpeechAudio, "/cognitus/speaker/sounding", 10)
        self.create_subscription(Utterance, "/cognitus/utterance", self._on_utterance, 10)
        self.create_subscription(String, "/cognitus/sim/question", self._on_question, 10)
        self.create_subscription(Bool, "/cognitus/person_speaking", self._on_person, 10)
        self.create_subscription(Empty, "/cognitus/console/activate", self._on_activate, 10)
        self.create_subscription(Empty, "/cognitus/console/deactivate", self._on_deactivate, 10)
        self.create_subscription(Empty, "/cognitus/speech/stop", self._on_cut_in, 10)
        self._chime = activation_chime() if self.output == "speaker" else None
        # the canceller's speaker comes and goes with the sound server's devices (a screen hand-over): the next
        # sentence plays on what is there (:func:`pulse.changed`)
        self._audio_changed = threading.Event()
        self._audio_events = (pulse.Events(self._audio_changed.set)
                              if self.output == "speaker" and os.environ.get("COGNITUS_SPEAKER_MASTER") else None)
        self._person: Optional[float] = None    # since when a person speaks (monotonic), None while nobody does
        self._cuts = 0                     # Sleeps and cut-ins so far: a sentence begun before the latest one stops
        # what is to be said or played, in order, with the cuts counted when it was asked for: (an Utterance, a
        # simulated Question (its WAV and words), or an Audio to play as it is (the activation sound), cuts); then,
        # prepared, (item, the text that sounds, audio, cuts, whether it is the item's last part): synthesis runs one
        # sentence ahead of playback, so a reply's next sentence is ready when the one before it ends; an item asked
        # for before a cut never sounds after it
        self._queue: "queue.Queue" = queue.Queue()
        self._ready: "queue.Queue" = queue.Queue(maxsize=1)
        self._pending = 0                  # items asked for and not yet played or dropped: the floor is the robot's
        self._pending_lock = threading.Lock()   # the speaking flag is published under it, in the order the count moves
        self._count = 0
        threading.Thread(target=self._prepare, daemon=True).start()
        threading.Thread(target=self._worker, daemon=True).start()
        self.get_logger().info(f"tts ready: {Path(g('voice_model')).stem}, effect={g('effect')}, "
                               f"output={self.output}")

    def _on_utterance(self, msg: Utterance) -> None:
        self._ask(msg)

    def _on_question(self, msg: String) -> None:
        if self.output == "speaker":                 # people around the robot hear the conversation
            question = json.loads(msg.data)
            self._ask(Question(question["wav"], question.get("text", "")))

    def _on_activate(self, _msg: Empty) -> None:
        if self._chime is not None:
            self._ask(self._chime)

    def _ask(self, item) -> None:
        """``item`` to be said or played: the floor is claimed before synthesis starts.  Runs on the executor's
        thread, as the cuts do, so the cuts it is tagged with are the ones before it."""
        with self._pending_lock:
            self._pending += 1
            self.speaking_pub.publish(Bool(data=True))
        self._queue.put((item, self._cuts))

    def _done(self) -> None:
        """An item played or dropped; the floor is given back once none is left."""
        with self._pending_lock:
            self._pending -= 1
            if self._pending <= 0:
                self.speaking_pub.publish(Bool(data=False))

    def _on_deactivate(self, _msg: Empty) -> None:
        self._cut("asleep: speech cut")

    def _on_cut_in(self, _msg: Empty) -> None:
        self._cut("a person cut in: speech cut")

    def _cut(self, why: str) -> None:
        self._cuts += 1                          # the sound playing stops at its next block (_play); one being
        for waiting in (self._queue, self._ready):   # synthesised is dropped when it is ready
            while True:
                try:
                    entry = waiting.get_nowait()
                except queue.Empty:
                    break
                if waiting is self._queue or entry[4]:   # an item asked for, or the last part of one made
                    with self._pending_lock:
                        self._pending -= 1
        with self._pending_lock:                 # the floor is given back at once: what still plays stops
            self.speaking_pub.publish(Bool(data=False))
        self.get_logger().info(why)

    def _on_person(self, msg: Bool) -> None:
        self._person = time.monotonic() if msg.data else None     # since when a person speaks

    def _prepare(self) -> None:
        """Synthesis, one item ahead of playback (the ready queue holds one); a comment over a person is dropped
        before it is synthesised."""
        for text in WAKE_REPLIES + GOODBYE_REPLIES:     # said with no time to lose: prepared while nothing waits
            if not self._queue.empty():
                break
            try:
                self.speaker.synthesize(text, keep=True)
            except Exception as exc:  # the voice reports its own failure again when it is needed
                self.get_logger().warning(f"could not prepare '{text}': {exc}")
                break
        while rclpy.ok():
            item, cuts = self._queue.get()
            try:
                if isinstance(item, Audio):
                    self._ready.put((item, "", item, cuts, True))                  # the activation sound
                    continue
                if isinstance(item, Question):
                    self._ready.put((item, item.text, load_wav(Path(item.wav)), cuts, True))  # a simulated question
                    continue
                if self._held_back(item):
                    self._done()
                    continue
            except Exception as exc:  # one failed sentence must not silence the robot for good
                self.get_logger().error(f"could not prepare '{getattr(item, 'text', item)}': {exc}")
                self._done()
                continue
            said = parts(item.text)
            for k, part in enumerate(said):
                audio = None                             # a part not made (a cut, a failure) is not played
                if cuts == self._cuts:
                    try:
                        audio = self.speaker.synthesize(part, keep=item.kind in FIXED)
                    except Exception as exc:  # one failed sentence must not silence the robot for good
                        self.get_logger().error(f"could not prepare '{part}': {exc}")
                self._ready.put((item, part, audio, cuts, k == len(said) - 1))

    def _worker(self) -> None:
        """Playback of what :meth:`_prepare` made, in order; what a Sleep or a cut-in overtook is dropped."""
        while rclpy.ok():
            item, text, audio, cuts, last = self._ready.get()
            try:
                if audio is not None and cuts == self._cuts \
                        and not (isinstance(item, Utterance) and self._held_back(item)):
                    if isinstance(item, Utterance):
                        self._announce(item, text, audio, last)
                    self._sounding(item, text, audio)
                    self._play(audio, cuts)
            except Exception as exc:  # one failed sentence must not silence the robot for good
                self.get_logger().error(f"could not play '{text or item}': {exc}")
            finally:
                if last:                                 # the item's last part: played or dropped
                    self._done()

    def _held_back(self, msg: Utterance) -> bool:
        """A comment of the robot's own while a person is speaking: not said."""
        speaking = self._person is not None and time.monotonic() - self._person <= PERSON_SPEAKING_MAX_S
        if msg.kind in UNPROMPTED and speaking:              # (an end never reported does not silence it for good)
            self.get_logger().info(f"[{msg.kind}] not said, a person is speaking: {msg.text}")
            return True
        return False

    def _announce(self, msg: Utterance, text: str, audio: Audio, last: bool) -> None:
        """The sentence (or part of it: ``last`` its last) about to sound: kept as a WAV (``save_dir``) and published
        on ``/cognitus/speech_audio`` with the whole sentence it belongs to."""
        wav_path = ""
        if self.save_dir is not None:
            wav = self.save_dir / f"speech_{self._count:03d}.wav"
            audio.write_wav(wav)
            wav_path = str(wav)
        self._count += 1
        start = self.get_clock().now()
        self.audio_pub.publish(SpeechAudio(start=start.to_msg(), text=text, utterance=msg.text, last=last,
                                           kind=msg.kind, refs=list(msg.refs), wav_path=wav_path,
                                           duration_s=float(audio.duration_s)))
        self.get_logger().info(f"[{msg.kind}] {text}")

    def _sounding(self, item, text: str, audio: Audio) -> None:
        """Whatever the loudspeaker plays from now, on ``/cognitus/speaker/sounding``: kind the utterance's, or
        ``question`` (a simulated question, its words) or ``sound`` (the activation sound)."""
        if isinstance(item, Utterance):
            kind = item.kind
        elif isinstance(item, Question):
            kind = "question"
        else:
            kind, text = "sound", CHIME_TEXT
        self.sounding_pub.publish(SpeechAudio(start=self.get_clock().now().to_msg(), text=text, utterance=text,
                                              last=True, kind=kind, refs=[], wav_path="",
                                              duration_s=float(audio.duration_s)))

    def _fall_back_to_master(self) -> bool:
        """The echo-cancelled sink is gone: play on the speaker it wrapped from now on (:mod:`.pulse`).  Whether it
        changed anything."""
        master = pulse.fall_back("sinks")
        if master:
            self.get_logger().warning(f"echo-cancelled speaker gone: speaking on {master} without it")
        return bool(master)

    def _play(self, audio: Audio, cuts: Optional[int] = None) -> None:
        """Play ``audio`` (without a speaker: wait out its duration), cut short by a Sleep or a cut-in after ``cuts``
        (by default: from now on)."""
        cuts = self._cuts if cuts is None else cuts
        if self.output != "speaker":
            end = time.monotonic() + audio.duration_s
            while time.monotonic() < end and self._cuts == cuts:
                time.sleep(min(BLOCK_S, max(0.0, end - time.monotonic())))
            return
        import sounddevice
        change = ""
        if self._audio_changed.is_set():
            self._audio_changed.clear()
            change = pulse.changed("sinks")      # the canceller went or came back since the last sentence
        if change:
            self.get_logger().warning(f"echo-cancelled speaker {change}: speaking on {os.environ['PULSE_SINK']}")
        rate = int(sounddevice.query_devices(self.device, "output")["default_samplerate"])
        samples = audio.samples if rate == audio.sample_rate else resample(audio.samples, audio.sample_rate, rate)
        samples = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1, 1)
        block = max(1, int(rate * BLOCK_S))
        try:
            stream = sounddevice.OutputStream(samplerate=rate, channels=1, dtype="float32", device=self.device)
        except Exception:
            if not self._fall_back_to_master():
                raise
            stream = sounddevice.OutputStream(samplerate=rate, channels=1, dtype="float32", device=self.device)
        with stream:
            for start in range(0, len(samples), block):
                if self._cuts != cuts:
                    stream.abort()               # this thread's own stream: dropped at once, closed below
                    return
                stream.write(samples[start:start + block])


def _device(value: str):
    """A sounddevice device given as a name or an index; None for the system default."""
    if not value:
        return None
    return int(value) if value.isdigit() else value


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TTSNode()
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
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
