"""Plays the people in a scenario: asks its questions out loud, on time.

It follows the dataset player (``/cognitus/dataset/status``): when a scene is loaded, each question of its scenario
is synthesised with a human voice into ``audio_dir``, once: the file is named by a hash of the voice and the words,
so a scene loaded again (also after a restart) finds its questions there, and the voice's Piper process is stopped
after the load instead of idling beside the robot's own.  Question times are positions in the scene's
playback, so a paused scene holds its questions and a new run (load, restart, loop) asks them again.  Like a
polite person, the simulated speaker waits until the scheduled time, until the robot has been quiet for
``quiet_s``, and until the previous question has been answered.  While asking, ``/cognitus/person_speaking`` is
``True`` and the question's record goes to ``/cognitus/sim/question``; when the person has finished, the WAV path
goes to ``/cognitus/question_audio``, where the speech recogniser picks it up exactly as it would pick up a
microphone recording.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import time
from pathlib import Path
from typing import Optional

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, String

from cognitus_msgs.msg import Utterance

from cognitus_voice.speech import Speaker, load_wav

from .library import load_scenario

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)


class ScenarioNode(Node):
    def __init__(self):
        super().__init__("scenario")
        self.declare_parameter("voice_model", "/models/piper/en_US-amy-medium.onnx")
        self.declare_parameter("audio_dir", "/tmp/cognitus_questions")
        self.declare_parameter("quiet_s", 0.6)
        g = lambda name: self.get_parameter(name).value  # noqa: E731
        self.speaker = Speaker(g("voice_model"), "none")
        self.audio_dir = Path(g("audio_dir"))
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self.quiet_s = g("quiet_s")
        self.answer_timeout_s = 30.0
        self.questions = []
        self._scenario: Optional[str] = None
        self._run = None
        self._position = (0.0, 0.0, False)   # scene position, at monotonic time, playing
        self._next = 0
        self._talking_until = None       # end of the question being asked
        self._robot_speaking = False
        self._robot_quiet_since = 0.0
        self._awaiting_answer = False
        self._talking_ended = 0.0
        self.record_pub = self.create_publisher(String, "/cognitus/sim/question", 10)
        self.audio_pub = self.create_publisher(String, "/cognitus/question_audio", 10)
        self.person_pub = self.create_publisher(Bool, "/cognitus/person_speaking", 10)
        self.create_subscription(String, "/cognitus/dataset/status", self._on_status, LATCHED)
        self.create_subscription(Bool, "/cognitus/speaking", self._on_robot_speaking, LATCHED)
        self.create_subscription(Utterance, "/cognitus/utterance", self._on_utterance, 10)
        self.create_timer(0.05, self._tick)
        self.get_logger().info("waiting for a scene from the dataset player")

    def _on_status(self, msg: String) -> None:
        status = json.loads(msg.data)
        scenario = status.get("scenario")
        if scenario != self._scenario:
            self._scenario = scenario
            self._load(scenario)
        if status.get("run") != self._run:
            self._run = status.get("run")
            self._restart()
        self._position = (float(status.get("t") or 0.0), time.monotonic(), status.get("state") == "playing")

    def _load(self, scenario: Optional[str]) -> None:
        self.questions = []
        if not scenario:
            return
        for q in sorted(load_scenario(Path(scenario))["questions"], key=lambda q: q["t"]):
            wav = self._spoken(q["text"])
            self.questions.append({"t": float(q["t"]), "duration": round(load_wav(wav).duration_s, 3),
                                   "text": q["text"], "wav": str(wav)})
        self.speaker.close()            # Piper starts again only for a question not spoken before
        self.get_logger().info(f"{len(self.questions)} questions scheduled for {Path(scenario).stem}")

    def _spoken(self, text: str) -> Path:
        """The question's audio file, synthesised the first time these words are asked in this voice."""
        key = hashlib.sha1(f"{Path(self.speaker.voice_path).name}|{text}".encode()).hexdigest()[:16]
        wav = self.audio_dir / f"question_{key}.wav"
        if not wav.is_file():
            part = wav.with_suffix(".part")
            self.speaker.synthesize(text).write_wav(part)
            os.replace(part, wav)           # never a half-written question
        return wav

    def _restart(self) -> None:
        """A new run of the scene: ask every question again; a question being asked is cut off."""
        if self._talking_until is not None:
            self.person_pub.publish(Bool(data=False))
        self._next = 0
        self._talking_until = None
        self._awaiting_answer = False

    def _scene_time(self, now: float) -> Optional[float]:
        t, at, playing = self._position
        return t + (now - at) if playing else None

    def _on_utterance(self, msg: Utterance) -> None:
        if msg.kind == "answer":
            self._awaiting_answer = False

    def _on_robot_speaking(self, msg: Bool) -> None:
        if self._robot_speaking and not msg.data:
            self._robot_quiet_since = time.monotonic()
        self._robot_speaking = msg.data

    def _tick(self) -> None:
        now = time.monotonic()
        if self._talking_until is not None:
            if now >= self._talking_until:
                self.person_pub.publish(Bool(data=False))
                self.audio_pub.publish(String(data=self.questions[self._next]["wav"]))
                self._awaiting_answer = True
                self._talking_ended = now
                self._talking_until = None
                self._next += 1
            return
        scene_t = self._scene_time(now)
        if scene_t is None or self._next >= len(self.questions):
            return
        q = self.questions[self._next]
        quiet = not self._robot_speaking and now - self._robot_quiet_since >= self.quiet_s
        if self._awaiting_answer and now - self._talking_ended > self.answer_timeout_s:
            self._awaiting_answer = False          # no answer came; do not wait forever
        if scene_t >= q["t"] and quiet and not self._awaiting_answer:
            self.person_pub.publish(Bool(data=True))
            self.record_pub.publish(String(data=json.dumps(q)))
            self._talking_until = now + q["duration"]


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ScenarioNode()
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
