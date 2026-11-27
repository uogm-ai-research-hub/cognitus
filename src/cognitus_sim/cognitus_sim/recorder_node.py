"""Writes runs to disk: sessions (see :mod:`cognitus_sim.session`) and the light records of live runs.

Two modes:

* ``session_dir`` set (the PC simulation, ``sim.launch.py``): one run of one scene.  Session time starts at the
  first camera frame.  When the player reports the end of the sequence the recorder waits for the robot to finish
  its last sentence, closes the session and exits, which ends the launch.
* ``sessions_dir`` set (the robot, ``limo_pro.launch.py``): the recorder runs for the whole uptime and follows the
  stack (rules in :mod:`cognitus_sim.runs`):

  - every dataset run goes to ``<sessions_dir>/<scene>/``, one session per scene: a run is written to
    ``.<scene>.partial`` and replaces the scene's previous session when it reaches its end; a run stopped before
    its end is kept only when the scene has no session yet, and a run cut short is dropped;
  - a live run keeps no pictures or sound: a light record per Activate in ``<live_dir>/<YYYYmmdd-HHMMSS>/``
    (:mod:`cognitus_sim.live_log`: a sparse scene summary and the text of what was said and asked), written in
    chunks and pruned every hour after 30 days or beyond 200 MB, oldest first;
  - while the Console's Record toggle is on (``/cognitus/console/record``, live camera only), a full session with
    the camera images (the pair each scene graph was computed from, which perception publishes while someone
    listens: colour JPEG, depth PNG) goes to
    ``<sessions_dir>/live-<YYYYmmdd-HHMMSS>/``, with its own ``sequence`` folder, so the Console replays it like a
    dataset session.  A recording does not start with less than ``record_min_free_gb`` (5 GB) free on the disk and
    ends by itself after ``record_max_minutes`` (30), when the free space falls below that floor, or on a disk
    error, always closed cleanly.  Recordings are never deleted automatically:
    ``/cognitus/console/delete_recordings`` (``std_msgs/Empty``, the Console's button) deletes them all, except one
    in progress.

  What is being written is latched on ``/cognitus/recorder/state`` (``std_msgs/String`` JSON: ``recording``,
  ``session``, ``since``, ``kind``; ``stopped``, why the last recording ended by itself or could not start; and
  ``space``: ``recordings``, ``used_bytes``, ``free_bytes``, ``min_free_bytes``).

  A disk error never stops the node: the dataset session it hit is dropped and the live record closed.

Session meta records the scene, the models, the input and the hardware report of ``/cognitus/platform``; a live
run's (its light record and a recording) also the camera mount perception measures with (``camera_mount``: pitch,
roll, height, its source and the depth noise law, from ``/cognitus/camera/mount``), so a recording is measured again
as the robot measured it (``tools/srm_v4/compare.py``).
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool, Empty, String

from cognitus_msgs.msg import DatasetFrame, SceneGraph, SceneReset, SpeechAudio, Utterance
from cognitus_perception.conversions import depth_image_to_array, image_to_bgr, msg_to_frame, stamp_to_sec
from . import live_log
from .runs import (CLOSE, CLOSE_RECORDING, DISCARD, END, FINISH, OPEN_DATASET, OPEN_LIVE, OPEN_RECORDING, STOPPED,
                   RunTracker, session_name)
from .session import SessionWriter, replace_session, unique_dir

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
PAIRS_KEPT = 4                  # processed pairs waiting for their scene graph (it follows them at once)
PAIR = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)
SPACE_CHECK_EVERY = 10          # pictures between two free-space checks while recording (about 5 s)
PENDING_UTTERANCES = 8          # sentences waiting for their sound (none comes for one held back, cut or unsaid)
RECORDING_PREFIX = "live-"


def free_bytes(path: Path) -> int:
    """Free space for an ordinary user on the disk that holds ``path`` (or its nearest existing parent)."""
    path = Path(path)
    while not path.exists() and path != path.parent:
        path = path.parent
    return shutil.disk_usage(path).free


def tree_bytes(path: Path) -> int:
    total = 0
    for dirpath, _, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(dirpath, name))
            except OSError:
                pass
    return total


def _stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


class Recording:
    """A full live session with pictures: ``frames``/``graphs``/``speech``/... plus ``sequence/{rgb,depth}``."""

    def __init__(self, root: Path, meta: dict, depth: bool):
        self.root = root
        self.sequence = root / "sequence"
        (self.sequence / "rgb").mkdir(parents=True, exist_ok=True)
        if depth:
            (self.sequence / "depth").mkdir(exist_ok=True)
        self.depth = depth
        self.writer = SessionWriter(root, dict(meta, sequence="sequence"))
        self.times: List[float] = []
        self.size = (0, 0)
        self.camera_matrix: Optional[list] = None
        self.sensor = meta.get("sensor")
        self._write_sequence_meta()

    def add(self, t: float, bgr: np.ndarray, depth_mm: Optional[np.ndarray]) -> int:
        """Store one picture; returns its frame number.  OSError when the disk refuses it."""
        k = len(self.times)
        if not cv2.imwrite(str(self.sequence / "rgb" / f"{k:06d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 85]):
            raise OSError(f"could not write picture {k}")
        if self.depth and depth_mm is not None \
                and not cv2.imwrite(str(self.sequence / "depth" / f"{k:06d}.png"), depth_mm):
            raise OSError(f"could not write depth picture {k}")
        self.times.append(t)
        self.size = (int(bgr.shape[1]), int(bgr.shape[0]))
        if k == 0:
            self._write_sequence_meta()
        return k

    def _write_sequence_meta(self) -> None:
        meta = {"width": self.size[0] or 640, "height": self.size[1] or 480, "camera_matrix": self.camera_matrix,
                "sensor": self.sensor, "timestamps_s": [round(t, 3) for t in self.times], "frames": len(self.times)}
        (self.sequence / "meta.json").write_text(json.dumps(meta, indent=1))

    def close(self, duration_s: float) -> None:
        self._write_sequence_meta()
        self.writer.update_meta(duration_s=round(duration_s, 3), camera_matrix=self.camera_matrix)
        self.writer.close()


class RecorderNode(Node):
    def __init__(self):
        super().__init__("recorder")
        for name, default in (("session_dir", ""), ("sessions_dir", ""), ("live_dir", ""), ("scene", ""),
                              ("title", ""), ("sequence", ""), ("playback_rate", 0.5), ("llm_model", ""),
                              ("detector", ""), ("relation_engine", ""), ("naming_engine", ""), ("answer_engine", ""),
                              ("voice", ""), ("voice_effect", ""),
                              ("tail_s", 1.5), ("camera_info_topic", "/camera/color/camera_info"),
                              ("record_depth", True),
                              ("live_max_age_days", 30.0), ("live_max_mb", 200.0), ("record_max_minutes", 30.0),
                              ("record_min_free_gb", 5.0)):
            self.declare_parameter(name, default)
        g = lambda name: self.get_parameter(name).value  # noqa: E731
        self.g = g
        self.models = {"llm": g("llm_model"), "detector": os.path.basename(g("detector")).rsplit(".", 1)[0],
                       "relation_engine": g("relation_engine"), "naming_engine": g("naming_engine"),
                       "answer_engine": g("answer_engine"), "voice": g("voice"),
                       "voice_effect": g("voice_effect")}
        self.tail_s = g("tail_s")
        self.answer_timeout_s = 30.0
        self.platform: Optional[dict] = None
        self.camera_mount: Optional[dict] = None   # the mount perception uses with the camera (live runs' meta)
        # the session of a dataset run (or of the single simulated run)
        self.session: Optional[SessionWriter] = None
        self.root: Optional[Path] = None
        self._final: Optional[Path] = None       # where a dataset run goes once complete (None: written in place)
        self._complete = True                    # whether the run being finished reached its end
        self._t0: Optional[float] = None
        self._since = 0.0                        # graphs stamped before this belong to an earlier run
        self._reset_at = 0.0
        self._last_frame = 0
        self._frame_of: Dict[Tuple[int, int], int] = {}   # image stamp -> frame number (dataset runs)
        self._latency = {}
        self._done_at: Optional[float] = None
        self._speaking = False
        self._unanswered = 0                     # questions asked whose answer has not been spoken yet
        # the light record of a live run, and a full recording with pictures
        self.live: Optional[live_log.LiveRecord] = None
        self._live_t0 = 0.0
        self._summary_gate = live_log.SummaryGate()
        self.recording: Optional[Recording] = None
        self._rec_t0 = 0.0
        self._rec_since: Optional[float] = None
        self._camera_subs: list = []
        self._pairs: Dict[Tuple[int, int], List[Optional[Image]]] = {}   # stamp -> [colour, depth]
        self._camera_matrix: Optional[list] = None
        self.max_record_s = float(g("record_max_minutes")) * 60.0
        self.min_free = int(float(g("record_min_free_gb")) * 1e9)
        self._stopped: Optional[str] = None      # why the last recording ended by itself or could not start
        self._space: Optional[dict] = None

        self.single = bool(g("session_dir"))
        if self.single:
            self._open(Path(g("session_dir")), {"scene": g("scene"), "title": g("title") or g("scene"),
                                                "sequence": g("sequence"), "playback_rate": g("playback_rate"),
                                                "input": "dataset"})
        elif g("sessions_dir"):
            self.sessions = Path(g("sessions_dir"))
            self.live_dir = Path(g("live_dir") or self.sessions.parent / "live")
            self.tracker = RunTracker()
            self.state_pub = self.create_publisher(String, "/cognitus/recorder/state", LATCHED)
            self.create_subscription(String, "/cognitus/dataset/status", self._on_status, LATCHED)
            self.create_subscription(String, "/cognitus/input/active", self._on_input, LATCHED)
            # woken (the screen's Activate or "Hey Kogi"; the brain latches it): a live record starts
            self._awake = False
            self.create_subscription(Bool, "/cognitus/robot/active", self._on_active, LATCHED)
            self.create_subscription(Bool, "/cognitus/console/record", self._on_record, LATCHED)
            self.create_subscription(SceneReset, "/cognitus/scene/reset", self._on_reset, 10)
            self.create_subscription(Empty, "/cognitus/console/delete_recordings", self._on_delete_recordings, 10)
            self.create_subscription(Empty, "/cognitus/console/forget", self._on_forget, 10)
            self.create_timer(3600.0, self._prune)
            self.create_timer(60.0, self._refresh_space)
            self._prune()
            self._publish_state()
            self.get_logger().info(f"recording dataset runs to {self.sessions}, live runs to {self.live_dir}")
        else:
            raise SystemExit("recorder: set session_dir (one run) or sessions_dir (the robot)")
        self.create_subscription(String, "/cognitus/platform", self._on_platform, LATCHED)
        self.create_subscription(String, "/cognitus/camera/mount", self._on_mount, LATCHED)
        self.create_subscription(String, "/cognitus/llm/state", self._on_llm, LATCHED)   # the model really answering
        self.create_subscription(DatasetFrame, "/cognitus/sim/frame", self._on_frame, 50)
        self.create_subscription(String, "/cognitus/scene/view", self._on_view, LATCHED)
        self.create_subscription(SceneGraph, "/cognitus/scene_graph", self._on_graph, 20)
        self.create_subscription(Utterance, "/cognitus/utterance", self._on_utterance, 10)
        self.create_subscription(SpeechAudio, "/cognitus/speech_audio", self._on_speech, 10)
        self.create_subscription(String, "/cognitus/sim/question", self._on_question, 10)
        self.create_subscription(String, "/cognitus/asked", self._on_transcript, 10)
        self.create_subscription(Bool, "/cognitus/speaking", self._on_speaking, LATCHED)
        self.create_subscription(String, "/cognitus/searches", self._on_search, 10)
        self.create_subscription(Empty, "/cognitus/sim/done", self._on_done, 1)
        self.create_timer(0.2, self._check_finished)

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _meta(self, run: dict) -> dict:
        return dict(run, platform=self.platform, created=time.strftime("%Y-%m-%dT%H:%M:%S%z"), **self.models)

    # -- dataset sessions
    def _open(self, root: Path, run: dict) -> None:
        """Start writing a dataset session at ``root``; session time starts at the next camera frame."""
        sequence = run.get("sequence")
        seq = json.loads((Path(sequence) / "meta.json").read_text()) if sequence else {}
        if root.exists() and not self.single:
            shutil.rmtree(root)                  # an earlier interrupted run of the same scene
        try:
            self.session = SessionWriter(root, self._meta(dict(
                run, source=run.get("source") or "ROS 2 live run", camera_matrix=seq.get("camera_matrix"),
                sensor=seq.get("sensor") or run.get("sensor"))))
        except OSError as exc:
            self.get_logger().error(f"run not recorded (disk: {exc}): {root}")
            shutil.rmtree(root, ignore_errors=True)
            return
        self.root = root
        self._t0, self._since = None, self._reset_at
        self._latency, self._unanswered, self._done_at = {}, 0, None
        self.get_logger().info(f"recording to {root}")

    def _close(self, keep: bool) -> None:
        """End the dataset session: keep it (in place of the scene's session) or drop it (a run cut short)."""
        if self.session is None:
            return
        session, root, final = self.session, self.root, self._final
        if keep and self._t0 is not None:
            session.update_meta(duration_s=round(self._now() - self._t0, 3), complete=self._complete)
        self.session, self.root, self._final, self._t0, self._done_at = None, None, None, None, None
        session.close()
        if keep and session.error is not None:
            self.get_logger().error(f"session not kept after a disk error ({session.error}): {root}")
            keep = False
        if not keep:
            shutil.rmtree(root, ignore_errors=True)
            self.get_logger().info(f"run not kept: {root}")
            return
        try:
            if final is not None:
                replace_session(root, final)
        except OSError as exc:
            self.get_logger().error(f"session could not be put in place ({exc}): {root}")
            return
        self.get_logger().info(f"session {'complete' if self._complete else 'kept (stopped early)'}: "
                               f"{final or root}")

    # -- live records and recordings
    def _open_live(self) -> None:
        try:
            self.live = live_log.LiveRecord(self.live_dir, self._meta({"input": "camera",
                                                                       "camera_mount": self.camera_mount}))
        except OSError as exc:
            self.get_logger().error(f"no live record (disk: {exc})")
            return
        self._live_t0 = self._now()
        self._summary_gate = live_log.SummaryGate()
        self._prune()
        self.get_logger().info(f"live record {self.live.root} (no pictures or sound)")

    def _close_live(self) -> None:
        if self.live is not None:
            self.live.close(duration_s=round(self._now() - self._live_t0, 3))
            self.live = None

    def _live_write(self, stream: str, record: dict) -> None:
        if self.live is not None and not self.live.write(stream, record):
            self.get_logger().error(f"live record closed after a disk error ({self.live.error})")
            self.live = None

    def _prune(self) -> None:
        keep = [self.live.root] if self.live is not None else []
        for path in live_log.prune(self.live_dir, time.time(), self.g("live_max_age_days") * 86400.0,
                                   int(self.g("live_max_mb") * 1024 * 1024), keep):
            self.get_logger().info(f"live record removed (retention): {path}")

    def _open_recording(self) -> None:
        free = free_bytes(self.sessions)
        if free < self.min_free:
            self._recording_failed(f"less than {self.min_free / 1e9:.0f} GB free on the robot's disk "
                                   f"({free / 1e9:.1f} GB): delete recordings to record")
            return
        root = unique_dir(self.sessions, f"{RECORDING_PREFIX}{_stamp()}")
        camera = next((c for c in (self.platform or {}).get("cameras", []) if c.get("role") == "depth"), {})
        try:
            self.recording = Recording(root, self._meta({
                "scene": root.name, "title": "Live camera", "playback_rate": 1.0, "source": "live camera",
                "input": "camera", "sensor": camera.get("model") or camera.get("name") or "robot camera",
                "camera_mount": self.camera_mount}),
                depth=bool(self.g("record_depth")))
        except OSError as exc:
            shutil.rmtree(root, ignore_errors=True)
            self._recording_failed(f"the recording could not start (disk: {exc})")
            return
        self.recording.camera_matrix = self._camera_matrix
        self._stopped = None
        self._rec_t0, self._rec_since = self._now(), time.time()
        self._camera_subs = [
            self.create_subscription(Image, "/cognitus/perception/color", lambda m: self._on_pair(m, 0), PAIR),
            self.create_subscription(Image, "/cognitus/perception/depth", lambda m: self._on_pair(m, 1), PAIR),
            self.create_subscription(CameraInfo, self.g("camera_info_topic"), self._on_info,
                                     qos_profile_sensor_data)]
        self.get_logger().info(f"recording the live camera with pictures to {self.recording.root}")

    def _close_recording(self, reason: Optional[str] = None) -> None:
        """End the recording: on the toggle, or by itself with ``reason`` (the toggle must be set again)."""
        if self.recording is None:
            return
        for sub in self._camera_subs:
            self.destroy_subscription(sub)
        self._camera_subs, self._rec_since = [], None
        self._pairs.clear()
        recording, self.recording = self.recording, None
        try:
            recording.close(self._now() - self._rec_t0)
        except OSError as exc:
            reason = reason or f"disk error: {exc}"
        self.get_logger().info(f"recording closed: {recording.root} ({len(recording.times)} pictures)"
                               + (f": {reason}" if reason else ""))
        if reason:
            self._recording_failed(reason)

    def _recording_failed(self, reason: str) -> None:
        """A recording ended by itself or could not start: say why, and do not reopen it on the latched toggle."""
        self._stopped = reason
        self.tracker.recording_stopped()
        self.get_logger().warning(f"recording: {reason}")
        self._publish_state()

    def _on_pair(self, msg: Image, which: int) -> None:
        """A half of the pair a scene graph was computed from (0 colour, 1 depth)."""
        key = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        self._pairs.setdefault(key, [None, None])[which] = msg
        while len(self._pairs) > PAIRS_KEPT:
            del self._pairs[next(iter(self._pairs))]

    def _record_picture(self, frame, msg: SceneGraph, now: float) -> None:
        """Store the pictures of the scene graph ``msg``, within the recording's limits."""
        colour, depth = self._pairs.pop((msg.header.stamp.sec, msg.header.stamp.nanosec), (None, None))
        if colour is None:
            return
        stamp = stamp_to_sec(msg.header.stamp)
        rec = self.recording
        try:
            depth_mm = None
            if depth is not None:
                raw = depth_image_to_array(depth)
                depth_mm = (np.nan_to_num(raw * 1000.0).clip(0, 65535).astype(np.uint16)
                            if raw.dtype.kind == "f" else raw.astype(np.uint16))
            k = rec.add(stamp - self._rec_t0, image_to_bgr(colour), depth_mm)
            rec.writer.write("frames", {"t": round(now - self._rec_t0, 3), "frame": k})
            self._write_graph(rec.writer, frame, now - self._rec_t0, stamp - self._rec_t0, k)
            if rec.writer.error is not None:
                raise OSError(rec.writer.error)
        except OSError as exc:
            self._close_recording(f"disk error: {exc}")
            return
        if now - self._rec_t0 >= self.max_record_s:
            self._close_recording(f"the {self.max_record_s / 60.0:g}-minute limit was reached")
        elif k % SPACE_CHECK_EVERY == 0 and free_bytes(rec.root) < self.min_free:
            self._close_recording(f"less than {self.min_free / 1e9:.0f} GB free on the robot's disk")

    def _on_info(self, msg: CameraInfo) -> None:
        self._camera_matrix = [float(v) for v in msg.k]
        if self.recording is not None and self.recording.camera_matrix is None:
            self.recording.camera_matrix = self._camera_matrix

    # -- following the stack
    def _apply(self, actions) -> None:
        for action in actions:
            if action.kind in (OPEN_DATASET, OPEN_LIVE) and self._done_at is not None:
                self._close(keep=True)                   # a finished run still waiting for its last sentence
            if action.kind == FINISH:
                self._complete = True
                self._done_at = time.monotonic()         # kept by _check_finished after the last sentence
            elif action.kind == STOPPED:
                if self._final is not None and self._final.exists():
                    self._close(keep=False)              # stopped early: the scene keeps its session
                else:
                    self._complete = False
                    self._done_at = time.monotonic()
            elif action.kind in (END, DISCARD):
                self._complete = True
                self._close(keep=action.kind == END)
            elif action.kind == OPEN_DATASET:
                st = action.status
                scene = session_name(st["scene"])
                self._open(self.sessions / f".{scene}.partial",
                           {"scene": st["scene"], "title": st.get("title") or st["scene"], "room": st.get("room"),
                            "sequence": st.get("sequence"), "playback_rate": st.get("playback_rate"),
                            "source": st.get("source"), "sensor": st.get("sensor"), "input": "dataset"})
                self._final = self.sessions / scene
                self._complete = True
            elif action.kind == OPEN_LIVE:
                self._open_live()
            elif action.kind == CLOSE:
                self._close_live()
            elif action.kind == OPEN_RECORDING:
                self._open_recording()
            elif action.kind == CLOSE_RECORDING:
                self._close_recording()
        if actions:
            self._publish_state()

    def _publish_state(self) -> None:
        if self.single or not rclpy.ok():                     # stopped: ROS is down, no one to tell
            return
        rec = self.recording
        kind = "live" if rec is not None else ("dataset" if self.session is not None else None)
        self._space = self._measure_space()
        self.state_pub.publish(String(data=json.dumps({
            "recording": rec is not None, "session": rec.root.name if rec is not None else None,
            "since": self._rec_since, "kind": kind, "stopped": self._stopped, "space": self._space})))

    def _recordings(self) -> List[Path]:
        if not self.sessions.is_dir():
            return []
        return sorted(p for p in self.sessions.iterdir() if p.is_dir() and p.name.startswith(RECORDING_PREFIX))

    def _measure_space(self) -> dict:
        recordings = self._recordings()
        return {"recordings": len(recordings), "used_bytes": sum(tree_bytes(p) for p in recordings),
                "free_bytes": free_bytes(self.sessions), "min_free_bytes": self.min_free}

    def _refresh_space(self) -> None:
        """The space the Console shows, checked every minute (a recording grows, other files come and go)."""
        if self._measure_space() != self._space:
            self._publish_state()

    def _on_delete_recordings(self, _msg: Empty) -> None:
        current = self.recording.root if self.recording is not None else None
        deleted = [p for p in self._recordings() if p != current]
        for path in deleted:
            shutil.rmtree(path, ignore_errors=True)
            self.get_logger().info(f"recording deleted (Console): {path}")
        self._publish_state()

    def _on_forget(self, _msg: Empty) -> None:
        """The Console's "forget everything": every live record (what the robot saw, took as asked and said) is
        deleted; a live run goes on in a new one.  Recordings the operator made are kept (their own delete button)."""
        running = self.live is not None
        self._close_live()
        if self.live_dir.is_dir():
            for path in self.live_dir.iterdir():
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
        self.get_logger().info("every live record deleted (forget everything)")
        if running:
            self._open_live()

    def _on_status(self, msg: String) -> None:
        self._apply(self.tracker.on_status(json.loads(msg.data)))

    def _on_input(self, msg: String) -> None:
        self._apply(self.tracker.on_input(json.loads(msg.data).get("input")))

    def _on_active(self, msg: Bool) -> None:
        woke, self._awake = msg.data and not self._awake, bool(msg.data)
        if woke:
            self._apply(self.tracker.on_activate())

    def _on_record(self, msg: Bool) -> None:
        self._apply(self.tracker.on_record(msg.data))

    def _on_reset(self, msg: SceneReset) -> None:
        self._reset_at = max(self._reset_at, stamp_to_sec(msg.stamp))
        if msg.input == "camera":
            self._summary_gate = live_log.SummaryGate()

    def _on_llm(self, msg: String) -> None:
        """The language model the brain uses (its mode may be the cloud's): the sessions name that one, not the
        local model the stack was started with."""
        try:
            state = json.loads(msg.data)
        except ValueError:
            return
        if not isinstance(state, dict) or not state.get("model"):
            return
        self.models.update(llm=state["model"], llm_mode=state.get("mode") or "")
        for writer in (self.session, self.live, self.recording.writer if self.recording else None):
            if writer is not None:
                writer.update_meta(llm=self.models["llm"], llm_mode=self.models["llm_mode"])

    def _on_mount(self, msg: String) -> None:
        """The camera mount perception uses (its status; ``state`` none while the camera is not the input)."""
        try:
            status = json.loads(msg.data)
        except ValueError:
            return
        if not isinstance(status, dict) or status.get("state") in (None, "none", "measuring"):
            return                                    # a mount being measured is not the one in use yet
        self.camera_mount = {k: status.get(k) for k in ("pitch_deg", "roll_deg", "height_m", "source", "noise")}
        for writer in (self.live, self.recording.writer if self.recording else None):
            if writer is not None:
                writer.update_meta(camera_mount=self.camera_mount)

    def _on_platform(self, msg: String) -> None:
        try:
            self.platform = json.loads(msg.data)
        except ValueError:
            return
        for writer in (self.session, self.live, self.recording.writer if self.recording else None):
            if writer is not None:
                writer.update_meta(platform=self.platform)

    def shutdown(self) -> None:
        """A run that reached its end and waits for its last sentence is kept as it is; a run in progress ends as
        the tracker says (one scenario: its session is kept as far as it got)."""
        if self._done_at is not None:
            self._close(keep=True)
        if not self.single:
            self._apply(self.tracker.on_shutdown())
        elif self.session is not None:
            self._complete = False               # stopped before the scenario's end
            self._close(keep=True)

    # -- streams
    def _writers(self) -> List[Tuple[SessionWriter, float]]:
        """The sessions that take the stack's text streams now, with their time origin."""
        out = []
        if self.session is not None and self._t0 is not None:
            out.append((self.session, self._t0))
        if self.recording is not None:
            out.append((self.recording.writer, self._rec_t0))
        return out

    def _on_frame(self, msg: DatasetFrame) -> None:
        if self.session is None:
            return
        now = self._now()
        if self._t0 is None:
            self._t0 = now
        self._last_frame = int(msg.frame)
        self._frame_of[(msg.stamp.sec, msg.stamp.nanosec)] = self._last_frame
        while len(self._frame_of) > 64:
            del self._frame_of[next(iter(self._frame_of))]
        self.session.write("frames", {"t": round(now - self._t0, 3), "frame": self._last_frame})

    def _on_graph(self, msg: SceneGraph) -> None:
        stamp, now = stamp_to_sec(msg.header.stamp), self._now()
        frame = None
        if self.session is not None and self._t0 is not None and stamp >= self._since:
            frame = msg_to_frame(msg)
            k = self._frame_of.get((msg.header.stamp.sec, msg.header.stamp.nanosec), self._last_frame)
            self._write_graph(self.session, frame, now - self._t0, stamp - self._t0, k)
        if self.session is not None and self.session.error is not None:
            self.get_logger().error(f"dataset run dropped after a disk error ({self.session.error})")
            self._close(keep=False)
            self._publish_state()
        if self.recording is not None:
            frame = frame or msg_to_frame(msg)
            self._record_picture(frame, msg, now)

    def _on_view(self, msg: String) -> None:
        """The brain's scene view: its stable facts go to the live record when they change."""
        if self.live is None:
            return
        try:
            facts, record = live_log.summary(json.loads(msg.data))
        except (ValueError, KeyError, TypeError):
            return
        written = self._summary_gate.offer(self._now() - self._live_t0, facts, record)
        if written is not None:
            self._live_write("summary", written)

    @staticmethod
    def _write_graph(writer: SessionWriter, frame, t: float, captured: float, k: int) -> None:
        record = frame.to_dict()
        record.pop("stamp", None)
        record.update(t=round(t, 3), frame=k, captured=round(captured, 3))
        writer.write("graphs", record)

    def _on_utterance(self, msg: Utterance) -> None:
        self._latency.pop(msg.text, None)                   # a repeated sentence moves to the newest place
        self._latency[msg.text] = (msg.latency_s, msg.question, stamp_to_sec(msg.stamp), msg.model)
        while len(self._latency) > PENDING_UTTERANCES:
            del self._latency[next(iter(self._latency))]

    def _on_speech(self, msg: SpeechAudio) -> None:
        """A sentence, or a part of it, starts to sound: recorded with its sentence's question, model and latency."""
        whole = msg.utterance or msg.text
        said = self._latency.pop(whole, None) if msg.last else self._latency.get(whole)
        latency, question, ready, model = said or (0.0, "", None, "")
        start = stamp_to_sec(msg.start)
        if msg.kind == "answer":
            self._unanswered = max(0, self._unanswered - 1)
        for writer, t0 in self._writers():
            wav = os.path.relpath(msg.wav_path, writer.root) if msg.wav_path else ""
            writer.write("speech", {
                "t": round(start - t0, 3), "duration": round(msg.duration_s, 3), "kind": msg.kind, "text": msg.text,
                "refs": list(msg.refs), "question": question, "latency_s": round(latency, 3),
                "t_request": None if ready is None else round(ready - latency - t0, 3), "model": model, "wav": wav})
        self._live_write("speech", {"t": round(start - self._live_t0, 3), "duration": round(msg.duration_s, 3),
                                    "kind": msg.kind, "text": msg.text, "refs": list(msg.refs),
                                    "question": question})

    def _on_question(self, msg: String) -> None:
        if self.session is None or self._t0 is None:
            return
        q = json.loads(msg.data)
        q["scheduled"] = q["t"]
        q["t"] = round(self._now() - self._t0, 3)       # when the person actually started asking
        q["wav"] = os.path.relpath(q["wav"], self.root)
        self._unanswered += 1
        self.session.write("questions", q)

    def _on_transcript(self, msg: String) -> None:
        now = self._now()
        for writer, t0 in self._writers():
            writer.write("transcripts", {"t": round(now - t0, 3), "text": msg.data})
        self._live_write("transcripts", {"t": round(now - self._live_t0, 3), "text": msg.data})

    def _on_search(self, msg: String) -> None:
        targets = self._writers() + ([(None, self._live_t0)] if self.live is not None else [])
        for writer, t0 in targets:
            record = json.loads(msg.data)
            record["t"] = round(record["t"] - t0, 3)
            for hit in record["found"] + record["similar"]:
                hit["captured"] = round(hit["captured"] - t0, 3)
            if writer is None:
                self._live_write("searches", record)
            else:
                writer.write("searches", record)

    def _on_speaking(self, msg: Bool) -> None:
        self._speaking = msg.data

    def _on_done(self, _msg: Empty) -> None:
        if self.single:
            self._done_at = time.monotonic()

    def _check_finished(self) -> None:
        if self._done_at is None or self._speaking or time.monotonic() - self._done_at < self.tail_s:
            return
        if self._unanswered and time.monotonic() - self._done_at < self.answer_timeout_s:
            return                               # let the robot finish answering
        self._close(keep=True)
        if self.single:
            raise SystemExit(0)
        self._publish_state()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = RecorderNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)    # the stop is under way: a repeated signal (a launch
        signal.signal(signal.SIGTERM, signal.SIG_IGN)   # passes on one its group already had) must not cut it
        node.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
