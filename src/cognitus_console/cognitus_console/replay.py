"""A recorded session played on its own clock: the Console's replay source.

Every message is built once when the session is loaded (:mod:`cognitus_console.state`) and published at its session
time ``t / speed`` seconds after playback starts (on Activate, or at once with ``autostart``); with ``loop`` the
replay restarts 2 s after the session ends, as a new epoch.  Each scene graph is shown on the camera image that was
captured for it, so the overlay matches the picture.

The selector of the robot screen offers the recorded sessions next to this one (``sessions_dir``, by default the
session's parent directory; hidden folders such as a run still being written are left out) for video production:
load another session (read in a worker thread, so a long recording never stalls the screen), play, pause, stop,
loop.  A pause freezes
the session clock (``hello.speed`` 0); Stop clears the screen (a new epoch) and Play starts the session again.
The hardware report the session was recorded on (``meta["platform"]``, when the recorder stored one) is sent as
``platform`` for the System view; onboarding answers are refused (nobody is there to answer).
"""

from __future__ import annotations

import asyncio
import bisect
import copy
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from cognitus_sim.library import room_type
from cognitus_spatial import frame_from_dict
from cognitus_sim.session import read_session

from .server import inside
from .state import (FrameBuilder, TAIL_S, SEARCH_SHOWN_S, answer_tone, camera_info, library_message,
                    platform_message, player_message, question_message, replay_states, search_message,
                    speech_message, state_message, state_timeline)

DEPTH_RANGE_M = (0.5, 5.0)     # the studio's depth colouring of recorded scenes
RESTART_AFTER_S = 2.0
END_TAIL_S = 0.8               # the session ends this long after the last sentence
NO_LIVE = "a replay shows recorded sessions; live input runs on the robot's stack"
_ORDER = {"frame": 0, "state": 1, "question": 2, "speech": 3, "search": 4}
# what loading a session sets (read in a worker thread on a copy of the source, then taken over on the loop)
_LOADED = ("session_dir", "meta", "sequence", "frames", "_frame_times", "duration", "size", "_info", "messages",
           "sessions", "_loads")
# a picture's key is (loads before its session) * FRAME_SPAN + its frame: every session loaded gets keys of its own, so
# neither the server's cache nor a browser's (pictures are cacheable in replay) shows another session's frame under it
FRAME_SPAN = 1_000_000


def resolve_sequence(recorded: Optional[str], session_dir: Path, root: Path) -> Optional[Path]:
    """The sequence directory a session was recorded from, on this machine: an existing absolute path as is, a
    relative path against the session, a container path (``/workspace/...``) against the repository root; ``None``
    for a session of the live camera (recorded without a sequence: no images to show)."""
    if not recorded:
        return None
    path = Path(recorded)
    if not path.is_absolute():
        return session_dir / path
    if not path.exists() and str(path).startswith("/workspace/"):
        return root / path.relative_to("/workspace")
    return path


def session_library(sessions_dir: Path) -> Dict[str, Path]:
    """The recorded sessions in ``sessions_dir`` (directories with a ``meta.json``), by directory name; hidden
    folders (a run being written, a session being replaced) are left out."""
    if not sessions_dir.is_dir():
        return {}
    return {d.name: d for d in sorted(sessions_dir.iterdir())
            if not d.name.startswith(".") and (d / "meta.json").is_file()}


class ReplaySource:
    mode = "replay"
    cacheable = True

    def __init__(self, session_dir: Path, root: Path, speed: float = 1.0, loop: bool = False,
                 autostart: bool = False, audio: bool = False, sessions_dir: Optional[Path] = None):
        self.root = Path(root)
        self.rate = float(speed)
        self.loop = loop
        self.autostart = autostart
        self.with_audio = audio
        self.sessions_dir = Path(sessions_dir) if sessions_dir else Path(session_dir).resolve().parent
        self.sessions: Dict[str, Path] = {}
        self._hub = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._task: Optional[asyncio.Task] = None
        self._loading: Optional[asyncio.Task] = None
        self.state = "waiting"          # waiting (for Activate) | playing | paused | stopped
        self._start: Optional[float] = None   # loop time of the last (re)start or resume
        self._offset = 0.0              # session time at that moment
        self._next = 0                  # index of the next message to publish
        self._loads = -1                # sessions loaded before this one (the pictures' keys)
        self._load(Path(session_dir))

    def _load(self, session_dir: Path) -> None:
        self._loads += 1
        self.session_dir = session_dir
        data = read_session(self.session_dir)
        self.meta = data["meta"]
        self.sequence = resolve_sequence(self.meta.get("sequence"), self.session_dir, self.root)
        seq_meta_path = self.sequence / "meta.json" if self.sequence is not None else None
        seq_meta = json.loads(seq_meta_path.read_text()) if seq_meta_path and seq_meta_path.is_file() else {}

        self.frames = sorted(data["frames"], key=lambda f: f["t"])
        self._frame_times = [f["t"] for f in self.frames]
        graphs = sorted(data["graphs"], key=lambda g: g["t"])
        speech = sorted(data["speech"], key=lambda e: e["t"])
        questions = sorted(data["questions"], key=lambda q: q["t"])
        searches = sorted(data["searches"], key=lambda s: s["t"])

        end = self.meta.get("duration_s") or (self._frame_times[-1] if self._frame_times else 0.0)
        self.duration = max([end] + [e["t"] + e["duration"] + END_TAIL_S for e in speech])

        size = next((g["size"] for g in graphs if g.get("size") and g["size"][0] > 0), None)
        if size is None:
            size = [seq_meta.get("width", 640), seq_meta.get("height", 480)]
        self.size = [int(size[0]), int(size[1])]
        matrix = self.meta.get("camera_matrix") or seq_meta.get("camera_matrix")
        rate = self.meta.get("playback_rate")
        source = self.meta.get("source") or "NYU Depth V2 raw"
        self._info = {
            "mode": self.mode, "title": self.meta.get("title") or self.meta.get("scene"),
            "scene": self.meta.get("scene"),
            "source": f"{source} · replay {rate:g}×" if rate else source,
            "sensor": self.meta.get("sensor") or seq_meta.get("sensor"),
            "engine": self.meta.get("relation_engine") or next((g.get("engine") for g in graphs if g.get("engine")),
                                                              None),
            "llm": self.meta.get("llm") or None, "llm_mode": self.meta.get("llm_mode") or None,
            "detector": self.meta.get("detector") or None,
            "duration_s": round(self.duration, 3),
            "camera": camera_info(matrix, self.size) if matrix is not None else None,
            "depth_range_m": list(DEPTH_RANGE_M),
            "capabilities": {"ask": False, "stop": False, "audio": self.with_audio, "desktop": False,
                             "sleep": False},
        }
        self.messages = self._schedule(graphs, speech, questions, searches)
        self.sessions = session_library(self.sessions_dir)

    # -- schedule
    def frame_at(self, t: float) -> Optional[int]:
        """The sequence frame the camera had published at session time ``t``."""
        i = bisect.bisect_right(self._frame_times, t + 0.001) - 1
        return self.frames[i]["frame"] if i >= 0 else None

    def _audio_url(self, wav: Optional[str]) -> Optional[str]:
        if not (self.with_audio and wav):
            return None
        name = wav[len("audio/"):] if wav.startswith("audio/") else wav
        return f"/media/audio/{name}"

    def _schedule(self, graphs, speech, questions, searches) -> List[Tuple[float, dict]]:
        events: List[Tuple[float, int, dict]] = []
        builder = FrameBuilder()
        for g in graphs:
            captured = g.get("captured")
            key = self.frame_at(captured) if captured is not None else None
            key = g.get("frame") if key is None else key
            key = None if self.sequence is None or key is None else self._key(key)   # live session: no pictures
            image = {"rgb": None if key is None else f"/media/rgb/{key}.jpg",
                     "depth": None if key is None else f"/media/depth/{key}.jpg", "size": self.size}
            events.append((g["t"], _ORDER["frame"], builder.build(frame_from_dict(g), g["t"], captured, image)))
        for t, state in state_timeline(replay_states(speech, questions, searches)):
            events.append((t, _ORDER["state"], state_message(t, state)))
        for q in questions:
            events.append((q["t"], _ORDER["question"], question_message(q, self._audio_url(q.get("wav")))))
        for e in speech:
            msg = speech_message(e, answer_tone(e, questions, searches), self._audio_url(e.get("wav")),
                                 self.meta.get("llm"))
            events.append((e["t"], _ORDER["speech"], msg))
        for s in searches:
            answer = next((e for e in speech if e["t"] >= s["t"] and e.get("kind") == "answer"), None)
            until = answer["t"] + answer["duration"] + TAIL_S if answer else s["t"] + SEARCH_SHOWN_S
            events.append((s["t"], _ORDER["search"], search_message(s, until, self._image_url)))
        events.sort(key=lambda e: (e[0], e[1]))
        return [(t, msg) for t, _, msg in events]

    def _image_url(self, captured: float) -> Optional[str]:
        key = self.frame_at(captured) if self.sequence is not None else None
        return None if key is None else f"/media/rgb/{self._key(key)}.jpg"

    def _key(self, frame: int) -> int:
        return self._loads * FRAME_SPAN + int(frame)

    def _frame(self, key: int) -> Optional[int]:
        """The frame of this session that picture ``key`` shows; None for another session's key."""
        loads, frame = divmod(int(key), FRAME_SPAN)
        return frame if loads == self._loads and self.sequence is not None else None

    # -- source interface
    @property
    def speed(self) -> float:
        """Session seconds per wall second: 0 while paused or stopped, so the browsers' clocks hold."""
        return 0.0 if self.state in ("paused", "stopped") else self.rate

    def info(self) -> dict:
        return self._info

    def clock(self) -> float:
        if self.state != "playing" or self._start is None:
            return self._offset
        return self._offset + (self._loop.time() - self._start) * self.rate

    async def start(self, hub) -> None:
        self._hub = hub
        self._loop = asyncio.get_running_loop()
        hub.publish(self.library())
        self._publish_platform()
        if self.autostart:
            hub.activated = True
            self._play_from_start()
        else:
            hub.publish(self.player())

    async def stop(self) -> None:
        task = self._halt()
        if task is not None:
            try:
                await task
            except asyncio.CancelledError:
                pass

    def activate(self) -> None:
        if self.state == "waiting":
            self._play_from_start()

    def deactivate(self) -> Optional[str]:
        return "sleep is only available on the live robot"

    def ask(self) -> Optional[str]:
        return "ask is not available in replay"

    def select_input(self, kind: str) -> Optional[str]:
        return NO_LIVE

    def answer(self, step: str, value) -> Optional[str]:
        return "onboarding is not available in replay"

    def record(self, on: bool) -> Optional[str]:
        return "recording is only available on the live robot"

    def delete_recordings(self) -> Optional[str]:
        return "recordings are deleted on the live robot"

    def forget(self) -> Optional[str]:
        return "a replay has no memory to forget"

    def mount(self, command: dict) -> Optional[str]:
        return "the camera mount is measured on the live robot"

    def screen(self, target: str) -> Optional[str]:
        return "the desktop switch is only available on the live robot"

    def stop_robot(self) -> Optional[str]:
        return "a replay has no motion to stop"

    def language_model(self, mode: str, api_key: Optional[str]) -> Optional[str]:
        return "the language model is chosen on the live robot"

    def _publish_platform(self) -> None:
        """The hardware report the session was recorded on (``meta["platform"]``), for the System view."""
        report = self.meta.get("platform")
        if isinstance(report, dict):
            self._hub.publish(platform_message(self.clock(), report))

    def scene(self, action: str, item: Optional[str], on: bool) -> Optional[str]:
        """The selector's commands: load another session, play, pause, stop, loop."""
        if action == "load":
            path = self.sessions.get(item or "")
            if path is None:
                return f"no recorded session {item!r} in {self.sessions_dir}"
            if self._loading is not None:
                return "another session is being loaded"
            if self.state == "playing":           # paused where it was while the other one loads (and if it fails)
                self._offset, self.state = self.clock(), "paused"
            self._halt()
            self._loading = asyncio.ensure_future(self._load_session(path))
        elif action == "play":
            if self.state == "playing":
                return None
            if self.state == "paused":
                self._resume()
            else:
                self._play_from_start()
        elif action == "pause":
            if self.state != "playing":
                return None
            self._offset = self.clock()
            self._halt()
            self.state = "paused"
            self._hub.refresh_hello()
            self._hub.publish(self.player())
        elif action == "stop":
            self._halt()
            self.state, self._offset, self._next = "stopped", 0.0, 0
            self._hub.restart()
            self._hub.publish(self.player())
        else:                                   # loop
            self.loop = bool(on)
            self._hub.publish(self.player())
        return None

    async def _load_session(self, path: Path) -> None:
        """Read ``path`` in a worker thread on a copy of this source, then show it from the start."""
        loaded = copy.copy(self)
        try:
            await self._loop.run_in_executor(None, loaded._load, path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._hub.publish({"type": "error", "message": f"session {path.name} could not be loaded: {exc}"})
            self._hub.refresh_hello()            # the one shown stays, paused where it was
            self._hub.publish(self.player())
            return
        finally:
            self._loading = None
        self.__dict__.update({key: getattr(loaded, key) for key in _LOADED})
        self._halt()                            # a Play pressed while it was loading played the previous one
        self._begin(new_epoch=True)
        self._hub.publish(self.library())
        self._publish_platform()

    def library(self) -> dict:
        items = []
        for name, path in self.sessions.items():
            try:
                meta = json.loads((path / "meta.json").read_text())
            except ValueError:
                continue                       # a session being written
            scene = str(meta.get("scene") or name)
            items.append({"id": name, "title": meta.get("title") or scene, "room": room_type(scene),
                          "duration_s": meta.get("duration_s")})
        return library_message(self.clock(), "sessions", items)

    def player(self) -> dict:
        status = {"scene": self.session_dir.name, "title": self._info["title"],
                  "room": room_type(str(self.meta.get("scene") or self.session_dir.name)),
                  "state": "stopped" if self.state == "waiting" else self.state, "t": self.clock(),
                  "duration_s": self.duration, "loop": self.loop}
        return player_message(self.clock(), "replay", status, False, NO_LIVE)

    def thumbnail(self, item: str) -> Optional[np.ndarray]:
        """The first picture of a listed session (blocking; called in a worker thread)."""
        path = self.sessions.get(item)
        if path is None:
            return None
        meta = json.loads((path / "meta.json").read_text())
        sequence = resolve_sequence(meta.get("sequence"), path, self.root)
        if sequence is None:
            return None                        # a live session: no pictures were kept
        with open(path / "frames.jsonl") as f:
            first = f.readline()
        frame = json.loads(first)["frame"] if first.strip() else 0
        image = sequence / "rgb" / f"{frame:06d}.jpg"
        return cv2.imread(str(image)) if image.is_file() else None

    def rgb_file(self, key: int) -> Optional[Tuple[Path, int]]:
        frame = self._frame(key)
        return None if frame is None else (self.sequence, frame)

    def rgb(self, key: int) -> Optional[np.ndarray]:
        frame = self._frame(key)
        if frame is None:
            return None
        path = self.sequence / "rgb" / f"{frame:06d}.jpg"
        return cv2.imread(str(path)) if path.is_file() else None

    def depth(self, key: int) -> Optional[np.ndarray]:
        frame = self._frame(key)
        if frame is None:
            return None
        path = self.sequence / "depth" / f"{frame:06d}.png"
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED) if path.is_file() else None
        return None if raw is None else raw.astype(np.float32) / 1000.0

    def audio(self, path: str) -> Optional[Path]:
        if not self.with_audio:
            return None
        return inside(self.session_dir / "audio", path)

    # -- playback
    def _halt(self) -> Optional[asyncio.Task]:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
        return task

    def _play_from_start(self) -> None:
        self._begin(new_epoch=self.state != "waiting" or self._next > 0)   # something was shown: clear the screens

    def _begin(self, new_epoch: bool) -> None:
        self.state, self._offset, self._next = "playing", 0.0, 0
        self._start = self._loop.time()
        if new_epoch:
            self._hub.restart()
        self._hub.publish(self.player())
        self._task = asyncio.ensure_future(self._run())

    def _resume(self) -> None:
        self.state = "playing"
        self._start = self._loop.time()
        self._hub.refresh_hello()               # the clock runs again
        self._hub.publish(self.player())
        self._task = asyncio.ensure_future(self._run())

    async def _run(self) -> None:
        while True:
            while self._next < len(self.messages):
                t, msg = self.messages[self._next]
                delay = (t - self.clock()) / self.rate
                if delay > 0:
                    await asyncio.sleep(delay)
                self._hub.publish(msg)
                self._next += 1
            if not self.loop:
                delay = (self.duration - self.clock()) / self.rate
                if delay > 0:
                    await asyncio.sleep(delay)
                self._offset, self._next = self.duration, len(self.messages)
                self.state = "stopped"
                self._task = None
                self._hub.refresh_hello()
                self._hub.publish(self.player())
                return
            delay = (self.duration + RESTART_AFTER_S - self.clock()) / self.rate
            if delay > 0:
                await asyncio.sleep(delay)
            self._offset, self._next, self._start = 0.0, 0, self._loop.time()
            self._hub.restart()
            self._hub.publish(self.player())
