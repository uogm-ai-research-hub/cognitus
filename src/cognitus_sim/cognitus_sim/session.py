"""The on-disk record of one run, shared by the ROS recorder, the offline
replay and the video studio.

A session directory holds::

    meta.json         what ran: scene, sequence, playback rate, models, source
    frames.jsonl      {"t", "frame"}: which sequence frame the camera published when
    graphs.jsonl      {"t", "frame", "engine", "size", "objects", "relations", "support", "gravity", "dropped",
                      "timing_ms"}: every scene graph (SceneFrame.to_dict)
    speech.jsonl      {"t", "duration", "kind", "text", "refs", "question", "latency_s", "t_request", "model", "wav"}:
                      what the robot said (a long sentence in parts, each with the sentence's question, model and
                      latency; ``question`` as the robot understood it)
    questions.jsonl   {"t", "duration", "text", "wav"}: questions people asked, as audio (the scenario's wording)
    transcripts.jsonl {"t", "text"}: the questions the robot took, as it understood them
    searches.jsonl    {"t", "queries", "frames_searched", "elapsed_s", "found", "similar"}: searches for named objects
    audio/            the WAV files referenced above that the session keeps (a ``wav`` may also point outside it,
                      to the simulated questions' shared folder, or be empty when the voice kept no file)

All ``t`` values are seconds since the session started.  An answer replies to the latest question asked before the
robot set out to answer it (:func:`answered_question`), never to the one with the same text: speech recognition may
change case, punctuation and words.  The stream files reach the disk at least every
``sync_every_s`` (an fsync), ``meta.json`` is replaced atomically, and a reader skips a last line torn by a power
cut.  A disk error never escapes the writer: it is kept in ``error`` and later writes are dropped, so the process
that records keeps running and decides what to do with the session.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

STREAMS = ("frames", "graphs", "speech", "questions", "transcripts", "searches")
SYNC_EVERY_S = 5.0


def write_json(path: Path, data: dict) -> None:
    """Replace ``path`` with ``data`` atomically (a reader never sees half a file)."""
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w") as f:
        f.write(json.dumps(data, indent=1))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def unique_dir(parent: Path, name: str) -> Path:
    """``parent / name``, or ``name-2``, ``name-3`` ... when that exists (two records started in one second)."""
    path, n = Path(parent) / name, 1
    while path.exists():
        n += 1
        path = Path(parent) / f"{name}-{n}"
    return path


class SessionWriter:
    """Writes ``meta.json`` and one JSON-lines file per stream (a session's by default; the light live record of
    :mod:`cognitus_sim.live_log` has streams of its own and no audio folder)."""

    def __init__(self, root: Path, meta: dict, streams: Sequence[str] = STREAMS, audio: bool = True,
                 sync_every_s: float = SYNC_EVERY_S):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        if audio:
            (self.root / "audio").mkdir(exist_ok=True)
        write_json(self.root / "meta.json", meta)
        self._files = {name: open(self.root / f"{name}.jsonl", "w") for name in streams}
        self._lock = threading.Lock()
        self.sync_every_s = sync_every_s
        self._synced = time.monotonic()
        self.bytes_written = 0
        self.error: Optional[str] = None          # the first disk error; nothing is written after it

    def write(self, stream: str, record: dict) -> bool:
        """Append ``record`` to ``stream``; False once a disk error happened (then and later)."""
        with self._lock:
            if self.error is not None:
                return False
            line = json.dumps(record, separators=(",", ":")) + "\n"
            try:
                f = self._files[stream]
                f.write(line)
                f.flush()
                if time.monotonic() - self._synced >= self.sync_every_s:
                    self._sync()
            except OSError as exc:
                self.error = f"{stream}: {exc}"
                return False
            self.bytes_written += len(line)
            return True

    def _sync(self) -> None:
        for f in self._files.values():
            os.fsync(f.fileno())
        self._synced = time.monotonic()

    def update_meta(self, **fields) -> None:
        with self._lock:
            if self.error is not None:
                return
            try:
                meta = json.loads((self.root / "meta.json").read_text())
                meta.update(fields)
                write_json(self.root / "meta.json", meta)
            except (OSError, ValueError) as exc:
                self.error = f"meta.json: {exc}"

    def close(self) -> None:
        with self._lock:
            for f in self._files.values():
                try:
                    if self.error is None:
                        f.flush()
                        os.fsync(f.fileno())
                    f.close()
                except OSError as exc:
                    self.error = self.error or f"close: {exc}"


def replace_session(partial: Path, final: Path) -> None:
    """Put the finished session ``partial`` in place of ``final`` (a previous session of the same scene, if any).
    The old folder is renamed aside before the new one is moved in, so ``final`` is never half written."""
    partial, final = Path(partial), Path(final)
    old = final.with_name("." + final.name + ".old")
    if old.exists():
        shutil.rmtree(old)
    if final.exists():
        os.replace(final, old)
    os.replace(partial, final)
    if old.exists():
        shutil.rmtree(old)


def read_stream(root: Path, stream: str) -> List[dict]:
    """The records of ``stream``; a torn last line (the writer stopped mid-line) is left out."""
    path = Path(root) / f"{stream}.jsonl"
    if not path.exists():
        return []
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    records = [json.loads(line) for line in lines[:-1]]
    if lines:
        try:
            records.append(json.loads(lines[-1]))
        except ValueError:
            pass
    return records


def answered_question(answer: dict, questions: Sequence[dict]) -> Optional[dict]:
    """The question a recorded answer replies to: the latest one a person started asking before the robot set out to
    answer (its request; its start when no request was recorded).  None for what is not an answer to a question."""
    if answer.get("kind") != "answer" or not answer.get("question"):
        return None
    start = answer["t_request"] if answer.get("t_request") is not None else answer["t"]
    asked = [q for q in questions if q["t"] <= start]
    return max(asked, key=lambda q: q["t"]) if asked else None


def first_answers(speech: Sequence[dict], questions: Sequence[dict]) -> List[Optional[dict]]:
    """For each question (in order), the first recorded speech that answers it, or None."""
    first: List[Optional[dict]] = [None] * len(questions)
    for e in sorted(speech, key=lambda e: e["t"]):
        q = answered_question(e, questions)
        if q is not None:
            k = next(i for i, other in enumerate(questions) if other is q)
            first[k] = first[k] or e
    return first


def read_session(root: Path) -> Dict[str, object]:
    root = Path(root)
    data: Dict[str, object] = {"meta": json.loads((root / "meta.json").read_text())}
    for name in STREAMS:
        data[name] = read_stream(root, name)
    return data

