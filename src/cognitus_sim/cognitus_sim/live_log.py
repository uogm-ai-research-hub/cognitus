"""The light record of a live run: decisions and summaries, never pictures or sound.

Live runs on the robot keep no video (by design).  A live record holds what the robot decided and said:

    meta.json         when, which models, the hardware report
    summary.jsonl     {"t", "objects": [{"name", "label", "distance_m"}], "relations": [[a, label, b]], "place"}:
                      the stable scene facts of the brain's scene memory, written only when they change and at
                      most once per ``min_period_s``
    speech.jsonl      {"t", "duration", "kind", "text", "refs", "question"}: what the robot said (text only)
    transcripts.jsonl {"t", "text"}: the questions the robot took, as it understood them
    searches.jsonl    the searches for named objects (as in a session)

Live records live in ``<data_dir>/live/<YYYYmmdd-HHMMSS>/``.  A run is written in chunks (:class:`LiveRecord`): a
new folder starts at local midnight and when the current one passes ``CHUNK_BYTES``, each naming the run's first
folder (``run``) and its part, so a run of days is pruned piece by piece.  The recorder prunes every hour
(:func:`prune`): records older than ``max_age_s`` (30 days) or beyond ``max_bytes`` (200 MB) in total, oldest
first; the newest record and the chunk being written are never deleted.  The episodic memory of the brain is
separate and unchanged.  Pure Python apart from the files; the recorder node drives it.
"""

from __future__ import annotations

import math
import shutil
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .session import SessionWriter, unique_dir

STREAMS = ("summary", "speech", "transcripts", "searches")
MAX_AGE_S = 30 * 24 * 3600.0
MAX_BYTES = 200 * 1024 * 1024
CHUNK_BYTES = 20 * 1024 * 1024


def summary(view: dict) -> Tuple[Tuple, Dict[str, Any]]:
    """``(facts, record)`` of the brain's scene view (``/cognitus/scene/view``,
    :func:`cognitus_spatial.language.memory_view`): the stable facts (objects in view, stable relations between them,
    the place) as a comparable key, and the record that is written when the key changes.  Distances are in the
    record but not in the key, so a robot that stands still writes nothing."""
    objects = sorted(view["objects"], key=lambda o: o["name"])
    relations = sorted(tuple(rel) for rel in view["relations"])
    place = (view.get("place") or {}).get("label")
    facts = (tuple(o["name"] for o in objects), tuple(relations), place)
    record = {"objects": [{"name": o["name"], "label": o["label"], "distance_m": o.get("distance_m")}
                          for o in objects],
              "relations": [list(rel) for rel in relations], "place": place}
    return facts, record


class SummaryGate:
    """Lets a summary through only when the facts changed, and at most once per ``min_period_s``; a change that
    comes too soon is written with the first offer after the period (as it is by then)."""

    def __init__(self, min_period_s: float = 1.0):
        self.min_period_s = min_period_s
        self._facts: Optional[Tuple] = None      # facts last written
        self._last = -math.inf

    def offer(self, t: float, facts: Tuple, record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if facts == self._facts or t - self._last < self.min_period_s:
            return None
        self._facts, self._last = facts, t
        return dict(record, t=round(t, 3))


class LiveRecord:
    """The light record of one live run, written in chunks under ``live_dir`` (see the module text).  The same
    interface as :class:`~cognitus_sim.session.SessionWriter`: ``write``, ``update_meta``, ``close``, ``root`` (the
    chunk being written) and ``error``."""

    def __init__(self, live_dir: Path, meta: dict, chunk_bytes: int = CHUNK_BYTES,
                 wall: Callable[[], float] = time.time):
        self.live_dir = Path(live_dir)
        self.meta = dict(meta)
        self.chunk_bytes = chunk_bytes
        self.wall = wall
        self.run: Optional[str] = None
        self.part = 0
        self.writer = self._open()

    def _open(self) -> SessionWriter:
        now = self.wall()
        path = unique_dir(self.live_dir, time.strftime("%Y%m%d-%H%M%S", time.localtime(now)))
        self.run = self.run or path.name
        self.part += 1
        self._day = date.fromtimestamp(now)
        return SessionWriter(path, dict(self.meta, started=path.name, run=self.run, part=self.part),
                             streams=STREAMS, audio=False)

    @property
    def root(self) -> Path:
        return self.writer.root

    @property
    def error(self) -> Optional[str]:
        return self.writer.error

    def write(self, stream: str, record: dict) -> bool:
        if self.writer.bytes_written >= self.chunk_bytes or date.fromtimestamp(self.wall()) != self._day:
            previous = self.writer
            self.writer = self._open()
            previous.update_meta(next=self.writer.root.name)
            previous.close()
        return self.writer.write(stream, record)

    def update_meta(self, **fields) -> None:
        """Into the chunk being written and every later one."""
        self.meta.update(fields)
        self.writer.update_meta(**fields)

    def close(self, **fields) -> None:
        self.writer.update_meta(**fields)
        self.writer.close()


def _size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def prune(root: Path, now: float, max_age_s: float = MAX_AGE_S, max_bytes: int = MAX_BYTES,
          keep: Sequence[Path] = ()) -> List[Path]:
    """Delete live records under ``root`` older than ``max_age_s`` and then, oldest first, until the rest fit in
    ``max_bytes``; ``keep`` (the chunk being written) and the newest record are never deleted.  Returns what was
    deleted."""
    root = Path(root)
    if not root.is_dir():
        return []
    keep = {Path(k).resolve() for k in keep}
    records = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: (p.stat().st_mtime, p.name))
    if records:
        keep.add(records[-1].resolve())
    sizes = {p: _size(p) for p in records}
    total = sum(sizes.values())
    deleted = []
    for path in records:
        if path.resolve() in keep:
            continue
        if now - path.stat().st_mtime > max_age_s or total > max_bytes:
            shutil.rmtree(path, ignore_errors=True)
            total -= sizes[path]
            deleted.append(path)
    return deleted
