"""Episodic memory: what the robot saw and was told, with when, in a single SQLite file.

Every scene event (an object confirmed, a span in view, a relation becoming stable) and every utterance is stored
with its time.  Retrieval is exact: the brain asks for the episodes of the object labels a question mentions, and
full-text search (FTS5, stemmed, ranked by bm25) covers words that are not labels.  No embedding model or vector
database is needed, which keeps the memory footprint on the robot to a few kilobytes of SQLite.

Two classes:

* :class:`EpisodeStore` owns the file for the lifetime of the brain: the schema (and the migration of older files),
  write-ahead logging with one transaction per batch, retention (``keep_s``, 2 days, oldest first; a size cap as a
  backstop; checked at start and hourly by :meth:`EpisodeStore.maintain`), forgetting everything at once (the
  Console's "forget everything") or one place (a recorded scene that runs again), and database errors: a busy or full
  disk skips the write and is logged, a corrupt file is moved aside and a fresh one started, so the brain never stops
  over its memory.
* :class:`EpisodicMemory` is one session's view on it, used by the brain: it records into the session and recalls from
  every session of the same **site** within the retention time.  The site is the place the robot is in for the live
  camera (the place manager's place, ``place-3``, when the motion stack runs; the configured site, ``home``, when it
  does not), and ``scene:<id>`` for a recorded scene, so recorded scenes never mix with each other or with the robot's
  own memories.  Two places found to be one merge their memories (:meth:`EpisodeStore.merge_sites`).  The labels of the
  site are kept in memory, so a question never scans the file.

Each row carries its wall-clock time (UTC seconds) and whether the clock was synchronised then (``clock_ok``), so an
answer can say "yesterday at 15:20" only when that time is trustworthy (:mod:`.clock`).
"""

from __future__ import annotations

import logging
import math
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

SCHEMA_VERSION = 2
KEEP_S = 2 * 86400.0                 # two days of memory
MAX_BYTES = 200 * 2 ** 20            # backstop for the file size (the live records use the same cap)
MAINTAIN_EVERY_S = 3600.0
PRUNE_BATCH = 5000
RECALLED_KINDS_EXCLUDED = ("question", "utterance")   # the robot's own sentences and the questions asked of it

_COLUMNS = ("session", "site", "wall_time", "scene_time", "end_time", "clock_ok", "kind", "subject", "label",
            "relation", "object", "distance", "bearing", "text")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY,
    session TEXT NOT NULL,
    site TEXT NOT NULL DEFAULT '',
    wall_time REAL NOT NULL,
    scene_time REAL NOT NULL,
    end_time REAL,
    clock_ok INTEGER NOT NULL DEFAULT 0,
    kind TEXT NOT NULL,
    subject TEXT,
    label TEXT,
    relation TEXT,
    object TEXT,
    distance REAL,
    bearing TEXT,
    text TEXT
);
"""

_INDEXES_AND_SEARCH = """
DROP INDEX IF EXISTS episodes_label;
CREATE INDEX IF NOT EXISTS episodes_site_label ON episodes(site, label, wall_time);
CREATE INDEX IF NOT EXISTS episodes_time ON episodes(wall_time);
CREATE INDEX IF NOT EXISTS episodes_session ON episodes(session);
DROP TRIGGER IF EXISTS episodes_ai;
DROP TRIGGER IF EXISTS episodes_ad;
DROP TRIGGER IF EXISTS episodes_au;
DROP TABLE IF EXISTS episodes_fts;
CREATE VIRTUAL TABLE episodes_fts USING fts5(text, site UNINDEXED, content='episodes', content_rowid='id',
                                             tokenize='porter unicode61');
CREATE TRIGGER episodes_ai AFTER INSERT ON episodes BEGIN
    INSERT INTO episodes_fts(rowid, text, site) VALUES (new.id, new.text, new.site);
END;
CREATE TRIGGER episodes_ad AFTER DELETE ON episodes BEGIN
    INSERT INTO episodes_fts(episodes_fts, rowid, text, site) VALUES ('delete', old.id, old.text, old.site);
END;
CREATE TRIGGER episodes_au AFTER UPDATE OF text, site ON episodes BEGIN
    INSERT INTO episodes_fts(episodes_fts, rowid, text, site) VALUES ('delete', old.id, old.text, old.site);
    INSERT INTO episodes_fts(rowid, text, site) VALUES (new.id, new.text, new.site);
END;
INSERT INTO episodes_fts(episodes_fts) VALUES ('rebuild');
"""


@dataclass
class Episode:
    session: str
    scene_time: float
    kind: str
    subject: Optional[str]
    label: Optional[str]
    relation: Optional[str]
    obj: Optional[str]
    distance: Optional[float]
    bearing: Optional[str]
    text: str
    wall_time: float = 0.0
    clock_ok: bool = False
    end_time: Optional[float] = None


_SELECT = ("SELECT e.session, e.scene_time, e.kind, e.subject, e.label, e.relation, e.object, e.distance, e.bearing,"
           " e.text, e.wall_time, e.clock_ok, e.end_time")


def _episode(row) -> Episode:
    return Episode(*row[:11], clock_ok=bool(row[11]), end_time=row[12])


class EpisodeStore:
    """The memory file: schema, batched writes, retention, forgetting, and resilience to database errors."""

    def __init__(self, path: str = ":memory:", keep_s: float = KEEP_S, max_bytes: int = MAX_BYTES,
                 log: Optional[Callable[[str], None]] = None, wall: Callable[[], float] = time.time):
        self.path = path
        self.keep_s = keep_s
        self.max_bytes = max_bytes
        self.wall = wall
        self.log = log or logging.getLogger("cognitus.episodic").warning
        self.errors = 0                         # database errors met so far (writes skipped, files replaced)
        self._lock = threading.RLock()
        self._pending: List[Tuple] = []
        self._labels: Dict[str, Set[str]] = {}   # site -> labels within the retention time
        self._maintained = -float("inf")
        try:
            self._db = self._open()
        except sqlite3.OperationalError as exc:            # unreadable folder, full disk: remember until restart
            self.errors += 1
            self.log(f"episodic memory file {path} cannot be opened ({exc}); keeping memories in RAM only")
            self.path = ":memory:"
            self._db = self._open()
        except sqlite3.DatabaseError as exc:               # damaged at start
            self.errors += 1
            self._move_aside(exc)
            self._db = self._open()

    # -- the file
    def _open(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        if self.path != ":memory:":
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
        db.execute("PRAGMA busy_timeout=2000")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version < SCHEMA_VERSION:
            self._migrate(db, version)
        return db

    @staticmethod
    def _migrate(db: sqlite3.Connection, version: int) -> None:
        """Create the schema, or bring a file of an older version up to date (new columns, the stemmed full-text
        index with deletions, the indexes, incremental vacuum)."""
        exists = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='episodes'").fetchone()
        if not exists:
            db.execute("PRAGMA auto_vacuum=INCREMENTAL")        # must precede the first table
        db.executescript(_SCHEMA)
        have = {row[1] for row in db.execute("PRAGMA table_info(episodes)")}
        for column, decl in (("site", "TEXT NOT NULL DEFAULT ''"), ("end_time", "REAL"),
                             ("clock_ok", "INTEGER NOT NULL DEFAULT 0")):
            if column not in have:
                db.execute(f"ALTER TABLE episodes ADD COLUMN {column} {decl}")
        db.executescript(_INDEXES_AND_SEARCH)
        if exists and db.execute("PRAGMA auto_vacuum").fetchone()[0] != 2:
            db.execute("PRAGMA auto_vacuum=INCREMENTAL")
            db.execute("VACUUM")                                 # once: an older file switches to incremental
        db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    def _move_aside(self, exc: Exception) -> None:
        if self.path == ":memory:":
            return
        aside = f"{self.path}.corrupt-{time.strftime('%Y%m%d-%H%M%S')}"
        for suffix in ("", "-wal", "-shm"):
            if os.path.exists(self.path + suffix):
                os.replace(self.path + suffix, aside + suffix)
        self.log(f"episodic memory file damaged ({exc}); moved to {aside}, starting an empty one")

    def _replace_corrupt(self, exc: Exception) -> None:
        """The file is damaged: keep it aside for inspection and carry on with an empty memory."""
        try:
            self._db.close()
        except sqlite3.Error:
            pass
        self._move_aside(exc)
        self._labels.clear()
        self._pending.clear()
        self._db = self._open()

    def _run(self, work: Callable[[sqlite3.Connection], object], default=None):
        """Run ``work`` on the connection; a database error never reaches the brain."""
        with self._lock:
            try:
                return work(self._db)
            except sqlite3.OperationalError as exc:              # busy, disk full, I/O error: skip this time
                self.errors += 1
                self.log(f"episodic memory: {exc} (skipped)")
            except (sqlite3.IntegrityError, sqlite3.ProgrammingError, sqlite3.InterfaceError) as exc:
                self.errors += 1
                self.log(f"episodic memory: {exc}")
            except sqlite3.DatabaseError as exc:                 # malformed, not a database
                self.errors += 1
                self._replace_corrupt(exc)
            return default

    # -- writing
    def add(self, row: Tuple) -> None:
        """Queue one row (in :data:`_COLUMNS` order); :meth:`flush` writes the queue in one transaction."""
        with self._lock:
            self._pending.append(row)
            if row[8] and row[1] in self._labels:                    # a label of a site already read whole
                self._labels[row[1]].add(row[8])

    def flush(self) -> None:
        with self._lock:
            if not self._pending:
                return
            rows, self._pending = self._pending, []

            def write(db):
                with db:
                    db.execute("BEGIN")
                    db.executemany(f"INSERT INTO episodes ({', '.join(_COLUMNS)}) VALUES "
                                   f"({', '.join('?' * len(_COLUMNS))})", rows)
            self._run(write)

    def update_end(self, session: str, subject: str, kind: str, end_time: float) -> None:
        """Extend the latest ``kind`` row of ``subject`` in ``session`` to ``end_time`` (a span still open)."""
        self.flush()

        def update(db):
            with db:
                db.execute("BEGIN")
                db.execute("UPDATE episodes SET end_time = ? WHERE id = (SELECT id FROM episodes WHERE session = ?"
                           " AND subject = ? AND kind = ? ORDER BY id DESC LIMIT 1)",
                           (end_time, session, subject, kind))
        self._run(update)

    # -- reading
    def labels(self, site: str) -> Set[str]:
        """Labels recorded at ``site`` within the retention time (kept in memory; read from the file once)."""
        with self._lock:
            if site not in self._labels:                             # the file's, and the rows not written yet
                since = self.wall() - self.keep_s
                rows = self._run(lambda db: db.execute(
                    "SELECT DISTINCT label FROM episodes WHERE site = ? AND wall_time >= ? AND label IS NOT NULL",
                    (site, since)).fetchall(), [])
                self._labels[site] = {r[0] for r in rows} | {r[8] for r in self._pending if r[1] == site and r[8]}
            return set(self._labels[site])

    def query(self, sql: str, args: Sequence) -> List[Episode]:
        self.flush()
        rows = self._run(lambda db: db.execute(sql, args).fetchall(), [])
        return [_episode(r) for r in rows]

    # -- retention and forgetting
    def maintain(self, now: Optional[float] = None, force: bool = False) -> int:
        """Delete rows older than the retention time, then, while the file is over its size cap, the oldest rows in
        proportion to the excess (down to 90 % of the cap); in batches, so the brain is never held up long.  The
        full-text index is compacted and the freed pages returned.  Runs at most hourly unless ``force``; returns the
        rows deleted."""
        now = self.wall() if now is None else now
        if not force and now - self._maintained < MAINTAIN_EVERY_S:
            return 0
        self._maintained = now
        self.flush()

        def delete_oldest(db, before, count):
            with db:
                db.execute("BEGIN")
                return db.execute("DELETE FROM episodes WHERE id IN (SELECT id FROM episodes WHERE wall_time < ?"
                                  " ORDER BY wall_time LIMIT ?)", (before, count)).rowcount

        def compact(db):
            db.execute("INSERT INTO episodes_fts(episodes_fts) VALUES ('optimize')")   # drops the deletion marks
            db.execute("PRAGMA incremental_vacuum").fetchall()                            # each row frees a page

        deleted = 0
        while True:
            n = self._run(lambda db: delete_oldest(db, now - self.keep_s, PRUNE_BATCH), 0) or 0
            deleted += n
            if n < PRUNE_BATCH:
                break
        if deleted:
            self._run(compact)
        while True:
            size = self.size_bytes()
            rows = self._run(lambda db: db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0], 0) or 0
            if size <= self.max_bytes or rows == 0:
                break
            count = min(PRUNE_BATCH, max(1, math.ceil(rows * (size - 0.9 * self.max_bytes) / size)))
            n = self._run(lambda db: delete_oldest(db, float("inf"), count), 0) or 0
            deleted += n
            self._run(compact)
            if n == 0:
                break
        if deleted:
            with self._lock:
                self._labels.clear()                          # read again on demand
        return deleted

    def size_bytes(self) -> int:
        """The space the rows take (pages in use; free pages are left out)."""
        def size(db):
            pages = db.execute("PRAGMA page_count").fetchone()[0] - db.execute("PRAGMA freelist_count").fetchone()[0]
            return pages * db.execute("PRAGMA page_size").fetchone()[0]
        return self._run(size, 0) or 0

    def forget_site(self, site: str) -> None:
        """Delete everything recorded at ``site`` (a recorded scene that runs again)."""
        with self._lock:
            self._pending = [r for r in self._pending if r[1] != site]
            self._labels.pop(site, None)

        def delete(db):
            with db:
                db.execute("BEGIN")
                db.execute("DELETE FROM episodes WHERE site = ?", (site,))
        self._run(delete)

    def merge_sites(self, old: str, new: str) -> None:
        """What was recorded at ``old`` belongs to ``new`` from now on (two places found to be one)."""
        if old == new:
            return
        def update(db):
            with db:
                db.execute("BEGIN")
                db.execute("UPDATE episodes SET site = ? WHERE site = ?", (new, old))
        with self._lock:                         # the cache is read again once the file says the merged site
            self._pending = [(r[0], new) + tuple(r[2:]) if r[1] == old else r for r in self._pending]
            self._run(update)
            self._labels.pop(old, None)
            self._labels.pop(new, None)

    def forget_all(self) -> None:
        """Delete every memory at once (the Console's "forget everything"), and give the space back."""
        with self._lock:
            self._pending.clear()
            self._labels.clear()

        def delete(db):
            with db:
                db.execute("BEGIN")
                db.execute("DELETE FROM episodes")
            db.execute("PRAGMA incremental_vacuum").fetchall()
        self._run(delete)

    def close(self) -> None:
        self.flush()
        with self._lock:
            try:
                self._db.close()
            except sqlite3.Error:
                pass


class EpisodicMemory:
    """One session's view on an :class:`EpisodeStore`: it records into the session and recalls from every session of
    its site within the retention time."""

    def __init__(self, store: Optional[EpisodeStore] = None, session: Optional[str] = None, site: str = "",
                 clock_ok: Callable[[], bool] = lambda: True):
        self.store = store if store is not None else EpisodeStore()
        self.session = session or time.strftime("%Y%m%d-%H%M%S")
        self.site = site
        self.clock_ok = clock_ok

    def record(self, scene_time: float, kind: str, text: str, subject: Optional[str] = None,
               label: Optional[str] = None, relation: Optional[str] = None, obj: Optional[str] = None,
               distance: Optional[float] = None, bearing: Optional[str] = None,
               end_time: Optional[float] = None) -> None:
        """Queue an episode; :meth:`flush` writes what was queued (the brain flushes once per scene update)."""
        self.store.add((self.session, self.site, self.store.wall(), scene_time, end_time, int(self.clock_ok()),
                        kind, subject, label, relation, obj, distance, bearing, text))

    def flush(self) -> None:
        self.store.flush()

    def extend(self, subject: str, kind: str, end_time: float) -> None:
        """The span ``kind`` of ``subject`` in this session now lasts until ``end_time``."""
        self.store.update_end(self.session, subject, kind, end_time)

    def labels(self) -> List[str]:
        """Labels recorded at this site within the retention time (any session)."""
        return sorted(self.store.labels(self.site))

    def about_labels(self, labels: Sequence[str], limit: int = 6) -> List[Episode]:
        """Latest episodes that involve any of ``labels`` at this site, newest first (any session)."""
        if not labels:
            return []
        marks = ",".join("?" * len(labels))
        since = self.store.wall() - self.store.keep_s
        return self.store.query(
            f"{_SELECT} FROM episodes e WHERE e.site = ? AND e.label IN ({marks}) AND e.wall_time >= ?"
            f" AND e.kind NOT IN ('question', 'utterance', 'chat') ORDER BY e.wall_time DESC, e.id DESC LIMIT ?",
            (self.site, *labels, since, limit))

    def search(self, words: Sequence[str], limit: int = 4, stop: Sequence[str] = ()) -> List[Episode]:
        """Full-text match on any of ``words`` (stemmed; ``stop`` words left out) at this site, best match first;
        the robot's own sentences and the questions are not recalled."""
        stopped = set(stop)
        terms = [w for w in (''.join(ch for ch in w if ch.isalnum()) for w in words)
                 if len(w) > 2 and w.lower() not in stopped]
        if not terms:
            return []
        query = " OR ".join(f'"{t}"' for t in dict.fromkeys(terms))
        since = self.store.wall() - self.store.keep_s
        excluded = ",".join(f"'{k}'" for k in RECALLED_KINDS_EXCLUDED)
        return self.store.query(
            f"{_SELECT} FROM episodes_fts f JOIN episodes e ON e.id = f.rowid WHERE episodes_fts MATCH ?"
            f" AND f.site = ? AND e.wall_time >= ? AND e.kind NOT IN ({excluded})"
            f" ORDER BY bm25(episodes_fts), e.wall_time DESC LIMIT ?", (query, self.site, since, limit))
