"""The object maps of every place on disk: one SQLite file (``<data_dir>/cognitus/objects.sqlite``), its own schema
version and failure handling, as the episodic memory's file has.

* :meth:`ObjectStore.load` reads a place's objects, relations and pairs seen together into an
  :class:`~object_map.ObjectMap` (only the place the robot is in is held in RAM), or None when the file cannot be
  read (an empty map would hand out ids that overwrite the stored ones); :meth:`ObjectStore.save` writes what changed
  since (the records, relations and pairs marked, the records merged away or pruned) in one transaction.  A write
  that fails (a busy or full disk) is logged and its changes stay marked, so the next save writes them.
* Two places found to be one (:meth:`ObjectStore.merge_places`): the objects of the place taken for new are
  renumbered after those of the place it is, and every reference (holders, relations) with them; the brain then
  folds the duplicates together (:meth:`~object_map.ObjectMap.consolidate`).
* Retention (:meth:`ObjectStore.maintain`): an object gone for ``keep_gone_s`` (30 days) is deleted with its
  relations, and so is a relation ended that long ago; forgetting every place (:meth:`ObjectStore.forget_all`: the
  Console's "forget everything", or RTAB-Map's database being reset) is counted (:meth:`ObjectStore.forgotten`), so
  the place manager, which may not run then, learns later that the places' explored flags went with the maps.
* A file of an older schema is brought up to date with its records; a damaged file is moved aside
  (``objects.sqlite.corrupt-<time>``) and an empty one started; a folder that cannot be written keeps the maps in RAM
  until the next start.  No database error reaches the brain.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import threading
import time
from typing import Callable, Optional

import numpy as np

from .object_map import MapObject, ObjectMap, ObjectMapConfig, Relation

SCHEMA_VERSION = 5               # 2: whether the clock was trusted when a record was seen and found gone; 3: through;
                                 # 4: how many times everything was forgotten; 5: the word said for it
KEEP_GONE_S = 30 * 86400.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS places (
    place TEXT PRIMARY KEY,
    next_id INTEGER NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS objects (
    place TEXT NOT NULL,
    id INTEGER NOT NULL,
    label TEXT NOT NULL,
    labels TEXT NOT NULL,
    x REAL NOT NULL, y REAL NOT NULL, z REAL NOT NULL,
    var_xy REAL NOT NULL, var_z REAL NOT NULL, radius REAL NOT NULL,
    node INTEGER NOT NULL, ox REAL NOT NULL, oy REAL NOT NULL, oz REAL NOT NULL,
    low REAL, high REAL,
    holder INTEGER NOT NULL, holder_kind TEXT NOT NULL, holder_at REAL,
    first_seen REAL NOT NULL, last_seen REAL NOT NULL, sightings INTEGER NOT NULL,
    existence REAL NOT NULL, expected_at REAL, gone_at REAL,
    colour BLOB, colour_weight REAL NOT NULL, width REAL, height REAL, whole INTEGER NOT NULL,
    seen_clock_ok INTEGER NOT NULL, gone_clock_ok INTEGER NOT NULL, through REAL NOT NULL DEFAULT 0, name TEXT,
    PRIMARY KEY (place, id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS objects_label ON objects(place, label);
CREATE INDEX IF NOT EXISTS objects_gone ON objects(gone_at);
CREATE TABLE IF NOT EXISTS relations (
    place TEXT NOT NULL,
    a INTEGER NOT NULL,
    label TEXT NOT NULL,
    b INTEGER NOT NULL,
    first REAL NOT NULL,
    last REAL NOT NULL,
    ended REAL,
    PRIMARY KEY (place, a, label, b)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS apart (
    place TEXT NOT NULL,
    a INTEGER NOT NULL,
    b INTEGER NOT NULL,
    PRIMARY KEY (place, a, b)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS forgotten (
    times INTEGER NOT NULL
);
"""

_OBJECT_COLUMNS = ("place", "id", "label", "labels", "x", "y", "z", "var_xy", "var_z", "radius", "node", "ox", "oy",
                   "oz", "low", "high", "holder", "holder_kind", "holder_at", "first_seen", "last_seen", "sightings",
                   "existence", "expected_at", "gone_at", "colour", "colour_weight", "width", "height", "whole",
                   "seen_clock_ok", "gone_clock_ok", "through", "name")


def _sql(value):
    """NaN as NULL (SQLite has no NaN)."""
    return None if isinstance(value, float) and math.isnan(value) else value


def _num(value) -> float:
    return math.nan if value is None else float(value)


class ObjectStore:
    def __init__(self, path: str = ":memory:", keep_gone_s: float = KEEP_GONE_S,
                 log: Optional[Callable[[str], None]] = None, wall: Callable[[], float] = time.time):
        self.path = path
        self.keep_gone_s = keep_gone_s
        self.wall = wall
        self.log = log or logging.getLogger("cognitus.objects").warning
        self.errors = 0
        self._lock = threading.RLock()
        try:
            self._db = self._open()
        except sqlite3.OperationalError as exc:            # unreadable folder, full disk: RAM until the next start
            self.errors += 1
            self.log(f"object map file {path} cannot be opened ({exc}); keeping the object maps in RAM only")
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
        if db.execute("PRAGMA user_version").fetchone()[0] < SCHEMA_VERSION:
            self._migrate(db)
        return db

    @staticmethod
    def _migrate(db: sqlite3.Connection) -> None:
        """Create the schema, or bring a file of an older version up to date (its records kept; a time kept before
        the clock's trust was is not vouched for, as in the episodic memory)."""
        db.executescript(_SCHEMA)
        have = {row[1] for row in db.execute("PRAGMA table_info(objects)")}
        for column in ("seen_clock_ok", "gone_clock_ok"):
            if column not in have:
                db.execute(f"ALTER TABLE objects ADD COLUMN {column} INTEGER NOT NULL DEFAULT 0")
        if "through" not in have:                           # not known for a record kept before: as a solid one
            db.execute("ALTER TABLE objects ADD COLUMN through REAL NOT NULL DEFAULT 0")
        if "name" not in have:                              # named again when its track is
            db.execute("ALTER TABLE objects ADD COLUMN name TEXT")
        db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    def _move_aside(self, exc: Exception) -> None:
        if self.path == ":memory:":
            return
        aside = f"{self.path}.corrupt-{time.strftime('%Y%m%d-%H%M%S')}"
        for suffix in ("", "-wal", "-shm"):
            if os.path.exists(self.path + suffix):
                os.replace(self.path + suffix, aside + suffix)
        self.log(f"object map file damaged ({exc}); moved to {aside}, starting an empty one")

    def _run(self, work: Callable[[sqlite3.Connection], object], default=None, failed=None):
        """Run ``work``; a database error never reaches the caller (``failed`` is returned when it was skipped)."""
        with self._lock:
            try:
                return work(self._db)
            except sqlite3.OperationalError as exc:              # busy, disk full, I/O error: skipped this time
                self.errors += 1
                self.log(f"object map: {exc} (skipped)")
            except (sqlite3.IntegrityError, sqlite3.ProgrammingError, sqlite3.InterfaceError) as exc:
                self.errors += 1
                self.log(f"object map: {exc}")
            except sqlite3.DatabaseError as exc:                 # malformed, not a database
                self.errors += 1
                try:
                    self._db.close()
                except sqlite3.Error:
                    pass
                self._move_aside(exc)
                self._db = self._open()
            return default if failed is None else failed

    # -- reading
    def load(self, place: str, config: ObjectMapConfig = ObjectMapConfig()) -> Optional[ObjectMap]:
        """The objects, relations and pairs of ``place`` (empty for a place without any); None when the file could
        not be read."""
        m = ObjectMap(place, config)

        def read(db):
            row = db.execute("SELECT next_id FROM places WHERE place = ?", (place,)).fetchone()
            objects = db.execute(f"SELECT {', '.join(_OBJECT_COLUMNS)} FROM objects WHERE place = ?",
                                 (place,)).fetchall()
            relations = db.execute("SELECT a, label, b, first, last, ended FROM relations WHERE place = ?",
                                   (place,)).fetchall()
            apart = db.execute("SELECT a, b FROM apart WHERE place = ?", (place,)).fetchall()
            return row, objects, relations, apart
        got = self._run(read)
        if got is None:
            return None
        row, objects, relations, apart = got
        for r in objects:
            v = dict(zip(_OBJECT_COLUMNS, r))
            obj = MapObject(int(v["id"]), v["label"], {k: float(w) for k, w in json.loads(v["labels"]).items()},
                            np.array([v["x"], v["y"], v["z"]], dtype=float), float(v["var_xy"]), float(v["var_z"]),
                            float(v["radius"]), float(v["first_seen"]), float(v["last_seen"]), int(v["node"]),
                            (float(v["ox"]), float(v["oy"]), float(v["oz"])), _num(v["low"]), _num(v["high"]),
                            int(v["holder"]), v["holder_kind"], _num(v["holder_at"]), int(v["sightings"]),
                            float(v["existence"]), _num(v["expected_at"]),
                            None if v["gone_at"] is None else float(v["gone_at"]),
                            np.frombuffer(v["colour"], dtype="<f4").astype(float) if v["colour"] else None,
                            float(v["colour_weight"]), _num(v["width"]), _num(v["height"]), bool(v["whole"]),
                            bool(v["seen_clock_ok"]), bool(v["gone_clock_ok"]), float(v["through"]), v["name"])
            m.objects[obj.id] = obj
        for a, label, b, first, last, ended in relations:
            if a in m.objects and b in m.objects:
                m.relations[(int(a), label, int(b))] = Relation(float(first), float(last),
                                                                None if ended is None else float(ended))
        for a, b in apart:
            if a in m.objects and b in m.objects:
                m.apart.setdefault(int(a), set()).add(int(b))
                m.apart.setdefault(int(b), set()).add(int(a))
        m.next_id = max([int(row[0]) if row else 1] + [oid + 1 for oid in m.objects])
        return m

    def places(self) -> list:
        return [r[0] for r in self._run(lambda db: db.execute("SELECT place FROM places").fetchall(), [])]

    # -- writing
    def save(self, m: ObjectMap) -> bool:
        """What changed in ``m`` since it was last saved, in one transaction; False when the write was skipped (the
        changes stay marked for the next save)."""
        with self._lock:
            dirty, relations, deleted = set(m.dirty), set(m.dirty_relations), set(m.deleted)
            apart = set(m.dirty_apart)
            if not (dirty or relations or deleted or apart):
                return True
            rows = [self._object_row(m.place, m.objects[i]) for i in dirty if i in m.objects]
            kept = [(m.place, k[0], k[1], k[2], r.first, r.last, r.ended)
                    for k in relations for r in [m.relations.get(k)] if r is not None]
            gone_keys = [(m.place, k[0], k[1], k[2]) for k in relations if k not in m.relations]

            def write(db):
                with db:
                    db.execute("BEGIN")
                    db.execute("INSERT INTO places (place, next_id) VALUES (?, ?) ON CONFLICT(place) DO UPDATE "
                               "SET next_id = MAX(next_id, excluded.next_id)", (m.place, m.next_id))
                    db.executemany("DELETE FROM objects WHERE place = ? AND id = ?", [(m.place, i) for i in deleted])
                    db.executemany("DELETE FROM apart WHERE place = ? AND (a = ? OR b = ?)",
                                   [(m.place, i, i) for i in deleted])
                    db.executemany(f"INSERT OR REPLACE INTO objects ({', '.join(_OBJECT_COLUMNS)}) VALUES "
                                   f"({', '.join('?' * len(_OBJECT_COLUMNS))})", rows)
                    db.executemany("DELETE FROM relations WHERE place = ? AND a = ? AND label = ? AND b = ?",
                                   gone_keys)
                    db.executemany("INSERT OR REPLACE INTO relations (place, a, label, b, first, last, ended) "
                                   "VALUES (?, ?, ?, ?, ?, ?, ?)", kept)
                    db.executemany("INSERT OR IGNORE INTO apart (place, a, b) VALUES (?, ?, ?)",
                                   [(m.place, a, b) for a, b in apart if a in m.objects and b in m.objects])
                return True
            if not self._run(write, failed=False):
                return False
            m.dirty -= dirty
            m.dirty_relations -= relations
            m.deleted -= deleted
            m.dirty_apart -= apart
            return True

    @staticmethod
    def _object_row(place: str, o: MapObject) -> tuple:
        return tuple(_sql(v) for v in (
            place, o.id, o.label, json.dumps({k: round(v, 4) for k, v in o.labels.items()}),
            float(o.position[0]), float(o.position[1]), float(o.position[2]), o.var_xy, o.var_z, o.radius,
            o.node, *o.offset, o.low, o.high, o.holder, o.holder_kind, o.holder_at, o.first_seen, o.last_seen,
            o.sightings, o.existence, o.expected_at, o.gone_at,
            o.colour.astype("<f4").tobytes() if o.colour.size else None, o.colour_weight, o.width, o.height,
            int(o.whole), int(o.seen_clock_ok), int(o.gone_clock_ok), float(o.through), o.name))

    def merge_places(self, old: str, new: str) -> Optional[int]:
        """The objects, relations and pairs of ``old`` belong to ``new`` from now on, renumbered after ``new``'s; the
        number added to ``old``'s ids is returned (0 when nothing moved, None when the file could not be changed)."""
        if old == new:
            return 0

        def top(db, place):                             # the highest id the place has given out
            row = db.execute("SELECT next_id FROM places WHERE place = ?", (place,)).fetchone()
            used = db.execute("SELECT COALESCE(MAX(id), 0) FROM objects WHERE place = ?", (place,)).fetchone()
            return max(int(row[0]) - 1 if row else 0, int(used[0]))

        def merge(db):
            with db:
                db.execute("BEGIN")
                top_new, top_old = top(db, new), top(db, old)
                if not db.execute("SELECT 1 FROM objects WHERE place = ? LIMIT 1", (old,)).fetchone():
                    db.execute("DELETE FROM relations WHERE place = ?", (old,))
                    db.execute("DELETE FROM apart WHERE place = ?", (old,))
                    db.execute("DELETE FROM places WHERE place = ?", (old,))
                    return 0
                offset = int(top_new)
                db.execute("UPDATE objects SET place = ?, id = id + ?, holder = CASE WHEN holder_kind = 'object' "
                           "AND holder >= 0 THEN holder + ? ELSE holder END WHERE place = ?",
                           (new, offset, offset, old))
                db.execute("UPDATE relations SET place = ?, a = a + ?, b = b + ? WHERE place = ?",
                           (new, offset, offset, old))
                db.execute("UPDATE apart SET place = ?, a = a + ?, b = b + ? WHERE place = ?",
                           (new, offset, offset, old))
                db.execute("DELETE FROM places WHERE place = ?", (old,))
                db.execute("INSERT INTO places (place, next_id) VALUES (?, ?) ON CONFLICT(place) DO UPDATE "
                           "SET next_id = MAX(next_id, excluded.next_id)", (new, offset + top_old + 1))
                return offset
        offset = self._run(merge)
        return None if offset is None else int(offset)

    # -- retention and forgetting
    def maintain(self, now: Optional[float] = None) -> int:
        """Objects gone for ``keep_gone_s`` and relations ended that long ago are deleted; how many objects."""
        before = (self.wall() if now is None else now) - self.keep_gone_s

        def prune(db):
            with db:
                db.execute("BEGIN")
                doomed = db.execute("SELECT place, id FROM objects WHERE gone_at IS NOT NULL AND gone_at < ?",
                                    (before,)).fetchall()
                for place, oid in doomed:
                    db.execute("DELETE FROM relations WHERE place = ? AND (a = ? OR b = ?)", (place, oid, oid))
                    db.execute("DELETE FROM apart WHERE place = ? AND (a = ? OR b = ?)", (place, oid, oid))
                    db.execute("UPDATE objects SET holder = -1, holder_kind = '' WHERE place = ? AND holder = ? "
                               "AND holder_kind = 'object'", (place, oid))
                db.executemany("DELETE FROM objects WHERE place = ? AND id = ?", doomed)
                db.execute("DELETE FROM relations WHERE ended IS NOT NULL AND ended < ?", (before,))
                return len(doomed)
        return int(self._run(prune, 0) or 0)

    def forget_all(self) -> None:
        def delete(db):
            with db:
                db.execute("BEGIN")
                for table in ("objects", "relations", "apart", "places"):
                    db.execute(f"DELETE FROM {table}")
                times = db.execute("SELECT times FROM forgotten").fetchone()
                db.execute("DELETE FROM forgotten")
                db.execute("INSERT INTO forgotten (times) VALUES (?)", ((times[0] if times else 0) + 1,))
        self._run(delete)

    def forgotten(self) -> int:
        """How many times everything was forgotten (0 in a new or a damaged and restarted file)."""
        row = self._run(lambda db: db.execute("SELECT times FROM forgotten").fetchone())
        return int(row[0]) if row else 0

    def close(self) -> None:
        with self._lock:
            try:
                self._db.close()
            except sqlite3.Error:
                pass
