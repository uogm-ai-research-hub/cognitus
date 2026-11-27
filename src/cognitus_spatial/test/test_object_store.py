"""The object maps on disk: a place's records, relations and the pairs seen together come back as written (looks and
the clock's trust included); only what changed is written, and a write that failed is written by the next save; a
load or a merge the file refuses says so instead of giving an empty map; two places found to be one are renumbered
with every reference; an object gone for 30 days goes with its relations; forgetting clears everything; a file of
the first schema is brought up to date with its records; a damaged file is moved aside and an empty one started."""

import math
import sqlite3

import numpy as np
import pytest

from cognitus_spatial.appearance import histogram
from cognitus_spatial.object_map import MapObject, ObjectMap, Relation
from cognitus_spatial.object_store import SCHEMA_VERSION, ObjectStore

DAY = 86400.0


def record(oid, label="cup", x=1.0, gone_at=None, holder=-1, holder_kind=""):
    colour = histogram(np.zeros(50), np.ones(50), np.full(50, 0.8))
    return MapObject(oid, label, {label: 3.0, "mug": 1.0}, np.array([x, 0.5, 0.3]), 0.001, 0.002, 0.05, 100.0, 200.0,
                     node=7, offset=(0.1, -0.2, 0.3), low=0.25, high=0.35, holder=holder, holder_kind=holder_kind,
                     holder_at=150.0 if holder_kind else math.nan, sightings=12, existence=3.5, expected_at=210.0,
                     gone_at=gone_at, colour=colour, colour_weight=12.0, width=0.08, height=0.1, whole=True,
                     seen_clock_ok=False, gone_clock_ok=True)


def filled(place="place-1"):
    m = ObjectMap(place)
    m.objects = {1: record(1, "dining table", x=1.0, holder_kind="floor"), 2: record(2, holder=1, holder_kind="object"),
                 3: record(3, x=1.2)}
    m.relations = {(2, "on", 1): Relation(120.0, 190.0), (3, "near", 2): Relation(130.0, 140.0, 141.0)}
    m.apart = {2: {3}, 3: {2}}
    m.next_id = 4
    m.dirty, m.dirty_relations, m.dirty_apart = set(m.objects), set(m.relations), {(2, 3)}
    return m


def test_a_place_comes_back_as_written():
    store = ObjectStore()
    m = filled()
    assert store.save(m) and not (m.dirty or m.dirty_relations or m.dirty_apart)
    again = store.load("place-1")
    assert set(again.objects) == {1, 2, 3} and again.next_id == 4
    a, b = again.objects[2], m.objects[2]
    for name in ("label", "labels", "var_xy", "var_z", "radius", "first_seen", "last_seen", "node", "offset", "low",
                 "high", "holder", "holder_kind", "holder_at", "sightings", "existence", "expected_at", "gone_at",
                 "colour_weight", "width", "height", "whole", "seen_clock_ok", "gone_clock_ok"):
        assert getattr(a, name) == pytest.approx(getattr(b, name)), name
    assert np.allclose(a.position, b.position) and np.allclose(a.colour, b.colour, atol=1e-6)
    assert a.alternatives == b.alternatives == ("mug",)
    assert math.isnan(again.objects[3].holder_at)                   # NaN survives as NULL
    assert again.relations[(3, "near", 2)].ended == 141.0 and again.apart == {2: {3}, 3: {2}}
    assert store.load("place-9").objects == {}


def test_only_what_changed_is_written_and_a_failed_write_is_written_next_time(monkeypatch):
    store = ObjectStore()
    m = filled()
    store.save(m)
    m.objects[2].sightings = 77                                     # changed but not marked: not written
    m.objects[3].sightings = 99
    m.dirty.add(3)
    real = store._run
    monkeypatch.setattr(store, "_run", lambda work, default=None, failed=None: failed)   # the disk is busy
    assert not store.save(m) and m.dirty == {3}
    monkeypatch.setattr(store, "_run", real)
    assert store.save(m) and not m.dirty
    again = store.load("place-1")
    assert again.objects[3].sightings == 99 and again.objects[2].sightings == 12
    monkeypatch.setattr(store, "_run", lambda work, default=None, failed=None: default)     # the file refuses
    assert store.load("place-1") is None and store.merge_places("place-2", "place-1") is None


def test_two_places_found_to_be_one_are_renumbered_with_every_reference():
    store = ObjectStore()
    store.save(filled("place-1"))
    store.save(filled("place-2"))
    offset = store.merge_places("place-2", "place-1")
    assert offset == 3
    m = store.load("place-1")
    assert set(m.objects) == {1, 2, 3, 4, 5, 6} and m.next_id == 7
    assert m.objects[5].holder == 4 and m.objects[4].holder_kind == "floor"      # the holder renumbered too
    assert (5, "on", 4) in m.relations and m.apart[5] == {6}
    assert store.load("place-2").objects == {} and store.places() == ["place-1"]
    assert store.merge_places("place-3", "place-1") == 0                         # nothing there: nothing moves


def test_an_object_gone_for_thirty_days_goes_with_its_relations_and_forgetting_clears_everything():
    store = ObjectStore(wall=lambda: 40 * DAY)
    m = filled()
    m.objects[1].gone_at = 5 * DAY                                  # the table, gone 35 days ago
    store.save(m)
    assert store.maintain() == 1
    again = store.load("place-1")
    assert set(again.objects) == {2, 3}
    assert again.objects[2].holder == -1 and again.objects[2].holder_kind == ""
    assert (2, "on", 1) not in again.relations
    assert store.forgotten() == 0
    store.forget_all()
    assert store.load("place-1").objects == {} and store.places() == [] and store.forgotten() == 1
    store.forget_all()
    assert store.forgotten() == 2


def test_a_damaged_file_is_moved_aside_and_an_empty_one_started(tmp_path):
    path = tmp_path / "objects.sqlite"
    path.write_bytes(b"this is not a database" * 100)
    logged = []
    store = ObjectStore(str(path), log=logged.append)
    assert store.save(filled()) and set(store.load("place-1").objects) == {1, 2, 3}
    assert any("damaged" in line for line in logged) and list(tmp_path.glob("objects.sqlite.corrupt-*"))
    store.close()
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_a_file_of_the_first_schema_is_brought_up_to_date_with_its_records(tmp_path):
    path = str(tmp_path / "objects.sqlite")
    store = ObjectStore(path)
    store.save(filled())
    store.close()
    with sqlite3.connect(path) as db:                                # as version 1 wrote it: no clock columns
        db.execute("ALTER TABLE objects DROP COLUMN seen_clock_ok")
        db.execute("ALTER TABLE objects DROP COLUMN gone_clock_ok")
        db.execute("PRAGMA user_version=1")
    store = ObjectStore(path)
    m = store.load("place-1")
    assert set(m.objects) == {1, 2, 3} and not m.objects[2].gone_clock_ok    # written True: not vouched for now
    m.objects[2].sightings = 50
    m.dirty.add(2)
    assert store.save(m) and store.load("place-1").objects[2].sightings == 50 and store.errors == 0
    assert store.forgotten() == 0
