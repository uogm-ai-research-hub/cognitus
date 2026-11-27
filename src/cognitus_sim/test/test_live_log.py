"""Light records of live runs: the sparse scene summary and the retention, without ROS."""

import json
import os

from cognitus_spatial import SceneMemory
from cognitus_spatial.language import memory_view

from cognitus_sim.live_log import LiveRecord, SummaryGate, prune, summary
from cognitus_sim.runs import CLOSE_RECORDING, OPEN_LIVE, OPEN_RECORDING, RunTracker


def test_a_summary_is_written_only_when_the_facts_change():
    gate = SummaryGate(min_period_s=1.0)
    first = gate.offer(0.0, (("cup#1",), (), None), {"objects": [{"name": "cup#1"}]})
    assert first == {"objects": [{"name": "cup#1"}], "t": 0.0}
    assert gate.offer(5.0, (("cup#1",), (), None), {"objects": []}) is None          # same facts: nothing
    assert gate.offer(9.0, (("cup#1", "table#1"), (), None), {"n": 2}) == {"n": 2, "t": 9.0}


def test_summaries_are_written_at_most_once_a_second():
    gate = SummaryGate(min_period_s=1.0)
    assert gate.offer(0.0, ("a",), {}) is not None
    assert gate.offer(0.4, ("b",), {}) is None              # too soon
    assert gate.offer(0.8, ("c",), {}) is None
    assert gate.offer(1.1, ("c",), {"x": 1}) == {"x": 1, "t": 1.1}   # the change, as it is by then
    assert gate.offer(1.5, ("d",), {}) is None


def test_an_empty_scene_has_a_summary_without_objects():
    facts, record = summary(memory_view(SceneMemory()))
    assert facts == ((), (), None)
    assert record == {"objects": [], "relations": [], "place": None}


def test_the_summary_comes_from_the_brains_scene_view_and_ignores_distances():
    view = {"objects": [{"name": "table#1", "label": "table", "distance_m": 1.3},
                        {"name": "cup#1", "label": "cup", "distance_m": 1.1}],
            "relations": [["cup#1", "on", "table#1"]], "stable": [], "pairs": {},
            "place": {"label": "kitchen", "certainty": 0.8, "alternatives": [], "generic": False}}
    facts, record = summary(view)
    assert facts == (("cup#1", "table#1"), (("cup#1", "on", "table#1"),), "kitchen")
    assert record["objects"][0] == {"name": "cup#1", "label": "cup", "distance_m": 1.1}
    view["objects"][0]["distance_m"] = 1.35
    assert summary(view)[0] == facts                            # standing still: the same facts


def _record(root, name, size, age_s, now):
    path = root / name
    path.mkdir()
    (path / "summary.jsonl").write_bytes(b"x" * size)
    os.utime(path, (now - age_s, now - age_s))
    return path


def test_records_older_than_the_limit_are_deleted(tmp_path):
    now = 1_000_000_000.0
    old = _record(tmp_path, "20260801-100000", 10, 40 * 86400, now)
    new = _record(tmp_path, "20261005-100000", 10, 86400, now)
    assert prune(tmp_path, now, max_age_s=30 * 86400, max_bytes=10_000) == [old]
    assert new.exists()


def test_beyond_the_size_cap_the_oldest_records_go_first_and_the_open_one_stays(tmp_path):
    now = 1_000_000_000.0
    a = _record(tmp_path, "a", 400, 300, now)
    b = _record(tmp_path, "b", 400, 200, now)
    c = _record(tmp_path, "c", 400, 100, now)
    assert prune(tmp_path, now, max_bytes=900, keep=[a]) == [b]      # a is in progress, b is the next oldest
    assert a.exists() and c.exists()


def test_after_a_restart_the_newest_record_is_never_deleted(tmp_path):
    now = 1_000_000_000.0
    a = _record(tmp_path, "a", 400, 300, now)
    b = _record(tmp_path, "b", 4000, 100, now)          # the large newest record, nothing in progress
    assert prune(tmp_path, now, max_bytes=100) == [a]
    assert b.exists()


def test_a_long_live_run_is_written_in_chunks_that_name_their_run(tmp_path):
    clock = [1_791_280_800.0]                            # 2026-10-06 10:00 UTC
    record = LiveRecord(tmp_path, {"input": "camera"}, chunk_bytes=100, wall=lambda: clock[0])
    for k in range(6):
        clock[0] += 1.0
        assert record.write("speech", {"t": float(k), "text": "a sentence of about forty characters"})
    record.close(duration_s=6.0)
    chunks = sorted(tmp_path.iterdir())
    metas = [json.loads((c / "meta.json").read_text()) for c in chunks]
    assert len(chunks) == 3 and [m["part"] for m in metas] == [1, 2, 3]
    assert {m["run"] for m in metas} == {chunks[0].name} and metas[0]["next"] == chunks[1].name
    assert metas[-1]["duration_s"] == 6.0 and "next" not in metas[-1]


def test_a_new_day_starts_a_new_chunk(tmp_path):
    clock = [1_791_331_190.0]
    record = LiveRecord(tmp_path, {}, wall=lambda: clock[0])
    record.write("speech", {"t": 0.0})
    clock[0] += 86400.0
    record.write("speech", {"t": 1.0})
    record.close()
    assert len(list(tmp_path.iterdir())) == 2


def test_prune_of_a_missing_folder_does_nothing(tmp_path):
    assert prune(tmp_path / "none", 0.0) == []


def test_record_toggle_writes_a_full_session_only_on_the_camera():
    tracker = RunTracker()
    tracker.on_input("dataset")
    assert tracker.on_record(True) == []                  # dataset input: nothing recorded with pictures
    kinds = [a.kind for a in tracker.on_input("camera")]
    assert kinds == [OPEN_RECORDING]                      # the toggle was on: recording starts on the camera
    assert [a.kind for a in tracker.on_activate()] == [OPEN_LIVE]
    assert [a.kind for a in tracker.on_record(False)] == [CLOSE_RECORDING]
    tracker.on_record(True)
    assert CLOSE_RECORDING in [a.kind for a in tracker.on_input("dataset")]
    assert [a.kind for a in tracker.on_shutdown()] == []
