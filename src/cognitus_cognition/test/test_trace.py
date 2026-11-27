"""Per-turn traces: one JSON line per record in a file per day, old days deleted; a turn's latency by stage."""

import json
import os
import time

from cognitus_cognition.trace import Latency, Tracer, TurnTrace


def test_records_are_json_lines_in_a_file_per_day_and_old_days_go(tmp_path):
    old = tmp_path / "2026-01-01.jsonl"
    old.write_text("{}\n")
    os.utime(old, (time.time() - 20 * 86400,) * 2)
    tracer = Tracer(str(tmp_path), keep_days=14)
    assert not old.exists()
    turn = TurnTrace("what do you see?")
    turn.step("model", calls=["describe_view"])
    tracer.write(turn.finish(said="A table."))
    tracer.write({"latency": {"said": "what do you see?"}})
    (day,) = tmp_path.glob("*.jsonl")
    lines = [json.loads(line) for line in day.read_text().splitlines()]
    assert lines[0]["heard"] == "what do you see?" and lines[0]["steps"][0]["kind"] == "model"
    assert lines[1] == {"latency": {"said": "what do you see?"}}

    tracer.forget()                                               # "forget everything"
    assert list(tmp_path.glob("*.jsonl")) == []


def test_a_turn_begun_before_forget_everything_writes_no_trace(tmp_path):
    tracer = Tracer(str(tmp_path))
    turn = TurnTrace("where did I leave my keys?", since=tracer.forgets)
    tracer.forget()                                               # pressed while the turn ran
    tracer.write(turn.finish(said="On the table."), turn.since)
    assert list(tmp_path.glob("*.jsonl")) == []
    later = TurnTrace("hello", since=tracer.forgets)
    tracer.write(later.finish(said="Hi."), later.since)
    assert len(list(tmp_path.glob("*.jsonl"))) == 1


def test_a_brain_running_for_days_deletes_old_traces_when_a_new_day_begins(tmp_path):
    tracer = Tracer(str(tmp_path), keep_days=14)
    tracer.write({"t": "first"})
    old = tmp_path / "2026-01-01.jsonl"                           # a day gone past keep_days while it ran
    old.write_text("{}\n")
    os.utime(old, (time.time() - 20 * 86400,) * 2)
    tracer._day = "yesterday"                                     # the next write is the first of a new day
    tracer.write({"t": "next"})
    assert not old.exists()
    turn = TurnTrace("hello")
    assert turn.record["t"][-6] in "+-"                           # the time with its zone


def test_a_typed_question_has_no_speech_stages_and_the_line_names_each_stage():
    latency = Latency("what do you see?", None, started=100.0)
    latency.handed_over("I see a table.", 101.2)
    latency.handed_over("It has a cup on it.", 102.0)            # only the first sentence counts
    record = latency.record(sounded=101.5)
    assert record["latency"] == {"said": "what do you see?", "first_sentence_s": 1.2, "speech_s": 0.3, "total_s": 1.5}
    assert Latency.line(record) == 'latency "what do you see?": first sentence 1.20 s + speech 0.30 s = 1.50 s'
