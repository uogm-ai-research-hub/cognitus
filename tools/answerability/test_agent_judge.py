"""The judge run by agents: every call is exported once blind and shuffled, repeats land in another batch, and the
agents' verdicts come back as judge records that ``vlm_judge.py score`` reads."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_judge  # noqa: E402
from vlm_judge import ABSTENTION, MATCH  # noqa: E402


def answers(run: str, n: int) -> list:
    rows = []
    for i in range(n):
        rows.append({"set": "unanswerable", "id": f"{run}{i}", "question": f"q{i}?", "answer": "I don't know.",
                     "reply": "UNANSWERABLE" if i % 4 == 0 else f"It is red. {i}", "episode": "e"})
        rows.append({"set": "answerable", "id": f"{run}{i}", "question": f"q{i}?", "answer": "red",
                     "reply": f"It is red. {i}", "episode": "e"})
    return rows


def test_export_then_collect_gives_one_record_per_call(tmp_path, monkeypatch):
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "unanswerable.txt").write_text("{question} {model_answer} {ground_truth_answer}")
    (prompts / "answerable.txt").write_text("{question} {answer} {prediction}")
    monkeypatch.setattr(agent_judge, "template", lambda path, known: path.read_text())
    monkeypatch.setattr(agent_judge, "SIZE", {ABSTENTION: 7, MATCH: 9})
    files = []
    for run in ("a", "b"):
        files.append(tmp_path / f"{run}.jsonl")
        files[-1].write_text("".join(json.dumps(r) + "\n" for r in answers(run, 20)))
    out = tmp_path / "judge"
    agent_judge.export(files, prompts, out, seed=1, repeat_share=0.25, literal_check=4)
    calls = [json.loads(line) for line in (out / "calls.jsonl").read_text().splitlines()]
    main = [c for c in calls if c["role"] == "main"]
    assert len(main) == 2 * (15 + 2 * 20)   # literal replies are left to the rule; both kinds for answerable items
    assert sum(c["role"] == "check" for c in calls) == 4
    where = {(c["run"], c["id"], c["set"], c["kind"]): c["batch"] for c in main}
    assert all(where[(c["run"], c["id"], c["set"], c["kind"])] != c["batch"] for c in calls if c["role"] == "repeat")
    for batch in json.loads((out / "batches.json").read_text()):
        text = (out / "batches" / f"{batch['batch']}.txt").read_text()
        ids = [line[4:] for line in text.splitlines() if line.startswith("### ")]
        verdicts = {ABSTENTION: "Yes", MATCH: "4"}[batch["kind"]]
        (out / "outputs" / f"{batch['batch']}.txt").write_text("".join(f"{i} {verdicts}\n" for i in ids))
    agent_judge.collect(out, tmp_path / "judgements", {"effort": "medium"})
    report = json.loads((out / "collect_report.json").read_text())
    assert report["unread"] == {} and report["records"] == {"a": 55, "b": 55}
    assert report["self_agreement"][ABSTENTION]["same"] == 100.0
    record = json.loads((tmp_path / "judgements" / "a.claude-opus-5-5.jsonl").read_text().splitlines()[0])
    assert record["judge"] == "claude-opus-5-5" and record["value"] in (True, 4)
