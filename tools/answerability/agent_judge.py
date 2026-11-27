"""AbstainEQA's judge run by Claude Code agents (experiment E1 of ``papers/04-measurement-grounded-abstention``):
``export`` writes the judge's calls as batches that an agent reads, ``collect`` turns the agents' verdicts into judge
records in the archive format of ``vlm_judge.py``, so that ``vlm_judge.py score`` reads them as it reads any other back
end.

**The calls** are those of ``vlm_judge.calls``: the abstention verdict of every reply and LLM-Match of every reply to an
answerable item, each with the fields of the benchmark's judge prompt filled as ``vlm_judge.prompt_for`` fills them.
A batch holds the fields only; the agent reads the prompt template once and answers each call as that prompt asks
("Yes" or "No"; a mark from 1 to 5).  Replies that are the benchmark's literal abstention (``vlm_judge.literal``) are
left to the rule, except a fixed random sample, judged to check the rule.

**Blind and repeated.**  The calls of all runs are shuffled together with a fixed seed, so no batch shows which system
wrote a reply.  A fixed share of the calls is asked a second time in another batch; the two verdicts measure the
judge's agreement with itself.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlm_answer import template  # noqa: E402
from vlm_judge import (ABSTENTION, MATCH, PROMPTS, cut_after_last_stop, literal, mark, prompt_for,  # noqa: E402
                       read_jsonl, verdict)

JUDGE = "claude-opus-5-5"
SIZE = {ABSTENTION: 150, MATCH: 200}         # calls per agent
FIELDS = {ABSTENTION: ("[QUESTION]: {question}", "[MODEL ANSWER]: {reply}", "[GROUND TRUTH ANSWER]: {answer}"),
          MATCH: ("Question: {question}", "Answer: {answer}", "Response: {prediction}")}


def block(cid: str, call: dict) -> str:
    fields = dict(call, prediction=cut_after_last_stop(call["reply"]))
    return "\n".join([f"### {cid}"] + [line.format(**fields) for line in FIELDS[call["kind"]]])


def plan(runs: Dict[str, List[dict]], seed: int, repeat_share: float, literal_check: int) -> List[dict]:
    """Every call with its role (``main``, ``repeat`` of a main call, ``check`` of the literal rule), shuffled."""
    rng = random.Random(seed)
    main, literals = [], []
    for run, answers in sorted(runs.items()):
        for a in answers:
            if literal(a["reply"]):
                literals.append(dict(a, run=run, kind=ABSTENTION, role="check"))
                continue
            kinds = (ABSTENTION, MATCH) if a["set"] == "answerable" else (ABSTENTION,)
            main += [dict(a, run=run, kind=kind, role="main") for kind in kinds]
    for i, call in enumerate(main):
        call["key"] = i
    repeats = [dict(c, role="repeat") for c in rng.sample(main, round(repeat_share * len(main)))]
    checks = rng.sample(literals, min(literal_check, len(literals)))
    calls = main + repeats + checks
    rng.shuffle(calls)
    return calls


def batches(calls: List[dict], size: Dict[str, int]) -> Dict[str, List[dict]]:
    """Calls of one kind per batch; a repeat never shares a batch with the call it repeats."""
    out = {}
    for kind in (ABSTENTION, MATCH):
        mine = [c for c in calls if c["kind"] == kind]
        n = -(-len(mine) // size[kind])
        groups = [mine[i::n] for i in range(n)]
        for g, group in enumerate(groups):
            mains = {c["key"] for c in group if c["role"] == "main"}
            for i, c in enumerate(group):
                if c["role"] == "repeat" and c["key"] in mains:
                    other = groups[(g + 1) % n]
                    j = next(k for k, d in enumerate(other) if d["role"] != "repeat" and d.get("key") not in
                             {e["key"] for e in group if e["role"] == "repeat"})
                    group[i], other[j] = other[j], group[i]
        out.update({f"{kind}_{g:03d}": group for g, group in enumerate(groups)})
    return out


def export(answer_files: List[Path], prompts: Path, out: Path, seed: int, repeat_share: float,
           literal_check: int) -> None:
    templates = {name: template(prompts / name, PROMPTS) for name in PROMPTS}
    runs = {f.name[:-len(".jsonl")]: read_jsonl(f) for f in answer_files}
    groups = batches(plan(runs, seed, repeat_share, literal_check), SIZE)
    (out / "batches").mkdir(parents=True, exist_ok=True)
    (out / "outputs").mkdir(exist_ok=True)
    rows, index, n = [], [], 0
    for name, group in sorted(groups.items()):
        text = []
        for call in group:
            n += 1
            cid = f"c{n:06d}"
            text.append(block(cid, call))
            rows.append({"cid": cid, "batch": name, "run": call["run"], "set": call["set"], "id": call["id"],
                         "kind": call["kind"], "role": call["role"], "prompt": prompt_for(call["kind"], call, templates)})
        (out / "batches" / f"{name}.txt").write_text("\n\n".join(text) + "\n", encoding="utf-8")
        index.append({"batch": name, "kind": group[0]["kind"], "calls": len(group)})
    (out / "calls.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (out / "batches.json").write_text(json.dumps(index, indent=1) + "\n")
    for name in PROMPTS:
        (out / name).write_text(templates[name] + "\n", encoding="utf-8")
    print(json.dumps({"runs": sorted(runs), "calls": len(rows), "batches": len(index),
                      "roles": Counter(r["role"] for r in rows), "kinds": Counter(r["kind"] for r in rows)}))


def outputs(path: Path) -> Dict[str, str]:
    """An agent's verdicts: one line per call, its id and the judge's answer."""
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cid, _, answer = line.strip().partition(" ")
            found[cid] = answer.strip()
    return found


def collect(out: Path, judgements: Path, settings: dict) -> None:
    rows = read_jsonl(out / "calls.jsonl")
    given, missing = {}, defaultdict(int)
    for name in sorted({r["batch"] for r in rows}):
        path = out / "outputs" / f"{name}.txt"
        given.update(outputs(path) if path.exists() else {})
    per_run, pairs, checks = defaultdict(list), defaultdict(dict), []
    for r in rows:
        answer = given.get(r["cid"])
        value = None if answer is None else verdict(answer) if r["kind"] == ABSTENTION else mark(answer)
        if value is None:
            missing[r["batch"]] += 1
            continue
        if r["role"] == "check":
            checks.append(value)
            continue
        pairs[(r["run"], r["set"], r["id"], r["kind"])][r["role"]] = value
        if r["role"] == "main":
            per_run[r["run"]].append({"set": r["set"], "id": r["id"], "kind": r["kind"], "judge": JUDGE,
                                      "model": JUDGE, "served_model": JUDGE, "settings": settings,
                                      "prompt": r["prompt"], "output": answer, "value": value, "cid": r["cid"]})
    judgements.mkdir(parents=True, exist_ok=True)
    for run, records in sorted(per_run.items()):
        (judgements / f"{run}.{JUDGE}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in records))
    twice = [p for p in pairs.values() if "repeat" in p and "main" in p]
    same = lambda kind: [p["main"] == p["repeat"] for k, p in pairs.items() if k[3] == kind and p in twice]
    report = {"judge": JUDGE, "settings": settings, "calls": len(rows), "unread": dict(missing),
              "records": {run: len(v) for run, v in per_run.items()},
              "self_agreement": {kind: {"pairs": len(same(kind)), "same": round(100.0 * sum(same(kind)) /
                                        len(same(kind)), 2) if same(kind) else None} for kind in (ABSTENTION, MATCH)},
              "literal_rule_check": {"judged": len(checks), "called_abstention": sum(bool(v) for v in checks)}}
    (out / "collect_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("answers", type=Path, nargs="+", help="answer archives of vlm_answer.py")
    e.add_argument("--prompts", type=Path, required=True, help="AbstainEQA's prompts/judge")
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--seed", type=int, default=1234)
    e.add_argument("--repeat-share", type=float, default=0.04)
    e.add_argument("--literal-check", type=int, default=200)
    c = sub.add_parser("collect")
    c.add_argument("--out", type=Path, required=True, help="the directory export wrote")
    c.add_argument("--judgements", type=Path, required=True)
    c.add_argument("--effort", default="medium")
    args = ap.parse_args(argv)
    if args.command == "export":
        export(args.answers, args.prompts, args.out, args.seed, args.repeat_share, args.literal_check)
    else:
        collect(args.out, args.judgements, {"harness": "Claude Code workflow agents", "effort": args.effort,
                                            "calls_per_agent": SIZE})


if __name__ == "__main__":
    main()
