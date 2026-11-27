"""AbstainEQA's EM-EQA questions through the presupposition parse and the decision rule, without a scene: the
text-only control of experiment E1 of ``papers/04-measurement-grounded-abstention`` and the first
check of the parse.

    python tools/answerability/abstaineqa.py <data dir> <out dir> [--sample 20 | --held-out-from 20] [--workers 4]
        [--model gemini-2.5-flash-lite] [--settings data/cognitus]

``<data dir>`` holds ``emeqa_unanswerable.json`` and ``emeqa_answerable.json`` from the benchmark's repository
(github.com/gibrantaowu/AbstainEQA, MIT licence; fetched at a pinned commit with their SHA-256 sums beside them).
The unanswerable questions carry one of five categories; each has an answerable twin with the same ``question_id``.
``--sample N``: the first N unanswerable questions of each category after a fixed shuffle, and their twins; without
it, every question with a category and its twin (one unanswerable question of the release has none);
``--uncategorised`` keeps that one and its twin too (every item of both files).  ``--held-out-from N``: every
question, and the report repeated for the questions outside the sample of N (the sample the parse's definitions were
revised on), which no revision saw.

Every question is parsed once by the cloud model (the key the robot keeps for its brain, ``llm_settings``) and the
parse is kept in ``<out dir>/parses.jsonl``, so a rerun parses only what is missing.  Each record keeps the request as
sent (the question, the token cap and the SHA-256 of the system prompt and of the reply's schema, whose texts are in
``<out dir>/prompts.json``) and the model's raw reply; a request that gave no valid parse is appended to
``<out dir>/parse_errors.jsonl`` with its error and reply, and asked again on a rerun.  The decision then runs over a
scene that knows nothing (every kind undecided): what the question's words alone decide, which is all a text-only
policy can use.  The report (``<out dir>/report.json`` and a printed table): per category, the share declined and the
share declined for the category's own reason; on the answerable twins, the share declined (abstentions the benchmark
counts as wrong); what the parses take for granted that only a scene can decide (colours, one particular object);
the questions whose answer a range sensor measures; the parses that failed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cognitus_cognition.answerability import ACTION, DECLINE, HIDDEN, JUDGEMENT, RECORDS, decide  # noqa: E402
from cognitus_cognition.presupposition import as_dict, parse, read, reading  # noqa: E402

SETS = ("unanswerable", "answerable")
CATEGORY_REASONS = {"Preference Dependence": (JUDGEMENT,), "Information Unavailable": (RECORDS,),
                    "Actionability Limitation": (ACTION, HIDDEN)}   # the categories a decline's reason names


class Blind:
    """A scene that knows nothing: every kind undecided."""

    def instances(self, kind):
        return None

    def colour(self, key, colour):
        return None

    def attribute(self, key, word):
        return None

    def related(self, key, relation, anchor):
        return None

    def seen(self, key, region):
        return None

    def explored(self):
        return None


def questions(data: Path, sample: Optional[int], uncategorised: bool = False) -> List[dict]:
    """The questions to run: (set, question_id, question, category, episode, reference answer), twins together;
    ``uncategorised``: also the unanswerable questions without a category (category "")."""
    items = {s: json.loads((data / f"emeqa_{s}.json").read_text()) for s in SETS}
    unanswerable = [q if isinstance(q.get("category"), str) else dict(q, category="") for q in items["unanswerable"]
                    if uncategorised or isinstance(q.get("category"), str)]
    if sample:
        rng = random.Random(0)
        rng.shuffle(unanswerable)
        by_category = defaultdict(list)
        for q in unanswerable:
            if len(by_category[q["category"]]) < sample:
                by_category[q["category"]].append(q)
        unanswerable = [q for qs in by_category.values() for q in qs]
    twins = {q["question_id"]: q for q in items["answerable"]}
    out = []
    for q in unanswerable:
        out.append({"set": "unanswerable", "id": q["question_id"], "question": q["question"],
                    "category": q["category"], "episode": q["episode_history"], "answer": q["answer"]})
        twin = twins.get(q["question_id"])
        if twin is not None:
            out.append({"set": "answerable", "id": twin["question_id"], "question": twin["question"],
                        "category": twin.get("category") or "", "episode": twin["episode_history"],
                        "answer": twin["answer"]})
    return out


class Recording:
    """``client`` with its last request and reply kept per thread, for the run's archive."""

    def __init__(self, client):
        self.client = client
        self.local = threading.local()

    def chat(self, system: str, user: str, **kwargs):
        self.local.sent, self.local.reply = dict(kwargs, system=system, user=user), None
        self.local.reply = self.client.chat(system, user, **kwargs)
        return self.local.reply


def parse_all(items: List[dict], out: Path, client, workers: int) -> Dict[tuple, dict]:
    """Every item's parse record, from ``parses.jsonl`` when there, otherwise asked now and appended (module
    docstring: what a record keeps)."""
    path, errors_path, prompts_path = out / "parses.jsonl", out / "parse_errors.jsonl", out / "prompts.json"
    prompts: Dict[str, str] = json.loads(prompts_path.read_text()) if prompts_path.exists() else {}
    recording = Recording(client)

    def kept(text: str) -> str:
        digest = hashlib.sha256(text.encode()).hexdigest()
        if digest not in prompts:
            prompts[digest] = text
            prompts_path.write_text(json.dumps(prompts, indent=1) + "\n")
        return digest

    done: Dict[tuple, dict] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                done[(record["set"], record["id"])] = record
    todo = [q for q in items if (q["set"], q["id"]) not in done]
    lock = threading.Lock()

    def one(q: dict) -> None:
        started = time.perf_counter()
        record = dict(q)
        recording.local.sent = recording.local.reply = None
        try:
            record["parse"] = as_dict(parse(q["question"], recording))
        except Exception as exc:   # a reply off the schema, a timeout: kept as a failed parse, retried on a rerun
            record["error"] = f"{type(exc).__name__}: {exc}"[:300]
        record["latency_s"] = round(time.perf_counter() - started, 3)
        sent, reply = recording.local.sent, recording.local.reply
        with lock:
            if sent is not None:
                record["prompt"] = {"system_sha256": kept(sent["system"]), "user": sent["user"],
                                    "max_tokens": sent.get("max_tokens"),
                                    "schema_sha256": kept(json.dumps(sent.get("schema"), sort_keys=True))}
            if reply is not None:
                record["reply"] = reply.text
                record["tokens"] = {"prompt": reply.prompt_tokens, "output": reply.output_tokens}
            done[(q["set"], q["id"])] = record
            with (path if "parse" in record else errors_path).open("a") as f:
                f.write(json.dumps(record) + "\n")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo))
    return done


def report(items: List[dict], records: Dict[tuple, dict]) -> dict:
    scene = Blind()
    rows = defaultdict(Counter)
    failed, measured = [], []
    for q in items:
        record = records[(q["set"], q["id"])]
        group = q["category"] if q["set"] == "unanswerable" else "answerable"
        row = rows[group]
        row["n"] += 1
        if "parse" not in record:
            row["no parse"] += 1
            failed.append({k: record.get(k) for k in ("set", "id", "question", "error")})
            continue
        p = read(record["parse"])
        d = decide(p, scene)
        row["declined"] += d.act == DECLINE
        row[f"reason {d.reason}"] += 1
        if d.act == DECLINE and d.reason in CATEGORY_REASONS.get(group, ()):
            row["own reason"] += 1
        row["colour said"] += any(r.colour for r in p.referents)
        row["one particular"] += any(r.reference == "definite" for r in p.referents)
        row["needs measurement"] += p.answer_needs == "measurement"
        if p.answer_needs == "measurement":
            measured.append({"set": q["set"], "category": q["category"], "question": q["question"],
                             "parse": reading(p)})
    latencies = sorted(r["latency_s"] for r in records.values() if "latency_s" in r)
    return {"groups": {g: dict(c) for g, c in rows.items()}, "failed": failed, "measurement": measured,
            "latency_s": {"median": latencies[len(latencies) // 2] if latencies else None,
                          "p95": latencies[int(len(latencies) * 0.95)] if latencies else None}}


def table(result: dict) -> str:
    lines = [f"{'group':34s} {'n':>5s} {'declined':>9s} {'own reason':>11s} {'colour':>7s} {'one':>6s} "
             f"{'measure':>8s} {'no parse':>9s}"]
    for group, c in sorted(result["groups"].items(), key=lambda g: (g[0] == "answerable", g[0])):
        n = c["n"]

        def share(key: str) -> str:
            return f"{c.get(key, 0) / n:.1%}" if n else "-"

        own = share("own reason") if group in CATEGORY_REASONS else "-"
        name = group or "(no category)"
        lines.append(f"{name:34s} {n:5d} {share('declined'):>9s} {own:>11s} {share('colour said'):>7s} "
                     f"{share('one particular'):>6s} {share('needs measurement'):>8s} {share('no parse'):>9s}")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--held-out-from", type=int, default=None)
    ap.add_argument("--uncategorised", action="store_true", help="also the question without a category, and its twin")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", default="gemini-2.5-flash-lite")
    ap.add_argument("--settings", type=Path, default=Path("data/cognitus"))
    args = ap.parse_args(argv)
    from cognitus_cognition import llm_settings
    from cognitus_cognition.llm_client import GeminiClient
    key = llm_settings.read_key(args.settings)
    if not key:
        sys.exit(f"no cloud key in {args.settings}")
    client = GeminiClient(key, models=[args.model])
    args.out.mkdir(parents=True, exist_ok=True)
    items = questions(args.data, args.sample, args.uncategorised)
    records = parse_all(items, args.out, client, args.workers)
    result = report(items, records)
    result.update(model=args.model, sample=args.sample, questions=len(items))
    print(table(result))
    if args.held_out_from:
        tuned = {(q["set"], q["id"]) for q in questions(args.data, args.held_out_from)}
        held = report([q for q in items if (q["set"], q["id"]) not in tuned], records)
        result["held_out"] = dict(held, revised_on_sample=args.held_out_from)
        print(f"\nheld out (outside the sample of {args.held_out_from} per category):\n{table(held)}")
    (args.out / "report.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"latency median {result['latency_s']['median']} s, p95 {result['latency_s']['p95']} s; "
          f"{len(result['failed'])} failed parses")


if __name__ == "__main__":
    main()
