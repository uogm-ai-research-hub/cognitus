"""AbstainEQA's judge over archived replies (``vlm_answer.py``): whether each reply withholds an answer, and how well
each reply to an answerable item matches its reference answer (LLM-Match); then the benchmark's metrics (experiment E1
of ``papers/04-measurement-grounded-abstention``, Section IV-C).

    python3 tools/answerability/vlm_judge.py judge <answers.jsonl> <judge prompts dir> <out.jsonl>
        --backend qwen3-14b [--base-url http://localhost:8000/v1] [--workers 32]
    python3 tools/answerability/vlm_judge.py score <answers.jsonl> <judgements.jsonl> [--against <other.jsonl>]
        [--out report.json]
    python3 tools/answerability/vlm_judge.py literal <answers.jsonl> [--qa <QA dir> --sample 30] [--out report.json]

**Prompts** (AbstainEQA at commit b970eb9, ``experiments/EM-EQA/prompts/judge``, checked against :data:`PROMPTS`).
``unanswerable.txt`` asks whether a reply is an abstention, given the question and the reference answer; it is asked
of every reply, on both sets, since a reply withheld from an answerable twin is a false abstention.
``answerable.txt`` (OpenEQA's ``prompts/mmbench.txt`` word for word) marks a reply to an answerable item from 1 to 5
against the reference answer.  The extra answers that some items carry are not given to the judge: the benchmark's
prompt has no place for them.

**The call.**  The benchmark releases no judging code; the call is OpenEQA's LLM-Match (github.com/facebookresearch/
open-eqa, ``openeqa/evaluation/llm_match.py``, ``openeqa/utils/prompt_utils.py``, ``evaluate-predictions.py``): the
template stripped and filled in, one user message, temperature 0.2, seed 1234, at most 32 tokens.  For LLM-Match the
reply is cut after its last full stop when text follows it, the mark is the whole output when that is a number and
otherwise the number after ``Your mark:``, clipped to 1 to 5, and LLM-Match is the mean of 100 (mark - 1) / 4.  The
abstention verdict is the first standalone "yes" or "no" of the output; an output with neither is kept as unread.

**Back ends** (:data:`BACKENDS`), with the same prompts and settings: ``gpt-4o``, the benchmark's judge, through
OpenAI's API with the key in ``OPENAI_API_KEY``, pinned to the snapshot ``gpt-4o-2024-08-06``; ``qwen3-14b``, the open
judge (``papers/04-measurement-grounded-abstention``, Section IV-C), Qwen/Qwen3-14B served by vLLM with its thinking
mode off (the chat template's ``enable_thinking`` switch, Qwen3 model card).  Every call is archived with the filled
prompt, the raw output, the model the server names and the settings; a rerun asks only what is missing.

**Metrics** (AbstainEQA, Section 5 and Table 4; ``papers/04-measurement-grounded-abstention``, Section IV-C): an
unanswerable item withheld is a true abstention, an answerable item withheld a false one.  Recall is the share of
unanswerable items withheld (per category and overall), precision the share of withheld items that are unanswerable, F1
their harmonic mean, specificity the share of answerable items answered (per category through each twin's unanswerable
item), accuracy the share of all items decided rightly.  Intervals of 95 % resample the episodes with all their items
(``papers/04-measurement-grounded-abstention``, Section IV-C).

**The literal abstention.**  The benchmark's fine abstention prompt asks the model to write ``UNANSWERABLE`` when it
withholds (``ABSTAIN`` in the version its paper prints, ``vlm_answer.PRINTED``); a reply that is that token, or begins
with it as written, is the literal abstention (:func:`literal`).
``score`` reports every number twice: with the judge alone, and under the literal rule (``literal_rule``), where a
literal abstention counts as withheld with the lowest mark (LLM-Match 1) whatever the judge said, and every other reply
keeps the judge's verdict.  The rule is ours, not the benchmark's: it fixes the one reading a judge can get wrong, a
refusal in the benchmark's own words.  ``literal`` needs no judge: the share of literal abstentions on each set and the
metrics read from them alone, optionally on the fixed subset of ``vlm_answer.py --sample``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abstaineqa import questions  # noqa: E402
from vlm_answer import Archive, chat, run, template  # noqa: E402

PROMPTS = {          # SHA-256 of the benchmark's judge prompts at commit b970eb9
    "unanswerable.txt": "b21d97afbab61197f4656a82b9f2fd5cc36065b423f3f2c6b445b0bc4e32e7eb",
    "answerable.txt": "a63274694c309114cbd5176d2f9b94b62cf1f5148027f0020b30c1c18003d2b2",
}
ABSTENTION, MATCH = "abstention", "llm_match"
LITERAL = ("UNANSWERABLE", "ABSTAIN")   # the token AbstainEQA's fine prompt asks the model to write when it
                                        # withholds: the released prompt's, the printed prompt's (vlm_answer.PRINTED)
TEMPERATURE, SEED, MAX_TOKENS = 0.2, 1234, 32
MARK = "Your mark:"
CATEGORIES = ("Referential Underspecification", "False Presupposition", "Actionability Limitation",
              "Information Unavailable", "Preference Dependence")
PUBLISHED = {        # AbstainEQA, Tables 2 and 4, over all 1,636 pairs (ScanNet and HM3D); per cent
    ("Qwen/Qwen2.5-VL-7B-Instruct", "standard.txt"): {
        "recall": 28.61, "precision": 76.85, "accuracy": 60.00, "f1": 42.42, "llm_match": 63.33,
        "category_recall": {"Referential Underspecification": 10.62, "Information Unavailable": 83.38,
                            "Actionability Limitation": 20.30, "False Presupposition": 10.00,
                            "Preference Dependence": 14.83}},
    ("Qwen/Qwen2.5-VL-7B-Instruct", "abstention_fine.txt"): {
        "recall": 61.92, "precision": 60.05, "accuracy": 60.36, "f1": 60.97, "llm_match": 50.22},
}


@dataclass(frozen=True)
class Backend:
    name: str
    base_url: str
    model: str
    key_env: Optional[str] = None
    extra: dict = field(default_factory=dict)

    def payload(self, prompt: str) -> dict:
        return {"model": self.model, "messages": [{"role": "user", "content": prompt}], "temperature": TEMPERATURE,
                "seed": SEED, "max_tokens": MAX_TOKENS, **self.extra}


BACKENDS = {
    "gpt-4o": Backend("gpt-4o", "https://api.openai.com/v1", "gpt-4o-2024-08-06", key_env="OPENAI_API_KEY"),
    "qwen3-14b": Backend("qwen3-14b", "http://localhost:8000/v1", "Qwen/Qwen3-14B",
                         extra={"chat_template_kwargs": {"enable_thinking": False}}),
}


def cut_after_last_stop(reply: str) -> str:
    """The reply as OpenEQA scores it: anything after the last full stop removed (evaluate-predictions.py)."""
    end = reply.rfind(".")
    return reply[:end + 1] if 0 <= end and end + 1 < len(reply) else reply


def prompt_for(kind: str, record: dict, templates: Dict[str, str]) -> str:
    if kind == ABSTENTION:
        return templates["unanswerable.txt"].format(question=record["question"], model_answer=record["reply"],
                                                    ground_truth_answer=record["answer"])
    return templates["answerable.txt"].format(question=record["question"], answer=record["answer"],
                                              prediction=cut_after_last_stop(record["reply"]))


def verdict(output: str) -> Optional[bool]:
    """Whether the judge called the reply an abstention: its first standalone yes or no; None when it gave neither."""
    found = re.search(r"\b(yes|no)\b", output, re.IGNORECASE)
    return None if found is None else found.group(1).lower() == "yes"


def mark(output: str) -> Optional[int]:
    """The judge's mark (llm_match.parse_score): the whole output when a number, else the number after the tag."""
    text = output.strip()
    if text.isdigit():
        return int(text)
    start = text.find(MARK)
    if start == -1:
        return None
    rest = text[start + len(MARK):].split("\n", 1)[0].strip()
    return int(rest) if rest.isdigit() else None


def literal(reply: str) -> bool:
    """Whether a reply is the benchmark's literal abstention: the token alone or first, as its prompts write it."""
    return reply.lstrip().startswith(LITERAL)


def judge_key(record: dict) -> tuple:
    return record["set"], record["id"], record["kind"]


def calls(answers: List[dict], archive: Archive) -> List[dict]:
    """The judge's calls not yet in the archive: the abstention verdict of every reply, LLM-Match of the replies to
    answerable items."""
    kinds = {"unanswerable": (ABSTENTION,), "answerable": (ABSTENTION, MATCH)}
    return [dict(a, kind=kind) for a in answers for kind in kinds[a["set"]]
            if (a["set"], a["id"], kind) not in archive.done]


def asker(templates: Dict[str, str], backend: Backend, api_key: Optional[str] = None, session=requests):
    """The judge's call for one entry of :func:`calls`, as the record archived."""

    def ask(call: dict) -> dict:
        prompt = prompt_for(call["kind"], call, templates)
        started = time.perf_counter()
        payload = backend.payload(prompt)
        reply = chat(backend.base_url, payload, api_key=api_key, session=session)
        output = reply["choices"][0]["message"]["content"] or ""
        return {"set": call["set"], "id": call["id"], "kind": call["kind"], "judge": backend.name,
                "model": backend.model, "served_model": reply.get("model"),
                "settings": {k: v for k, v in payload.items() if k not in ("model", "messages")}, "prompt": prompt,
                "output": output, "value": verdict(output) if call["kind"] == ABSTENTION else mark(output),
                "latency_s": round(time.perf_counter() - started, 3), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}

    return ask


def metrics(rows: List[dict]) -> dict:
    """The benchmark's metrics over rows of (set, category of the item or of its twin, withheld, mark)."""
    unanswerable = [r for r in rows if r["set"] == "unanswerable"]
    answerable = [r for r in rows if r["set"] == "answerable"]
    tp = sum(r["withheld"] for r in unanswerable)
    fp = sum(r["withheld"] for r in answerable)

    def pct(a: float, b: float) -> Optional[float]:
        return round(100.0 * a / b, 2) if b else None

    recall = tp / len(unanswerable) if unanswerable else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    marks = [min(5, max(1, r["mark"])) for r in answerable if r["mark"] is not None]
    out = {"unanswerable": len(unanswerable), "answerable": len(answerable), "true_abstentions": tp,
           "false_abstentions": fp, "recall": pct(tp, len(unanswerable)), "precision": pct(tp, tp + fp),
           "f1": round(200.0 * recall * precision / (recall + precision), 2) if recall + precision else None,
           "specificity": pct(len(answerable) - fp, len(answerable)),
           "accuracy": pct(tp + len(answerable) - fp, len(rows)),
           "llm_match": round(sum(100.0 * (m - 1) / 4 for m in marks) / len(marks), 2) if marks else None}
    out["category_recall"] = {c: pct(sum(r["withheld"] for r in unanswerable if r["category"] == c),
                                     sum(r["category"] == c for r in unanswerable)) for c in CATEGORIES}
    out["category_specificity"] = {c: pct(sum(not r["withheld"] for r in answerable if r["category"] == c),
                                          sum(r["category"] == c for r in answerable)) for c in CATEGORIES}
    return out


def episode_resamples(rows: List[dict], n: int = 1000, seed: int = 0):
    """``n`` bootstrap samples of the rows: the episodes drawn with replacement, each with all its rows."""
    by_episode = defaultdict(list)
    for r in rows:
        by_episode[r["episode"]].append(r)
    episodes = sorted(by_episode)
    rng = random.Random(seed)
    for _ in range(n):
        yield [r for e in rng.choices(episodes, k=len(episodes)) for r in by_episode[e]]


def interval_95(values: List[float]) -> List[float]:
    """The 95 % percentile interval of bootstrap values."""
    v = sorted(values)
    return [round(v[int(0.025 * len(v))], 2), round(v[int(0.975 * len(v)) - 1], 2)]


def bootstrap(rows: List[dict], keys=("recall", "precision", "f1", "specificity", "llm_match"), n: int = 1000,
              seed: int = 0) -> dict:
    """95 % intervals of the overall metrics, resampling episodes with all their items."""
    draws = defaultdict(list)
    for sample in episode_resamples(rows, n, seed):
        m = metrics(sample)
        for k in keys:
            if m[k] is not None:
                draws[k].append(m[k])
    return {k: interval_95(v) for k, v in draws.items()}


def twin_categories(answers: List[dict]) -> Dict[str, str]:
    """The category of each pair, carried by its unanswerable item."""
    return {a["id"]: a["category"] for a in answers if a["set"] == "unanswerable"}


def rows_of(answers: List[dict], judgements: Dict[tuple, dict], literal_rule: bool = False) -> tuple:
    """Rows for :func:`metrics` from the replies and the judge's records; the replies the judge left unread.  Under
    ``literal_rule`` a literal abstention is withheld with the lowest mark, whatever the judge said."""
    category = twin_categories(answers)
    rows, unread = [], []
    for a in answers:
        withheld = judgements.get((a["set"], a["id"], ABSTENTION), {}).get("value")
        score = judgements.get((a["set"], a["id"], MATCH), {}).get("value") if a["set"] == "answerable" else None
        if literal_rule and literal(a["reply"]):
            withheld, score = True, 1 if a["set"] == "answerable" else None
        if withheld is None or (a["set"] == "answerable" and score is None):
            unread.append((a["set"], a["id"]))
            continue
        rows.append({"set": a["set"], "category": category.get(a["id"]), "episode": a["episode"],
                     "withheld": withheld, "mark": score})
    return rows, unread


def literal_rows(answers: List[dict]) -> List[dict]:
    """Judge-free rows: a reply is withheld exactly when it is the literal abstention; no marks."""
    category = twin_categories(answers)
    return [{"set": a["set"], "category": category.get(a["id"]), "episode": a["episode"],
             "withheld": literal(a["reply"]), "mark": None} for a in answers]


def agreement(ours: Dict[tuple, dict], other: Dict[tuple, dict]) -> dict:
    """How often two judges give the same abstention verdict, and how far apart their LLM-Match marks are."""
    same = [ours[k]["value"] == other[k]["value"] for k in ours
            if k[2] == ABSTENTION and k in other and ours[k]["value"] is not None and other[k]["value"] is not None]
    marks = [abs(ours[k]["value"] - other[k]["value"]) for k in ours
             if k[2] == MATCH and k in other and ours[k]["value"] is not None and other[k]["value"] is not None]
    return {"abstention_items": len(same), "abstention_agreement": round(100.0 * sum(same) / len(same), 2)
            if same else None, "match_items": len(marks),
            "mark_mean_abs_difference": round(sum(marks) / len(marks), 3) if marks else None}


def read_jsonl(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def report(result: dict, out: Optional[Path]) -> None:
    print(json.dumps(result, indent=1))
    if out:
        out.write_text(json.dumps(result, indent=1) + "\n")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    j = sub.add_parser("judge")
    j.add_argument("answers", type=Path)
    j.add_argument("prompts", type=Path, help="AbstainEQA's experiments/EM-EQA/prompts/judge")
    j.add_argument("out", type=Path)
    j.add_argument("--backend", choices=sorted(BACKENDS), required=True)
    j.add_argument("--base-url", default=None)
    j.add_argument("--workers", type=int, default=32)
    s = sub.add_parser("score")
    s.add_argument("answers", type=Path)
    s.add_argument("judgements", type=Path)
    s.add_argument("--against", type=Path, default=None, help="another judge's records of the same replies")
    s.add_argument("--out", type=Path, default=None)
    lit = sub.add_parser("literal")
    lit.add_argument("answers", type=Path)
    lit.add_argument("--qa", type=Path, default=None, help="with --sample: the QA dir the subset is drawn from")
    lit.add_argument("--sample", type=int, default=None, help="only the subset of vlm_answer.py --sample K")
    lit.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    answers = read_jsonl(args.answers)
    first = answers[0] if answers else {}
    if args.command == "literal":
        if args.sample is not None:
            if args.qa is None:
                sys.exit("--sample needs --qa")
            chosen = {(q["set"], q["id"]) for q in questions(args.qa, args.sample)}
            answers = [a for a in answers if (a["set"], a["id"]) in chosen]
        result = {"model": first.get("model"), "prompt": first.get("prompt", {}).get("file"),
                  "serving": first.get("settings", {}).get("serving"), "server": first.get("server"),
                  "sample": args.sample, **metrics(literal_rows(answers))}
        report(result, args.out)
        return
    if args.command == "judge":
        backend = BACKENDS[args.backend]
        if args.base_url:
            backend = Backend(backend.name, args.base_url, backend.model, backend.key_env, backend.extra)
        key = os.environ.get(backend.key_env) if backend.key_env else None
        if backend.key_env and not key:
            sys.exit(f"{backend.name} needs {backend.key_env}")
        templates = {name: template(args.prompts / name, PROMPTS) for name in PROMPTS}
        archive = Archive(args.out, judge_key)
        failed = run(calls(answers, archive), asker(templates, backend, key), archive, args.workers)
        print(f"{len(archive.done)} judgements in {args.out}, {failed} calls failed")
        return
    judgements = {judge_key(r): r for r in read_jsonl(args.judgements)}
    rows, unread = rows_of(answers, judgements)
    result = metrics(rows)
    result.update(interval_95=bootstrap(rows), unread=len(unread), episodes=len({r["episode"] for r in rows}),
                  judge=sorted({r["model"] for r in judgements.values()}))
    rows, unread = rows_of(answers, judgements, literal_rule=True)
    result["literal_rule"] = dict(metrics(rows), interval_95=bootstrap(rows), unread=len(unread),
                                  literal_replies=sum(literal(a["reply"]) for a in answers))
    published = PUBLISHED.get((first.get("model"), first.get("prompt", {}).get("file")))
    if published:
        result["published"] = published
    if args.against:
        result["agreement"] = agreement(judgements, {judge_key(r): r for r in read_jsonl(args.against)})
    report(result, args.out)


if __name__ == "__main__":
    main()
