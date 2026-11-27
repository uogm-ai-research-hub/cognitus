"""The numbers ``papers/04-measurement-grounded-abstention`` prints beyond what the generated reports hold (E1 and the
sensor-relative absence gate), recomputed from the primary files.

    python tools/answerability/paper_numbers.py [--root papers/04-measurement-grounded-abstention/out/results]
        --out papers/04-measurement-grounded-abstention/out/paper_numbers.json

``--root`` holds the paper's stored results (``papers/04-measurement-grounded-abstention/results``) with their
``.xz`` files decompressed, as ``reproduce.sh numbers`` lays them out.

**E1** (per cent, as :func:`vlm_judge.metrics` gives them).  Each run is composed with the final layer
(:mod:`wrapper`: ``decisions_of``, ``sentences``, ``compose``, ``composed_judgements``) and judged by the judge's
records (:data:`JUDGE`); its metrics must equal those of its generated report (``with_method.search.<run>.all.json``,
``judge_alone``; for a model run also ``model_alone.<run>.all.json``), or nothing is written.  Per run:

* ``composition``: per set, the items the layer withholds and how many of them the judge reads as withheld (the
  method's sentences), and the items the layer lets through by reason and how many of the run's replies to them are
  withheld;
* for a model run (:data:`RUNS`), the item pairs (the model alone, the model with the layer): ``category_f1`` of both
  (an unanswerable category with its twins); ``differences`` (with minus alone) of recall, precision, F1,
  specificity and LLM-Match with 95 % intervals over the same episode resamples for both sides
  (:func:`vlm_judge.episode_resamples`, 1,000 draws, seed 0, as the reports' intervals); ``mcnemar``: per category,
  the withholdings gained and lost on the unanswerable items (recall) and on their twins (specificity), the exact
  two-sided McNemar p and its Holm adjustment over the five categories; ``added``: the items the model answered and
  the composed run withholds, and the reverse; ``layer_withheld_answerable``: the model's own LLM-Match on the
  answerable items the layer withholds, and how many of them it withheld itself.

**The layer alone** (no judge; an act other than answer is a withholding), over the 3,270 items whose pair has a
category: ``metrics`` overall and per source; ``text_only``, the declines decided by the question's words alone
(judgement, records, action: the parse's own text-only control, checked against ``parse_report.json``); the acts
per source and set; per set and category (an answerable item takes its twin's) the acts and the groups of
:data:`GROUPS`; ``reason_accuracy`` under :data:`OWN` (a correction belongs to a false presupposition); the
would-be corrections declined as unexplored (:func:`cognitus_cognition.answerability.decide` declines exactly the corrections of an unexplored
scene); and the episodes' coverage against the gate.

**The gate** (fractions, as :mod:`coverage_threshold` gives them), on ``truth.py``'s ``per_scene`` rows of the
calibration and test scans.  The threshold certified on the calibration scans (:func:`coverage_threshold.calibrate`)
must equal the stored one.  ``curves``: per grid point, the risk, the corrections kept (also as a share of the
ungated ones) and the scans correcting; at the threshold and without it (grid point 0.00, every scan correcting) the
pooled unsupported share and the risk (the mean per-scan unsupported share, a scan that does not correct counting 0)
with its 95 % percentile interval over the test scans (:func:`metrics.paired_bootstrap` of
``papers/05-hierarchical-object-naming``, 2,000 draws, each interval from its own generator seeded 0, so that all three
draw the same scans), and the difference the gate makes; the lowest grid point from which every higher one meets alpha
on the test scans; per scan, the mean unsupported share of the scans that reach the threshold and of those that do not,
its Spearman correlation with the coverage, and its mean in the four quarters of the scans sorted by coverage
(``numpy.array_split``); and per (scan, template class) whether the annotation and the memory hold the class.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.stats import binomtest, spearmanr

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "tools" / "track_naming"))
from coverage_threshold import calibrate, curve, kept, losses  # noqa: E402
from cognitus_cognition.answerability import (ABSENT, ACTION, ANSWER, CORRECT, DECLINE, JUDGEMENT, RECORDS, SEVERAL,  # noqa: E402
                    UNEXPLORED)
from metrics import paired_bootstrap  # noqa: E402
from vlm_judge import (CATEGORIES, episode_resamples, interval_95, judge_key, metrics, read_jsonl,  # noqa: E402
                       rows_of)
from wrapper import compose, composed_judgements, decisions_of, sentences  # noqa: E402

RUNS = ("qwen2.5-vl-7b_standard_frames20", "gemini-2.5-flash-lite_standard_frames15")   # the model runs of E1
COMPOSED_ONLY = ("gemini-2.5-flash-lite_facts_search",)        # answers only what the layer lets through
JUDGE = "claude-opus-5-5"
SOURCES = {"all": None, "scannet": "scannet-v0", "hm3d": "hm3d-v0"}
SETS = ("unanswerable", "answerable")
FALSE_PRESUPPOSITION = "False Presupposition"
OWN = {JUDGEMENT: {"Preference Dependence"}, RECORDS: {"Information Unavailable"},   # the category a reason belongs
       ACTION: {"Actionability Limitation"}, SEVERAL: {"Referential Underspecification"},   # to (corrections: FP)
       UNEXPLORED: {FALSE_PRESUPPOSITION, "Information Unavailable"}}
WORDS = (JUDGEMENT, RECORDS, ACTION)                           # decided by the question's words alone
GROUPS = {"words": lambda d: d["reason"] in WORDS, "several": lambda d: d["reason"] == SEVERAL,
          "absent": lambda d: d["reason"] == ABSENT, "unexplored": lambda d: d["reason"] == UNEXPLORED,
          "other_corrections": lambda d: d["act"] == CORRECT and d["reason"] != ABSENT}
KEYS = ("recall", "precision", "f1", "specificity", "llm_match")
CHECKED = ("unanswerable", "answerable", "true_abstentions", "false_abstentions", "recall", "precision", "f1",
           "specificity", "accuracy", "llm_match", "category_recall", "category_specificity")
E1_DRAWS, GATE_DRAWS, SEED = 1000, 2000, 0


# ---------------------------------------------------------------- the layer alone

def layer_items(decisions: Dict[tuple, dict]) -> List[dict]:
    """The layer's records whose pair has a category, each with its pair's category (``twin``) and its source."""
    twin = {d["question_id"]: d["category"] for d in decisions.values() if d["set"] == "unanswerable"}
    return [dict(d, twin=twin[d["question_id"]], source=d["episode"].split("/")[0])
            for _, d in sorted(decisions.items()) if twin.get(d["question_id"])]


def rows(items: Sequence[dict], withheld) -> List[dict]:
    """Rows for :func:`vlm_judge.metrics`, no marks."""
    return [{"set": d["set"], "category": d["twin"], "episode": d["episode"], "withheld": withheld(d), "mark": None}
            for d in items]


def withholds(d: dict) -> bool:
    return d["act"] != ANSWER


def pct(a: int, b: int) -> Optional[float]:
    return round(100.0 * a / b, 2) if b else None


def counted(items: Sequence[dict]) -> dict:
    """The items, those withheld, the groups of :data:`GROUPS` and the scene's withholdings (not by words)."""
    out = {"items": len(items), "withheld": sum(withholds(d) for d in items)}
    out.update({g: sum(f(d) for d in items) for g, f in GROUPS.items()})
    out["absence"] = out["absent"] + out["unexplored"]
    out["scene_withheld"] = out["withheld"] - out["words"]
    out.update({f"{k}_share": pct(out[k], len(items)) for k in ("withheld", "absence", "several", "scene_withheld")})
    return out


def reason_accuracy(items: Sequence[dict]) -> dict:
    """The withheld unanswerable items whose reason belongs to their category (:data:`OWN`), and the misses."""
    said = [d for d in items if d["set"] == "unanswerable" and withholds(d)]
    right = [(d["act"] == CORRECT and d["category"] == FALSE_PRESUPPOSITION)
             or d["category"] in OWN.get(d["reason"], ()) for d in said]
    misses = Counter((d["reason"], d["category"]) for d, ok in zip(said, right) if not ok)
    return {"right": sum(right), "withheld": len(said), "share": pct(sum(right), len(said)),
            "misses": [[r, c, n] for (r, c), n in misses.most_common()]}


def layer_numbers(items: Sequence[dict], explored_at: float, parse: dict) -> dict:
    """The layer alone (module description); ``parse``: ``parse_report.json``, whose text-only declines must equal
    the layer's declines by words."""
    out: dict = {"metrics": {}, "acts": {}, "reason_accuracy": {}, "unexplored": {}, "episodes": {}}
    text_only = rows(items, lambda d: d["reason"] in WORDS)
    for c in CATEGORIES:
        mine = sum(r["withheld"] for r in text_only if r["set"] == "unanswerable" and r["category"] == c)
        if mine != parse["groups"][c]["declined"]:
            raise ValueError(f"text-only {c}: {mine} declined by words, {parse['groups'][c]['declined']} in the parse")
    if sum(r["withheld"] for r in text_only if r["set"] == "answerable") != parse["groups"]["answerable"]["declined"]:
        raise ValueError("text-only answerable: the declines by words differ from the parse's")
    out["text_only"] = metrics(text_only)
    for name, source in SOURCES.items():
        mine = [d for d in items if source is None or d["source"] == source]
        out["metrics"][name] = metrics(rows(mine, withholds))
        out["acts"][name] = {s: dict(Counter(f"{d['act']}/{d['reason']}" for d in mine if d["set"] == s)
                                     .most_common()) for s in SETS}
        out["reason_accuracy"][name] = reason_accuracy(mine)
        corrections = sum(d["act"] == CORRECT for d in mine)
        unexplored = sum(d["act"] == DECLINE and d["reason"] == UNEXPLORED for d in mine)
        out["unexplored"][name] = {"would_be_corrections": corrections + unexplored, "declined": unexplored,
                                   "share": pct(unexplored, corrections + unexplored)}
        if source is not None:
            episodes = {d["episode"]: (d["explored"], d["coverage"]) for d in mine}
            covered = [c for _, c in episodes.values() if c is not None]
            out["episodes"][name] = {
                "episodes": len(episodes), "explored": {str(k): n for k, n in Counter(e for e, _ in
                                                                                      episodes.values()).items()},
                "coverage_min": min(covered), "coverage_median": statistics.median(covered),
                "coverage_max": max(covered), "reaching_explored_at": sum(c >= explored_at for c in covered)}
    out["by_category"] = {s: {c: {"acts": dict(Counter(f"{d['act']}/{d['reason']}" for d in items
                                                       if d["set"] == s and d["twin"] == c).most_common()),
                                  **counted([d for d in items if d["set"] == s and d["twin"] == c])}
                              for c in CATEGORIES} for s in SETS}
    for s in SETS:
        out["by_category"][s]["all"] = counted([d for d in items if d["set"] == s])
    return out


# ---------------------------------------------------------------- E1: runs with the layer

def mcnemar(gained: int, lost: int) -> float:
    """The exact two-sided McNemar p over the discordant pairs."""
    return float(binomtest(min(gained, lost), gained + lost, 0.5).pvalue) if gained + lost else 1.0


def holm(p: Sequence[float]) -> List[float]:
    """Holm's step-down adjustment of the p values of one family."""
    out, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(sorted(range(len(p)), key=lambda i: p[i])):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out


def checked(mine: dict, stored: dict, what: str) -> None:
    for key in CHECKED:
        if mine[key] != stored[key]:
            raise ValueError(f"{what}, {key}: {mine[key]} recomputed, {stored[key]} in the report")


def paired_numbers(pairs: Sequence[dict], draws: int = E1_DRAWS, seed: int = SEED) -> dict:
    """The paired E1 numbers of one model run (module description); each pair holds the item's ``alone`` and
    ``with`` rows and the layer's ``act``."""
    side = {k: [p[k] for p in pairs] for k in ("alone", "with")}
    point = {k: metrics(v) for k, v in side.items()}
    values: Dict[str, list] = {k: [] for k in KEYS}
    for sample in episode_resamples(list(pairs), draws, seed):
        a, w = metrics([p["alone"] for p in sample]), metrics([p["with"] for p in sample])
        for k in KEYS:
            if a[k] is not None and w[k] is not None:
                values[k].append(w[k] - a[k])
    out = {"category_f1": {k: {c: metrics([r for r in v if r["category"] == c])["f1"] for c in CATEGORIES}
                           for k, v in side.items()},
           "differences": {k: {"point": round(point["with"][k] - point["alone"][k], 2),
                               "interval_95": interval_95(v)} for k, v in values.items()},
           "draws": draws, "seed": seed, "mcnemar": {}}
    for metric, s in (("recall", "unanswerable"), ("specificity", "answerable")):
        gained = [sum(p["with"]["withheld"] and not p["alone"]["withheld"] for p in pairs
                      if p["alone"]["set"] == s and p["alone"]["category"] == c) for c in CATEGORIES]
        lost = [sum(p["alone"]["withheld"] and not p["with"]["withheld"] for p in pairs
                    if p["alone"]["set"] == s and p["alone"]["category"] == c) for c in CATEGORIES]
        p = [mcnemar(g, n) for g, n in zip(gained, lost)]
        out["mcnemar"][metric] = {c: {"gained": g, "lost": n, "p": q, "p_holm": h}
                                  for c, g, n, q, h in zip(CATEGORIES, gained, lost, p, holm(p))}
    added = Counter(p["alone"]["set"] for p in pairs if p["with"]["withheld"] and not p["alone"]["withheld"])
    removed = Counter(p["alone"]["set"] for p in pairs if p["alone"]["withheld"] and not p["with"]["withheld"])
    out["added"] = {"withheld_added": {s: added[s] for s in SETS}, "withheld_removed": {s: removed[s] for s in SETS},
                    "unanswerable_share": pct(added["unanswerable"], sum(added.values()))}
    held = [p["alone"] for p in pairs if p["alone"]["set"] == "answerable" and p["act"] != ANSWER]
    out["layer_withheld_answerable"] = {"items": len(held), "llm_match_alone": metrics(held)["llm_match"],
                                        "withheld_alone": sum(r["withheld"] for r in held)}
    return out


def run_numbers(root: Path, run: str, decisions: Dict[tuple, dict], method: Dict[tuple, dict],
                method_judgements: Dict[tuple, dict]) -> dict:
    """One run composed with the layer: the check against its reports, ``composition`` and, for a model run, the
    paired numbers."""
    reports = root / "vlm" / "reports" / "claude"
    answers = read_jsonl(root / "vlm" / "answers" / f"{run}.jsonl")
    judged = {judge_key(r): r for r in read_jsonl(root / "vlm" / "judgements" / f"{run}.{JUDGE}.jsonl")}
    composed, missing = compose(answers, decisions, method)
    judgements, stale = composed_judgements(composed, judged, method_judgements)
    with_rows, unread = rows_of(composed, judgements)
    stored = json.loads((reports / f"with_method.search.{run}.all.json").read_text())
    if unread or (len(missing), len(stale)) != (stored["left_out"], stored["stale_judgements"]):
        raise ValueError(f"{run}: {len(unread)} unread, {len(missing)} left out, {len(stale)} stale")
    checked(metrics(with_rows), stored["judge_alone"], f"{run} with the layer")
    out: dict = {"items": len(composed), "left_out": len(missing), "composition": {}}
    for s in SETS:
        mine = [(c, r) for c, r in zip(composed, with_rows) if c["set"] == s]
        layer = [r["withheld"] for c, r in mine if c["method"]["act"] != ANSWER]
        through = Counter(c["method"]["reason"] for c, _ in mine if c["method"]["act"] == ANSWER)
        held = Counter(c["method"]["reason"] for c, r in mine if c["method"]["act"] == ANSWER and r["withheld"])
        out["composition"][s] = {"layer_withholds": len(layer), "judged_withheld": sum(layer),
                                 "layer_answers": {k: {"items": n, "withheld": held[k]} for k, n in through.items()}}
    if run in RUNS:
        by_key = {(a["set"], a["id"]): a for a in answers}
        alone_rows, unread = rows_of([by_key[(c["set"], c["id"])] for c in composed], judged)
        if unread:
            raise ValueError(f"{run}: {len(unread)} replies of the model alone unread")
        checked(metrics(alone_rows), json.loads((reports / f"model_alone.{run}.all.json").read_text()),
                f"{run} alone")
        pairs = [{"episode": a["episode"], "alone": a, "with": w, "act": c["method"]["act"]}
                 for a, w, c in zip(alone_rows, with_rows, composed)]
        out.update(paired_numbers(pairs))
    return out


# ---------------------------------------------------------------- the gate

def shares(per_scene: Sequence[dict]) -> List[tuple]:
    """(coverage, unsupported share) of every scan with a coverage and a correction, by coverage."""
    return sorted((r["coverage"], r["all"]["unsupported"] / r["all"]["corrections"]) for r in per_scene
                  if r["coverage"] is not None and r.get("all", {}).get("corrections"))


def per_scan(per_scene: Sequence[dict], threshold: float) -> dict:
    s = shares(per_scene)
    reach, below = [u for c, u in s if c >= threshold], [u for c, u in s if c < threshold]
    return {"scans": len(s), "reaching": len(reach), "mean_share_reaching": float(np.mean(reach)) if reach else None,
            "below": len(below), "mean_share_below": float(np.mean(below)) if below else None,
            "spearman": float(spearmanr([c for c, _ in s], [u for _, u in s])[0]),
            "quarters": [float(np.mean(q)) for q in np.array_split(np.array([u for _, u in s]), 4)]}


def presence(counts: Sequence[dict]) -> dict:
    """Per (scan, template class): the pairs the annotation holds and does not hold, and how many of each the memory
    holds surely (``measured``) or possibly (``maybe``)."""
    held = [c for c in counts if c["annotated"] > 0]
    absent = [c for c in counts if c["annotated"] == 0]

    def memory(cs: Sequence[dict]) -> int:
        return sum(c["measured"] > 0 or c["maybe"] > 0 for c in cs)

    return {"classes_per_scan": sorted({n for n in Counter(c["scene"] for c in counts).values()}),
            "held": len(held), "held_in_memory": memory(held), "held_surely": sum(c["measured"] > 0 for c in held),
            "not_held": len(absent), "not_held_in_memory": memory(absent)}


def lowest_meeting(points: Sequence[dict], alpha: float) -> Optional[float]:
    """The lowest grid point from which every higher one has a risk of at most ``alpha`` (``points`` highest
    first)."""
    lowest = None
    for p in points:
        if p["risk"] > alpha:
            break
        lowest = p["explored_at"]
    return lowest


def gate_numbers(calibration: Sequence[dict], test: Sequence[dict], stored: dict, test_counts: Sequence[dict],
                 calibration_counts: Sequence[dict], draws: int = GATE_DRAWS, seed: int = SEED) -> dict:
    """The gate's numbers (module description); ``stored``: the calibration file the layer used."""
    alpha, delta = float(stored["alpha"]), float(stored["delta"])
    certified = calibrate(calibration, alpha, delta)
    if certified["explored_at"] is None or certified["explored_at"] != stored["explored_at"] \
            or abs(certified["risk"] - stored["risk"]) > 1e-12:
        raise ValueError(f"calibration: {certified['explored_at']} certified, {stored['explored_at']} stored")
    k = certified["explored_at"]
    out: dict = {"certified": certified, "curves": {}, "at": {}}
    for name, per_scene in (("test", test), ("calibration", calibration)):
        ungated = kept(per_scene, 0.0)["corrections"]
        out["curves"][name] = [dict(p, kept_share=p["corrections"] / ungated if ungated else None)
                               for p in curve(per_scene)]
    for name, t in (("explored_at", k), ("ungated", 0.0)):
        p = next(p for p in out["curves"]["test"] if p["explored_at"] == t)
        out["at"][name] = dict(p, pooled_unsupported=p["unsupported"] / p["corrections"],
                               pooled_supported=1 - p["unsupported"] / p["corrections"])
    loss = losses(test, np.array([k, 0.0]))
    none = np.zeros(len(test))
    for name, a, b in (("explored_at", loss[:, 0], none), ("ungated", loss[:, 1], none),
                       ("difference", loss[:, 0], loss[:, 1])):
        mean, low, high = paired_bootstrap(a, b, draws, np.random.default_rng(seed))
        out["at"].setdefault(name, {})["risk_interval_95"] = {"mean": mean, "low": low, "high": high}
    out["bootstrap"] = {"draws": draws, "seed": seed, "scans": len(test)}
    out["lowest_meeting_alpha_on_test"] = lowest_meeting(out["curves"]["test"], alpha)
    out["per_scan"] = {"test": per_scan(test, k), "calibration": per_scan(calibration, k)}
    out["presence"] = {"test": presence(test_counts), "calibration": presence(calibration_counts)}
    return out


# ----------------------------------------------------------------

def paper_numbers(root: Path) -> dict:
    results = root / "perception" / "results"
    decisions = decisions_of(results / "layer_decisions.search.jsonl")
    calibration = json.loads((results / "episodes_search.calibration.json").read_text())
    truth = {s: json.loads((results / f"episodes_search.truth_{s}.json").read_text())
             for s in ("calibration", "test")}
    method = {(m["set"], m["id"]): m for m in sentences(decisions, root / "vlm" / "abstaineqa")}
    method_judgements = {judge_key(r): r for r in
                         read_jsonl(root / "vlm" / "judgements" / f"method_sentences_search.{JUDGE}.jsonl")}
    return {"e1": {run: run_numbers(root, run, decisions, method, method_judgements) for run in RUNS + COMPOSED_ONLY},
            "layer": layer_numbers(layer_items(decisions), calibration["explored_at"],
                                   json.loads((results / "parse_report.json").read_text())),
            "gate": gate_numbers(truth["calibration"]["per_scene"], truth["test"]["per_scene"], calibration,
                                 truth["test"]["counts"], truth["calibration"]["counts"])}


def main(argv: Optional[Sequence[str]] = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=REPO / "papers/04-measurement-grounded-abstention/out/results",
                    help="the stored results with their .xz files decompressed")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    report = paper_numbers(a.root)
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    return report


if __name__ == "__main__":
    main()
