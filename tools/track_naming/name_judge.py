"""The check of the names said, by a judge model (experiment E5 of ``papers/05-hierarchical-object-naming``):
``export`` writes blind batches of the names the rule said for a judge to read, ``collect`` turns the judge's answers
into records and a sheet for a human reviewer's own review, ``score`` measures them against the WordNet loss.

    python tools/track_naming/name_judge.py export --names <final_e1_wsr.names.jsonl> \
        --scenes <scannet_annotations/scenes> --out <e5 dir> [--items 300] [--seed 0] [--repeat-share 0.1] \
        [--batch-size 100]
    python tools/track_naming/name_judge.py collect --out <e5 dir>
    python tools/track_naming/name_judge.py score --out <e5 dir> [--owner <a human reviewer's filled owner_review.csv>]

**The items.**  The names the paper's rule (``ours``) said at its calibrated point (``run_oracle.py``'s names file):
per track its first name, the one it keeps, since the rule commits.  A name is *fine* when it is a detector label's
sense, the detector's own word for the object, and *coarse* when it is a category above the label senses only, reached
by pooling (:mod:`cognitus_spatial.track_naming`); the sample takes as many of each (the other stratum fills a short
one), each track at most once, with a fixed seed, so that both kinds are judged; the score weighs the strata by
their share of the names said.
Each item keeps the object's category as the ScanNet annotator wrote it (the aggregation's raw label,
:meth:`scannet.Scene.objects`) and the word the robot says for the name (:func:`said_word`).

**The word said** for a sense is the detector's own word for it: a label from LVIS or the reviewed list that WordNet
lists as a word for that sense, the sense's head word first ("couch" for ``sofa.n.01``, which no such label calls
"sofa"); a sense without such a label (every category reached by pooling) is said by its head word, WordNet's first
lemma (:func:`cognitus_spatial.track_naming.lemma`); the robot says the same word
(:func:`cognitus_spatial.track_naming.said_word`).  No gloss is shown: the product
does not speak one.

**Two blind passes.**  The judge reads the items twice, as two independent annotators (``judge_a``, ``judge_b``): each
pass orders and batches the items with its own seed, and asks a share of them (``--repeat-share``) a second time, in
another batch of the same pass, to measure the judge's agreement with itself.  A batch shows each call as a block
``### n001`` with the annotated category and the word said, never the scene, the sense or WordNet's verdict; the
judge's instructions (:data:`INSTRUCTIONS`) are in ``batches/instructions.txt``.  Two questions per call: *correct*
(is the word a right name for the object, from its meaning) and *useful* (would a person in the home find the word
useful to know which object is meant).  The judge writes one line per call, ``n001 Yes No``, into
``outputs/<batch>.txt``.

**Score.**  Each pass, and a human reviewer's own review once filled in (``owner_review.csv``), against the WordNet loss
(:class:`loss.Judge`: a name is right when it is the truth's sense or a category above it; a finer name counts wrong):
raw agreement and Cohen's kappa on *correct*, over all items, over the names not finer than the annotation and per
stratum, with the agreement weighted by the strata's shares of the names said; the share of finer names judged
correct; the share judged useful, fine against coarse; kappa and agreement between the passes; each pass's agreement
with itself.  Intervals are percentile bootstraps over homes (:func:`metrics.paired_bootstrap`), whose objects share a
room and are not independent.

Written by ``export``: ``items.jsonl`` (no verdict), ``wordnet_key.jsonl`` (each item's truth and the loss's
verdict, read only by ``score``), ``calls.jsonl``, ``batches/``, ``batches.json`` and ``export.json``; by ``collect``:
``judgements.jsonl``, ``owner_review.csv`` (UTF-8 with a byte order mark, so that Excel reads it; no verdict) and
``collect.json``; by ``score``: ``score.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cognitus_spatial.vocabulary import ObjectVocabulary, vocabulary  # noqa: E402

from loss import FINER, RIGHT, Judge  # noqa: E402
from metrics import paired_bootstrap  # noqa: E402
from scannet import Scene  # noqa: E402
from cognitus_spatial.track_naming import Tree, lemma, said_word  # noqa: E402

METHOD = "ours"
PASSES = ("judge_a", "judge_b")
QUESTIONS = ("correct", "useful")
FINE, COARSE = "fine", "coarse"
MAIN, REPEAT = "main", "repeat"
JUDGE = "claude-opus-5-5"
DRAWS = 2000
OWNER = ("owner_correct", "owner_useful", "owner_note")
SHEET = ("item", "scene", "track", "annotated_label", "word_said", "judge_a_correct", "judge_a_useful",
         "judge_b_correct", "judge_b_useful", "passes_disagree") + OWNER
INSTRUCTIONS = (
    "You are checking the names a home robot gave to objects it saw. Each block starts with an id line such as "
    "\"### n001\" and gives two things: the object, as the person who annotated a 3D scan of the home wrote its "
    "category, and the word the robot said for that object. Answer two questions for every block, from the meaning of "
    "the words alone. Correct: is the word a right name for this object? Useful: would a person in the home find the "
    "word useful to know which object is meant? A word can be correct without being useful. Judge each block on its "
    "own and do not look anything up. Write one line per block, in the order given: the id, then Yes or No for "
    "correct, then Yes or No for useful, separated by spaces (for example \"n001 Yes No\"), and nothing else.")


# ---------------------------------------------------------------------------------------------- the items
def first_names(path: Path, method: str = METHOD) -> List[dict]:
    """``{track, scene, truth, sense}`` of every track ``method`` named: its first name, the one the rule keeps."""
    out = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        said = next((n for n in r["names"] if n), None) if r["method"] == method else None
        if said is not None:
            out.append({"track": r["track"], "scene": r["track"].rsplit("/", 1)[0], "truth": r["truth"],
                        "sense": said})
    return out


def stratum(tree: Tree, sense: str) -> str:
    """:data:`FINE` for a detector label's sense, :data:`COARSE` for a category reached by pooling only."""
    return FINE if sense in tree.chains else COARSE


def relation(judge: Judge, sense: str, truth: str) -> str:
    """WordNet's verdict on a name: ``same`` sense or ``coarser`` (both right), ``finer`` or ``wrong``."""
    code = judge.relation(judge.tree.index[sense], truth)
    return ("same" if sense == truth else "coarser") if code == RIGHT else "finer" if code == FINER else "wrong"


def sample(rows: Sequence[dict], tree: Tree, n: int, rng: random.Random) -> List[dict]:
    """``n`` rows, as many of each stratum as it allows (a short one filled from the other), in a random order."""
    by: Dict[str, List[dict]] = {FINE: [], COARSE: []}
    for r in sorted(rows, key=lambda r: r["track"]):
        by[stratum(tree, r["sense"])].append(r)
    take = {s: min(len(by[s]), n // 2) for s in by}
    for s, other in ((FINE, COARSE), (COARSE, FINE)):
        take[s] = min(len(by[s]), n - take[other])
    picked = [r for s in (FINE, COARSE) for r in rng.sample(by[s], take[s])]
    rng.shuffle(picked)
    return picked


# ---------------------------------------------------------------------------------------------- the passes
def plan(items: Sequence[str], seed: int, repeat_share: float, batch_size: int) -> List[List[Tuple[str, str]]]:
    """One pass: batches of ``(item, role)``, every item once as :data:`MAIN` and a share again as :data:`REPEAT`, in
    another batch than its main call, the batches as even as that allows, each in a random order."""
    rng = random.Random(seed)
    order = list(items)
    rng.shuffle(order)
    repeats = rng.sample(order, round(repeat_share * len(order)))
    count = max(2 if repeats else 1, math.ceil((len(order) + len(repeats)) / batch_size))
    batches: List[List[Tuple[str, str]]] = [[] for _ in range(count)]
    home = {}
    for k, item in enumerate(order):
        home[item] = k % count
        batches[k % count].append((item, MAIN))
    for item in repeats:
        b = min((b for b in range(count) if b != home[item]), key=lambda b: (len(batches[b]), b))
        batches[b].append((item, REPEAT))
    for b in batches:
        rng.shuffle(b)
    return batches


def block(cid: str, item: dict) -> str:
    return f"### {cid}\nObject (annotated): {item['label']}\nWord said: {item['word']}"


def export(names: Path, scenes: Path, out: Path, n: int, seed: int, repeat_share: float, batch_size: int) -> None:
    tree, vocab = Tree.from_vocabulary(), vocabulary()
    judge = Judge(tree)
    rows = first_names(names)
    labels: Dict[str, Dict[int, str]] = {}
    items, key = [], []
    for k, r in enumerate(sample(rows, tree, n, random.Random(seed)), 1):
        scene = r["scene"]
        if scene not in labels:
            labels[scene] = Scene(scenes / scene).objects()
        item = {"item": f"e{k:03d}", "scene": scene, "track": r["track"],
                "label": labels[scene][int(r["track"].rsplit("/", 1)[1])], "word": said_word(r["sense"], tree, vocab),
                "sense": r["sense"], "stratum": stratum(tree, r["sense"])}
        items.append(item)
        key.append({"item": item["item"], "truth": r["truth"], "relation": relation(judge, r["sense"], r["truth"])})
    by_id = {i["item"]: i for i in items}
    (out / "batches").mkdir(parents=True, exist_ok=True)
    (out / "outputs").mkdir(exist_ok=True)
    calls, index = [], []
    for p, name in enumerate(PASSES):
        number = 0
        for b, group in enumerate(plan(list(by_id), seed + 1 + p, repeat_share, batch_size)):
            batch, text = f"{name}_{b:03d}", []
            for item, role in group:
                number += 1
                cid = f"n{number:03d}"
                text.append(block(cid, by_id[item]))
                calls.append({"pass": name, "batch": batch, "cid": cid, "item": item, "role": role})
            (out / "batches" / f"{batch}.txt").write_text("\n\n".join(text) + "\n", encoding="utf-8")
            index.append([batch, len(group)])
    (out / "batches" / "instructions.txt").write_text(INSTRUCTIONS + "\n", encoding="utf-8")
    write_jsonl(out / "items.jsonl", items)
    write_jsonl(out / "wordnet_key.jsonl", key)
    write_jsonl(out / "calls.jsonl", calls)
    (out / "batches.json").write_text(json.dumps(index) + "\n")
    population = Counter(stratum(tree, r["sense"]) for r in rows)
    report = {"names": str(names), "method": METHOD, "seed": seed, "pass_seeds": {p: seed + 1 + k
                                                                                  for k, p in enumerate(PASSES)},
              "repeat_share": repeat_share, "batch_size": batch_size, "tracks_named": len(rows),
              "population": dict(population), "items": dict(Counter(i["stratum"] for i in items)),
              "relations": dict(Counter(x["relation"] for x in key)), "batches": index,
              "calls": dict(Counter((c["pass"] + " " + c["role"]) for c in calls))}
    (out / "export.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report))


# ---------------------------------------------------------------------------------------------- collect
YES, NO = "yes", "no"


def answer(word: str) -> Optional[bool]:
    """``True`` for yes, ``False`` for no, ``None`` for anything else (also y/n, true/false, 1/0, any case)."""
    w = word.strip().strip(".,;:").lower()
    return True if w in (YES, "y", "true", "1") else False if w in (NO, "n", "false", "0") else None


def outputs(path: Path) -> Tuple[Dict[str, Tuple[bool, bool]], List[str]]:
    """A batch's answers, ``cid -> (correct, useful)``, and the lines that are not one call's two answers."""
    found, bad = {}, []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.replace("#", " ").split()
        if not parts:
            continue
        values = [answer(w) for w in parts[1:]]
        if len(values) == 2 and None not in values:
            found[parts[0].rstrip(":,.")] = (values[0], values[1])
        else:
            bad.append(line)
    return found, bad


def mark(value: Optional[bool]) -> str:
    return "" if value is None else "Yes" if value else "No"


def owner_filled(path: Path) -> bool:
    return path.exists() and any(any(r.get(c, "").strip() for c in OWNER) for r in read_sheet(path))


def collect(out: Path) -> None:
    sheet = out / "owner_review.csv"
    if owner_filled(sheet):
        raise SystemExit(f"{sheet} holds a human reviewer's answers: move it away before collecting again")
    items = read_jsonl(out / "items.jsonl")
    given, bad, missing = {}, {}, Counter()
    calls = read_jsonl(out / "calls.jsonl")
    for batch in sorted({c["batch"] for c in calls}):
        path = out / "outputs" / f"{batch}.txt"
        found, wrong = outputs(path) if path.exists() else ({}, [])
        given.update({(batch, cid): v for cid, v in found.items()})
        if wrong:
            bad[batch] = wrong
    records = []
    for c in calls:
        v = given.get((c["batch"], c["cid"]))
        if v is None:
            missing[c["batch"]] += 1
            continue
        records.append(dict(c, judge=JUDGE, correct=v[0], useful=v[1]))
    write_jsonl(out / "judgements.jsonl", records)
    main = {(r["pass"], r["item"]): r for r in records if r["role"] == MAIN}
    with sheet.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(SHEET)
        for i in items:
            row = [i["item"], i["scene"], i["track"], i["label"], i["word"]]
            got = [main.get((p, i["item"])) for p in PASSES]
            for g in got:
                row += [mark(g["correct"]), mark(g["useful"])] if g else ["", ""]
            both = all(got)
            row.append(mark(any(got[0][q] != got[1][q] for q in QUESTIONS)) if both else "")
            w.writerow(row + [""] * len(OWNER))
    report = {"judge": JUDGE, "calls": len(calls), "answered": len(records), "unanswered": dict(missing),
              "unreadable_lines": bad, "sheet": str(sheet)}
    (out / "collect.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


# ---------------------------------------------------------------------------------------------- score
def kappa(a: Sequence[bool], b: Sequence[bool]) -> Optional[float]:
    """Cohen's kappa of two binary ratings of the same items; ``None`` when chance agreement is certain."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.size == 0:
        return None
    observed = float(np.mean(a == b))
    chance = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return None if chance >= 1.0 else (observed - chance) / (1 - chance)


def share(x: Sequence[bool], homes: Sequence[str], rng: np.random.Generator) -> dict:
    """The share of ``x`` that is true, with its bootstrap interval over homes."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return {"n": 0, "share": None, "low": None, "high": None}
    mean, low, high = paired_bootstrap(x, np.zeros_like(x), DRAWS, rng, np.asarray(homes))
    return {"n": int(x.size), "share": round(mean, 4), "low": round(low, 4), "high": round(high, 4)}


def agreement(a: Sequence[bool], b: Sequence[bool], homes: Sequence[str], rng: np.random.Generator) -> dict:
    """Raw agreement (with its interval) and Cohen's kappa, with a percentile bootstrap interval over homes."""
    a, b, homes = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool), np.asarray(homes)
    out = share(a == b, homes, rng)
    k = kappa(a, b)
    out["kappa"] = None if k is None else round(k, 4)
    if k is not None:
        _, g = np.unique(homes, return_inverse=True)
        members = [np.flatnonzero(g == h) for h in range(g.max() + 1)]
        draws = []
        for _ in range(DRAWS):
            pick = np.concatenate([members[h] for h in rng.integers(0, len(members), len(members))])
            v = kappa(a[pick], b[pick])
            if v is not None:
                draws.append(v)
        out["kappa_low"], out["kappa_high"] = (round(float(q), 4) for q in np.quantile(draws, [0.025, 0.975]))
    return out


def against_wordnet(rated: Dict[str, Tuple[bool, bool]], items: Dict[str, dict], key: Dict[str, dict],
                    weights: Dict[str, float], rng: np.random.Generator) -> dict:
    """One rater's answers (``item -> (correct, useful)``) against the WordNet loss, and the useful shares."""
    ids = [i for i in items if i in rated]
    homes = [items[i]["scene"] for i in ids]
    correct = [rated[i][0] for i in ids]
    right = [key[i]["relation"] in ("same", "coarser") for i in ids]

    def where(test) -> List[int]:
        return [k for k, i in enumerate(ids) if test(i)]

    def pick(values: Sequence, idx: List[int]) -> list:
        return [values[k] for k in idx]

    report = {"items": len(ids), "correct": {"all": agreement(correct, right, homes, rng)}}
    not_finer = where(lambda i: key[i]["relation"] != "finer")
    report["correct"]["not_finer"] = agreement(pick(correct, not_finer), pick(right, not_finer),
                                               pick(homes, not_finer), rng)
    by_stratum = {}
    for s in (FINE, COARSE):
        idx = where(lambda i: items[i]["stratum"] == s)
        by_stratum[s] = agreement(pick(correct, idx), pick(right, idx), pick(homes, idx), rng)
    report["correct"]["by_stratum"] = by_stratum
    report["correct"]["weighted_agreement"] = (
        round(sum(weights[s] * by_stratum[s]["share"] for s in by_stratum if by_stratum[s]["n"]), 4)
        if all(by_stratum[s]["n"] for s in by_stratum) else None)
    report["correct"]["by_relation"] = {
        r: share(pick(correct, idx), pick(homes, idx), rng)
        for r in ("same", "coarser", "finer", "wrong") for idx in [where(lambda i: key[i]["relation"] == r)]}
    report["useful"] = {s: share([rated[ids[k]][1] for k in idx], pick(homes, idx), rng)
                        for s in (FINE, COARSE) for idx in [where(lambda i: items[i]["stratum"] == s)]}
    report["useful"]["by_relation"] = {
        r: share([rated[ids[k]][1] for k in idx], pick(homes, idx), rng)
        for r in ("same", "coarser", "finer", "wrong") for idx in [where(lambda i: key[i]["relation"] == r)]}
    return report


def read_sheet(path: Path) -> List[dict]:
    """The reviewer's sheet as rows of its columns, whether Excel saved it with commas or semicolons."""
    text = path.read_text(encoding="utf-8-sig")
    dialect = csv.Sniffer().sniff(text.splitlines()[0], delimiters=",;\t")
    return list(csv.DictReader(text.splitlines(), dialect=dialect))


def owner_answers(path: Path, items: Dict[str, dict]) -> Dict[str, Tuple[bool, bool]]:
    """The items the reviewer answered both questions for, ``item -> (correct, useful)``."""
    out = {}
    for r in read_sheet(path):
        if r["item"] not in items:
            raise SystemExit(f"{path}: item {r['item']} is not one of the export's items")
        c, u = answer(r.get("owner_correct", "")), answer(r.get("owner_useful", ""))
        if c is not None and u is not None:
            out[r["item"]] = (c, u)
    return out


def score(out: Path, owner: Optional[Path]) -> None:
    rng = np.random.default_rng(0)
    items = {i["item"]: i for i in read_jsonl(out / "items.jsonl")}
    key = {k["item"]: k for k in read_jsonl(out / "wordnet_key.jsonl")}
    population = json.loads((out / "export.json").read_text())["population"]
    weights = {s: population.get(s, 0) / sum(population.values()) for s in (FINE, COARSE)}
    records = read_jsonl(out / "judgements.jsonl")
    rated = {p: {r["item"]: (r["correct"], r["useful"]) for r in records if r["pass"] == p and r["role"] == MAIN}
             for p in PASSES}
    report = {"judge": JUDGE, "strata_weights": weights, "passes": {}}
    for p in PASSES:
        report["passes"][p] = against_wordnet(rated[p], items, key, weights, rng)
        again = {r["item"]: (r["correct"], r["useful"]) for r in records if r["pass"] == p and r["role"] == REPEAT}
        twice = [i for i in again if i in rated[p]]
        report["passes"][p]["self_agreement"] = {
            q: {"pairs": len(twice), "same": round(float(np.mean([rated[p][i][k] == again[i][k] for i in twice])), 4)
                if twice else None} for k, q in enumerate(QUESTIONS)}
    both = [i for i in items if all(i in rated[p] for p in PASSES)]
    homes = [items[i]["scene"] for i in both]
    report["between_passes"] = {q: agreement([rated[PASSES[0]][i][k] for i in both],
                                             [rated[PASSES[1]][i][k] for i in both], homes, rng)
                                for k, q in enumerate(QUESTIONS)}
    if owner is not None:
        mine = owner_answers(owner, items)
        report["owner"] = {"sheet": str(owner), **against_wordnet(mine, items, key, weights, rng)}
        for p in PASSES:
            common = [i for i in mine if i in rated[p]]
            report["owner"][f"against_{p}"] = {
                q: agreement([mine[i][k] for i in common], [rated[p][i][k] for i in common],
                             [items[i]["scene"] for i in common], rng) for k, q in enumerate(QUESTIONS)}
    (out / "score.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


# ---------------------------------------------------------------------------------------------- files
def read_jsonl(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("--names", type=Path, required=True, help="run_oracle.py's names file of the calibrated run")
    e.add_argument("--scenes", type=Path, required=True, help="the ScanNet scene folders (aggregations)")
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--items", type=int, default=300)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--repeat-share", type=float, default=0.1)
    e.add_argument("--batch-size", type=int, default=100)
    for name in ("collect", "score"):
        c = sub.add_parser(name)
        c.add_argument("--out", type=Path, required=True, help="the folder export wrote")
        if name == "score":
            c.add_argument("--owner", type=Path, help="a human reviewer's filled owner_review.csv")
    a = ap.parse_args(argv)
    if a.command == "export":
        export(a.names, a.scenes, a.out, a.items, a.seed, a.repeat_share, a.batch_size)
    elif a.command == "collect":
        collect(a.out)
    else:
        score(a.out, a.owner)


if __name__ == "__main__":
    main()
