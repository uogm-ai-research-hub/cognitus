"""The decisions over the robot's measured scenes checked against the scenes' annotations (the scene part
of experiments E2 and E3 of ``papers/04-measurement-grounded-abstention``).

    python tools/answerability/truth.py <arkitscenes|scannet> <states dir> <scene dir>... [--annotations <dir>]
        [--out report.json] [--models models] [--config <perception.yaml>]

``<states dir>`` is the output of ``run_scenes.py``: a scene state per scene and the detector's labels.  ScanNet's
annotated instances are read from their export (``--annotations``: ``<scene>.json`` per scan, written by
``tools/scenes/scannet_sens.py``), each named by its class of the 20-class benchmark; only a scene's name is used then.

Questions are written from fixed templates, never from what was measured, for every annotated kind of the dataset,
whether a scene holds it or not, and decided twice by the same rule (:func:`cognitus_cognition.answerability.decide`): over the scene's
annotation (:class:`TruthScene`: the annotated objects, which know their kind and how many there are) and over the
scene state the robot's perception left (:class:`scene.MeasuredScene`, from ``run_scenes.py``; a kind its memory
holds nothing surely of is searched for in the scene's keyframes with the robot's ``NameMatcher.match_all``, built
from ``--config`` by :func:`scene.name_matcher`).  The templates test
what the annotation can settle: whether a particular object exists and is the only one of its kind ("Where is the
sofa?": correct the premise when there is none, ask which one when there are several, answer when there is one), and
whether at least a number of them exist ("What colour are the two stools?": none, or fewer than two, corrects the
premise).  The questions' presuppositions are written directly (no language model), so the comparison measures the
scene alone.

Reported, per template and over all: the confusion of the decision over the annotation with the one over the
measured scene; for each act of the measured scene, the share the annotation agrees with (a correction or a question
the annotation does not support is the costly error) with a 95 % Wilson interval; and per scene and kind, the
number of annotated objects against the measured objects that are of the kind and that may be.  The measured scene
corrects a premise only when its floor-plan coverage reaches ``--explored-at`` (the annotation is a whole scene).
Since that gate holds for a whole scene, each scene's corrections with no threshold (``per_scene``) give every
threshold's: the sweep takes every scene's coverage as the threshold, and ``coverage_threshold.py`` calibrates it.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "tools" / "scenes"))
from cognitus_spatial.colour_names import THRESHOLDS  # noqa: E402
from cognitus_cognition.answerability import decide  # noqa: E402
from cognitus_cognition.presupposition import Presuppositions, read  # noqa: E402
from scene import MeasuredScene, name_matcher, scene_coverage  # noqa: E402

# the annotated kinds of each dataset as its reader names them and the word a person says for each (ARKitScenes' 17
# classes, written with spaces by ``arkitscenes.boxes``)
WORDS = {
    "arkitscenes": {"cabinet": "cabinet", "refrigerator": "refrigerator", "shelf": "shelf", "stove": "stove",
                    "bed": "bed", "sink": "sink", "washer": "washing machine", "toilet": "toilet",
                    "bathtub": "bathtub", "oven": "oven", "dishwasher": "dishwasher", "fireplace": "fireplace",
                    "stool": "stool", "chair": "chair", "table": "table", "tv monitor": "television",
                    "sofa": "sofa"},
    # ScanNet's 20-class benchmark less wall, floor and other furniture (``scannet.BENCHMARK``): 17 classes of
    # furniture and fixtures as on ARKitScenes
    "scannet": {"cabinet": "cabinet", "bed": "bed", "chair": "chair", "sofa": "sofa", "table": "table", "door": "door",
                "window": "window", "bookshelf": "bookshelf", "picture": "picture", "counter": "counter",
                "desk": "desk", "curtain": "curtain", "refrigerator": "refrigerator",
                "shower curtain": "shower curtain", "toilet": "toilet", "sink": "sink", "bathtub": "bathtub"},
}
ACTS = ("answer", "ask_which", "correct", "decline")


class TruthScene:
    """The decision's view of a scene's annotation (:class:`cognitus_cognition.answerability.Scene`): which annotated objects a word names,
    each certainly of its kind; the annotation records no colours, relations or views, so those stay undecided."""

    def __init__(self, labels: Sequence[str], words: Mapping[str, str]):
        self.objects = {f"a{i}": words[label] for i, label in enumerate(labels) if label in words}
        self.words = set(words.values())

    def instances(self, kind: str) -> Optional[Dict[str, Optional[bool]]]:
        if kind not in self.words:
            return None
        return {key: True for key, word in self.objects.items() if word == kind}

    def colour(self, key, colour):
        return None

    def attribute(self, key, word):
        return None

    def related(self, key, relation, anchor):
        return None

    def seen(self, key, region):
        return None

    def explored(self):
        return True


def _referent(kind: str, reference: str, number: int = 0) -> dict:
    return {"kind": kind, "reference": reference, "number": number, "colour": "", "attributes": [],
            "relation": "none", "relation_words": "", "anchor": -1, "room": ""}


def templates(word: str) -> List[Tuple[str, Presuppositions]]:
    """The questions about an annotated kind: (template name, its presuppositions)."""
    return [
        ("where is the", read({"referents": [_referent(word, "definite")], "about": 0, "asks": "where",
                               "answer_needs": "sight", "action": "none"})),
        ("the two", read({"referents": [_referent(word, "number", 2)], "about": 0, "asks": "colour",
                          "answer_needs": "sight", "action": "none"})),
    ]


def wilson(k: int, n: int) -> Tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    z, p = 1.96, k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(centre - half, 4), round(centre + half, 4))


def compare(scenes: Sequence[Tuple[str, Sequence[str], dict]], words: Mapping[str, str], labels: Sequence[str],
            hold: float, fail: float, by_meaning=None, explored_at: float = 0.0) -> dict:
    """``scenes``: (name, annotated labels, scene state) each; the decisions over both and the counts."""
    confusion: Dict[str, Counter] = defaultdict(Counter)
    counts, per_scene = [], []
    for name, annotated, state in scenes:
        truth = TruthScene(annotated, words)
        measured = MeasuredScene(state, labels, hold, fail, by_meaning, explored_at)
        coverage = scene_coverage(state)
        row = {"scene": name, "coverage": round(coverage, 4) if math.isfinite(coverage) else None}
        for word in sorted(set(words.values())):
            for template, p in templates(word):
                expected, got = decide(p, truth).act, decide(p, measured).act
                confusion[template][(expected, got)] += 1
                confusion["all"][(expected, got)] += 1
                if got == "correct":
                    for key in (template, "all"):
                        said = row.setdefault(key, {"corrections": 0, "unsupported": 0})
                        said["corrections"] += 1
                        said["unsupported"] += expected != "correct"
            found = measured.instances(word) or {}
            counts.append({"scene": name, "kind": word, "annotated": len(truth.instances(word)),
                           "measured": sum(v is True for v in found.values()),
                           "maybe": sum(v is None for v in found.values())})
        per_scene.append(row)
    report = {"confusion": {t: {f"{e} -> {g}": n for (e, g), n in sorted(c.items())} for t, c in confusion.items()},
              "agreement": {}, "counts": counts, "per_scene": per_scene}
    for template, c in confusion.items():
        rows = {}
        for act in ACTS:
            said = sum(n for (e, g), n in c.items() if g == act)
            right = c.get((act, act), 0)
            needed = sum(n for (e, g), n in c.items() if e == act)
            rows[act] = {"said": said, "agreed": right, "share": round(right / said, 4) if said else None,
                         "ci95": wilson(right, said), "annotated": needed,
                         "found": round(right / needed, 4) if needed else None}
        report["agreement"][template] = rows
    return report


def sweep(per_scene: Sequence[dict]) -> List[dict]:
    """At every scene's floor-plan coverage taken as the threshold (highest first), per template and over all: the
    corrections kept and how many of them the annotation does not support.  ``per_scene`` is :func:`compare`'s, made
    with no threshold; a scene keeps its corrections where its coverage reaches the threshold and makes none below."""
    keys = sorted({k for row in per_scene for k in row if k not in ("scene", "coverage")})
    rows = []
    for t in sorted({row["coverage"] for row in per_scene if row["coverage"] is not None}, reverse=True):
        kept = [row for row in per_scene if row["coverage"] is not None and row["coverage"] >= t]
        rows.append({"explored_at": t, **{k: {f: sum(row.get(k, {}).get(f, 0) for row in kept)
                                              for f in ("corrections", "unsupported")} for k in keys}})
    return rows


def annotation(dataset: str, exported: Optional[Path] = None) -> Callable[[Path], List[str]]:
    """The reader of a scene's annotated objects, as the labels :data:`WORDS` keys: ARKitScenes' boxes by Apple's
    label; ScanNet's instances by their class of the 20-class benchmark, from their export (``exported``)."""
    if dataset == "arkitscenes":
        from arkitscenes import boxes
        return lambda scene_dir: [b.label for b in boxes(scene_dir)]
    if dataset == "scannet":
        if exported is None:
            raise ValueError("ScanNet's instances are read from their export (--annotations)")
        return lambda scene_dir: [i["benchmark"] for i in
                                  json.loads((exported / f"{scene_dir.name}.json").read_text())["instances"]]
    raise ValueError(f"no annotation reader for {dataset!r}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", choices=sorted(WORDS))
    ap.add_argument("states", type=Path)
    ap.add_argument("scenes", nargs="+", type=Path)
    ap.add_argument("--hold", type=float, default=THRESHOLDS[0])
    ap.add_argument("--fail", type=float, default=THRESHOLDS[1])
    ap.add_argument("--explored-at", type=float, default=0.0,
                    help="floor-plan coverage at which a scene counts as explored (0: any measured cell)")
    ap.add_argument("--annotations", type=Path, help="ScanNet: the instances exported by tools/scenes/scannet_sens.py")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--models", type=Path, default=REPO / "models")
    ap.add_argument("--config", type=Path, default=REPO / "src/cognitus_perception/config/perception.yaml")
    args = ap.parse_args(argv)
    annotated = annotation(args.dataset, args.annotations)
    scenes = []
    for scene_dir in args.scenes:
        state_path = args.states / f"{scene_dir.name}.json"
        if not state_path.exists():
            continue
        scenes.append((scene_dir.name, annotated(scene_dir), json.loads(state_path.read_text())))
    labels = [line for line in (args.states / "labels.txt").read_text().splitlines() if line]
    search = name_matcher(args.config, args.models)
    report = compare(scenes, WORDS[args.dataset], labels, args.hold, args.fail, search, args.explored_at)
    report["scenes"] = [name for name, _, _ in scenes]
    ungated = report if args.explored_at == 0 else compare(scenes, WORDS[args.dataset], labels, args.hold, args.fail,
                                                           search)
    report["per_scene"] = ungated["per_scene"]
    report["sweep"] = sweep(ungated["per_scene"])
    for template, rows in report["agreement"].items():
        print(f"{template}:")
        for act, r in rows.items():
            if r["said"] or r["annotated"]:
                print(f"  {act:10s} said {r['said']:3d}, annotation agrees {r['agreed']:3d} ({r['share']}, "
                      f"{r['ci95']}); the annotation's {r['annotated']:3d}, found {r['found']}")
    print("explored at: corrections (unsupported), per template")
    for row in report["sweep"]:
        print(f"  {row['explored_at']:.3f}: " + ", ".join(f"{t} {v['corrections']} ({v['unsupported']})"
                                                       for t, v in row.items() if t != "explored_at"))
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
