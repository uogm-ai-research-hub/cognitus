"""The numbers ``papers/05-hierarchical-object-naming`` prints beyond what ``run_oracle.py`` stores (E1 and E2, under
the paper's bound WSR and its ablation HB), recomputed from each run's names file.

    python tools/track_naming/paper_numbers.py <runs_dir>/final_e{1,2}_{wsr,hb}.json --out <output_dir>/paper_numbers.json

Each run is ``run_oracle.py``'s JSON with its ``<run>.names.jsonl`` beside it: per test track and method, the name
said at each decision frame at the calibrated point.  Every name is judged by the run's own loss
(:class:`loss.Judge`, with the run's ``finer_right`` setting), and the track's risk, home risk, first-name risk,
tracks named and finer names recomputed from the names file must equal those the run's JSON stores
(``methods.<m>.test``), or nothing is written.  Per method, at its calibrated point on the test homes:

* ``home_risk``, the mean over the test homes of each home's share of tracks named wrongly (the quantity the bound
  controls, :func:`metrics.scene_means`), with its 95 % percentile bootstrap interval over the homes (the homes
  resampled, each with its share; :func:`metrics.paired_bootstrap`, the run's ``settings.draws``, and one generator
  seeded with its ``settings.seed`` drawn through the methods in the run's order, as ``run_oracle.py`` draws its
  paired intervals),
  and ``homes_above_alpha``, the test homes whose own share exceeds alpha (the bound is on the expected share of a
  home, not on every home);
* ``named`` and ``named_wrongly``, counts of tracks named at least once and named wrongly at some frame, of
  ``tracks``; ``wrong_among_named`` and ``silent`` (never named) as shares;
* ``first_names``: the first name of each named track (the one a committed rule keeps), ``fine`` when it is a
  detector label's sense and ``coarse`` when it is a category reached by pooling only (:func:`name_judge.stratum`),
  and the most frequent;
* ``bits_per_decision_frame``: the information said per decision frame, the test coverage times log2 N
  (:mod:`cognitus_spatial.track_naming`).

Per run: the median number of decision frames per track (every method names the same tracks), and
``lowest_risk``: along the risk-coverage curves of the test tracks (``methods.<m>.curve``) up to the run's
``area_up_to_coverage``, which method has the lowest risk, as segments of coverage on a grid of ``STEP``, each
curve joined linearly from the silent rule's (0, 0) as :func:`metrics.area` joins it.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decision import SILENT  # noqa: E402
from loss import FINER, Judge  # noqa: E402
from metrics import paired_bootstrap, scene_means  # noqa: E402
from name_judge import FINE, stratum  # noqa: E402
from cognitus_spatial.track_naming import Tree  # noqa: E402

TOP = 10                     # most frequent first names kept per method
STEP = 1e-4                  # coverage grid of ``lowest_risk``
CHECKED = ("risk", "home_risk", "first_name_risk", "tracks_named")
TOLERANCE = 1e-9


def judged(rows: Sequence[dict], judge: Judge) -> Dict[str, np.ndarray]:
    """Per track of one method: its home, whether it was named, named wrongly at some frame, first named wrongly,
    given a finer name; and its first name ('' when never named)."""
    tree = judge.tree
    out: Dict[str, list] = {k: [] for k in ("home", "named", "wrong", "first_wrong", "finer", "first")}
    for r in rows:
        said = np.array([tree.index[n] if n else SILENT for n in r["names"]], dtype=int)
        codes = judge.codes(said, r["truth"])
        wrong = judge.wrong(codes)
        spoken = np.flatnonzero(said != SILENT)
        out["home"].append(r["track"].rsplit("/", 1)[0])
        out["named"].append(spoken.size > 0)
        out["wrong"].append(bool(wrong.any()))
        out["first_wrong"].append(bool(spoken.size and wrong[spoken[0]]))
        out["finer"].append(bool((codes == FINER).any()))
        out["first"].append(r["names"][spoken[0]] if spoken.size else "")
    return {k: np.array(v) for k, v in out.items()}


def method_numbers(t: Dict[str, np.ndarray], stored: dict, tree: Tree, alpha: float, draws: int,
                   rng: np.random.Generator) -> dict:
    """One method's numbers (module description) from its judged tracks ``t``, checked against ``stored``, the
    run's ``methods.<m>.test``."""
    wrong = t["wrong"].astype(float)
    shares = scene_means(wrong, t["home"])
    home_risk, low, high = paired_bootstrap(shares, np.zeros_like(shares), draws, rng)
    recomputed = {"risk": float(wrong.mean()), "home_risk": float(shares.mean()),
                  "first_name_risk": float(t["first_wrong"].mean()), "tracks_named": float(t["named"].mean())}
    for key in CHECKED:
        if abs(recomputed[key] - float(stored[key])) > TOLERANCE:
            raise ValueError(f"{key}: {recomputed[key]} from the names file, {stored[key]} in the run")
    if int(t["finer"].sum()) != int(stored["finer"]):
        raise ValueError(f"finer: {int(t['finer'].sum())} from the names file, {stored['finer']} in the run")
    named, named_wrongly, tracks = int(t["named"].sum()), int(t["wrong"].sum()), int(t["named"].size)
    firsts = Counter(f for f in t["first"].tolist() if f)
    fine = sum(n for f, n in firsts.items() if stratum(tree, f) == FINE)
    return {"tracks": tracks, "named": named, "named_wrongly": named_wrongly,
            "wrong_among_named": named_wrongly / named if named else None, "silent": 1 - named / tracks,
            "home_risk": home_risk, "home_risk_low": low, "home_risk_high": high,
            "homes": int(shares.size), "homes_above_alpha": int((shares > alpha).sum()),
            "first_names": {"fine": fine, "coarse": named - fine, "most_frequent": firsts.most_common(TOP)},
            "bits_per_decision_frame": float(stored["coverage"]) * math.log2(len(tree.chains))}


def joined_risk(coverage: Sequence[float], risk: Sequence[float], at: np.ndarray) -> np.ndarray:
    """The risk of a curve at the coverages ``at``, the curve joined linearly from (0, 0) (as :func:`metrics.area`)."""
    order = np.argsort(coverage, kind="stable")
    c = np.concatenate([[0.0], np.asarray(coverage, dtype=float)[order]])
    r = np.concatenate([[0.0], np.asarray(risk, dtype=float)[order]])
    return np.interp(at, c, r)


def lowest_risk(curves: Dict[str, dict], upto: float, step: float = STEP) -> List[dict]:
    """Segments ``{method, from, to}`` of coverage in (0, ``upto``] over which a method's curve has the lowest risk
    (ties go to the method listed first)."""
    at = np.arange(1, int(math.floor(upto / step + 1e-9)) + 1) * step
    names = list(curves)
    risks = np.stack([joined_risk(curves[n]["coverage"], curves[n]["risk"], at) for n in names])
    best = risks.argmin(axis=0)
    segments: List[dict] = []
    for x, b in zip(at.tolist(), best.tolist()):
        if segments and segments[-1]["method"] == names[b]:
            segments[-1]["to"] = round(x, 4)
        else:
            segments.append({"method": names[b], "from": round(x, 4), "to": round(x, 4)})
    return segments


def run_numbers(path: Path, tree: Tree) -> dict:
    """Every number of one run (module description)."""
    run = json.loads(path.read_text())
    settings = run["settings"]
    by_method: Dict[str, List[dict]] = {}
    for line in path.with_suffix(".names.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            by_method.setdefault(r["method"], []).append(r)
    if set(by_method) != set(run["methods"]):
        raise ValueError(f"{path.name}: the names file's methods differ from the run's")
    keys = {m: [r["track"] for r in rows] for m, rows in by_method.items()}
    first = next(iter(keys.values()))
    if any(k != first for k in keys.values()):
        raise ValueError(f"{path.name}: the methods name different tracks")
    judge = Judge(tree, finer_wrong=not settings["finer_right"])
    alpha = float(settings["alpha"])
    rng = np.random.default_rng(int(settings["seed"]))
    methods = {}
    for name, entry in run["methods"].items():
        try:
            methods[name] = method_numbers(judged(by_method[name], judge), entry["test"], tree, alpha,
                                           int(settings["draws"]), rng)
        except ValueError as e:
            raise ValueError(f"{path.name}, {name}: {e}") from None
    upto = float(run["area_up_to_coverage"])
    frames = [len(r["frames"]) for r in next(iter(by_method.values()))]
    return {"experiment": "E1" if settings["tracks"] == "oracle" else "E2", "bound": settings["bound"],
            "alpha": alpha, "delta": settings["delta"], "draws": settings["draws"], "seed": settings["seed"],
            "test_homes": run["test_scenes"], "tracks": len(first),
            "median_decision_frames": statistics.median(frames),
            "area_up_to_coverage": upto,
            "lowest_risk": lowest_risk({m: e["curve"] for m, e in run["methods"].items()}, upto),
            "methods": methods}


def main(argv: Optional[Sequence[str]] = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", type=Path, nargs="+", help="run_oracle.py's JSON files, their names files beside them")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    tree = Tree.from_vocabulary()
    report = {"log2_senses": math.log2(len(tree.chains)),
              "runs": {p.stem: dict(run_numbers(p, tree), file=p.name) for p in a.runs}}
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    return report


if __name__ == "__main__":
    main()
