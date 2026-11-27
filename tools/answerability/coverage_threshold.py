"""The coverage at which a scene counts as explored, calibrated with a bound on unsupported premise corrections
(sensor-relative absence: ``papers/04-measurement-grounded-abstention``).

    python tools/answerability/coverage_threshold.py <truth report.json>... [--alpha 0.1] [--delta 0.1]
        [--test <truth report.json>...] [--out f.json]

A premise correction says that no further object fits, so the rule (:func:`cognitus_cognition.answerability.decide`) makes it only in a scene
whose floor-plan coverage reaches ``explored_at``; below it the same question is declined as unexplored.  The
calibration unit is a scene, and the calibration scenes are taken as independent draws from the scenes the rule
is used on.  A scene's
loss at a threshold ``t`` is the share of its corrections that its annotation does not support when its coverage
reaches ``t``, and 0 otherwise (or when it corrects nothing): a decline asserts nothing about the scene.  The risk is
the expected loss of a scene.  Since the gate holds for a whole scene, every threshold's loss follows from the
scene's corrections made with no threshold (``truth.py``'s ``per_scene`` rows, over all of its template questions).

The grid runs from 1.00, where only fully covered scenes correct, down to 0.00 in steps of 0.01, fixed before any
data.  Learn-then-Test with fixed-sequence testing (:func:`calibrate.learn_then_test`, the procedure of
``papers/05-hierarchical-object-naming``) returns the lowest threshold of the grid whose risk is at most ``alpha``, with
probability at least ``1 - delta`` over the calibration scenes; when the highest one is not certified, the rule never
corrects a premise.

With ``--test``, the scenes of other ``truth.py`` reports (scenes that took no part in the calibration) are scored at
every grid point (:func:`curve`): their risk, the scenes that still correct, and the corrections kept and unsupported.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "track_naming"))
from calibrate import learn_then_test  # noqa: E402

GRID = np.round(np.arange(100, -1, -1) / 100, 2)


def losses(per_scene: Sequence[dict], grid: np.ndarray = GRID) -> np.ndarray:
    """Scenes x grid points: the unsupported share of a scene's corrections where its coverage reaches the point."""
    out = np.zeros((len(per_scene), len(grid)))
    for i, row in enumerate(per_scene):
        said = row.get("all", {})
        if row["coverage"] is None or not said.get("corrections"):
            continue
        out[i, grid <= row["coverage"]] = said["unsupported"] / said["corrections"]
    return out


def kept(per_scene: Sequence[dict], threshold: Optional[float]) -> dict:
    """The scenes whose coverage reaches ``threshold`` (none for ``None``) and their corrections, unsupported or
    not."""
    rows = [r for r in per_scene if threshold is not None and r["coverage"] is not None and r["coverage"] >= threshold]
    return {"scenes_correcting": len(rows),
            "corrections": sum(r.get("all", {}).get("corrections", 0) for r in rows),
            "unsupported": sum(r.get("all", {}).get("unsupported", 0) for r in rows)}


def calibrate(per_scene: Sequence[dict], alpha: float, delta: float, grid: np.ndarray = GRID) -> dict:
    """The certified threshold (``None``: never correct) with the empirical risk, p-value and corrections kept."""
    c = learn_then_test(losses(per_scene, grid), alpha, delta)
    threshold: Optional[float] = float(grid[c.index]) if c.index >= 0 else None
    return {"alpha": alpha, "delta": delta, "scenes": c.units, "explored_at": threshold,
            "risk": float(c.risks[c.index]) if c.index >= 0 else None,
            "p_value": float(c.pvalues[c.index]) if c.index >= 0 else None, **kept(per_scene, threshold)}


def certified(report: Path) -> float:
    """The threshold a calibration report (``--out``) certifies; an error when it certifies none."""
    threshold = json.loads(report.read_text())["explored_at"]
    if threshold is None:
        raise ValueError(f"{report} certifies no threshold")
    return float(threshold)


def curve(per_scene: Sequence[dict], grid: np.ndarray = GRID) -> List[dict]:
    """At every grid point: the risk (the mean scene loss of :func:`losses`) and what :func:`kept` keeps."""
    risk = losses(per_scene, grid).mean(axis=0) if per_scene else np.full(len(grid), np.nan)
    return [{"explored_at": float(t), "risk": float(r), **kept(per_scene, float(t))} for t, r in zip(grid, risk)]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("reports", nargs="+", type=Path, help="truth.py reports of the calibration scenes")
    ap.add_argument("--alpha", type=float, default=0.1, help="the bound on a scene's unsupported share")
    ap.add_argument("--delta", type=float, default=0.1, help="the chance the bound may fail over calibration sets")
    ap.add_argument("--test", nargs="+", type=Path, default=[], help="truth.py reports of the test scenes")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    per_scene = [row for path in args.reports for row in json.loads(path.read_text())["per_scene"]]
    result = calibrate(per_scene, args.alpha, args.delta)
    if args.test:
        test = [row for path in args.test for row in json.loads(path.read_text())["per_scene"]]
        rows = curve(test)
        result["test"] = {"scenes": len(test), "curve": rows,
                          "at_explored_at": next((r for r in rows if r["explored_at"] == result["explored_at"]), None)}
    print(json.dumps({k: v for k, v in result.items() if k != "test"}, indent=1))
    if args.test:
        print("test:", json.dumps({k: v for k, v in result["test"].items() if k != "curve"}, indent=1))
    if args.out:
        args.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
