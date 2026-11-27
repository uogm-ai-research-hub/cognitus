"""Per relation and cell, the full framework against the depth-off configuration, from the stored count matrices.

    python tools/depth_relations/factsheet.py --results-root <out>/eval [--json-out factsheet.json]

Everything is derived from the per-frame (TP, FP, FN) counts each ``results.json`` stores per test block, so any
number of Tables 5, 6 and 7 and Fig. 2 can be rebuilt from the same
files: per relation the mean and standard deviation of F1 over the blocks, the mean number of reference
instances per block, and the difference to depth off on the seven relations both configurations can express.
The five depth-free relations must agree exactly (``check_parity.py``); a relation with fewer than
``--min-support`` reference instances per block is flagged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

DATASETS = ("sun_rgbd", "nyu_v2")
DETECTORS = ("ssd300", "yolov8s", "faster_rcnn")
# The seven relations the depth-off configuration can emit; the other six have no image-plane form.
SHARED = ("left_of", "right_of", "above", "below", "near_refined", "overlap_refined", "on_refined")
DEPTH_FREE = ("left_of", "right_of", "above", "below", "overlap_refined")
DEPTH_ONLY = ("in_front_of", "behind", "occludes", "occluded_by", "near_three_d", "coplanar")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results-root", required=True, help="<root>/<dataset>/<detector>/<variant>/results.json")
    p.add_argument("--variant", default="full", choices=("full", "median"))
    p.add_argument("--min-support", type=int, default=20)
    p.add_argument("--json-out", default=None)
    return p.parse_args(argv)


def _f1(tp: float, fp: float, fn: float) -> Optional[float]:
    """F1 from counts, or None when the relation has no reference instance."""
    if tp + fn == 0:
        return None
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn)
    return 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0


def _totals(counts: List[Dict[str, List[int]]]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for frame in counts:
        for lab, c in frame.items():
            out.setdefault(lab, np.zeros(3, dtype=np.int64))
            out[lab] += np.asarray(c, dtype=np.int64)
    return out


def load_cell(root: Path, ds: str, det: str, variant: str) -> Optional[dict]:
    """Per-block per-relation counts and F1 of one configuration."""
    path = root / ds / det / variant / "results.json"
    if not path.is_file():
        return None
    d = json.loads(path.read_text())
    per_rep = []
    for rep in d.get("replicates", []):
        t = _totals(rep["per_sample_counts"])
        per_rep.append({lab: {"f1": _f1(*t[lab]), "support": int(t[lab][0] + t[lab][2]), "tp": int(t[lab][0]),
                              "fp": int(t[lab][1]), "fn": int(t[lab][2])} for lab in t})
    return {"thresholds": d.get("calibrated_thresholds", {}), "oracle_variant": d.get("oracle_variant"),
            "n_replicates": len(per_rep), "per_replicate": per_rep}


def _agg(values: List[Optional[float]]) -> Dict[str, Optional[float]]:
    vals = [v for v in values if v is not None]
    if not vals:
        return {"mean": None, "std": None, "n": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if arr.size >= 2 else 0.0, "n": int(arr.size)}


def _column(cell: dict, lab: str, key: str) -> list:
    return [rep[lab][key] for rep in cell["per_replicate"] if lab in rep]


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    root = Path(args.results_root)
    report: Dict[str, Any] = {"cells": {}, "warnings": []}
    for ds in DATASETS:
        for det in DETECTORS:
            depth = load_cell(root, ds, det, args.variant)
            off = load_cell(root, ds, det, "depth_off")
            if depth is None or off is None:
                report["warnings"].append(f"missing cell {ds}/{det}")
                continue
            print(f"\n--- {ds} / {det}   ({args.variant}: {depth['n_replicates']} blocks, "
                  f"depth off: {off['n_replicates']} blocks)")
            print(f"{'relation':17s}{'off F1':>9}{'F1':>16}{'delta':>9}{'support':>10}   note")
            row: Dict[str, Any] = {}
            for lab in SHARED:
                da, ba = _agg(_column(depth, lab, "f1")), _agg(_column(off, lab, "f1"))
                sup = _column(depth, lab, "support")
                s_mean = float(np.mean(sup)) if sup else 0.0
                note = ""
                if lab in DEPTH_FREE:
                    note = "no depth term"
                    if da["mean"] is not None and ba["mean"] is not None and abs(da["mean"] - ba["mean"]) > 1e-6:
                        note = "PARITY BROKEN"
                        report["warnings"].append(f"{ds}/{det}/{lab}: depth-free relation differs "
                                                  f"({ba['mean']:.4f} vs {da['mean']:.4f})")
                elif s_mean < args.min_support:
                    note = f"support < {args.min_support}"
                delta = da["mean"] - ba["mean"] if da["mean"] is not None and ba["mean"] is not None else None
                b_txt = "--" if ba["mean"] is None else f"{ba['mean']:.3f}"
                d_txt = "--" if da["mean"] is None else f"{da['mean']:.3f}+/-{da['std']:.3f}"
                x_txt = "--" if delta is None else f"{delta:+.3f}"
                print(f"{lab:17s}{b_txt:>9}{d_txt:>16}{x_txt:>9}{s_mean:>10.1f}   {note}")
                row[lab] = {"baseline": ba, "depth": da, "support_mean": s_mean, "delta": delta}
            for lab in DEPTH_ONLY:
                da = _agg(_column(depth, lab, "f1"))
                sup = _column(depth, lab, "support")
                s_mean = float(np.mean(sup)) if sup else 0.0
                note = "" if s_mean >= args.min_support else f"support < {args.min_support}"
                shown = "--" if da["mean"] is None else f"{da['mean']:.3f}+/-{da['std']:.3f}"
                print(f"{lab:17s}{'':>9}{shown:>16}{'':>9}{s_mean:>10.1f}   {note}")
                row[lab] = {"depth": da, "support_mean": s_mean}
            report["cells"][f"{ds}/{det}"] = row
    if report["warnings"]:
        print("\nWARNINGS")
        for w in report["warnings"]:
            print(f"  {w}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2))
        print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
