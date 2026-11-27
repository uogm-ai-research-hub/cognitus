"""Check that the depth-free relations score identically with the depth stage on and off.

    python tools/depth_relations/check_parity.py --results-root <out>/eval [--variant full]

Five relations read no depth at all: the four directional ones (box centroids) and overlap (image-plane IoU).
With the frames, detector, matching, reference and scorer shared, their summed (TP, FP, FN) over the first test
block must be equal in ``--variant`` and in ``depth_off`` for every cell (the paper states it for Group A).
Exit status 1 when a count differs, 2 when nothing could be checked.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

DATASETS = ("sun_rgbd", "nyu_v2")
DETECTORS = ("ssd300", "yolov8s", "faster_rcnn")
DEPTH_FREE = ("left_of", "right_of", "above", "below", "overlap_refined")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results-root", required=True, help="<root>/<dataset>/<detector>/<variant>/results.json")
    p.add_argument("--variant", default="full", choices=("full", "median"))
    return p.parse_args(argv)


def _totals(payload: dict) -> Optional[Dict[str, tuple]]:
    """Summed (tp, fp, fn) per label over the first block."""
    counts = payload.get("per_sample_counts") or []
    if not counts:
        return None
    out: Dict[str, List[int]] = {}
    for frame in counts:
        for lab, (tp, fp, fn) in frame.items():
            acc = out.setdefault(lab, [0, 0, 0])
            acc[0] += tp
            acc[1] += fp
            acc[2] += fn
    return {lab: tuple(v) for lab, v in out.items()}


def _load(path: Path) -> Optional[dict]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    root = Path(args.results_root)
    failures: List[str] = []
    missing: List[str] = []
    checked = 0
    for ds in DATASETS:
        for det in DETECTORS:
            depth = _load(root / ds / det / args.variant / "results.json")
            off = _load(root / ds / det / "depth_off" / "results.json")
            if depth is None or off is None:
                missing.append(f"{ds}/{det}")
                continue
            a, b = _totals(depth), _totals(off)
            if a is None or b is None:
                missing.append(f"{ds}/{det} (no per_sample_counts)")
                continue
            for lab in DEPTH_FREE:
                if lab not in a or lab not in b:
                    missing.append(f"{ds}/{det}/{lab}")
                    continue
                checked += 1
                if a[lab] != b[lab]:
                    failures.append(f"{ds}/{det}/{lab}: depth on tp/fp/fn={a[lab]} vs depth off {b[lab]}")
    print(f"parity checks run: {checked}")
    if missing:
        print(f"cells not checked ({len(missing)}): {', '.join(missing[:8])}" + (" ..." if len(missing) > 8 else ""))
    if failures:
        print("\nPARITY FAILED: a relation without a depth term changed with the depth stage:")
        for line in failures:
            print(f"  {line}")
        return 1
    if checked == 0:
        print("nothing to check: are both configurations present?")
        return 2
    print("PARITY OK: every depth-free relation is identical with the depth stage on and off.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
