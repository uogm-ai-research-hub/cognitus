"""How far the median depth inside a detected box lies from the reference median of the object it matches.

    python tools/depth_relations/detection_effect.py --dataset nyu_v2 --dataset-root <nyu> --detector faster_rcnn \\
        --calibration-root <out>/calibration --num-frames 150 --output <out>/detection_effect_nyu_v2.json

The contact rule's co-depth condition compares two median depths with a tolerance of a few centimetres.  For
every detection matched to an annotated object (IoU 0.5) over the first ``--num-frames`` frames, this measures
the gap between the median depth in the detected box (the platform's extractor) and the reference value: the
error the rule sees at run time, comparable with the fitted ``epsilon_on`` (the discussion of Table
7).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cognitus_spatial.depth_features import QualityFlag  # noqa: E402

from common import DATASETS, IOU_MATCH, load_calibrated_thresholds, load_dataset, sample_intrinsics  # noqa: E402
from detector_adapter import make_detector_adapter  # noqa: E402
from matching import match_detected_to_gt  # noqa: E402
from oracle import RelationOracle  # noqa: E402
from variants import FULL, config_for, extract  # noqa: E402


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", default="nyu_v2", choices=DATASETS)
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--detector", default="faster_rcnn")
    p.add_argument("--num-frames", type=int, default=150)
    p.add_argument("--calibration-root", required=True, help="<root>/<dataset>/full/calibrated_thresholds.json")
    p.add_argument("--output", required=True)
    return p.parse_args(argv)


def summary(v: List[float]) -> Dict[str, float]:
    a = np.asarray(v, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "median": float(np.median(a)), "mean": float(a.mean()),
            "p90": float(np.percentile(a, 90))}


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    thr = load_calibrated_thresholds(Path(args.calibration_root) / args.dataset / FULL / "calibrated_thresholds.json")
    cfg = config_for(FULL, thr)
    loader = load_dataset(args.dataset, args.dataset_root)
    oracle = RelationOracle(cfg)
    detector = make_detector_adapter(args.detector)
    gaps: List[float] = []
    n_frames = min(args.num_frames, len(loader))
    for i in range(n_frames):
        sample = loader[i]
        local = replace(cfg, intrinsics=sample_intrinsics(sample) or cfg.intrinsics)
        summaries = oracle._collect_objects(sample)
        if not summaries:
            continue
        gt_boxes = [tuple(float(v) for v in s.bbox_2d) for s in summaries]
        det_boxes = [tuple(float(v) for v in o.bbox) for o in detector.run(sample, seed=None)
                     if getattr(o, "bbox", None) is not None]
        if not det_boxes:
            continue
        for d_idx, g_idx in match_detected_to_gt(det_boxes, gt_boxes, iou_threshold=IOU_MATCH).items():
            ref = summaries[g_idx].features
            if ref.q == QualityFlag.UNKNOWN or ref.d_p50 is None:
                continue
            pred = extract(local, sample.depth, [det_boxes[d_idx]])[0]
            if pred.q == QualityFlag.UNKNOWN or pred.d_p50 is None:
                continue
            if np.isfinite(pred.d_p50) and np.isfinite(ref.d_p50):
                gaps.append(abs(float(pred.d_p50) - float(ref.d_p50)))
    s = summary(gaps)
    eps_on = thr.get("epsilon_on")
    over = float(np.mean(np.asarray(gaps) > eps_on)) if gaps and eps_on else None
    print(f"=== {args.dataset} / {args.detector}   {n_frames} frames, {s.get('n', 0)} matched objects")
    if s.get("n"):
        print(f"median depth gap, detected box vs reference : {s['median']:.3f} m")
        print(f"mean                                        : {s['mean']:.3f} m")
        print(f"90th percentile                             : {s['p90']:.3f} m")
        print(f"fitted contact tolerance epsilon_on          : {eps_on} m")
        print(f"share of matched objects already past it     : {over:.1%}")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"dataset": args.dataset, "detector": args.detector, "n_frames": n_frames, "gap": s,
                               "epsilon_on": eps_on, "share_beyond_tolerance": over}, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
