"""How far the box-based descriptor of each annotated object lies from its reference descriptor (Fig. 4).

    python tools/depth_relations/extent_agreement.py --sun-rgbd <sun> --nyu-v2 <nyu> \\
        --calibration-root <out>/calibration --num-frames 150 --output <out>/extent_agreement.json

The two corpora annotate an object's depth extent differently: SUN RGB-D with an amodal 3D box, which also
encloses the surfaces turned away from the camera, NYU Depth V2 with an instance mask of the visible surface.
The framework's descriptor is always of the second kind, since it reads the depth frame.  For every annotated
object of the first ``--num-frames`` frames, the reference descriptor (:class:`oracle.RelationOracle`) is compared
with the descriptor the platform's extractor computes inside the same annotated box, so detection error is
excluded by construction: the near-edge, median and far-edge gaps, the two half-widths, and the median gap by box
area (below 2 %, 2 to 10 %, above 10 % of the image).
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

from common import load_calibrated_thresholds, load_dataset, sample_intrinsics  # noqa: E402
from detection_effect import summary  # noqa: E402
from oracle import RelationOracle  # noqa: E402
from variants import FULL, config_for, extract  # noqa: E402


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sun-rgbd", required=True, help="SUN RGB-D root")
    p.add_argument("--nyu-v2", required=True, help="folder holding nyu_depth_v2_labeled.mat")
    p.add_argument("--num-frames", type=int, default=150)
    p.add_argument("--calibration-root", required=True, help="<root>/<dataset>/full/calibrated_thresholds.json")
    p.add_argument("--output", required=True)
    return p.parse_args(argv)


def measure(dataset: str, root: str, calibration_root: Path, num_frames: int) -> Dict[str, object]:
    thr = load_calibrated_thresholds(calibration_root / dataset / FULL / "calibrated_thresholds.json")
    cfg = config_for(FULL, thr)
    loader = load_dataset(dataset, root)
    oracle = RelationOracle(cfg)
    gaps: Dict[str, List[float]] = {"p10": [], "p50": [], "p90": [], "sigma_pred": [], "sigma_ref": []}
    # A box drawn round a table covers far more non-object surface than one round a keyboard, and the contact
    # relation always has a large supporting object as one end.
    by_area: Dict[str, List[float]] = {"small": [], "medium": [], "large": []}
    n_frames = min(num_frames, len(loader))
    for i in range(n_frames):
        sample = loader[i]
        local = replace(cfg, intrinsics=sample_intrinsics(sample) or cfg.intrinsics)
        for obj in oracle._collect_objects(sample):
            ref = obj.features
            box = tuple(float(v) for v in obj.bbox_2d)
            pred = extract(local, sample.depth, [box])[0]
            if pred.q == QualityFlag.UNKNOWN or ref.q == QualityFlag.UNKNOWN:
                continue
            for k in ("p10", "p50", "p90"):
                va, vb = getattr(pred, f"d_{k}", None), getattr(ref, f"d_{k}", None)
                if va is not None and vb is not None and np.isfinite(va) and np.isfinite(vb):
                    gaps[k].append(abs(float(va) - float(vb)))
            area = (box[2] - box[0]) * (box[3] - box[1]) / float(sample.depth.size)
            bucket = "small" if area < 0.02 else "medium" if area < 0.10 else "large"
            if (pred.d_p50 is not None and ref.d_p50 is not None and np.isfinite(pred.d_p50)
                    and np.isfinite(ref.d_p50)):
                by_area[bucket].append(abs(float(pred.d_p50) - float(ref.d_p50)))
            if pred.sigma is not None and np.isfinite(pred.sigma):
                gaps["sigma_pred"].append(float(pred.sigma))
            if ref.sigma is not None and np.isfinite(ref.sigma):
                gaps["sigma_ref"].append(float(ref.sigma))
    out: Dict[str, object] = {k: summary(v) for k, v in gaps.items()}
    out["median_gap_by_box_area"] = {k: summary(v) for k, v in by_area.items()}
    print(f"\n=== {dataset}  ({n_frames} frames, {out['p50'].get('n', 0)} annotated objects with usable depth "
          f"on both sides)")
    print(f"{'quantity':26s}{'median gap (m)':>16s}{'mean':>10s}{'p90':>10s}")
    for k, label in (("p10", "near edge disagreement"), ("p50", "median disagreement"),
                     ("p90", "far edge disagreement"), ("sigma_pred", "half-width, from depth"),
                     ("sigma_ref", "half-width, reference")):
        r = out[k]
        if r.get("n"):
            print(f"{label:26s}{r['median']:16.3f}{r['mean']:10.3f}{r['p90']:10.3f}")
    print("median gap by box area")
    for k in ("small", "medium", "large"):
        r = out["median_gap_by_box_area"][k]
        if r.get("n"):
            print(f"  {k:24s}{r['median']:16.3f}{r['mean']:10.3f}{r['p90']:10.3f}   n={r['n']}")
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    roots = {"sun_rgbd": args.sun_rgbd, "nyu_v2": args.nyu_v2}
    payload = {ds: measure(ds, root, Path(args.calibration_root), args.num_frames) for ds, root in roots.items()}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
