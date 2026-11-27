"""The worked example of the method section: the descriptor of every annotated object of one NYU Depth V2 frame.

    python tools/depth_relations/worked_example.py --dataset-root <nyu> --frame 395 --output frame395.json

The frame is read in the trusted depth range, as in every experiment, and its intrinsics (the ones the loader
reports) are handed to the platform's extractor at the default thresholds of Table 2. Each annotated
object's box is summarised as the full framework summarises a detection: valid pixels, coverage, the depth band, the
dispersion, the 3D centroid and the reliability state.
The table is printed, and ``--output`` writes it as JSON (the paper folder's ``examples/`` holds the stored one).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cognitus_spatial.config import SpatialConfig  # noqa: E402
from cognitus_spatial.depth_features import DepthFeatureExtractor  # noqa: E402

from nyu_v2 import NYUDepthV2Loader  # noqa: E402
from variants import DEPTH_RANGE  # noqa: E402


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset-root", required=True, help="folder holding nyu_depth_v2_labeled.mat")
    p.add_argument("--frame", type=int, default=395)
    p.add_argument("--output", default=None)
    return p.parse_args(argv)


def _cell(x, w=7, d=3) -> str:
    return f"{x:{w}.{d}f}" if x is not None and np.isfinite(x) else f"{'---':>{w}s}"


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    sample = NYUDepthV2Loader(root_dir=args.dataset_root, depth_range=DEPTH_RANGE)[args.frame]
    K = np.asarray(sample.intrinsics, dtype=np.float64)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    print(f"frame {sample.image_id}")
    print(f"intrinsics: fx={fx:.2f} fy={fy:.2f} cx={cx:.2f} cy={cy:.2f}")
    print(f"depth shape {sample.depth.shape}\n")
    extractor = DepthFeatureExtractor(replace(SpatialConfig(), intrinsics=(float(fx), float(fy), float(cx), float(cy))))
    print(f"{'class':12s}{'box':26s}{'|omega|':>9s}{'rho':>7s}{'p10':>7s}{'p50':>7s}{'p90':>7s}{'sigma':>7s}"
          f"{'X':>8s}{'Y':>8s}{'Z':>8s}  q")
    rows = []
    for obj in sample.gt_objects:
        box = tuple(int(round(v)) for v in obj["bbox_2d"])
        feat = extractor.extract(sample.depth, box)
        px, py, pz = feat.p_3d
        name = str(obj.get("class_name", "?"))[:11]
        print(f"{name:12s}{str(box):26s}{feat.n_valid:9d}{feat.rho:7.3f}{_cell(feat.d_p10)}{_cell(feat.d_p50)}"
              f"{_cell(feat.d_p90)}{_cell(feat.sigma)}{_cell(px, 8)}{_cell(py, 8)}{_cell(pz, 8)}  {feat.q.name}")
        rows.append({"label": obj.get("class_name"), "bbox": box, "n_valid": int(feat.n_valid),
                     "rho": float(feat.rho), "d_p10": feat.d_p10, "d_p50": feat.d_p50, "d_p90": feat.d_p90,
                     "sigma": feat.sigma, "centroid_3d": list(feat.p_3d), "quality": feat.q.name})
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"frame": sample.image_id, "intrinsics": {"fx": fx, "fy": fy, "cx": cx, "cy": cy},
                                   "objects": rows}, indent=2, default=float))
        print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
