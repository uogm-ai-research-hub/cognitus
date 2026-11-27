"""Facts of the experimental setup measured from the data rather than stated (Section IV).

    python tools/depth_relations/protocol_facts.py --sun-rgbd <sun> --nyu-v2 <nyu> --output <out>/protocol_facts.json

1. The share of finite depth pixels that the trusted range (0.30 to 3.00 m) keeps, per corpus, over the first
   ``--num-clip-frames`` frames.  The loaders are opened without the range here, since they apply it while
   reading.
2. The sensor mix of SUN RGB-D (Kinect v1 and v2, Xtion, RealSense) over the whole corpus and per test block.
3. The size of the test pool, and the memory and logical cores of the machine that runs the script.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CALIBRATION_FRACTION, SPLIT_SEED, calibration_split, load_dataset  # noqa: E402
from evaluate import test_blocks  # noqa: E402
from nyu_v2 import NYUDepthV2Loader  # noqa: E402
from sun_rgbd import SUNRGBDLoader  # noqa: E402
from variants import DEPTH_RANGE  # noqa: E402

SENSORS = ("kv1", "kv2", "xtion", "realsense")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sun-rgbd", required=True, help="SUN RGB-D root")
    p.add_argument("--nyu-v2", required=True, help="folder holding nyu_depth_v2_labeled.mat")
    p.add_argument("--num-clip-frames", type=int, default=200)
    p.add_argument("--block-size", type=int, default=200)
    p.add_argument("--n-blocks", type=int, default=3)
    p.add_argument("--seed", type=int, default=SPLIT_SEED)
    p.add_argument("--calibration-fraction", type=float, default=CALIBRATION_FRACTION)
    p.add_argument("--output", required=True)
    return p.parse_args(argv)


def clip_retention(loader, n_frames: int, d_min: float = DEPTH_RANGE[0],
                   d_max: float = DEPTH_RANGE[1]) -> Dict[str, float]:
    """Share of finite depth pixels inside the trusted range, for a loader opened without it."""
    kept: List[float] = []
    for i in range(min(n_frames, len(loader))):
        d = np.asarray(loader[i].depth, dtype=np.float64)
        finite = np.isfinite(d) & (d > 0)
        n_finite = int(finite.sum())
        if n_finite == 0:
            continue
        kept.append(float((finite & (d >= d_min) & (d <= d_max)).sum()) / n_finite)
    a = np.asarray(kept)
    return {"n_frames": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)),
            "min": float(a.min()), "max": float(a.max())}


def sensor_of(image_id: str) -> str:
    for part in (q.lower() for q in str(image_id).replace("\\", "/").split("/")):
        if part in SENSORS:
            return part
    return "other"


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    payload: Dict[str, object] = {}

    unclipped = {"nyu_v2": NYUDepthV2Loader(root_dir=args.nyu_v2, depth_range=None),
                 "sun_rgbd": SUNRGBDLoader(root_dir=args.sun_rgbd, depth_range=None)}
    for ds, loader in unclipped.items():
        r = clip_retention(loader, args.num_clip_frames)
        payload[f"clip_retention_{ds}"] = r
        print(f"=== {ds}: trusted range over {r['n_frames']} frames")
        print(f"    retained, mean   : {r['mean'] * 100:.1f}% of finite depth pixels")
        print(f"    retained, median : {r['median'] * 100:.1f}%")
        print(f"    worst frame      : {r['min'] * 100:.1f}%")
        print(f"    best frame       : {r['max'] * 100:.1f}%")

    loader = load_dataset("sun_rgbd", args.sun_rgbd)
    ids = [str(x) for x in loader._real_index]
    corpus = Counter(sensor_of(x) for x in ids)
    print(f"\n=== SUN RGB-D sensor mix, whole corpus ({len(ids)} frames)")
    for k, v in corpus.most_common():
        print(f"    {k:10s}{v:6d}")
    _, test_indices = calibration_split(len(loader), calibration_fraction=args.calibration_fraction, seed=args.seed)
    blocks = test_blocks(test_indices, args.block_size, args.n_blocks)
    per_block = []
    print(f"\n=== sensor mix per test block ({len(blocks)} x {args.block_size})")
    for b_i, block in enumerate(blocks):
        c = Counter(sensor_of(ids[i]) for i in block)
        per_block.append(dict(c))
        print(f"    block {b_i}: " + "  ".join(f"{k}={c.get(k, 0)}" for k in SENSORS))
    payload["sun_rgbd_sensor_corpus"] = dict(corpus)
    payload["sun_rgbd_sensor_per_block"] = per_block
    payload["test_pool_size"] = len(test_indices)

    mem_gib = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                mem_gib = int(line.split()[1]) / (1024.0 ** 2)
                break
    except OSError:
        pass
    payload["mem_total_gib"] = mem_gib
    payload["cpu_count"] = os.cpu_count()
    if mem_gib:
        print(f"\n=== machine: {mem_gib:.1f} GiB total memory, {os.cpu_count()} logical cores")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=float))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
