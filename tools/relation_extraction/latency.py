"""E7: end-to-end latency on the robot, through the product's own perception chain (``SpatialPipeline.process``:
the detector's TensorRT engine, the depth-only stages of srm-v3/v4 overlapped with detection on a worker thread,
the input stage, the relation engine), for each engine of the series on the same frames.

    python tools/relation_extraction/latency.py --nyu <labeled.mat> --splits <splits.mat> \\
        --out <latency.json> [--frames 200]

Frames: the first ``--frames`` NYU test frames (raw depth, colour as the camera gives it).  Each engine runs its
own pass after ``WARM`` warm-up frames; nothing else runs on the robot (the COGNITUS services stopped).  Reported
per engine: wall time of ``process`` and every stage the pipeline times, median and 95th percentile, over all
frames and over the frames with at most 15 objects; the number of objects per frame; the power mode.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import CONFIDENCE, DETECTOR, K_NYU, Labelled, git_commit, nyu_split, write_json

ENGINES = ("srm-v1", "srm-v2", "srm-v3", "srm-v4")
WARM = 5


def stats(values):
    v = np.asarray(values, float)
    return {"p50": float(np.median(v)), "p95": float(np.percentile(v, 95)), "n": int(len(v))} if len(v) else None


def power_mode() -> str:
    try:
        return subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--nyu", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--detector", default=str(DETECTOR))
    a = ap.parse_args()

    import cv2

    from cognitus_spatial import Detector
    from cognitus_spatial.engines import engine
    from cognitus_spatial.warmup import warm_up
    data = Labelled(a.nyu)
    frames = nyu_split(a.splits)["test"][:a.frames]
    inputs = [(cv2.cvtColor(data.rgb(k), cv2.COLOR_RGB2BGR), data.depth(k, "raw")) for k in frames]
    detector = Detector(a.detector, confidence=CONFIDENCE)
    K = K_NYU
    report = {"commit": git_commit(), "frames": len(frames), "power_mode": power_mode(), "engines": {}}
    for name in ENGINES:
        warm_up(name)
        pipeline = engine(name).pipeline("nyu_kinect", detector=detector,
                                         intrinsics=(K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
        rows, small = defaultdict(list), defaultdict(list)
        objects = []
        for n, (bgr, depth) in enumerate(inputs[:WARM] + inputs):
            t = time.perf_counter()
            frame = pipeline.process(bgr, depth)
            wall = (time.perf_counter() - t) * 1e3
            if n < WARM:
                continue
            timing = {"wall": wall, **frame.timing_ms}
            for key, v in timing.items():
                rows[key].append(v)
                if len(frame.objects) <= 15:
                    small[key].append(v)
            objects.append(len(frame.objects))
        report["engines"][name] = {"all": {k: stats(v) for k, v in rows.items()},
                                   "at_most_15_objects": {k: stats(v) for k, v in small.items()},
                                   "objects": stats(objects), "backend": detector.backend}
        print(name, {k: round(v["p50"], 1) for k, v in report["engines"][name]["all"].items()}, flush=True)
    write_json(a.out, report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
