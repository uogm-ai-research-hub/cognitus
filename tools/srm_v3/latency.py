"""Per-stage latency of the srm-v3 reasoning layer on stored frames.

Reads a frame set in the format of ``tools/srm_v3/reference.py`` (``frames.npz`` + ``reference.json``: depth on
the stride-2 grid, YOLOE masks and boxes), runs ``cognitus_spatial.srm3.analyse`` on every frame after a few
warm-up frames, and reports the median and 95th percentile of every stage and of the total, over all frames and
over the frames with at most 15 objects.  Detection is not part of it.

usage: PYTHONPATH=src/cognitus_spatial python tools/srm_v3/latency.py <frame dir> [--tag T] [--out result.json]
"""

import argparse
import json
import os
import platform
import time

import numpy as np

from cognitus_spatial.srm3 import analyse

WARM = 3


def frames(path):
    ref = json.load(open(os.path.join(path, "reference.json")))
    arrays = np.load(os.path.join(path, "frames.npz"))
    H, W = ref["shape"]
    K = np.array(ref["K"])
    for index, rec in enumerate(ref["frames"]):
        grid_mm = arrays["depth_grid_mm"][index]
        depth = np.repeat(np.repeat(grid_mm, 2, 0), 2, 1).astype(np.float32) / np.float32(1000.0)
        depth[depth <= 0] = np.nan
        first = rec["first_mask"]
        masks = [np.unpackbits(arrays["masks"][first + k])[:H * W].reshape(H, W).astype(bool)
                 for k in range(len(rec["boxes"]))]
        yield rec["frame"], depth, K, masks, rec["boxes"]


def summary(rows, keys):
    out = {}
    for key in keys:
        v = np.array([r[key] for r in rows if key in r])
        if v.size:
            out[key] = dict(p50=round(float(np.median(v)), 2), p95=round(float(np.quantile(v, 0.95)), 2))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("frames")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    data = list(frames(a.frames))
    for _, depth, K, masks, boxes in data[:WARM]:
        analyse(depth, K, masks, boxes)
    rows = []
    for fid, depth, K, masks, boxes in data:
        t = time.perf_counter()
        scene = analyse(depth, K, masks, boxes)
        total = (time.perf_counter() - t) * 1e3
        rows.append(dict(frame=fid, n_objects=len(masks), total=total, **scene.timing_ms))
    stages = ["total"] + list(rows[0].keys())[3:]
    res = dict(tag=a.tag, machine=platform.node(), processor=platform.machine(), frames=len(rows),
               all=summary(rows, stages), max15=summary([r for r in rows if r["n_objects"] <= 15], stages),
               rows=rows, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    line = " ".join(f"{k} {v['p50']}/{v['p95']}" for k, v in res["max15"].items())
    n15 = sum(r["n_objects"] <= 15 for r in rows)
    print(f"{a.tag} [{res['machine']}] <=15 objects ({n15} frames) p50/p95 ms: {line}")
    if a.out:
        with open(a.out, "w") as fo:
            json.dump(res, fo, indent=1)


if __name__ == "__main__":
    main()
