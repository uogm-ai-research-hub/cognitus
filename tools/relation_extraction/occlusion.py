"""E3: occlusion order between objects against human labels (NYUv2-OR, Qiu et al. ECCV 2020, on the 654 NYU Depth V2
test frames).

    python tools/relation_extraction/occlusion.py run --nyu <labeled.mat> --or <NYUv2_OR dir> --dets <dir> \\
        --out <frames.jsonl>
    python tools/relation_extraction/occlusion.py score <frames.jsonl> [...] --out <summary.json>

**The reference** (independent of any engine): NYUv2-OR's human occluding contours (NYUv2-OC++, manual) with the
orientation its authors labelled on them (``gt_theta``: the edge, and theta in the image frame, x right, y down; the
background lies along n = (-sin theta, cos theta)), on a 440 x 592 crop at (21, 25) of the 480 x 640 frame.  Each
contour pixel is mapped to an ordered pair of NYU instances: along p + t n, |t| <= 8 px, the instance labels are
read and the label change nearest to t = 0 gives (front, back).  A pair gets "front occludes back" when at least 10
contour pixels say so and the opposite direction has at most half as many; a pair whose larger direction has 10 or
more pixels but neither twice the other is ambiguous (left out); 1 to 9 pixels: left out; no pixel: no occlusion
either way.
(The labels' pixel-pair file is not used: P2ORM derived it with the Kinect depth, which would make the reference
depend on the input the engines measure.)

**Run**: srm-v4 and srm-v3 decide ``occludes`` (TRUE / FALSE / UNKNOWN) for every ordered pair of the frame's
objects, on the hand-drawn object masks and on the product detector's masks after the product's input stage
(matched to the drawn objects at mask IoU >= 0.5; only matched pairs scored), with raw and in-painted depth; with
``--ablate`` also srm-v4 with each change that can move ``occludes`` off in turn.
**Score**: precision, recall and F1 of the TRUE decisions (UNKNOWN counts as not stated), the share of positives
left UNKNOWN, and precision among the decided pairs; 95 % bootstrap intervals over frames.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

from cognitus_spatial.detection import relation_objects
from common import (K_NYU, STRUCTURE, Labelled, box_of, git_commit, load_detections, match,
                    physical_engines, write_json)

Y0, X0 = 21, 25          # the labels' crop in the 480 x 640 frame
REACH = 8                # px along the contour's normal
N_REF = 10               # contour pixels that make a pair
# the srm-v4 changes that can move an occlusion decision (the object points enter through the overlap test)
OCCLUSION_CHANGES = ("overlap_unknown", "noise_eps", "points")


def contour_pairs(or_dir: Path, k: int, instance_map: np.ndarray) -> Counter:
    """Contour pixels per ordered instance pair "front>back" (instance indices of ``instance_map``, -1 = none)."""
    from scipy.io import loadmat
    g = loadmat(or_dir / "data" / f"{k:04d}.mat")["gtStruct"]["gt_theta"][0, 0][0, 0]
    ys, xs = np.nonzero(g[..., 0] > 0)
    theta = g[ys, xs, 1]
    ny, nx = np.cos(theta), -np.sin(theta)            # (y, x) of n = (-sin, cos) given in (x, y)
    t = np.arange(-REACH, REACH + 1)
    LY = np.rint((ys + Y0)[:, None] + t[None, :] * ny[:, None]).astype(int)
    LX = np.rint((xs + X0)[:, None] + t[None, :] * nx[:, None]).astype(int)
    H, W = instance_map.shape
    inside = (LY >= 0) & (LY < H) & (LX >= 0) & (LX < W)
    lab = np.where(inside, instance_map[np.clip(LY, 0, H - 1), np.clip(LX, 0, W - 1)], -1)
    pairs = Counter()
    for r in range(len(ys)):
        idx = np.nonzero(lab[r] >= 0)[0]
        if len(idx) < 2:
            continue
        L = lab[r, idx]
        tr = np.nonzero(L[1:] != L[:-1])[0]
        if not len(tr):
            continue
        mid = 0.5 * (t[idx[tr]] + t[idx[tr + 1]])
        j = tr[int(np.argmin(np.abs(mid)))]
        pairs[f"{int(L[j])}>{int(L[j + 1])}"] += 1
    return pairs


def reference(pairs: Counter, a: int, b: int) -> Optional[int]:
    """1 (a occludes b), 0 (it does not), None (left out) for the ordered instance pair."""
    ab, ba = pairs.get(f"{a}>{b}", 0), pairs.get(f"{b}>{a}", 0)
    top = max(ab, ba)
    if top == 0:
        return 0
    if top < N_REF:
        return None
    if ab >= 2 * ba:
        return 1
    if ba >= 2 * ab:
        return 0
    return None


def run(a) -> None:
    from cognitus_spatial.physical_relations import TRUE, UNKNOWN
    from cognitus_spatial.profiles import physical
    data = Labelled(a.nyu)
    frames = [int(x) for x in (a.or_dir / "test_iids.txt").read_text().split()]
    shard, shards = (int(v) for v in a.shard.split("/"))
    engines = physical_engines(OCCLUSION_CHANGES if a.ablate else ())
    config = physical("nyu_kinect")
    done = set()
    if a.out.exists():
        done = {json.loads(line)["frame"] for line in a.out.read_text().splitlines() if line.strip()}
    t0 = time.perf_counter()
    with open(a.out, "a") as out:
        for n, k in enumerate(frames[shard::shards]):
            if k in done:
                continue
            inst, names = data.instances(k)
            instance_map = np.full(inst[0].shape, -1, np.int64)
            for i, m in enumerate(inst):
                instance_map[m] = i
            pairs = contour_pairs(a.or_dir, k, instance_map)
            objects = [i for i, name in enumerate(names) if name not in STRUCTURE and name and inst[i].any()]
            drawn = [inst[i] for i in objects]
            dets = relation_objects(load_detections(a.dets / f"frame_{k:04d}.npz"))
            pairing = match([d.mask for d in dets], drawn)                 # detection -> drawn object index
            regions = {"drawn": (drawn, [box_of(m) for m in drawn], dict(enumerate(objects))),
                       "detector": ([d.mask for d in dets], [list(d.bbox) for d in dets],
                                    {d: objects[c] for d, c in pairing.items()})}
            record = {"frame": k, "results": {}}
            for depth_kind in ("raw", "filled"):
                depth = data.depth(k, depth_kind)
                for region_kind, (masks, boxes, to_instance) in regions.items():
                    if len(to_instance) < 2:
                        continue
                    for name, analyse in engines.items():
                        state = analyse(depth, K_NYU, masks, boxes, config).relations.state["occludes"]
                        c = Counter()
                        for i, gi in to_instance.items():
                            for j, gj in to_instance.items():
                                if i == j:
                                    continue
                                y = reference(pairs, gi, gj)
                                if y is None:
                                    c["left_out"] += 1
                                    continue
                                s = int(state[i, j])
                                c["pos" if y else "neg"] += 1
                                c["tp"] += int(y and s == TRUE)
                                c["fp"] += int(not y and s == TRUE)
                                c["unknown_pos"] += int(y and s == UNKNOWN)
                                c["unknown_neg"] += int(not y and s == UNKNOWN)
                        record["results"][f"{region_kind}/{depth_kind}/{name}"] = dict(c)
            out.write(json.dumps(record) + "\n")
            out.flush()
            if n % 20 == 0:
                print(f"{n} frames, {time.perf_counter() - t0:.0f} s", flush=True)


def score(a) -> None:
    records = [json.loads(line) for f in a.frames_file for line in f.read_text().splitlines() if line.strip()]
    per = defaultdict(lambda: defaultdict(list))
    for r in records:
        for key, c in r["results"].items():
            for what in ("pos", "neg", "tp", "fp", "unknown_pos", "unknown_neg", "left_out"):
                per[key][what].append(c.get(what, 0))
    rng = np.random.default_rng(0)
    summary = {"frames": len(records), "commit": git_commit(), "rates": {}}
    for key, c in sorted(per.items()):
        v = {w: np.asarray(x, float) for w, x in c.items()}
        idx = rng.integers(0, len(v["tp"]), size=(2000, len(v["tp"])))

        def prf(sel):
            tp, fp, pos = (v[w][sel].sum(-1) for w in ("tp", "fp", "pos"))
            p = tp / np.maximum(tp + fp, 1)
            r = tp / np.maximum(pos, 1)
            return p, r, 2 * p * r / np.maximum(p + r, 1e-12)
        point = prf(slice(None))
        boot = prf(idx)
        decided = v["pos"].sum() + v["neg"].sum() - v["unknown_pos"].sum() - v["unknown_neg"].sum()
        summary["rates"][key] = {
            **{name: [float(point[k]), float(np.percentile(boot[k], 2.5)), float(np.percentile(boot[k], 97.5))]
               for k, name in enumerate(("precision", "recall", "f1"))},
            "positives": int(v["pos"].sum()), "negatives": int(v["neg"].sum()), "left_out": int(v["left_out"].sum()),
            "unknown_on_positives": float(v["unknown_pos"].sum() / max(1, v["pos"].sum())),
            "coverage": float(decided / max(1, v["pos"].sum() + v["neg"].sum()))}
    write_json(a.out, summary)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("run")
    r.add_argument("--nyu", type=Path, required=True)
    r.add_argument("--or", dest="or_dir", type=Path, required=True)
    r.add_argument("--dets", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--shard", default="0/1")
    r.add_argument("--ablate", action="store_true", help="also srm-v4 with each change that can move occludes off")
    s = sub.add_parser("score")
    s.add_argument("frames_file", type=Path, nargs="+")
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    run(a) if a.mode == "run" else score(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
