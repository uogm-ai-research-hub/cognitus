"""List what perception sees in a sequence, and when, to help write a scenario.

    python tools/studio/probe_scene.py data/sequences_full/kitchen_0010 --rate 0.5

For every object label: the session-time windows (at the given playback rate)
in which a confirmed object of that label is in view, its typical distance,
and the most frequent stable relations involving it.  A scenario author picks
question times from this so that each object asked about is actually there.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from cognitus_spatial import LATEST, Detector, ObjectTracker, SceneMemory, depth_to_metres, engine
from cognitus_spatial.ego_motion import ImageShift
from cognitus_spatial.language import is_informative
from cognitus_spatial.profiles import tracking


def probe(seq_dir: Path, rate: float, detector_path: str, step: int, relation_engine: str) -> None:
    meta = json.loads((seq_dir / "meta.json").read_text())
    pipeline = engine(relation_engine).pipeline("nyu_kinect", Detector(detector_path, confidence=0.25))
    pipeline.set_intrinsics(np.array(meta["camera_matrix"]).ravel())
    tracker, memory, ego = ObjectTracker(tracking("nyu_kinect")), SceneMemory(), ImageShift()
    seen = defaultdict(list)            # label -> [(t, distance)]
    relations = Counter()
    for k in range(0, meta["num_frames"], step):
        t = meta["timestamps_s"][k] / rate
        bgr = cv2.imread(str(seq_dir / "rgb" / f"{k:06d}.jpg"))
        depth = depth_to_metres(cv2.imread(str(seq_dir / "depth" / f"{k:06d}.png"), cv2.IMREAD_UNCHANGED))
        frame = tracker.update(pipeline.process(bgr, depth, stamp=t), ego.update(bgr))
        memory.update(frame)
        for o in frame.objects:
            if o.confirmed:
                seen[o.label].append((t, o.distance))
        for a, label, b, _ in memory.stable_relations():
            if is_informative(a, label, b) and label not in ("left_of", "right_of", "above", "below"):
                relations[(a.label, label, b.label)] += 1
    print(f"{meta['scene']}: {meta['num_frames']} frames, {meta['duration_s'] / rate:.0f} s at {rate:g}x\n")
    for label, hits in sorted(seen.items(), key=lambda kv: -len(kv[1])):
        windows, start, prev = [], hits[0][0], hits[0][0]
        for t, _ in hits[1:]:
            if t - prev > 2.0:
                windows.append((start, prev))
                start = t
            prev = t
        windows.append((start, prev))
        dist = [d for _, d in hits if np.isfinite(d)]
        spans = ", ".join(f"{a:.0f}-{b:.0f}s" for a, b in windows if b - a >= 1.0)
        median = f"{np.median(dist):.1f} m" if dist else "no depth"
        print(f"  {label:16s} {len(hits):4d} sightings, median {median:9s} in view {spans}")
    print("\nmost stable informative relations:")
    for (a, label, b), n in relations.most_common(15):
        print(f"  {a} {label} {b}  ({n})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sequence", type=Path)
    ap.add_argument("--rate", type=float, default=0.5)
    ap.add_argument("--detector", default="models/yolo/yoloe-26s-seg-pf.pt")
    ap.add_argument("--step", type=int, default=2, help="process every n-th frame")
    ap.add_argument("--engine", default=LATEST, help="relation engine (the one the scenario will run with)")
    args = ap.parse_args()
    probe(args.sequence, args.rate, args.detector, args.step, args.engine)


if __name__ == "__main__":
    main()
