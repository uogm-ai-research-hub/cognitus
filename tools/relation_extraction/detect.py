"""Run the product detector over a dataset's frames once and keep every detection (mask, box, name, confidence), so
each experiment reads the same detections (on the robot: the TensorRT engine on the GPU).

    python tools/relation_extraction/detect.py nyu --nyu <nyu_depth_v2_labeled.mat> --out <dir>
    python tools/relation_extraction/detect.py images --list <paths.txt> --root <dataset root> --out <dir>

``nyu`` stores ``frame_<k>.npz`` for the 1,449 labelled frames; ``images`` stores one file per listed image (its
path relative to ``root`` with ``/`` as ``__``).  Every detection is kept; the product's input stage
(:func:`cognitus_spatial.detection.relation_objects`) is applied when an experiment reads them.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from common import CONFIDENCE, DETECTOR, Labelled, frame_list, save_detections, write_json


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=("nyu", "images"))
    ap.add_argument("--nyu", type=Path)
    ap.add_argument("--list", type=Path)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", default="", help="nyu: a:b (default: all)")
    ap.add_argument("--detector", default=str(DETECTOR))
    ap.add_argument("--confidence", type=float, default=CONFIDENCE)
    a = ap.parse_args()

    import cv2

    from cognitus_spatial import Detector
    detector = Detector(a.detector, confidence=a.confidence)
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    if a.mode == "nyu":
        data = Labelled(a.nyu)
        frames = frame_list(a.frames, data.n) or list(range(data.n))
        jobs = [(a.out / f"frame_{k:04d}.npz", lambda k=k: cv2.cvtColor(data.rgb(k), cv2.COLOR_RGB2BGR))
                for k in frames]
    else:
        for line in a.list.read_text().split():
            rel = line.strip().lstrip("/")
            jobs.append((a.out / (rel.replace("/", "__") + ".npz"), lambda p=a.root / rel: cv2.imread(str(p))))
    times = []
    for n, (out, read) in enumerate(jobs):
        if out.exists():
            continue
        bgr = read()
        t = time.perf_counter()
        dets = detector(bgr)
        times.append(time.perf_counter() - t)
        save_detections(out, dets, bgr.shape[:2])
        if n % 100 == 0:
            print(f"{n}/{len(jobs)}: {len(dets)} detections", flush=True)
    write_json(a.out / "detector.json", {"model": a.detector, "backend": detector.backend,
                                         "confidence": a.confidence, "images": len(jobs), "timed": len(times)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
