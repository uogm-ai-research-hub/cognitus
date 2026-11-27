"""Cost per frame of each detector and of the added stages (Table 8).

    python tools/depth_relations/latency.py --dataset nyu_v2 --dataset-root <nyu> \\
        --detectors ssd300,yolov8s,faster_rcnn --num-frames 50 --warmup 3 --torch-threads 4 \\
        --thresholds <cal>/nyu_v2/full/calibrated_thresholds.json --output <out>/latency

The real detector runs on real test frames, then the full framework's stages are timed one by one: the
descriptor (:func:`variants.extract`, the platform's extractor), the pair loop
(:func:`cognitus_spatial.relations.compute_relations`) and the construction of the scene graph of Eq.
(1) as a directed multigraph.  *Added* is the sum of the three.  Each timed frame runs ``--repeats``
times and keeps the median of each stage; the first ``--warmup`` frames are discarded (lazy model initialisation
and allocator warm-up).  The cost grows with the number of objects (the pair loop is quadratic), so every
frame's object count is stored and a quadratic fit of the added cost against it is reported.

Writes ``latency_<dataset>.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cognitus_spatial.relations import compute_relations  # noqa: E402

from common import (  # noqa: E402
    CALIBRATION_FRACTION, DATASETS, SPLIT_SEED, calibration_split, cap_indices, load_calibrated_thresholds,
    load_dataset, sample_intrinsics,
)
from detector_adapter import make_detector_adapter  # noqa: E402
from variants import FULL, EvalConfig, config_for, extract  # noqa: E402

logger = logging.getLogger("latency")

STAGES = ("detection_ms", "depth_features_ms", "spatial_reasoning_ms", "scene_graph_ms")
ADDED_STAGES = ("depth_features_ms", "spatial_reasoning_ms", "scene_graph_ms")
# Integer code of each relation on a graph edge (0: none).
GRAPH_CODES = {"left_of": 2, "right_of": 3, "above": 5, "below": 6, "near_refined": 4, "overlap_refined": 7,
               "on_refined": 1, "in_front_of": 8, "behind": 9, "occludes": 10, "occluded_by": 11,
               "near_three_d": 12, "coplanar": 13}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--detectors", default="ssd300,yolov8s,faster_rcnn")
    p.add_argument("--calibration-fraction", type=float, default=CALIBRATION_FRACTION)
    p.add_argument("--seed", type=int, default=SPLIT_SEED)
    p.add_argument("--num-frames", type=int, default=50, help="frames timed per detector, after warm-up")
    p.add_argument("--repeats", type=int, default=3, help="timed passes per frame")
    p.add_argument("--warmup", type=int, default=3, help="leading frames discarded")
    p.add_argument("--thresholds", default=None, help="calibrated_thresholds.json of the full framework")
    p.add_argument("--torch-threads", type=int, default=None, help="pin torch to this many threads")
    p.add_argument("--output", required=True)
    return p.parse_args(argv)


def _platform_record(torch_threads: Optional[int]) -> Dict[str, Any]:
    record: Dict[str, Any] = {"python": platform.python_version(), "machine": platform.machine(),
                              "processor": platform.processor(), "system": platform.system(),
                              "release": platform.release(), "cpu_count": os.cpu_count()}
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                record["cpu_model"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    try:
        import torch
        record["torch_version"] = torch.__version__
        if torch_threads is not None:
            torch.set_num_threads(int(torch_threads))
        record["torch_num_threads"] = torch.get_num_threads()
        record["cuda_available"] = bool(torch.cuda.is_available())
    except ImportError:
        record["torch_version"] = None
    return record


def _summarise(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {}
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if arr.size >= 2 else 0.0,
            "median": float(np.median(arr)), "p95": float(np.percentile(arr, 95)), "min": float(arr.min()),
            "max": float(arr.max()), "n": int(arr.size)}


def scene_graph(objects, features, relations) -> nx.MultiDiGraph:
    """The scene graph: one node per object with its box and descriptor, one edge per relation that holds."""
    graph: nx.MultiDiGraph = nx.MultiDiGraph()
    names = [f"{obj.class_name}_{obj.object_id}" for obj in objects]
    for idx, (obj, df) in enumerate(zip(objects, features)):
        graph.add_node(names[idx], index=idx, class_name=obj.class_name, object_id=int(obj.object_id),
                       confidence=float(obj.confidence), bbox=tuple(obj.bbox),
                       centroid_2d=(float(obj.centroid_x), float(obj.centroid_y)), d_p10=float(df.d_p10),
                       d_p50=float(df.d_p50), d_p90=float(df.d_p90), rho=float(df.rho), sigma=float(df.sigma),
                       quality=df.q.value, p_3d=tuple(float(v) for v in df.p_3d.tolist()))
    for edge in relations:
        graph.add_edge(names[edge.src_idx], names[edge.dst_idx], relation=edge.label, attributes=edge.attributes,
                       code=int(GRAPH_CODES.get(edge.label, 0)))
    return graph


def timed_stages(sample, config: EvalConfig, detections) -> Dict[str, Any]:
    """The added stages on one frame's detections, each timed."""
    intrinsics = sample_intrinsics(sample)
    local = replace(config, intrinsics=intrinsics) if intrinsics is not None else config
    boxes = [obj.bbox for obj in detections]
    t0 = time.perf_counter()
    features = extract(local, sample.depth, boxes)
    t1 = time.perf_counter()
    relations = compute_relations(features, boxes, local)
    t2 = time.perf_counter()
    scene_graph(detections, features, relations)
    t3 = time.perf_counter()
    return {"depth_features_ms": (t1 - t0) * 1e3, "spatial_reasoning_ms": (t2 - t1) * 1e3,
            "scene_graph_ms": (t3 - t2) * 1e3, "n_relations": len(relations)}


def benchmark_detector(samples: Sequence, detector_name: str, config: EvalConfig, warmup: int,
                       repeats: int = 3) -> Dict[str, Any]:
    detector = make_detector_adapter(detector_name)
    per_frame: List[Dict[str, float]] = []
    for i, sample in enumerate(samples):
        det_times, stage_times = [], []
        for _ in range(max(1, repeats) if i >= warmup else 1):
            t_det0 = time.perf_counter()
            detections = detector.run(sample, seed=None)
            det_times.append((time.perf_counter() - t_det0) * 1000.0)
            stage_times.append(timed_stages(sample, config, detections))
        if i < warmup:
            continue
        # The median over repeats: the minimum flatters, the mean follows scheduler outliers.
        row = {stage: float(np.median([st[stage] for st in stage_times])) for stage in ADDED_STAGES}
        row["detection_ms"] = float(np.median(det_times))
        row["detection_repeat_spread_ms"] = float(np.max(det_times) - np.min(det_times))
        row["sr_overhead_ms"] = sum(row[s] for s in ADDED_STAGES)
        row["total_ms"] = row["detection_ms"] + row["sr_overhead_ms"]
        row["n_objects"] = float(len(detections))
        row["n_relations"] = float(stage_times[-1]["n_relations"])
        per_frame.append(row)
    if not per_frame:
        return {"detector": detector_name, "error": "no frames timed"}

    summary: Dict[str, Any] = {key: _summarise([r[key] for r in per_frame])
                               for key in (*STAGES, "sr_overhead_ms", "total_ms", "n_objects", "n_relations")}
    n_obj = np.asarray([r["n_objects"] for r in per_frame], dtype=np.float64)
    sr = np.asarray([r["sr_overhead_ms"] for r in per_frame], dtype=np.float64)
    if n_obj.size >= 3 and len(set(n_obj.tolist())) >= 3:
        c2, c1, c0 = np.polyfit(n_obj, sr, 2)
        fit = c2 * n_obj ** 2 + c1 * n_obj + c0
        ss_res = float(np.sum((sr - fit) ** 2))
        ss_tot = float(np.sum((sr - sr.mean()) ** 2))
        summary["sr_overhead_vs_objects"] = {
            "model": "sr_ms = c2*n^2 + c1*n + c0", "c2": float(c2), "c1": float(c1), "c0": float(c0),
            "r_squared": (1.0 - ss_res / ss_tot) if ss_tot > 0 else None,
            "n_objects_range": [float(n_obj.min()), float(n_obj.max())],
        }
    return {"detector": detector_name, "summary": summary, "per_frame": per_frame}


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(levelname)s: %(message)s")
    args = parse_args(argv)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    loader = load_dataset(args.dataset, args.dataset_root)
    _, test_indices = calibration_split(len(loader), calibration_fraction=args.calibration_fraction, seed=args.seed)
    samples = [loader[i] for i in cap_indices(test_indices, args.num_frames + args.warmup)]
    thresholds = load_calibrated_thresholds(Path(args.thresholds)) if args.thresholds else {}
    config = config_for(FULL, thresholds)
    payload: Dict[str, Any] = {
        "dataset": args.dataset,
        "n_frames_timed": max(0, len(samples) - args.warmup),
        "warmup_frames": args.warmup,
        "calibrated_thresholds": thresholds,
        "platform": _platform_record(args.torch_threads),
        "detectors": {},
    }
    for name in [d.strip() for d in args.detectors.split(",") if d.strip()]:
        logger.info("Benchmarking %s ...", name)
        payload["detectors"][name] = benchmark_detector(samples, name, config, warmup=args.warmup,
                                                        repeats=args.repeats)
        s = payload["detectors"][name].get("summary", {})
        if s:
            logger.info("  %s: detection %.1f ms (median), added %.2f ms (median), %.1f objects per frame", name,
                        s["detection_ms"]["median"], s["sr_overhead_ms"]["median"], s["n_objects"]["mean"])
    out_path = out_dir / f"latency_{args.dataset}.json"
    out_path.write_text(json.dumps(payload, indent=2))
    logger.info("Wrote %s", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
