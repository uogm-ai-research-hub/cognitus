"""Which annotated objects an episode showed (experiment E2 of ``papers/04-measurement-grounded-abstention``,
restricted to the objects seen).

    python3 tools/answerability/visibility.py run <out dir> <scan dir>... [--max-frames 600] [--every-s 0.3]
        [--profile scannet_structure] [--tolerance 0.05] [--workers 4]
    python3 tools/answerability/visibility.py threshold <visibility dir> <states dir> <annotations dir> <scan>...
        [--out threshold.json]

**Run** (needs the dataset: the ``.sens`` recordings and the annotated meshes).  Over exactly the frames a scene
state was built from (``run_scenes.py``: the reader of ``tools/scenes/scannet_sens.py``, one frame every
``--every-s`` seconds among the recording's first ``--max-frames``), every pixel whose depth lies in the sensor
profile's trusted range (``PhysicalConfig.depth_range``) is carried into the map through the colour camera matrix
and the frame's pose; it shows annotated object i when the mesh vertex nearest to it lies within ``--tolerance`` and
belongs to i (``scannet_sens.vertex_objects``).  This is the depth test of the mesh projected into the frame, taken
from the side of the pixels: a vertex of i coincides with the surface the frame measured there, and where something
hides i, that is what the pixel measured.  Counting pixels rather than vertices keeps the count independent of how
densely the mesh is sampled.  A frame without a pose shows nothing.  The tolerance, 5 cm: on three scans read on
2026-11-16 the measured depth lay a median 1.1 to 1.5 cm from the mesh and 90 to 98 % of it within 5 cm; every record
keeps the share of its pixels matched, so the choice is checked on every scan.  Each scan's record
``<out>/<scan>.json``: the frames read (index, time, whether posed, trusted pixels, the share of them matched) and,
per annotated object (``objectId``), ``[frame index, pixels]`` for every frame that showed any of it.

**Seen** (:func:`seen`).  An object counts as seen when at least ``min_pixels`` of it showed in each of
``confirm_sightings`` frames spread over at least ``confirm_s`` seconds: the object map's own entry rule
(``ObjectMapConfig``: 4 sightings over 1 s), so an object that was not seen could not have entered the map.

**Threshold** (``threshold``).  ``min_pixels`` is derived from the objects the map did hold (:func:`held`: a measured
object of the annotated object's class, sure or possible, lies inside its box grown by ``absence.MARGIN``).  For
each, the pixels of its fourth largest view, the smallest view the entry rule needed; the threshold is the 5th
percentile of these over the held objects: smaller views almost never brought an object into the map.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Set

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "tools" / "scenes"))
from absence import inside_box  # noqa: E402
from cognitus_spatial.colour_names import THRESHOLDS  # noqa: E402
from scene import MeasuredScene  # noqa: E402

TOLERANCE_M = 0.05
PERCENTILE = 5.0


def _rotation(q: Sequence[float]) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(q).as_matrix()


def scan_visibility(scene_dir: Path, max_frames: int, every_s: float, depth_range: Sequence[float],
                    tolerance: float = TOLERANCE_M) -> dict:
    """The record of one scan (module docstring)."""
    from scipy.spatial import cKDTree

    from scannet_sens import frames, vertex_objects

    scene_dir = Path(scene_dir)
    vertices, owner = vertex_objects(scene_dir)
    tree = cKDTree(vertices)
    ids = np.unique(owner[owner >= 0])
    index_of = np.full(int(owner.max()) + 2 if len(ids) else 1, -1, dtype=np.int64)
    index_of[ids] = np.arange(len(ids))
    slot = np.where(owner >= 0, index_of[np.maximum(owner, 0)], -1)          # vertex -> the object's slot
    shown: Dict[int, List[List[int]]] = {int(i): [] for i in ids}
    read = []
    lo, hi = depth_range
    for frame in frames(scene_dir / f"{scene_dir.name}.sens", every_s):
        if frame.index >= max_frames:
            break
        depth = frame.depth_m
        trusted = np.isfinite(depth) & (depth >= lo) & (depth <= hi)
        row = {"index": frame.index, "stamp": round(frame.stamp, 4), "posed": frame.pose is not None,
               "pixels": int(trusted.sum()), "matched": 0.0}
        read.append(row)
        if frame.pose is None or not row["pixels"]:
            continue
        fx, _, cx, _, fy, cy = frame.camera_matrix[:6]
        v, u = np.nonzero(trusted)
        z = depth[v, u].astype(np.float64)
        points = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=1)
        points = points @ _rotation(frame.pose[3:]).T + np.asarray(frame.pose[:3])
        distance, nearest = tree.query(points, distance_upper_bound=tolerance)
        hit = np.isfinite(distance)
        row["matched"] = round(float(hit.mean()), 4)
        slots = slot[nearest[hit]]
        counts = np.bincount(slots[slots >= 0], minlength=len(ids))
        for k in np.nonzero(counts)[0]:
            shown[int(ids[k])].append([frame.index, int(counts[k])])
    return {"scene": scene_dir.name, "max_frames": max_frames, "every_s": every_s, "depth_range": list(depth_range),
            "tolerance_m": tolerance, "frames": read, "objects": {str(k): v for k, v in shown.items()}}


def seen(record: dict, min_pixels: int, sightings: int, seconds: float) -> Set[int]:
    """The objects of ``record`` (:func:`scan_visibility`) that showed at least ``min_pixels`` in ``sightings`` frames
    spread over at least ``seconds``."""
    stamp = {f["index"]: f["stamp"] for f in record["frames"]}
    out = set()
    for key, views in record["objects"].items():
        times = sorted(stamp[index] for index, pixels in views if pixels >= min_pixels)
        if len(times) >= sightings and times[-1] - times[0] >= seconds - 1e-9:
            out.add(int(key))
    return out


def held(state: dict, labels: Sequence[str], rows: Sequence[dict], words: Mapping[str, str]) -> Dict[int, List[str]]:
    """The annotated objects (``rows``: an export of ``tools/scenes/scannet_sens.py``, of a class ``words`` names)
    that the map holds: ``objectId`` -> the measured objects of its word, sure or possible, inside its box."""
    measured = MeasuredScene(state, labels, *THRESHOLDS)
    out = {}
    for row in rows:
        word = words.get(row["benchmark"])
        if word is None:
            continue
        of_kind = measured.instances(word) or {}
        centre, size, rotation = (np.asarray(row[k], dtype=float) for k in ("centre", "size", "rotation"))
        inside = [key for key in of_kind if inside_box(state["objects"][key]["position"], centre, size, rotation)]
        if inside:
            out[int(row["object_id"])] = inside
    return out


def view_needed(views: Sequence[Sequence[int]], sightings: int) -> int:
    """The pixels of an object's ``sightings``-th largest view (0 when it showed in fewer frames)."""
    pixels = sorted((p for _, p in views), reverse=True)
    return pixels[sightings - 1] if len(pixels) >= sightings else 0


def _run_one(job) -> str:
    scene_dir, out, max_frames, every_s, depth_range, tolerance = job
    path = out / f"{Path(scene_dir).name}.json"
    if path.exists():
        return f"{path.stem}: kept"
    record = scan_visibility(scene_dir, max_frames, every_s, depth_range, tolerance)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(record) + "\n")
    tmp.rename(path)
    matched = [f["matched"] for f in record["frames"] if f["posed"] and f["pixels"]]
    return (f"{path.stem}: {len(record['frames'])} frames, {len(record['objects'])} objects, matched median "
            f"{np.median(matched) if matched else float('nan'):.3f}")


def _one_thread() -> None:
    """A worker's OpenCV on one thread (the reader decodes and remaps each frame): ``--workers`` bounds the cores."""
    import cv2
    cv2.setNumThreads(1)


def run(args) -> None:
    from cognitus_spatial.profiles import physical
    depth_range = tuple(physical(args.profile).depth_range)
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(d, args.out, args.max_frames, args.every_s, depth_range, args.tolerance) for d in args.scenes]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_one_thread) as pool:
        for line in pool.map(_run_one, jobs):
            print(line, flush=True)


def threshold(args) -> None:
    from cognitus_spatial.object_map import ObjectMapConfig

    from truth import WORDS
    cfg = ObjectMapConfig()
    labels = [line for line in (args.states / "labels.txt").read_text().splitlines() if line]
    needed = []
    for scan in args.scenes:
        name = Path(scan).name
        state = json.loads((args.states / f"{name}.json").read_text())
        rows = json.loads((args.annotations / f"{name}.json").read_text())["instances"]
        record = json.loads((args.visibility / f"{name}.json").read_text())
        for object_id in held(state, labels, rows, WORDS["scannet"]):
            needed.append(view_needed(record["objects"].get(str(object_id), []), cfg.confirm_sightings))
    result = {"held_objects": len(needed), "percentile": PERCENTILE,
              "min_pixels": int(math.floor(np.percentile(needed, PERCENTILE))) if needed else None,
              "sightings": cfg.confirm_sightings, "seconds": cfg.confirm_s,
              "view_needed_quantiles": {str(q): float(np.percentile(needed, q)) for q in (0, 1, 5, 10, 25, 50)}
              if needed else {}}
    print(json.dumps(result, indent=1))
    if args.out:
        args.out.write_text(json.dumps(result, indent=1) + "\n")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("out", type=Path)
    r.add_argument("scenes", nargs="+", type=Path)
    r.add_argument("--max-frames", type=int, default=600)
    r.add_argument("--every-s", type=float, default=0.3)
    r.add_argument("--profile", default="scannet_structure")
    r.add_argument("--tolerance", type=float, default=TOLERANCE_M)
    r.add_argument("--workers", type=int, default=4)
    t = sub.add_parser("threshold")
    t.add_argument("visibility", type=Path)
    t.add_argument("states", type=Path)
    t.add_argument("annotations", type=Path)
    t.add_argument("scenes", nargs="+", type=Path)
    t.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    run(args) if args.command == "run" else threshold(args)


if __name__ == "__main__":
    main()
