"""E1 (and the support parts of E4-E6): who rests on what, against the NYU Depth V2 human support labels
(Silberman et al., ECCV 2012).

    python tools/relation_extraction/support.py run --nyu <labeled.mat> --support <support_labels.mat> \\
        --splits <splits.mat> --dets <dir of detect.py nyu> --out <frames.jsonl> [--split test|all] \\
        [--verified] [--ablate] [--frames a:b] [--shard i/n] [--settings ...]
    python tools/relation_extraction/support.py score <frames.jsonl> [...] --out <summary.json>

``run`` decides every frame of the split whose support list fits its instances (``measure.consistent``) in six
settings.  Regions: ``every`` = every hand-drawn instance mask, walls, floor and ceiling included, scored on every
labelled region (the literature's protocol, Silberman et al. "ground-truth regions"); ``drawn`` = the hand-drawn
masks of the objects alone (structure left to the engine's own structure layer, as on the robot), scored on the
objects; ``detector`` = the product detector's masks after the product's input stage (matched to the drawn
objects at mask IoU >= 0.5), scored on the matched objects.  Depth: the Kinect's raw depth or the labelled set's
in-painted depth.  Engines: srm-v4, srm-v3, and the box-rule baselines of
the series (srm-v1: the image-plane "on" of ``papers/01-real-time-spatial-relations``; srm-v2: the same with a
median-depth gap); with ``--ablate`` srm-v4 and srm-v3 and srm-v4 with each of its changes that can move a support edge
off in turn, without the box rules.  Per frame and setting it stores, for every engine, the counts of supported regions,
regions given a holder, right holders and right holders with the right type (from below / from behind), over every
holder and over measured holders alone.  ``score`` turns them into rates with 95 % bootstrap intervals over frames, and
paired differences srm-v4 - other on the same frames.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from cognitus_spatial.detection import relation_objects
from common import (K_NYU, STRUCTURE, Labelled, bootstrap, box_of, consistent, frame_list, git_commit,
                    load_detections, match, nyu_split, paired_bootstrap, physical_engines,
                    support_rows, write_json)

BOX_ENGINES = ("srm-v1", "srm-v2")
# the srm-v4 changes that can move a support edge (the rest act on the point relations and occlusion only)
SUPPORT_CHANGES = ("slope_normals", "edge_band", "slope_cores", "slope_visibility", "points", "floor_up",
                   "ground_consensus", "robust_base", "physical_tops", "centroid_contact", "surround_depth",
                   "beneath_not_occluder")
SETTINGS = ["every/raw", "every/filled", "drawn/raw", "detector/raw", "drawn/filled", "detector/filled"]


def box_holders(name: str, depth: np.ndarray, masks: List[np.ndarray], boxes: List[List[float]]):
    """holder(o) for a box engine: the object its "on" points at (the largest when several), else the floor."""
    from cognitus_spatial.detection import Detection
    from cognitus_spatial.engines import engine
    K = K_NYU
    pipe = engine(name).pipeline("nyu_kinect", intrinsics=(K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
    frame = pipe.process(None, depth, detections=[Detection("object", 1.0, tuple(b), m) for b, m in zip(boxes, masks)])
    area = [float(m.sum()) for m in masks]
    held: Dict[int, int] = {}
    for e in frame.relations:
        if e.label == "on_refined" and (e.src_idx not in held or area[e.dst_idx] > area[held[e.src_idx]]):
            held[e.src_idx] = e.dst_idx
    return lambda o: (held[o] + 1, "below") if o in held else (0, "below")


def physical_holders(scene, measured_only: bool):
    def holder(o: int) -> Optional[Tuple[int, str]]:
        if scene.forest is None:
            return None
        e = scene.forest.edges.get(o + 1)
        if e is None or (measured_only and not e.measured):
            return None
        floor = e.holder in scene.forest.ground or e.holder < 0
        return (0 if floor else e.holder, e.type)
    return holder


def score_rows(rows: np.ndarray, names: List[str], to_object: Dict[int, int], holder, holder_instance,
               structure: bool = False, path=None) -> Counter:
    """Counts over the labelled regions that have an object in this run (``to_object``: instance index -> object
    index): rows, decided, right holder, right holder and type.  ``holder(o)`` gives (holder region or 0 for the
    floor, type); ``holder_instance(region)`` the annotated instance the holder region is (an object through its
    match, a structure surface such as a wall by the instance it mostly covers), -1 for none.  Without
    ``structure`` only objects count (wall, floor and ceiling regions left out); with it every labelled region,
    as Silberman et al. score: a floor region (type 0, "is ground") is right when the engine roots it on the
    ground.  With ``path(o)`` (the deciding test of object o's edge) the counts are also kept per test
    (``<test>|rows``, ``<test>|right``, ``<test>|right_type``)."""
    floor = {i for i, name in enumerate(names) if name == "floor"}
    c = Counter()
    for s, t, kind in rows:
        if t < 0 or (s - 1) not in to_object:
            continue
        if not structure and (kind == 0 or names[s - 1] in STRUCTURE):
            continue
        c["rows"] += 1
        got = holder(to_object[s - 1])
        if got is None:
            continue
        c["decided"] += 1
        h, typ = got
        inst = -1 if h == 0 else holder_instance(h)
        if kind == 0:
            right = right_type = h == 0 and typ == "ground"
        else:
            right = (h == 0 or inst in floor) if names[t - 1] == "floor" else inst == t - 1
            right_type = right and typ == ("below" if kind == 1 else "behind")
        c["right"] += int(right)
        c["right_type"] += int(right_type)
        if path is not None:
            test = path(to_object[s - 1])
            c[f"{test}|rows"] += 1
            c[f"{test}|right"] += int(right)
            c[f"{test}|right_type"] += int(right_type)
    return c


def edge_path(scene):
    """o -> the deciding test of object o's support edge ("none" without one)."""
    def path(o: int) -> str:
        e = scene.forest.edges.get(o + 1) if scene.forest is not None else None
        return e.path if e is not None else "none"
    return path


def region_instances(scene, object_instance: Dict[int, int], instance_grid: np.ndarray):
    """region id -> annotated instance: an object region through ``object_instance`` (object index -> instance),
    a structure region by the instance under most of its grid cells (at least a third of them)."""
    cache: Dict[int, int] = {}

    def of(h: int) -> int:
        if h not in cache:
            regions = scene.regions
            if regions is None or h <= regions.n_objects:
                cache[h] = object_instance.get(h - 1, -1)
            else:
                under = instance_grid[regions.labels == h]
                under = under[under >= 0]
                if under.size:
                    vals, counts = np.unique(under, return_counts=True)
                    k = int(np.argmax(counts))
                    cache[h] = int(vals[k]) if counts[k] * 3 >= (regions.labels == h).sum() else -1
                else:
                    cache[h] = -1
        return cache[h]
    return of


def run(a) -> None:
    data = Labelled(a.nyu)
    rows_all = support_rows(a.support)
    frames = frame_list(a.frames, data.n) or (nyu_split(a.splits)[a.split] if a.split != "all" else
                                               list(range(data.n)))
    if a.only:
        keep = set(json.loads(a.only.read_text()))
        frames = [k for k in frames if k in keep]
    shard, shards = (int(v) for v in a.shard.split("/"))
    frames = frames[shard::shards]
    engines = physical_engines(SUPPORT_CHANGES if a.ablate else ())
    from cognitus_spatial.profiles import physical
    config = physical("nyu_kinect")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.out.exists():
        done = {json.loads(line)["frame"] for line in a.out.read_text().splitlines() if line.strip()}
    t0 = time.perf_counter()
    with open(a.out, "a") as out:
        for n, k in enumerate(frames):
            if k in done:
                continue
            inst, names = data.instances(k)
            rows = rows_all[k]
            if not consistent(rows, names) or (a.verified and not (rows[:, 2] == 0).any()):
                continue
            objects = [i for i, name in enumerate(names) if name not in STRUCTURE and inst[i].any()]
            drawn = [inst[i] for i in objects]
            dets = relation_objects(load_detections(a.dets / f"frame_{k:04d}.npz"))
            det_masks = [d.mask for d in dets]
            pairing = match(det_masks, drawn)                    # detection -> drawn object index
            every = [i for i in range(len(inst)) if inst[i].any()]
            regions = {"every": ([inst[i] for i in every], [box_of(inst[i]) for i in every],
                                 {i: c for c, i in enumerate(every)}),
                       "drawn": (drawn, [box_of(m) for m in drawn], {i: c for c, i in enumerate(objects)}),
                       "detector": (det_masks, [list(d.bbox) for d in dets],
                                    {objects[c]: d for d, c in pairing.items()})}
            instance_map = np.full(inst[0].shape, -1, np.int64)
            for i, m in enumerate(inst):
                instance_map[m] = i
            record = {"frame": k, "scene": data.scenes[k], "instances_supported": int(sum(
                1 for s, t, kind in rows if t >= 0 and kind != 0 and names[s - 1] not in STRUCTURE)),
                "results": {}}
            for depth_kind in ("raw", "filled"):
                depth = data.depth(k, depth_kind)
                for region_kind, (masks, boxes, to_object) in regions.items():
                    key = f"{region_kind}/{depth_kind}"
                    if not masks or key not in a.settings:
                        continue
                    res = record["results"][key] = {}
                    object_instance = {o: i for i, o in to_object.items()}
                    for name, analyse in engines.items():
                        scene = analyse(depth, K_NYU, masks, boxes, config)
                        grid = scene.regions.labels.shape if scene.regions is not None else instance_map.shape
                        step = -(-instance_map.shape[0] // grid[0])
                        holder_instance = region_instances(scene, object_instance,
                                                           instance_map[::step, ::step][:grid[0], :grid[1]])
                        for scope in ("all", "measured"):
                            res[f"{name}/{scope}"] = dict(score_rows(
                                rows, names, to_object, physical_holders(scene, scope == "measured"), holder_instance,
                                region_kind == "every", edge_path(scene) if scope == "all" else None))
                    for name in BOX_ENGINES if not a.ablate else ():
                        res[f"{name}/all"] = dict(score_rows(rows, names, to_object,
                                                             box_holders(name, depth, masks, boxes),
                                                             lambda h: object_instance.get(h - 1, -1),
                                                             region_kind == "every"))
            out.write(json.dumps(record) + "\n")
            out.flush()
            if n % 20 == 0:
                print(f"{n}/{len(frames)} frames, {time.perf_counter() - t0:.0f} s", flush=True)


def score(a) -> None:
    records = [json.loads(line) for f in a.frames_file for line in f.read_text().splitlines() if line.strip()]
    per = defaultdict(lambda: defaultdict(list))         # setting/engine/scope -> counter -> per-frame values
    for r in records:
        for setting, res in r["results"].items():
            for run, c in res.items():
                for what in ("rows", "decided", "right", "right_type"):
                    per[f"{setting}/{run}"][what].append(c.get(what, 0))
    paths = defaultdict(Counter)                          # setting/engine -> per-test totals
    for r in records:
        for setting, res in r["results"].items():
            for run, c in res.items():
                for k, v in c.items():
                    if "|" in k:
                        paths[f"{setting}/{run.rsplit('/', 1)[0]}"][k] += v
    summary = {"frames": len(records), "commit": git_commit(), "rates": {}, "paired": {}, "paths": {}}
    for key, c in sorted(paths.items()):
        tests = sorted({k.split("|")[0] for k in c})
        summary["paths"][key] = {t: {"rows": c[f"{t}|rows"], "right": c[f"{t}|right"],
                                     "right_type": c[f"{t}|right_type"],
                                     "precision": c[f"{t}|right"] / c[f"{t}|rows"] if c[f"{t}|rows"] else None}
                                 for t in tests}
    for key, c in sorted(per.items()):
        acc = bootstrap(c["right"], c["rows"])
        summary["rates"][key] = {
            "rows": int(sum(c["rows"])), "decided": int(sum(c["decided"])),
            "accuracy": acc, "accuracy_type": bootstrap(c["right_type"], c["rows"]),
            "coverage": bootstrap(c["decided"], c["rows"]),
            "precision": bootstrap(c["right"], c["decided"])}
    for key in per:
        setting, run, scope = key.rsplit("/", 2)
        if run == "srm-v4" or not (run.startswith("srm-v") and f"{setting}/srm-v4/{scope}" in per):
            continue
        a_, b_ = per[f"{setting}/srm-v4/{scope}"], per[key]
        if a_["rows"] != b_["rows"]:
            continue
        summary["paired"][f"{setting}/srm-v4-minus-{run}/{scope}"] = {
            "accuracy": paired_bootstrap(a_["right"], b_["right"], a_["rows"]),
            "accuracy_type": paired_bootstrap(a_["right_type"], b_["right_type"], a_["rows"])}
    write_json(a.out, summary)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("run")
    r.add_argument("--nyu", type=Path, required=True)
    r.add_argument("--support", type=Path, required=True)
    r.add_argument("--splits", type=Path, required=True)
    r.add_argument("--dets", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--split", choices=("test", "train", "all"), default="test")
    r.add_argument("--frames", default="")
    r.add_argument("--ablate", action="store_true")
    r.add_argument("--shard", default="0/1", help="i/n: every n-th frame from the i-th (parallel runs)")
    r.add_argument("--settings", nargs="+", default=SETTINGS, choices=SETTINGS, help="regions/depth to run")
    r.add_argument("--only", type=Path, help="a JSON list of frames: run only these (of the split)")
    r.add_argument("--verified", action="store_true",
                   help="only frames whose labels name the floor (a type-0 row) and put every such row on a floor "
                        "instance: the index-verified frames (454 of the 654 test frames)")
    s = sub.add_parser("score")
    s.add_argument("frames_file", type=Path, nargs="+")
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    run(a) if a.mode == "run" else score(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
