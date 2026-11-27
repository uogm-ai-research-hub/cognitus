"""E2: directional and depth relations on SpatialRGPT-Bench and CV-Bench 3D (pre-registered:
``papers/03-selective-relation-extraction``).

    python tools/relation_extraction/benchmarks.py images --data <dir> --out <paths.txt>
    python tools/relation_extraction/benchmarks.py geometry --data <dir> --dets <dir of detect.py images> \\
        --out <geometry.jsonl>
    python tools/relation_extraction/benchmarks.py score <geometry.jsonl> --data <dir> --out <summary.json>

``data`` holds ``SpatialRGPT-Bench_v1.json``, ``test_3d.jsonl``, the unpacked ``SUNRGBD/`` and the Hypersim frames
the questions use (``hypersim.py fetch``).  ``images`` lists
the frames the questions use (for ``detect.py images``); ``geometry`` decides every question's regions with srm-v4
and srm-v3 in each setting and stores the relation states and the measured quantities, without reading an answer;
``score`` applies the pre-registered read-out.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

import hypersim
from cognitus_spatial.detection import relation_objects
from common import git_commit, load_detections, physical_engines, write_json

RELATIONS = {"above", "below", "left", "right", "behind", "front"}
SOURCES = {"SUNRGBD": "sun", "Omni3D_SUNRGBD": "sun", "hypersim": "hypersim", "Omni3D_Hypersim": "hypersim"}
NOISE = (0.0011, 0.0016)                   # srm-v4's default depth noise law (PhysicalConfig.noise)
EPS = 0.05


# --------------------------------------------------------------------------- questions and frames
def questions(data: Path) -> List[dict]:
    qs = []
    for x in json.loads((data / "SpatialRGPT-Bench_v1.json").read_text()):
        cat = x["qa_info"]["category"]
        if x["image_info"]["dataset"] in SOURCES and cat.split("_")[0] in RELATIONS:
            qs.append(dict(bench="srgpt", id=x["id"], cat=cat, source=SOURCES[x["image_info"]["dataset"]],
                           img=x["image_info"]["file_path"].replace("//", "/"),
                           boxes=[[float(v) for v in b] for b in x["bbox"]], rle=x["rle"]))
    for line in (data / "test_3d.jsonl").read_text().splitlines():
        x = json.loads(line)
        if x["source_dataset"] in SOURCES:
            qs.append(dict(bench="cvb", id=x["filename"], cat=x["task"], source=SOURCES[x["source_dataset"]],
                           img=x["source_filename"].replace("//", "/"),
                           boxes=[[float(v) for v in b] for b in x["bbox"]], rle=None))
    return qs


def decode_rle(rle: dict) -> np.ndarray:
    """COCO compressed RLE (pycocotools' string form: 6-bit chunks, delta-coded counts, column-major)."""
    h, w = rle["size"]
    counts, s, p = [], rle["counts"], 0
    while p < len(s):
        x, k, more = 0, 0, True
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and c & 0x10:
                x |= -1 << (5 * k)
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    flat = np.zeros(h * w, bool)
    pos = 0
    for n, c in enumerate(counts):
        if n % 2:
            flat[pos:pos + c] = True
        pos += c
    return flat.reshape((w, h)).T


def sun_frame(data: Path, image: str) -> dict:
    """A SUN RGB-D frame by its image path: colour, measured and hole-filled depth (m, holes NaN), intrinsics."""
    import cv2
    folder = data / image.split("/image/")[0]

    def depth(sub: str) -> Optional[np.ndarray]:
        files = sorted((folder / sub).glob("*.png"))
        if not files:
            return None
        raw = cv2.imread(str(files[0]), cv2.IMREAD_UNCHANGED).astype(np.uint16)
        d = (((raw >> 3) | (raw << 13)) & 0xFFFF).astype(np.float32) / 1000.0     # the SUN toolbox's decoding
        d[~(d > 0)] = np.nan
        return d
    K = np.array([float(v) for v in (folder / "intrinsics.txt").read_text().split()][:9]).reshape(3, 3)
    return {"measured": depth("depth"), "filled": depth("depth_bfx"), "K": K}


def box_mask(b: List[float], shape) -> np.ndarray:
    m = np.zeros(shape, bool)
    x0, y0 = int(math.floor(max(0.0, b[0]))), int(math.floor(max(0.0, b[1])))
    x1, y1 = int(math.ceil(min(shape[1], b[2]))), int(math.ceil(min(shape[0], b[3])))
    m[y0:y1, x0:x1] = True
    return m


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def matched(dets, boxes) -> Dict[int, int]:
    """Given box -> detection by box IoU >= 0.5, greedily from the best pair."""
    pairs = sorted(((box_iou(d.bbox, b), i, k) for i, d in enumerate(dets) for k, b in enumerate(boxes)),
                   reverse=True)
    out, used = {}, set()
    for iou, i, k in pairs:
        if iou < 0.5:
            break
        if k not in out and i not in used:
            out[k] = i
            used.add(i)
    return out


# --------------------------------------------------------------------------- measured quantities
def summary(o, mask: np.ndarray) -> dict:
    ys, xs = np.nonzero(mask)
    s = {"px": [float(xs.mean()), float(ys.mean())] if ys.size else None, "n": 0}
    if o is not None:
        r = np.linalg.norm(o.P, axis=1)
        s.update(n=int(len(o.P)), tc=float(o.tc), hmed=float(np.median(o.h)),
                 rq=[float(v) for v in np.quantile(r, [0.05, 0.95])], rmed=float(np.median(r)),
                 zmed=float(np.median(o.P[:, 2])))
    return s


def surface_distance(a, b) -> float:
    """srm-v4's near statistic at any range: the k-th smallest nearest-neighbour distance between the 2-cm thinned
    point sets, k = max(3, ceil(1 % of the smaller))."""
    from scipy.spatial import cKDTree
    s, t = (a, b) if len(a.S) <= len(b.S) else (b, a)
    k = min(max(3, int(math.ceil(0.01 * len(s.S)))), len(s.S))
    d, _ = cKDTree(t.S).query(s.S, k=1)
    return float(np.partition(d, k - 1)[k - 1])


def tolerance(z: float) -> float:
    return max(EPS, 2.0 * (NOISE[0] + NOISE[1] * z * z)) if math.isfinite(z) else EPS


def geometry_of(scene, masks) -> dict:
    rel = scene.relations
    n = len(masks)
    states = {f"{label}/{i}{j}": int(rel.state[label][i, j]) for label in ("above", "below", "left_of", "right_of",
                                                                           "in_front_of", "behind")
              for i in range(n) for j in range(n) if i != j}
    out = {"obj": [summary(o, m) for o, m in zip(scene.objects, masks)], "states": states, "gravity":
           scene.gravity_source}
    objs = scene.objects
    if n == 3 and all(o is not None for o in objs):
        out["dist"] = [surface_distance(objs[0], objs[2]), surface_distance(objs[1], objs[2])]
    return out


def work(item) -> List[dict]:
    data, dets_dir, image, qs = item
    from cognitus_spatial.profiles import physical
    config = physical("nyu_kinect")
    f = sun_frame(data, image) if image.startswith("SUNRGBD/") else hypersim.frame(data, image)
    shape = f["measured"].shape
    dets = relation_objects(load_detections(dets_dir / (image.lstrip("/").replace("/", "__") + ".npz")))
    engines = physical_engines()
    out = []
    for q in qs:
        given = ([decode_rle(r) for r in q["rle"]] if q["rle"] is not None else
                 [box_mask(b, shape) for b in q["boxes"]])
        m = matched(dets, q["boxes"])
        detector = [dets[m[k]].mask if k in m else given[k] for k in range(len(given))]
        rec = {k: q[k] for k in ("bench", "id", "cat", "source", "img")}
        rec.update(covered=len(m) == len(given), sensor=image.split("/")[1], res={})
        for depth_kind in ("measured", "filled"):
            depth = f[depth_kind]
            if depth is None:
                continue
            for region_kind, masks in (("given", given), ("detector", detector)):
                boxes = [[float(v) for v in _bbox(mk)] for mk in masks]
                for name, analyse in engines.items():
                    scene = analyse(depth, f["K"], masks, boxes, config)
                    rec["res"][f"{region_kind}/{depth_kind}/{name}"] = geometry_of(scene, masks)
        out.append(rec)
    return out


def _bbox(mask: np.ndarray):
    rows, cols = np.nonzero(mask)
    if not rows.size:
        return [0.0, 0.0, 1.0, 1.0]
    return [cols.min(), rows.min(), cols.max() + 1, rows.max() + 1]


# --------------------------------------------------------------------------- the read-out
POS = ("Yes", "Correct", "Indeed", "That is True")
NEG = ("No", "Incorrect", "That is False", "Actually", "In fact")


def answer_key(data: Path) -> Dict[str, object]:
    key = {}
    for x in json.loads((data / "SpatialRGPT-Bench_v1.json").read_text()):
        cat = x["qa_info"]["category"]
        if cat.split("_")[0] not in RELATIONS:
            continue
        a = x["conversations"][1]["value"].strip()
        if cat.endswith("predicate"):
            yes, no = a.startswith(POS), a.startswith(NEG)
            if yes == no:
                raise ValueError(f"unparsed answer {x['id']}: {a!r}")
            key[x["id"]] = "yes" if yes else "no"
        else:
            named = {k for k in ("0", "1") if f"Region [{k}]" in a}
            if len(named) != 1:
                raise ValueError(f"unparsed answer {x['id']}: {a!r}")
            key[x["id"]] = int(named.pop())
    for line in (data / "test_3d.jsonl").read_text().splitlines():
        x = json.loads(line)
        key[x["filename"]] = {"(A)": 0, "(B)": 1}[x["answer"]]
    return key


TRUE = 1


def read_srgpt(cat: str, g: dict):
    """(selective answer or None, forced answer)."""
    rel, form = cat.split("_")
    label = {"above": "above", "below": "below", "left": "left_of", "right": "right_of", "front": "in_front_of",
             "behind": "behind"}[rel]
    o = g["obj"]
    st = g["states"]
    if all(x["n"] for x in o):
        if rel in ("left", "right"):
            first = (o[0]["tc"] < o[1]["tc"]) == (rel == "left")
        elif rel in ("above", "below"):
            first = (o[0]["hmed"] > o[1]["hmed"]) == (rel == "above")
        else:
            first = (o[0]["rmed"] < o[1]["rmed"]) == (rel == "front")
    else:
        a, b = o[0]["px"], o[1]["px"]
        first = {"left": a[0] < b[0], "right": a[0] > b[0], "above": a[1] < b[1], "below": a[1] > b[1],
                 "front": True, "behind": False}[rel]
    if form == "predicate":
        s = st.get(f"{label}/01")
        sel = None if s is None or s not in (0, 1) else ("yes" if s == TRUE else "no")
        return sel, "yes" if first else "no"
    if st.get(f"{label}/01") == TRUE:
        sel = 0
    elif st.get(f"{label}/10") == TRUE:
        sel = 1
    else:
        sel = None
    return sel, 0 if first else 1


def read_cvb(cat: str, g: dict):
    o = g["obj"]
    if not all(x["n"] for x in o):
        return None, 0
    if cat == "Depth":
        A, B = o[0]["rq"], o[1]["rq"]
        tol = tolerance(max(o[0]["zmed"], o[1]["zmed"]))
        if A[0] < B[0] - tol and A[1] < B[1] - tol:
            sel = 0
        elif B[0] < A[0] - tol and B[1] < A[1] - tol:
            sel = 1
        else:
            sel = None
        return sel, 0 if o[0]["rmed"] <= o[1]["rmed"] else 1
    d0, d1 = g["dist"]
    tol = tolerance(max(x["zmed"] for x in o))
    sel = 0 if d0 < d1 - tol else 1 if d1 < d0 - tol else None
    return sel, 0 if d0 <= d1 else 1


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return [float("nan")] * 3
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [p, c - h, c + h]


def family(bench: str, cat: str) -> str:
    if bench == "cvb":
        return cat
    return {"above": "above/below", "below": "above/below", "left": "left/right", "right": "left/right",
            "behind": "behind/front", "front": "behind/front"}[cat.split("_")[0]]


def score(a) -> None:
    key = answer_key(a.data)
    tally = defaultdict(Counter)
    for line in a.geometry.read_text().splitlines():
        r = json.loads(line)
        truth = key[r["id"]]
        for setting, g in r["res"].items():
            sel, forced = (read_srgpt if r["bench"] == "srgpt" else read_cvb)(r["cat"], g)
            for grp in (family(r["bench"], r["cat"]), "all"):
                c = tally[f"{r['bench']}/{r['source']}/{setting}/{grp}"]
                c["n"] += 1
                c["forced_right"] += forced == truth
                c["answered"] += sel is not None
                c["answered_right"] += sel is not None and sel == truth
                c["covered"] += r["covered"]
                c["covered_forced_right"] += r["covered"] and forced == truth
    rates = {}
    for k, c in sorted(tally.items()):
        rates[k] = {"n": c["n"], "forced": wilson(c["forced_right"], c["n"]),
                    "selective": wilson(c["answered_right"], c["answered"]),
                    "coverage": wilson(c["answered"], c["n"]),
                    "detector_covered": c["covered"], "forced_on_covered": wilson(c["covered_forced_right"],
                                                                                   c["covered"])}
    write_json(a.out, {"commit": git_commit(), "rates": rates})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=("images", "geometry", "score"))
    ap.add_argument("geometry", type=Path, nargs="?")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--dets", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    if a.mode == "images":
        a.out.write_text("\n".join(sorted({q["img"] for q in questions(a.data)})) + "\n")
        return 0
    if a.mode == "score":
        score(a)
        return 0
    by = defaultdict(list)
    for q in questions(a.data):
        by[q["img"]].append(q)
    items = [(a.data, a.dets, img, qs) for img, qs in sorted(by.items())]
    with Pool(a.workers) as pool, open(a.out, "w") as out:
        for n, recs in enumerate(pool.imap_unordered(work, items)):
            for r in recs:
                out.write(json.dumps(r) + "\n")
            if n % 25 == 0:
                print(f"{n}/{len(items)} frames", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
