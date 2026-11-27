"""Offline measurement of srm-v4 on the 1,449 NYU Depth V2 labelled frames (run on the robot).

    python tools/srm_v4/measure.py fetch --dir <nyu>
    python tools/srm_v4/measure.py detect --nyu <nyu>/nyu_depth_v2_labeled.mat --out <out>/nyu_dets
    python tools/srm_v4/measure.py run --nyu <nyu>/nyu_depth_v2_labeled.mat \\
        --support <nyu>/support_labels.mat --dets <out>/nyu_dets --out <out>/srm4_measure.json

``fetch`` downloads the labelled set and the support labels of Silberman et al. (ECCV 2012) from the official
server and records their sha256 (the server publishes none).  ``detect`` runs the product detector (YOLOE-26
prompt-free) on every RGB image and keeps every detection; ``run`` reads them through the product's input stage
(:func:`cognitus_spatial.detection.relation_objects`) and decides on the Kinect's raw depth, as the robot does
(``--depth filled``: the labelled set's in-painted depth).

``run`` decides every frame twice per contestant, once on the detector's masks and once on the hand-drawn instance
masks (the NYU toolbox's ``get_instance_masks`` order; wall, floor and ceiling are structure, not objects), and
compares:

* **contestants**: srm-v3, and srm-v4 with each object point set (``core``: its own depth layer, the lead
  candidate; ``witness``: the mask without mixed pixels at depth edges; ``ring``: the depth-owned mask ring;
  ``mask``: srm-v3's plain mask);
* **all 13 relations**: on the detections matched to an instance (mask IoU >= 0.5), each decision from the
  detector's masks against the same contestant's decision from the hand-drawn masks, and against srm-v3's from the
  hand-drawn masks (the frozen definition): agreement among definite decisions, and coverage;
* **support**: against the NYU human support labels (consistent frames only: every floor row on a floor
  instance), the holder of every matched supported object: right holder (and type), on all edges and on measured
  edges alone; for srm-v4 (core) also with the support prior (``support_prior.py``: a holder of a kind people do
  not see the object's kind on is held back, statistics without the frame's own recording) as ``srm-v4/core+kinds``;
* **guard bands**: a definite decision whose measured value lies within a band of its threshold becomes
  UNKNOWN, in two forms: fixed margins, and margins of twice the depth noise at the pair's depth; reported as the
  wrong decisions removed against the right ones lost (yardstick: the hand-drawn masks);
* a sample of disagreeing pairs with the objects' class names, for review.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests

REPO = Path(__file__).resolve().parents[2]
NYU = "http://horatio.cs.nyu.edu/mit/silberman"
FILES = {"nyu_depth_v2_labeled.mat": f"{NYU}/nyu_depth_v2/nyu_depth_v2_labeled.mat",
         "support_labels.mat": f"{NYU}/indoor_seg_sup/support_labels.mat"}
STRUCTURE = {"wall", "floor", "ceiling"}
IOU_MATCH = 0.5
POINT_SETS = ("core", "witness", "ring", "mask")
K_NYU = np.array([[5.1885790117450188e02, 0, 3.2558244941119034e02],
                  [0, 5.1946961112127485e02, 2.5373616633400465e02], [0, 0, 1.0]])
# label: (threshold, fixed band) of the measured value a guard band reads (above / in_front_of carry one on TRUE)
GUARDED = {"near": (0.5, 0.05), "above": (0.05, 0.02), "in_front_of": (0.05, 0.02), "left_of": (3.0, 1.0),
           "occludes": (0.5, 0.1)}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def fetch(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    record = {}
    for name, url in FILES.items():
        out = folder / name
        if not out.exists():
            print(f"fetching {url} ...", flush=True)
            part = out.with_name(name + ".part")
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(part, "wb") as f:
                    for block in r.iter_content(1 << 22):
                        f.write(block)
            part.rename(out)
        record[name] = {"url": url, "sha256": sha256(out), "bytes": out.stat().st_size}
        print(name, record[name]["sha256"])
    (folder / "sources.json").write_text(json.dumps(record, indent=1))


# --------------------------------------------------------------------------- the labelled set
class Labelled:
    """The NYU Depth V2 labelled set (MATLAB v7.3 / HDF5), one frame at a time."""

    def __init__(self, path: Path):
        import h5py
        self.f = h5py.File(path, "r")
        self.names = ["".join(map(chr, self.f[ref][:].ravel())) for ref in self.f["names"][0]]
        self.scenes = ["".join(map(chr, self.f[ref][:].ravel())) for ref in self.f["scenes"][0]]
        self.n = self.f["depths"].shape[0]

    def rgb(self, k: int) -> np.ndarray:
        return np.array(self.f["images"][k]).transpose(2, 1, 0)

    def depth(self, k: int, kind: str = "raw") -> np.ndarray:
        """Frame k's depth in metres: ``raw`` the Kinect's measurement projected to the colour camera (holes NaN; the
        robot's kind of input), ``filled`` the labelled set's in-painted depth."""
        d = np.array(self.f[{"raw": "rawDepths", "filled": "depths"}[kind]][k]).T.astype(np.float32)
        d[~(d > 0)] = np.nan
        return d

    def instances(self, k: int) -> Tuple[List[np.ndarray], List[str]]:
        """Every instance mask in the toolbox's order (unique (label, instance) pairs, (0, 0) left out) and its
        class name ('' for label 0)."""
        labels = np.array(self.f["labels"][k]).T.astype(np.int64)
        inst = np.array(self.f["instances"][k]).T.astype(np.int64)
        pairs = np.unique(np.stack([labels.ravel(), inst.ravel()], axis=1), axis=0)
        pairs = pairs[pairs.sum(axis=1) != 0]
        masks = [(labels == a) & (inst == b) for a, b in pairs]
        return masks, [self.names[a - 1] if a > 0 else "" for a, _ in pairs]


def support_rows(path: Path) -> List[np.ndarray]:
    from scipy.io import loadmat
    cells = loadmat(path)["supportLabels"]
    return [np.asarray(cells[k, 0], np.int64).reshape(-1, 3) for k in range(cells.shape[0])]


def consistent(rows: np.ndarray, names: Sequence[str]) -> bool:
    """The support list fits this frame's instances: every index exists and every floor row is on a floor."""
    if len(rows) and (rows[:, 0].max() > len(names) or rows[:, 1].max() > len(names)):
        return False
    return all(names[s - 1] == "floor" for s, _, t in rows if t == 0)


# --------------------------------------------------------------------------- detections
def detect(nyu: Path, out: Path, frames: Sequence[int], detector_path: str, confidence: float) -> None:
    import cv2

    from cognitus_spatial import INDOOR_VOCABULARY, Detector
    data = Labelled(nyu)
    detector = Detector(detector_path, vocabulary=list(INDOOR_VOCABULARY), confidence=confidence)
    out.mkdir(parents=True, exist_ok=True)
    for k in frames:
        bgr = cv2.cvtColor(data.rgb(k), cv2.COLOR_RGB2BGR)
        dets = [d for d in detector(bgr) if d.mask is not None and d.mask.any()]
        np.savez_compressed(out / f"frame_{k:04d}.npz",
                            masks=np.array([np.packbits(d.mask) for d in dets]).reshape(len(dets), -1),
                            boxes=np.array([d.bbox for d in dets], float).reshape(-1, 4),
                            labels=np.array([d.label for d in dets]), conf=np.array([d.confidence for d in dets]),
                            shape=np.array(bgr.shape[:2]))
        if k % 50 == 0:
            print(f"frame {k}: {len(dets)} detections", flush=True)


def stored(dets: Path, k: int) -> Tuple[List[np.ndarray], list, List[str]]:
    """Frame k's stored detections as the product hands them to a relation engine: masks, boxes and names."""
    from cognitus_spatial.detection import Detection, relation_objects
    path = dets / f"frame_{k:04d}.npz"
    f = np.load(path)
    if "conf" not in f.files:
        raise SystemExit(f"{path}: stored without confidences, which the input stage needs: run detect again")
    H, W = (int(v) for v in f["shape"])
    found = relation_objects([Detection(str(label), float(c), tuple(float(v) for v in box),
                                        np.unpackbits(m)[:H * W].reshape(H, W).astype(bool))
                              for label, c, box, m in zip(f["labels"], f["conf"], f["boxes"], f["masks"])])
    return [d.mask for d in found], [list(d.bbox) for d in found], [d.label for d in found]


def box_of(mask: np.ndarray) -> List[float]:
    rows, cols = np.nonzero(mask)
    return [float(cols.min()), float(rows.min()), float(cols.max() + 1), float(rows.max() + 1)]


def match(det: Sequence[np.ndarray], clean: Sequence[np.ndarray]) -> Dict[int, int]:
    """Detection -> instance by mask IoU >= IOU_MATCH, greedily from the best pair."""
    scores = []
    for i, a in enumerate(det):
        for j, b in enumerate(clean):
            inter = int((a & b).sum())
            if inter:
                iou = inter / float((a | b).sum())
                if iou >= IOU_MATCH:
                    scores.append((iou, i, j))
    out, used = {}, set()
    for _, i, j in sorted(scores, reverse=True):
        if i not in out and j not in used:
            out[i] = j
            used.add(j)
    return out


# --------------------------------------------------------------------------- contestants
def contestants():
    from cognitus_spatial import srm3, srm4
    runs = {"srm-v3": lambda d, K, m, b, c, g: srm3.analyse(d, K, m, b, c, g)}
    for points in POINT_SETS:
        options = srm4.Options(points=points)
        runs[f"srm-v4/{points}"] = (lambda o: lambda d, K, m, b, c, g: srm4.analyse(d, K, m, b, c, options=o))(options)
    return runs


# --------------------------------------------------------------------------- yardsticks
def holder_of(scene, k: int, measured_only: bool) -> Optional[Tuple[int, str]]:
    """(holder region, type) of object region k (holder 0 = the floor), None when undecided."""
    if scene.forest is None:
        return None
    e = scene.forest.edges.get(k)
    if e is None or (measured_only and not e.measured):
        return None
    floor = e.holder in scene.forest.ground or e.holder < 0
    return (0 if floor else e.holder, e.type)


def support_score(rows: np.ndarray, names: Sequence[str], to_object: Dict[int, int], holders, tally: Counter,
                  key: str) -> None:
    """Score holders against the support rows.  ``to_object``: instance index (0-based) -> object index of the
    run; ``holders(object) -> (holder region or 0, type) or None``."""
    for s, t, kind in rows:
        if t < 0 or kind == 0 or names[s - 1] in STRUCTURE or (s - 1) not in to_object:
            continue
        got = holders(to_object[s - 1])
        tally[f"{key}/rows"] += 1
        if got is None:
            tally[f"{key}/undecided"] += 1
            continue
        holder, typ = got
        if t == 0 or names[t - 1] == "floor":
            right = holder == 0
        else:
            right = (t - 1) in to_object and holder == to_object[t - 1] + 1
        tally[f"{key}/right_holder"] += right
        tally[f"{key}/right_type"] += right and typ == ("below" if kind == 1 else "behind")


def guard(state: int, value: float, label: str, depth: float, form: str) -> int:
    from cognitus_spatial.physical_relations import UNKNOWN
    threshold, fixed = GUARDED[label]
    if state == UNKNOWN or not math.isfinite(value):
        return state
    if form == "fixed":
        band = fixed
    elif label in ("near", "above", "in_front_of"):
        band = 2.0 * (0.0011 + 0.0016 * depth * depth)
    elif label == "left_of":
        band = 2.0 * math.degrees(2.0 / K_NYU[0, 0])           # two pixels of bearing
    else:
        band = fixed
    return UNKNOWN if abs(value - threshold) < band else state


def run(nyu: Path, support: Path, dets: Path, frames: Sequence[int], n_samples: int,
        depth_kind: str = "raw") -> dict:
    from cognitus_spatial import srm3
    from cognitus_spatial.physical_relations import LABELS, UNKNOWN
    from cognitus_spatial.profiles import physical
    from cognitus_spatial.vocabulary import KIND, SAME, vocabulary
    from support_prior import support_prior          # beside this script
    data = Labelled(nyu)
    rows_all = support_rows(support)
    prior, vocab = support_prior(), vocabulary()
    every_label = sorted(vocab.entries)

    @functools.lru_cache(maxsize=None)
    def class_kind(name: str) -> Optional[str]:
        hits = vocab.match(name, every_label) or []
        strong = [label for label, how in hits if how in (SAME, KIND)]
        return vocab.spoken(strong[0]) if strong else None

    def with_prior(holders, kinds, scene):
        """``holders`` with a holder of a kind people do not see the object's kind on held back (undecided)."""
        def held(o):
            got = holders(o)
            if got is None or got[0] == 0:
                return got
            a, b = kinds[o], kinds[got[0] - 1] if got[0] - 1 < len(kinds) else None
            return None if a and b and prior.withheld(a, b, exclude_scene=scene) else got
        return held
    config = physical("nyu_kinect")
    runs = contestants()
    agree = {name: defaultdict(Counter) for name in runs}
    guards = {name: defaultdict(Counter) for name in runs}
    support_tally = Counter()
    samples: List[dict] = []
    timing = defaultdict(list)
    n_frames = n_consistent = 0
    for k in frames:
        path = dets / f"frame_{k:04d}.npz"
        if not path.exists():
            continue
        depth = data.depth(k, depth_kind)
        inst, names = data.instances(k)
        objects = [i for i, name in enumerate(names) if name not in STRUCTURE and inst[i].any()]
        clean_masks = [inst[i] for i in objects]
        clean_boxes = [box_of(m) for m in clean_masks]
        det_masks, det_boxes, det_names = stored(dets, k)
        if not det_masks or not clean_masks:
            continue
        pairing = match(det_masks, clean_masks)              # detection -> clean object index
        rows = rows_all[k]
        ok_rows = consistent(rows, names)
        n_consistent += ok_rows
        inst_to_clean = {inst_i: c for c, inst_i in enumerate(objects)}
        inst_to_det = {objects[c]: d for d, c in pairing.items()}
        geometry = srm3.frame_geometry(depth, K_NYU, config)
        clean_v3 = None
        for name, analyse in runs.items():
            t = time.perf_counter()
            det = analyse(depth, K_NYU, det_masks, det_boxes, config, geometry)
            timing[name].append(time.perf_counter() - t)
            clean = analyse(depth, K_NYU, clean_masks, clean_boxes, config, geometry)
            if name == "srm-v3":
                clean_v3 = clean
            depth_of = [float(np.median(o.P[:, 2])) if o is not None else float("nan") for o in det.objects]
            for label in LABELS:
                for d1, c1 in pairing.items():
                    for d2, c2 in pairing.items():
                        if d1 == d2:
                            continue
                        sd = int(det.relations.state[label][d1, d2])
                        for ref_name, ref in (("own", clean), ("v3", clean_v3)):
                            sc = int(ref.relations.state[label][c1, c2])
                            tally = agree[name][f"{label}/{ref_name}"]
                            if sd == UNKNOWN or sc == UNKNOWN:
                                tally["unknown_det" if sd == UNKNOWN else "unknown_ref"] += 1
                            else:
                                tally["agree" if sd == sc else "disagree"] += 1
                                if sd != sc and ref_name == "own" and name == "srm-v4/core" and \
                                        len(samples) < 20 * n_samples:
                                    samples.append({"frame": k, "label": label, "a": det_names[d1],
                                                    "b": det_names[d2], "detector_masks": sd, "drawn_masks": sc})
                        if label in GUARDED and sd != UNKNOWN:
                            sc = int(clean.relations.state[label][c1, c2])
                            if sc == UNKNOWN:
                                continue
                            pair_depth = max(depth_of[d1], depth_of[d2])
                            for form in ("fixed", "noise"):
                                g = guard(sd, float(det.relations.value[label][d1, d2]), label, pair_depth, form)
                                c = guards[name][f"{label}/{form}"]
                                if g == UNKNOWN:
                                    c["removed_wrong" if sd != sc else "removed_right"] += 1
                                else:
                                    c["kept_wrong" if sd != sc else "kept_right"] += 1
            if ok_rows:
                for measured_only in (False, True):
                    suffix = "measured" if measured_only else "all"
                    det_holders = (lambda s, m: lambda o: holder_of(s, o + 1, m))(det, measured_only)
                    clean_holders = (lambda s, m: lambda o: holder_of(s, o + 1, m))(clean, measured_only)
                    support_score(rows, names, inst_to_det, det_holders, support_tally, f"{name}/detector/{suffix}")
                    support_score(rows, names, inst_to_clean, clean_holders, support_tally, f"{name}/drawn/{suffix}")
                    if name == "srm-v4/core":
                        scene = data.scenes[k]
                        det_kinds = [vocab.spoken(n) for n in det_names]
                        clean_kinds = [class_kind(names[i]) for i in objects]
                        support_score(rows, names, inst_to_det, with_prior(det_holders, det_kinds, scene),
                                      support_tally, f"{name}+kinds/detector/{suffix}")
                        support_score(rows, names, inst_to_clean, with_prior(clean_holders, clean_kinds, scene),
                                      support_tally, f"{name}+kinds/drawn/{suffix}")
        n_frames += 1
        if n_frames % 25 == 0:
            print(f"{n_frames} frames ({k})", flush=True)
    random.Random(0).shuffle(samples)
    report = {"depth": depth_kind, "frames": n_frames, "consistent_support_frames": n_consistent, "runs": {}, "support": {},
              "samples": samples[:n_samples]}
    for name in runs:
        report["runs"][name] = {
            "ms_p50": round(1e3 * float(np.median(timing[name])), 1) if timing[name] else None,
            "relations": {key: _rates(c) for key, c in sorted(agree[name].items())},
            "guard_bands": {key: dict(c) for key, c in sorted(guards[name].items())}}
    for key in sorted({k.rsplit("/", 1)[0] for k in support_tally}):
        rows_n = support_tally[f"{key}/rows"]
        share = (lambda what: round(support_tally[f"{key}/{what}"] / rows_n, 4) if rows_n else None)  # noqa: E731
        report["support"][key] = {"rows": rows_n, "undecided": support_tally[f"{key}/undecided"],
                                  "right_holder": share("right_holder"), "right_type": share("right_type")}
    return report


def _rates(c: Counter) -> dict:
    definite = c["agree"] + c["disagree"]
    total = definite + c["unknown_det"] + c["unknown_ref"]
    return {"agreement": round(c["agree"] / definite, 4) if definite else None,
            "coverage": round(definite / total, 4) if total else None, **dict(c)}


def frame_range(text: str, n: int = 1449) -> List[int]:
    if not text:
        return list(range(n))
    a, _, b = text.partition(":")
    return list(range(int(a or 0), int(b or n)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=("fetch", "detect", "run"))
    ap.add_argument("--dir", type=Path, default=Path("nyu_v2"), help="fetch: where the files go")
    ap.add_argument("--nyu", type=Path)
    ap.add_argument("--support", type=Path)
    ap.add_argument("--dets", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--frames", default="", help="a:b, e.g. 0:100 (default: all 1,449)")
    ap.add_argument("--detector", default=str(REPO / "models/yolo/yoloe-26s-seg-pf.pt"))
    ap.add_argument("--confidence", type=float, default=0.25)
    ap.add_argument("--samples", type=int, default=50, help="run: disagreeing pairs listed for review")
    ap.add_argument("--depth", choices=("raw", "filled"), default="raw",
                    help="run: the Kinect's raw depth (the robot's kind) or the labelled set's in-painted depth")
    a = ap.parse_args()
    if a.mode == "fetch":
        fetch(a.dir)
        return 0
    if a.nyu is None or a.out is None:
        ap.error(f"{a.mode} needs --nyu and --out")
    if a.mode == "detect":
        detect(a.nyu, a.out, frame_range(a.frames), a.detector, a.confidence)
        return 0
    if a.support is None or a.dets is None:
        ap.error("run needs --support and --dets")
    report = run(a.nyu, a.support, a.dets, frame_range(a.frames), a.samples, a.depth)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=1)[:6000])
    print(f"written: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
