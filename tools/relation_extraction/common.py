"""Shared pieces of the experiments of ``papers/03-selective-relation-extraction``: datasets, the product's input stage,
stored detections, the engines, and confidence intervals.

The experiments measure srm-v4, COGNITUS's relation engine, as the robot runs it: the product detector (YOLOE-26s
prompt-free, its TensorRT engine on the robot) and the product's input stage (names that are not objects routed
out, an object found twice kept once: ``SpatialPipeline.process``) in front of :func:`srm4.analyse`.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "srm_v4"))    # tools/srm_v4 beside this folder
from measure import K_NYU, STRUCTURE, Labelled, box_of, consistent, match, support_rows  # noqa: E402,F401

DETECTOR = REPO / "models/yolo/yoloe-26s-seg-pf.pt"
CONFIDENCE = 0.25                      # the product's (cognitus_perception/config/perception.yaml)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- NYU Depth V2
def nyu_split(path: Path) -> Dict[str, List[int]]:
    """The official train / test split of the labelled set (``splits.mat``, 1-based indices) as 0-based frames."""
    from scipy.io import loadmat
    s = loadmat(path)
    return {"train": sorted(int(i) - 1 for i in s["trainNdxs"].ravel()),
            "test": sorted(int(i) - 1 for i in s["testNdxs"].ravel())}


# --------------------------------------------------------------------------- stored detections
def save_detections(path: Path, dets, shape: Tuple[int, int]) -> None:
    dets = [d for d in dets if d.mask is not None and d.mask.any()]
    np.savez_compressed(path, masks=np.array([np.packbits(d.mask) for d in dets]).reshape(len(dets), -1),
                        boxes=np.array([d.bbox for d in dets], float).reshape(-1, 4),
                        labels=np.array([d.label for d in dets]), conf=np.array([d.confidence for d in dets]),
                        shape=np.array(shape))


def load_detections(path: Path):
    from cognitus_spatial.detection import Detection
    f = np.load(path)
    H, W = (int(v) for v in f["shape"])
    masks = [np.unpackbits(m)[:H * W].reshape(H, W).astype(bool) for m in f["masks"]]
    return [Detection(str(lab), float(c), tuple(float(v) for v in b), m)
            for lab, c, b, m in zip(f["labels"], f["conf"], f["boxes"], masks)]


# --------------------------------------------------------------------------- engines
def physical_engines(ablate: Sequence[str] = ()) -> Dict[str, Callable]:
    """name -> analyse(depth, K, masks, boxes, config) for srm-v3, srm-v4 and srm-v4 with each change named in
    ``ablate`` off in turn (``srm-v4-<change>``; ``points`` off = srm-v3's plain mask)."""
    from cognitus_spatial import srm3, srm4
    runs = {"srm-v3": lambda d, K, m, b, c: srm3.analyse(d, K, m, b, c),
            "srm-v4": lambda d, K, m, b, c: srm4.analyse(d, K, m, b, c)}
    for change in ablate:
        off = srm4.Options(points="mask") if change == "points" else srm4.Options(**{change: False})
        runs[f"srm-v4-{change}"] = (lambda o: lambda d, K, m, b, c: srm4.analyse(d, K, m, b, c, options=o))(off)
    return runs


# --------------------------------------------------------------------------- statistics
def bootstrap(num: Sequence[float], den: Sequence[float], n: int = 2000, seed: int = 0) -> Tuple[float, float, float]:
    """Ratio sum(num) / sum(den) and its 95 % percentile interval, resampling the units (frames or scenes) whose
    counts ``num[k]`` / ``den[k]`` are given."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if den.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n, len(num)))
    s_den = den[idx].sum(1)
    ratios = np.where(s_den > 0, num[idx].sum(1) / np.maximum(s_den, 1e-12), np.nan)
    lo, hi = np.nanpercentile(ratios, [2.5, 97.5])
    return float(num.sum() / den.sum()), float(lo), float(hi)


def paired_bootstrap(a_num, b_num, den, n: int = 2000, seed: int = 0) -> Tuple[float, float, float, float]:
    """Difference of two ratios over the same units (a - b), its 95 % interval and the share of resamples at or
    below zero (a one-sided p-value for a > b)."""
    a_num, b_num, den = (np.asarray(v, float) for v in (a_num, b_num, den))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(den), size=(n, len(den)))
    s_den = np.maximum(den[idx].sum(1), 1e-12)
    diff = (a_num[idx].sum(1) - b_num[idx].sum(1)) / s_den
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return float((a_num.sum() - b_num.sum()) / den.sum()), float(lo), float(hi), float((diff <= 0).mean())


def write_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1))
    print(f"written: {path}")


def git_commit() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def frame_list(text: str, n: int) -> Optional[List[int]]:
    if not text:
        return None
    a, _, b = text.partition(":")
    return list(range(int(a or 0), int(b or n)))
