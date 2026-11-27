"""Why the robot finds no object of a kind the scan holds (the scene part of experiment E3 of
``papers/04-measurement-grounded-abstention``): every annotated object against the frames the scene
run read and the object map it left.  An evaluation instrument, never part of the product.

    python tools/answerability/absence.py <states dir> <scene dir>... [--out report.json]

``<states dir>`` is the output of ``run_scenes.py``; each scene state names the profile and the frame spacing its run
used, so the same frames are read again (``arkitscenes.frames`` is deterministic).

**What a frame shows of a box.**  The faces of the box that face the camera are sampled every :data:`SPACING`.  A
sample is *shown* when it projects inside the image in front of the camera, the confident depth at its pixel lies
within the profile's trusted range, and that depth does not lie in front of the sample by more than three standard
deviations of the profile's noise law plus :data:`MARGIN` (something nearer hides it).  An annotated box encloses its
object, so the object's surface lies on or behind the faces.  A frame *shows* the box when at least :data:`SHOWN` of
its camera-facing samples are shown: the product places an object from the depth inside its mask, within the trusted
range, so a box shown less than that, or only beyond the range, is one the map could hardly take.

**Causes, for an annotated object of a kind of which the map holds no object, sure or possible** (the scene's
absence correction, which the annotation does not support):

* ``never shown``: no frame showed it;
* ``shown briefly``: shown, but in fewer frames, or over a shorter time, than an object needs to enter the map
  (``ObjectMapConfig.confirm_sightings`` and ``confirm_s``);
* ``named otherwise``: shown long enough, and the map holds an object inside its box (grown by :data:`MARGIN`) under
  a name the question's word does not match;
* ``not in the map``: shown long enough, and the map holds nothing inside its box.

For every annotated object, found or not, the report also gives the frames that showed it and whether the map holds
an object of its kind inside its box, so the share of shown objects the map took can be read beside the causes; and
the covered share of its footprint on the robot's floor plan (:func:`footprint_covered`), with how well that share
separates the objects shown long enough for the map from the rest (the area under the ROC curve).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "tools" / "scenes"))
from cognitus_spatial.colour_names import THRESHOLDS  # noqa: E402
from scene import MeasuredScene  # noqa: E402
from truth import WORDS  # noqa: E402

SPACING = 0.04          # m between the samples of a face
MARGIN = 0.05           # m: an annotated box's slack around its object (its faces end within 1.3 cm of the floor on
#                         the scans measured, tools/scenes/arkitscenes.py), with room for the depth's edge pixels
SHOWN = 0.5             # share of a box's camera-facing samples a frame must show
CAUSES = ("never shown", "shown briefly", "named otherwise", "not in the map")


def face_samples(centre: np.ndarray, size: np.ndarray, rotation: np.ndarray,
                 spacing: float = SPACING) -> Tuple[np.ndarray, np.ndarray]:
    """``(points, normals)``: points on the six faces of a box (``rotation``'s columns are its axes), each with its
    face's outward normal, spaced at most ``spacing`` apart."""
    points, normals = [], []
    for axis in range(3):
        j, k = [a for a in range(3) if a != axis]
        nj, nk = (max(2, int(math.ceil(size[a] / spacing - 1e-9)) + 1) for a in (j, k))
        sj, sk = np.meshgrid(np.linspace(-0.5, 0.5, nj) * size[j], np.linspace(-0.5, 0.5, nk) * size[k])
        for sign in (1.0, -1.0):
            local = np.zeros((sj.size, 3))
            local[:, axis] = sign * size[axis] / 2
            local[:, j], local[:, k] = sj.ravel(), sk.ravel()
            points.append(centre + local @ rotation.T)
            normals.append(np.repeat((sign * rotation[:, axis])[None], sj.size, axis=0))
    return np.vstack(points), np.vstack(normals)


def shown_share(points: np.ndarray, normals: np.ndarray, depth: np.ndarray, camera: Sequence[float],
                pose: Sequence[float], trusted: Tuple[float, float], noise: Tuple[float, float]) -> float:
    """The share of the camera-facing samples that one frame shows (module docstring); 0 when none faces it."""
    from scipy.spatial.transform import Rotation

    t = np.asarray(pose[:3], dtype=float)
    facing = np.einsum("ij,ij->i", normals, t - points) > 0
    if not facing.any():
        return 0.0
    R = Rotation.from_quat(pose[3:]).as_matrix()
    p = (points[facing] - t) @ R                     # into the optical frame: x right, y down, z along the view
    z = p[:, 2]
    fx, cx, fy, cy = camera[0], camera[2], camera[4], camera[5]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.rint(fx * p[:, 0] / z + cx)
        v = np.rint(fy * p[:, 1] / z + cy)
    h, w = depth.shape
    inside = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    d = np.full(z.shape, np.nan)
    d[inside] = depth[v[inside].astype(int), u[inside].astype(int)]
    a, b = noise
    with np.errstate(invalid="ignore"):
        shown = inside & np.isfinite(d) & (d >= trusted[0]) & (d <= trusted[1]) & \
            (d >= z - 3 * (a + b * z * z) - MARGIN)
    return float(shown.sum()) / float(facing.sum())


def inside_box(position: Sequence[float], centre: np.ndarray, size: np.ndarray, rotation: np.ndarray,
               grow: float = MARGIN) -> bool:
    """Whether a point of the map lies in the box grown by ``grow`` on every side."""
    local = (np.asarray(position, dtype=float) - centre) @ rotation
    return bool(np.all(np.abs(local) <= size / 2 + grow))


def footprint_covered(plan: dict, centre: np.ndarray, size: np.ndarray, rotation: np.ndarray, sightings: int,
                      seconds: float) -> float:
    """The share of the floor-plan cells under a box (their centres, at the box's mid height, inside it) that frames
    measured as often and as long as an object must be seen to enter the map; 0 when no cell centre lies under it."""
    cell = plan["cell"]
    covered = {(i, j) for i, j, n, first, last in plan["cells"] if n >= sightings and last - first >= seconds}
    reach = np.abs(rotation) @ (np.asarray(size) / 2)
    lo, hi = (np.floor((centre[:2] + sign * reach[:2]) / cell).astype(int) for sign in (-1, 1))
    under = [(i, j) for i in range(lo[0], hi[0] + 1) for j in range(lo[1], hi[1] + 1)
             if inside_box(((i + 0.5) * cell, (j + 0.5) * cell, centre[2]), centre, size, rotation, grow=0.0)]
    return sum(c in covered for c in under) / len(under) if under else 0.0


def separation(positive: Sequence[float], negative: Sequence[float]) -> float:
    """The area under the ROC curve: the chance that a positive's value exceeds a negative's, ties counted half."""
    if not positive or not negative:
        return math.nan
    a, b = np.asarray(positive)[:, None], np.asarray(negative)[None, :]
    return float(np.mean((a > b) + 0.5 * (a == b)))


def cause(frames_shown: Sequence[float], anything_inside: bool, sightings: int, seconds: float) -> str:
    """The cause for an annotated object of a kind the map holds none of: ``frames_shown`` are the times of the
    frames that showed it; ``anything_inside`` whether the map holds an object inside its box."""
    if not frames_shown:
        return CAUSES[0]
    if len(frames_shown) < sightings or max(frames_shown) - min(frames_shown) < seconds:
        return CAUSES[1]
    return CAUSES[2] if anything_inside else CAUSES[3]


def scan_report(scan_dir: Path, state: dict, labels: Sequence[str], words: Dict[str, str], hold: float = THRESHOLDS[0],
                fail: float = THRESHOLDS[1]) -> List[dict]:
    """One row per annotated object of the scan (module docstring)."""
    from arkitscenes import boxes, frames
    from cognitus_spatial.object_map import ObjectMapConfig
    from cognitus_spatial.profiles import physical

    config, cfg = physical(state["profile"]), ObjectMapConfig()
    measured = MeasuredScene(state, labels, hold, fail)
    annotated = [b for b in boxes(scan_dir) if b.label in words]
    samples = [face_samples(b.centre, b.size, b.rotation) for b in annotated]
    times: List[List[float]] = [[] for _ in annotated]
    best = [0.0] * len(annotated)
    for frame in frames(scan_dir, state["every_s"]):
        for i, (points, normals) in enumerate(samples):
            share = shown_share(points, normals, frame.depth_m, frame.camera_matrix, frame.pose, config.depth_range,
                                config.noise)
            best[i] = max(best[i], share)
            if share >= SHOWN:
                times[i].append(frame.stamp)
    rows = []
    for i, box in enumerate(annotated):
        word = words[box.label]
        of_kind = measured.instances(word) or {}
        inside = [key for key, o in state["objects"].items()
                  if inside_box(o["position"], box.centre, box.size, box.rotation)]
        row = {"scene": scan_dir.name, "label": box.label, "word": word, "frames_shown": len(times[i]),
               "seconds_shown": round(max(times[i]) - min(times[i]), 2) if times[i] else 0.0,
               "best_share": round(best[i], 3), "kind_in_map": bool(of_kind),
               "inside": {key: state["objects"][key]["label"] for key in inside},
               "inside_of_kind": any(key in of_kind for key in inside)}
        if not of_kind:
            row["cause"] = cause(times[i], bool(inside), cfg.confirm_sightings, cfg.confirm_s)
        if state.get("floor_plan"):
            row["footprint_covered"] = round(footprint_covered(state["floor_plan"], box.centre, box.size, box.rotation,
                                                               cfg.confirm_sightings, cfg.confirm_s), 3)
        rows.append(row)
    return rows


def summary(rows: Sequence[dict], sightings: int, seconds: float) -> dict:
    """The causes over the objects of kinds the map holds none of, and how often the map took a shown object."""
    missed = [r for r in rows if not r["kind_in_map"]]
    long_enough = [r for r in rows if r["frames_shown"] >= sightings and r["seconds_shown"] >= seconds]
    briefly = [r for r in rows if r not in long_enough]
    out = {"objects": len(rows), "of_kinds_absent": len(missed), "causes": dict(Counter(r["cause"] for r in missed)),
           "shown_long_enough": len(long_enough),
           "shown_long_enough_and_in_map_as_kind": sum(r["inside_of_kind"] for r in long_enough),
           "never_shown": sum(r["frames_shown"] == 0 for r in rows)}
    if all("footprint_covered" in r for r in rows):
        out["footprint_separation"] = round(separation([r["footprint_covered"] for r in long_enough],
                                                       [r["footprint_covered"] for r in briefly]), 3)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("states", type=Path)
    ap.add_argument("scenes", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    from cognitus_spatial.object_map import ObjectMapConfig

    labels = [line for line in (args.states / "labels.txt").read_text().splitlines() if line]
    rows = []
    for scene_dir in args.scenes:
        path = args.states / f"{scene_dir.name}.json"
        if path.exists():
            rows += scan_report(scene_dir, json.loads(path.read_text()), labels, WORDS["arkitscenes"])
    cfg = ObjectMapConfig()
    report = {"summary": summary(rows, cfg.confirm_sightings, cfg.confirm_s), "objects": rows,
              "settings": {"spacing": SPACING, "margin": MARGIN, "shown": SHOWN}}
    print(json.dumps(report["summary"], indent=1))
    for r in rows:
        if "cause" in r:
            print(f"  {r['scene']} {r['word']:16s} {r['cause']:16s} frames {r['frames_shown']:3d} "
                  f"best {r['best_share']:.2f} inside {sorted(r['inside'].values())}")
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
