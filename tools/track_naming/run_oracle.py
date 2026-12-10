"""E1: every naming method on ScanNet's ground-truth instances as oracle tracks, calibrated on a split of the scenes;
E2 (``--tracks tracker``): the same on the tracks of the robot's own tracker (``papers/05-hierarchical-object-naming``).

    python tools/track_naming/run_oracle.py --scenes <extracted scenes> --labels scannetv2-labels.combined.tsv \
        --detections <detections dir> --out e1.json [--keep-ids scannet200_ids.txt] [--stride 10] \
        [--tracks oracle|tracker] [--bound hb|wsr] \
        [--calibration-scenes <scenes> --calibration-detections <detections dir>]

``--scenes`` holds one folder per scene as :mod:`scannet` reads it.  ``--detections`` holds ``<scene>.jsonl`` per
scene, one detection per line, in the colour image's pixels: ``frame``, ``label``, ``confidence``, ``bbox`` (x0, y0,
x1, y1), ``q`` (the depth quality flag the product's pipeline gave it: ``KNOWN``, ``NOISY`` or ``UNKNOWN``), ``mask``
(``{"polygon": [x0, y0, x1, y1, ...]}`` or a COCO RLE ``{"size": [h, w], "counts": ...}``) and, optionally,
``scores``, the detector's best classes for the box as ``[[label, score], ...]``; E2 reads ``track`` and
``track_label`` too (the robot's tracker's id for the object and its name once the tracker confirmed the track,
``null`` before: ``detect_scannet.py``).  ``--stride`` is the frame step the
detector ran at (frames 0, stride, 2 stride, ...); the others are not read.  ``--keep-ids`` lists the ScanNet label
ids to keep (one per line, for ScanNet200 the ``VALID_CLASS_IDS_200`` of ``BenchmarkScripts/ScanNet200``); without
it every annotated instance is kept.  ``--half-life`` sets how fast a track's evidence fades in the rules that pool it
(the product's 4 s by default, ``inf`` for no fading; E7's sensitivity) and ``--prior`` their evidence for "something
else" (:data:`decision.PRIOR` by default).

Per frame the detections go through the product's own front end (``cognitus_spatial.detection.relation_objects``: names
that are not objects routed out, an object found twice kept once), get the product's evidence weights and the
partial-view test (:func:`evidence.measure`) over all the frame's objects, and are matched to the instances
(:func:`scannet.match_instances`).  E1: each instance sighted at least once is a track; its truth comes from
:func:`scannet.truth`, and tracks whose truth is not checkable (:meth:`cognitus_spatial.track_naming.Tree.checkable`)
are counted and left out.  E2 (:func:`tracker_tracks`): each track the robot's tracker confirmed is a track, with all
its sightings and the truth of the instance most of them match; the robot names a track only once its tracker has
confirmed it (``tracking.ObjectTracker``), so every method is silent in the frames before (``evidence.Track.quiet``).  A
track whose sightings match more than one instance carries an identity switch (merged); the counts add, over the
instances in view, how many tracks each sighted instance was split into and how often its track changed from one frame
to the next, the track of its best-matching detection in each frame it was sighted in (CLEAR MOT's identity switches,
Bernardin and Stiefelhagen, EURASIP JIVP 2008), and every method's results add how many of its wrongly named test tracks
are merged ones (``identity``).  Every method (:func:`baselines.methods`) is calibrated by Learn-then-Test with the
calibration homes (scenes) as the units, each with its share of wrongly named tracks as its loss
(:func:`metrics.calibrate`), with the p-values of ``--bound`` (:mod:`calibrate`: the paper's :data:`metrics.BOUND` by
default, the other its ablation, or one of the references without a guarantee, :data:`calibrate.REFERENCES`), and measured on the test homes.  The calibration and test homes are a random split of
``--scenes`` (``--calibration-share``), or, with ``--calibration-scenes`` and ``--calibration-detections``, those scenes
calibrate and every scene of ``--scenes`` is a test scene (a development set and a test set read once).

Written to ``--out`` (JSON): the settings and counts (with two sets, the calibration set's apart); per method its
grid, the calibrated point, the test results at it (risk over the tracks and as the mean of the homes' shares, risk at
the first name, coverage, named shares, utility, median time to the first name, finer and unreviewed wrong names),
its risk-coverage curve over the grid on the test tracks with the area up to the coverage every method reaches, with
one set the bound's validity over ``--splits`` random splits of its homes (the same splits for every method), and,
for every other method, paired bootstrap intervals of the paper's rule minus it over the test tracks, drawn by home.
Next to it, ``<out>.names.jsonl``: per test track and method, the name said at each decision frame at the calibrated
point.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cognitus_spatial.detection import Detection, relation_objects  # noqa: E402
from cognitus_spatial.tracking import TrackingConfig  # noqa: E402

from baselines import methods  # noqa: E402
from calibrate import BOUNDS, REFERENCES, Calibration  # noqa: E402
from decision import HALF_LIFE, PRIOR, SILENT, Method, spoken  # noqa: E402
from evidence import Sighting, Track, measure, scene_object  # noqa: E402
from loss import Judge  # noqa: E402
from metrics import (BOUND, Summary, area, calibrate, curve, median_delay, paired_bootstrap,  # noqa: E402
                     scene_means, scene_split, summarise, validity)
from scannet import LabelRow, Scene, decode_mask, match_instances, read_labels, stamp, truth  # noqa: E402
from cognitus_spatial.track_naming import Tree  # noqa: E402


def read_detections(path: Path) -> Dict[int, List[dict]]:
    """A scene's detections, by frame."""
    by_frame: Dict[int, List[dict]] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            by_frame.setdefault(int(d["frame"]), []).append(d)
    return by_frame


def frame_sightings(lines: Sequence[dict], instances: np.ndarray, frame: int, config: TrackingConfig,
                    min_iou: float) -> List[Tuple[int, Sighting, dict]]:
    """``(objectId, sighting, line)`` for every detection of one frame the product's front end keeps, objectId -1 for
    one that matches no instance."""
    if not lines:
        return []
    h, w = instances.shape[:2]
    raw = [Detection(d["label"], float(d["confidence"]), tuple(float(v) for v in d["bbox"]),
                     decode_mask(d["mask"], (h, w))) for d in lines]
    line_of = {(r.label, r.bbox): d for r, d in zip(raw, lines)}
    kept = relation_objects(raw)
    objects = [scene_object(k.label, k.confidence, k.bbox, line_of[(k.label, k.bbox)]["q"]) for k in kept]
    out = []
    for k, (measured, weight), (oid, pixels) in zip(kept, measure(objects, w, h, config),
                                                     match_instances([k.mask for k in kept], instances, min_iou)):
        line = line_of[(k.label, k.bbox)]
        scores = tuple((str(a), float(b)) for a, b in line.get("scores", ()))
        out.append((oid, Sighting(frame, stamp(frame), k.label, k.confidence, measured, weight, pixels, scores), line))
    return out


Found = List[Tuple[int, Sighting, dict]]


def scene_sightings(scene: Scene, detections: Dict[int, List[dict]], stride: int,
                    min_iou: float) -> Tuple[Dict[int, float], Found]:
    """The stamp of the first frame each instance is in view, and every detection the front end keeps, in time order
    (:func:`frame_sightings`)."""
    config = TrackingConfig()
    seen: Dict[int, float] = {}
    found: Found = []
    for frame in (f for f in scene.frames() if f % stride == 0):
        instances = scene.instances(frame)
        for value in np.unique(instances):
            if value:
                seen.setdefault(int(value) - 1, stamp(frame))
        found += frame_sightings(detections.get(frame, []), instances, frame, config, min_iou)
    return seen, found


class Truths:
    """A scene's instances as the evaluation keeps and judges them: kept when ``keep`` (``--keep-ids``) holds their
    label id (all without it), their truth from :func:`scannet.truth`, judged only when it is checkable
    (:meth:`cognitus_spatial.track_naming.Tree.checkable`)."""

    def __init__(self, objects: Dict[int, str], labels: Dict[str, LabelRow], tree: Tree, keep: Optional[Set[int]],
                 scannet_senses: bool):
        self.objects, self.labels, self.tree, self.keep, self.scannet_senses = objects, labels, tree, keep, \
            scannet_senses

    def kept(self, oid: int) -> bool:
        row = self.labels.get(self.objects.get(oid, ""))
        return self.keep is None or (row is not None and row.id in self.keep)

    def sense(self, oid: int, counts: Counter) -> Optional[str]:
        """The instance's checkable truth, or None; either way counted in ``counts``."""
        raw = self.objects.get(oid, "")
        sense, source = truth(raw, self.labels.get(raw), self.tree, self.scannet_senses)
        if not self.tree.checkable(sense):
            counts["uncheckable_truth"] += 1
            return None
        counts[f"truth_{source}"] += 1
        return sense


def oracle_tracks(name: str, seen: Dict[int, float], found: Found, truths: Truths, counts: Counter) -> List[Track]:
    """E1: the oracle tracks of one scene with a checkable truth; what was left out is added to ``counts``."""
    sightings: Dict[int, List[Sighting]] = {}
    for oid, s, _ in found:
        if oid >= 0:
            sightings.setdefault(oid, []).append(s)
    tracks = []
    for oid, first in sorted(seen.items()):
        if not truths.kept(oid):
            continue
        counts["instances"] += 1
        if oid not in sightings:
            counts["never_sighted"] += 1
            continue
        sense = truths.sense(oid, counts)
        if sense is not None:
            tracks.append(Track(f"{name}/{oid}", name, sense, first, tuple(sightings[oid])))
    return tracks


def tracker_tracks(name: str, seen: Dict[int, float], found: Found, truths: Truths,
                   counts: Counter) -> Tuple[List[Track], Set[str]]:
    """E2: the tracks of one scene the robot's tracker confirmed, with the checkable truth of the instance most of
    their sightings match, and the keys of those whose sightings match more than one instance (merged); what was left
    out, and the instances' tracks and identity switches, are added to ``counts`` (module description)."""
    by_track: Dict[int, Found] = {}
    for item in found:
        if "track" not in item[2]:
            raise ValueError(f"{name}: a detection without the tracker's id (detect_scannet.py writes it)")
        by_track.setdefault(int(item[2]["track"]), []).append(item)
    tracks, merged = [], set()
    for tid, items in sorted(by_track.items()):
        counts["tracker_tracks"] += 1
        confirmed = [i for i, (_, _, line) in enumerate(items) if line.get("track_label") is not None]
        if not confirmed:
            counts["never_confirmed"] += 1
            continue
        matched = Counter(oid for oid, _, _ in items if oid >= 0)
        if not matched:
            counts["no_instance"] += 1
            continue
        oid = matched.most_common(1)[0][0]
        if not truths.kept(oid):
            counts["other_instances"] += 1
            continue
        sense = truths.sense(oid, counts)
        if sense is None:
            continue
        sightings = tuple(s for _, s, _ in items)               # one per frame: the tracker gives a track one object
        key = f"{name}/t{tid}"
        tracks.append(Track(key, name, sense, sightings[0].stamp, sightings, quiet=confirmed[0]))
        if len(matched) > 1:
            merged.add(key)
    best: Dict[int, Dict[int, Tuple[int, int]]] = {}         # objectId -> frame -> (pixels, track) of its best match
    for oid, s, line in found:
        if oid >= 0 and (oid not in best or s.frame not in best[oid] or s.pixels > best[oid][s.frame][0]):
            best.setdefault(oid, {})[s.frame] = (s.pixels, int(line["track"]))
    for oid in seen:
        if truths.kept(oid):
            counts["instances"] += 1
            ids = [best[oid][f][1] for f in sorted(best.get(oid, {}))]
            if ids:
                counts["instances_sighted"] += 1
                counts["instance_tracks"] += len(set(ids))
                counts["identity_switches"] += sum(a != b for a, b in zip(ids, ids[1:]))
    return tracks, merged


@dataclass(frozen=True)
class SceneData:
    """One scene as the evaluation reads it: when each instance is first in view, every kept detection with its
    instance (:func:`scene_sightings`) and the instances' truths."""

    name: str
    seen: Dict[int, float]
    found: Found
    truths: Truths


def read_scenes(a: argparse.Namespace, tree: Tree, scenes: Path, detections: Path) -> List[SceneData]:
    """Every scene of the folder ``scenes`` with its detections in ``detections``, read with the options of
    :func:`parse`."""
    labels = read_labels(a.labels)
    keep = {int(x) for x in a.keep_ids.read_text().split()} if a.keep_ids else None
    out = []
    for folder in sorted(p for p in scenes.iterdir() if p.is_dir()):
        scene = Scene(folder)
        seen, found = scene_sightings(scene, read_detections(detections / f"{scene.name}.jsonl"), a.stride,
                                      a.min_iou)
        out.append(SceneData(scene.name, seen, found, Truths(scene.objects(), labels, tree, keep, a.scannet_senses)))
    return out


def build_tracks(scenes: Sequence[SceneData], mode: str, counts: Counter) -> Tuple[List[Track], Set[str]]:
    """The tracks of every scene, E1's oracle tracks or E2's tracker tracks (``mode``: ``oracle`` or ``tracker``),
    and the keys of the merged ones (E2); what was left out is added to ``counts``."""
    tracks: List[Track] = []
    merged: Set[str] = set()
    for d in scenes:
        if mode == "oracle":
            tracks += oracle_tracks(d.name, d.seen, d.found, d.truths, counts)
        else:
            scene_tracks, scene_merged = tracker_tracks(d.name, d.seen, d.found, d.truths, counts)
            tracks += scene_tracks
            merged |= scene_merged
    return tracks, merged


def at(s: Summary, rows: np.ndarray, scenes: np.ndarray, k: int) -> Dict[str, float]:
    """The results over the tracks of ``rows`` at grid point ``k`` (-1: the silent rule); ``home_risk`` is the mean
    over their homes (``scenes``) of each home's share of wrongly named tracks, the risk the bound controls."""
    if k < 0:
        return {"risk": 0.0, "home_risk": 0.0, "first_name_risk": 0.0, "coverage": 0.0, "named": 0.0,
                "tracks_named": 0.0, "utility": 0.0, "median_delay_s": math.nan, "finer": 0, "unreviewed_wrong": 0}
    return {"risk": float(s.wrong[rows, k].mean()),
            "home_risk": float(scene_means(s.wrong[rows, k], scenes[rows]).mean()),
            "first_name_risk": float(s.first_wrong[rows, k].mean()),
            "coverage": float(s.coverage[rows, k].mean()), "named": float(s.named[rows, k].mean()),
            "tracks_named": float((s.named[rows, k] > 0).mean()), "utility": float(s.utility[rows, k].mean()),
            "median_delay_s": median_delay(s, rows, k), "finer": int(s.finer[rows, k].sum()),
            "unreviewed_wrong": int(s.unreviewed[rows, k].sum())}


def column(values: np.ndarray, rows: np.ndarray, k: int) -> np.ndarray:
    """One grid point's per-track values over ``rows`` (zeros for the silent rule)."""
    return values[rows, k] if k >= 0 else np.zeros(int(rows.sum()))


def identity(s: Summary, rows: np.ndarray, merged: np.ndarray, k: int) -> Dict[str, object]:
    """E2, over the tracks of ``rows`` at grid point ``k``: the tracks named wrong, how many of them are merged
    tracks (an identity switch), and the risk on merged tracks and on the others."""
    wrong, m = column(s.wrong, rows, k), merged[rows]
    return {"wrong": int(wrong.sum()), "wrong_merged": int(wrong[m].sum()), "merged": int(m.sum()),
            "risk_merged": float(wrong[m].mean()) if m.any() else None,
            "risk_other": float(wrong[~m].mean()) if (~m).any() else None}


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else str(value) if math.isinf(value) else float(value)    # strict JSON
    if isinstance(value, np.integer):
        return int(value)
    return value


def parser(description: str = __doc__.split("\n\n")[0]) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--detections", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--keep-ids", type=Path)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--min-iou", type=float, default=0.5)
    p.add_argument("--alpha", type=float, default=0.1, help="the bound on the rate of wrongly named tracks")
    p.add_argument("--delta", type=float, default=0.1, help="the chance the bound may fail over calibration sets")
    p.add_argument("--calibration-share", type=float, default=0.5)
    p.add_argument("--splits", type=int, default=100)
    p.add_argument("--draws", type=int, default=2000, help="bootstrap draws")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--finer-right", action="store_true", help="count names finer than the truth as right")
    p.add_argument("--scannet-senses", action="store_true", help="take ScanNet's WordNet keys alone as the truth")
    p.add_argument("--half-life", type=float, default=HALF_LIFE,
                   help="seconds in which a track's evidence halves (inf: no fading)")
    p.add_argument("--prior", type=float, default=PRIOR, help="the evidence for something else")
    p.add_argument("--tracks", choices=("oracle", "tracker"), default="oracle",
                   help="E1's ground-truth instances or E2's tracks of the robot's tracker")
    p.add_argument("--bound", choices=BOUNDS + REFERENCES, default=BOUND,
                   help="the bound behind Learn-then-Test's p-values, or a reference without a guarantee")
    p.add_argument("--calibration-scenes", type=Path, help="calibrate on these scenes, test on all of --scenes")
    p.add_argument("--calibration-detections", type=Path, help="the detections of --calibration-scenes")
    return p


def parse(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    p = parser()
    a = p.parse_args(argv)
    if (a.calibration_scenes is None) != (a.calibration_detections is None):
        p.error("--calibration-scenes and --calibration-detections go together")
    return a


def read_tracks(a: argparse.Namespace, tree: Tree, scenes: Path,
                detections: Path) -> Tuple[List[Track], Set[str], Counter]:
    """The tracks of one set of scenes (:func:`build_tracks`), the keys of the merged ones and the counts."""
    counts: Counter = Counter()
    tracks, merged = build_tracks(read_scenes(a, tree, scenes, detections), a.tracks, counts)
    counts["tracks"] = len(tracks)
    if a.tracks == "tracker":
        counts["merged_tracks"] = len(merged)
    return tracks, merged, counts


def main(argv: Optional[Iterable[str]] = None) -> dict:
    a = parse(argv)
    tree = Tree.from_vocabulary()
    tracks, merged, counts = read_tracks(a, tree, a.scenes, a.detections)
    rng = np.random.default_rng(a.seed)
    sets = {"counts": dict(counts)}
    if a.calibration_scenes is not None:
        held, held_merged, held_counts = read_tracks(a, tree, a.calibration_scenes, a.calibration_detections)
        if {t.scene for t in tracks} & {t.scene for t in held}:
            raise ValueError("a scene is both a calibration and a test scene")
        test = np.r_[np.ones(len(tracks), dtype=bool), np.zeros(len(held), dtype=bool)]
        tracks, merged = tracks + held, merged | held_merged
        sets["calibration_counts"] = dict(held_counts)
    else:
        if len({t.scene for t in tracks}) < 2:
            raise ValueError("calibration and test need tracks from at least two scenes")
        test = ~scene_split(np.array([t.scene for t in tracks]), a.calibration_share, rng)
    scenes = np.array([t.scene for t in tracks])
    calibration = ~test

    judge = Judge(tree, finer_wrong=not a.finer_right)
    runs: Dict[str, Tuple[Method, Summary, Calibration]] = {}
    for method in methods(tree, a.half_life, a.prior):
        s = summarise(method, tracks, judge)
        runs[method.name] = (method, s, calibrate(s, calibration, scenes, a.alpha, a.delta, bound=a.bound))
    curves = {name: curve(s, test) for name, (_, s, _) in runs.items()}
    upto = min(float(c["coverage"].max()) for c in curves.values())

    ours_name, (_, ours, ours_c) = next(iter(runs.items()))
    switched = np.array([t.key in merged for t in tracks])
    results: Dict[str, dict] = {}
    for name, (method, s, c) in runs.items():
        k = c.index
        entry = {"grid": list(method.grid), "calibrated": {"index": k, "value": method.grid[k] if k >= 0 else None,
                                                             "calibration_risk": float(c.risks[k]) if k >= 0 else 0.0},
                 "test": at(s, test, scenes, k), "curve": curves[name],
                 "area": area(curves[name]["coverage"], curves[name]["risk"], upto)}
        if a.calibration_scenes is None:                # the same splits for every method, so that they compare
            entry["validity"] = validity(s, scenes, a.alpha, a.delta, a.splits, a.calibration_share,
                                         np.random.default_rng([a.seed, 1]), bound=a.bound)
        if name != ours_name:
            entry["ours_minus_this"] = {
                field: dict(zip(("mean", "low", "high"), paired_bootstrap(
                    column(getattr(ours, field), test, ours_c.index), column(getattr(s, field), test, k),
                    a.draws, rng, groups=scenes[test])))
                for field in ("coverage", "named", "utility", "wrong")}
        if a.tracks == "tracker":
            entry["identity"] = identity(s, test, switched, k)
        results[name] = entry
    report = {"settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, **sets,
              "calibration_scenes": int(np.unique(scenes[calibration]).size),
              "test_scenes": int(np.unique(scenes[test]).size), "area_up_to_coverage": upto, "methods": results}
    a.out.write_text(json.dumps(_plain(report), indent=1))

    test_tracks = [t for t, in_test in zip(tracks, test) if in_test]
    with open(a.out.with_suffix(".names.jsonl"), "w") as f:
        for name, (method, _, c) in runs.items():
            for t in test_tracks:
                said = spoken(method, t)[:, c.index] if c.index >= 0 else np.full(t.decisions, SILENT)
                f.write(json.dumps({"method": name, "track": t.key, "truth": t.truth,
                                    "frames": [group[0].frame for _, group in t.frames()],
                                    "names": [tree.nodes[n] if n != SILENT else None for n in said.tolist()]}) + "\n")
    return report


def calibrated(path: Path) -> dict:
    """The paper's rule's threshold as its final calibration certified it, for the code that runs the rule on the
    robot's tracks (the NYU pilot, the figures): ``methods.ours.calibrated`` of this script's JSON of E2 (the robot's
    tracker) calibrated on a development set, which must be the rule they run (its prior and half-life)."""
    run = json.loads(path.read_text())
    settings, ours = run["settings"], run["methods"]["ours"]["calibrated"]
    if settings["tracks"] != "tracker" or not settings.get("calibration_scenes"):
        raise SystemExit(f"{path}: not the final calibration with the robot's tracker")
    if float(settings["prior"]) != PRIOR or float(settings["half_life"]) != HALF_LIFE:
        raise SystemExit(f"{path}: calibrated with another prior or half-life than the rule run")
    if ours["value"] is None:
        raise SystemExit(f"{path}: the calibration certified no threshold for the rule")
    return {"value": float(ours["value"]), "run": path.name, "bound": settings["bound"],
            "alpha": settings["alpha"], "delta": settings["delta"], "calibration_homes": run["calibration_scenes"]}


if __name__ == "__main__":
    main()
