"""The pilot of ``papers/05-hierarchical-object-naming`` on NYU Depth V2: recorded raw
scenes through the product's detector and tracker, every labelled object of the scenes' labelled frames matched to its
track, and the names the robot would give it checked against the NYU label.  Heavy: run it on the robot.

    python tools/track_naming/nyu_pilot.py <out dir> <scene dir>... --labelled nyu_depth_v2_labeled.mat \
        --calibration <run_oracle's final E2 JSON> [--profile nyu_kinect] [--every-s 0.3] [--models models] \
        [--config perception.yaml]

**The chain.**  Each scene (``data/sequences_full/<raw scene>``) is read by ``tools/scenes/rgbd.nyu_frames``, one frame
every ``--every-s`` seconds (0.3 s: about the robot's perception rate) with the labelled frames always among them, and
goes through the detector and relation engine configured as the robot's perception is (``run_scenes.perception``,
``SpatialPipeline.process``) and the product's tracker with the camera's image motion, as ``tools/answerability/
scene.py`` runs them.  Every detection is also kept as a sighting of its track (:class:`evidence.Sighting`), the
input of the paper's rule (:class:`Held`); the sightings follow the tracker's own belief, so a track that takes over
the identity of a lost one starts afresh, as the product's belief does.

**The labelled frames.**  The labelled set names the raw colour file each labelled frame's labels lie on
(``rawRgbFilenames``); the recording keeps its frames by number.  The labelled frame is therefore the recording's frame
whose colour image is the labelled image: the smallest mean absolute difference over the NYU toolbox's evaluation crop,
accepted at :data:`SAME_IMAGE` grey levels or less (JPEG at the recording's quality changes a pixel by a few levels; a
neighbouring frame of a moving camera differs by far more).  A labelled frame not found so is reported and left out.
Each labelled object (one class and instance of the frame) is matched to the detection whose mask overlaps it best, at
an intersection over union of at least 0.5 (:func:`scannet.match_instances`), and so to that detection's track.

**The truth.**  NYU's class names carry no WordNet sense; each is placed by the product's object vocabulary
(:func:`place`).  Names placed ambiguously, placed nowhere or unknown to the vocabulary are reported apart and not
measured.

**The names, at the labelled frame.**  The *frame's name*: the detection's label, with its confidence.  The *committed
name*: the track's name as the product commits it (``ObjectTracker``; confirmed tracks only, an unconfirmed track says
nothing).  The *rule's name* (``category``): what the paper's rule (:class:`decision.Pooled`) says for the track's
sightings so far at the threshold of its final calibration with the robot's tracker (``--calibration``: the JSON of
``run_oracle.py``'s E2 calibrated on the development homes, read by :func:`run_oracle.calibrated`), silent before the
tracker confirmed the track (:attr:`evidence.Track.quiet`), as in E2: the most informative category whose share
reaches the threshold, kept from the frame it is first said on.  A name's *evidence share* is the share its category
holds of the track's sightings, each faded by its age (:class:`evidence.Evidence`), pooled up the tree and smoothed by
:data:`decision.PRIOR`.  Each name is judged by :class:`loss.Judge`: right (the truth
or a category above it), finer than the truth (counted wrong: the conservative reading of the paper's loss) or wrong; a
label without a sense cannot be judged and is counted apart.  A name *one level up* is the first category above the
name's sense in the vocabulary's chain (nearest first), said only when it carries
:data:`cognitus_spatial.track_naming.MIN_INFORMATION`.

Written: ``<out dir>/<scene>.json`` per scene (its labelled frames and where they were found, one row per labelled
object; a scene already written is skipped, so a stopped run goes on where it stopped) and ``<out dir>/summary.json``
over every scene written there (:func:`summarise`): over all of them, and over the demo scenes, on which the robot's
perception and tracker were developed (:func:`demo_scenes`), and the others apart.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Collection, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
SCENARIOS = REPO / "src" / "cognitus_sim" / "scenarios"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "tools" / "answerability"))
sys.path.insert(0, str(REPO / "tools" / "scenes"))
from cognitus_spatial import ObjectTracker  # noqa: E402
from cognitus_spatial.ego_motion import ImageShift  # noqa: E402
from cognitus_spatial.tracking import TrackingConfig  # noqa: E402
from cognitus_spatial.vocabulary import SAME, ObjectVocabulary, vocabulary  # noqa: E402

from absence import separation  # noqa: E402
from decision import HALF_LIFE, PRIOR, SHARES, SILENT, Pooled  # noqa: E402
from evidence import Evidence, Sighting, Track, measure  # noqa: E402
from loss import FINER, RIGHT, WRONG, Judge  # noqa: E402
from run_oracle import calibrated  # noqa: E402
from scannet import match_instances  # noqa: E402
from cognitus_spatial.track_naming import Tree  # noqa: E402
from truth import wilson  # noqa: E402

NYU_CROP = (slice(44, 471), slice(40, 601))   # the toolbox's evaluation crop: rows 45-471, columns 41-601 (1-based)
SAME_IMAGE = 8.0                              # grey levels: the most two copies of one colour image may differ by
OUTCOMES = {RIGHT: "right", FINER: "finer", WRONG: "wrong"}
COUNTED_WRONG = ("wrong", "finer")
NOT_SAID = ("silent", "no sense")


# ---------------------------------------------------------------------------------------------- the labelled set
@dataclass(frozen=True)
class Labelled:
    """One labelled frame: its number in the labelled set, its raw colour file, its image (BGR) and its objects
    (``objects``: 0 where nothing is labelled, ``k`` on the ``k``-th object, whose class name is ``names[k - 1]``)."""

    index: int
    rgb: str
    image: np.ndarray
    objects: np.ndarray
    names: Tuple[str, ...]


def labelled_objects(labels: np.ndarray, instances: np.ndarray) -> Tuple[np.ndarray, List[int]]:
    """The objects of one labelled frame, one per labelled class and instance (class 0 is unlabelled): the image of
    their numbers (0 none, 1 ...) and the class of each."""
    keys = labels.astype(np.int64) * 65536 + instances.astype(np.int64)
    keys[labels == 0] = 0
    found = np.unique(keys[keys > 0])
    objects = np.where(keys > 0, np.searchsorted(found, keys) + 1, 0)
    return objects.astype(np.int32), [int(k // 65536) for k in found]


class LabelledSet:
    """NYU Depth V2's labelled set (``nyu_depth_v2_labeled.mat``, MATLAB 7.3, read with h5py): every array is stored
    transposed (an image as 3 x W x H) and every string as a reference to an array of UTF-16 codes."""

    def __init__(self, path: Path):
        import h5py
        self.file = h5py.File(path, "r")
        self.names = tuple(self._text(r) for r in self.file["names"][0])
        self.raw = tuple(self._text(r) for r in self.file["rawRgbFilenames"][0])

    def _text(self, ref) -> str:
        return "".join(chr(c) for c in self.file[ref][()].ravel())

    def frames(self, scene: str) -> List[int]:
        """The labelled frames whose colour file lies in the raw scene ``scene``."""
        return [i for i, name in enumerate(self.raw) if name.split("/")[0] == scene]

    def frame(self, i: int) -> Labelled:
        image = np.ascontiguousarray(self.file["images"][i].transpose(2, 1, 0)[:, :, ::-1])
        objects, classes = labelled_objects(self.file["labels"][i].T, self.file["instances"][i].T)
        return Labelled(i, self.raw[i], image, objects, tuple(self.names[c - 1] for c in classes))


def _crop(bgr: np.ndarray) -> np.ndarray:
    return bgr[NYU_CROP][::2, ::2].astype(np.int16)


def find_frames(images: Sequence[np.ndarray], sequence: Path) -> List[Tuple[int, float]]:
    """For each labelled colour image (BGR), ``(frame, difference)``: the recording's frame with the smallest mean
    absolute difference over the evaluation crop, -1 when even that exceeds :data:`SAME_IMAGE`."""
    if not images:
        return []
    count = len(json.loads((sequence / "meta.json").read_text())["timestamps_s"])
    targets = [_crop(image) for image in images]
    best = [(-1, math.inf)] * len(targets)
    for k in range(count):
        bgr = cv2.imread(str(sequence / "rgb" / f"{k:06d}.jpg"))
        if bgr is None:
            raise FileNotFoundError(f"{sequence.name}: frame {k}")
        here = _crop(bgr)
        for t, target in enumerate(targets):
            d = float(np.abs(here - target).mean())
            if d < best[t][1]:
                best[t] = (k, d)
    return [(k if d <= SAME_IMAGE else -1, d) for k, d in best]


# ---------------------------------------------------------------------------------------------- the truth
def place(name: str, tree: Tree, vocab: ObjectVocabulary) -> Tuple[str, str]:
    """``(sense, source)`` of an NYU class name by the product's object vocabulary:

    * ``label``: the sense of the detector label of that name (or its singular) when the vocabulary trusts it (LVIS or
      reviewed: the robot would say that word for that thing);
    * ``word``: else the word's one sense in the category tree, when that sense is a detector label's (the senses a
      judge can check);
    * ``ambiguous`` (several senses in the tree: "plant" names a factory and a living plant), ``unplaced`` (a word the
      vocabulary knows whose one sense in the tree is a category only, or none) or ``unknown``, with no sense."""
    same = [label for label, how in vocab.match(name, list(tree.senses)) or () if how == SAME]
    trusted = {tree.senses[label] for label in same if tree.trusted[label]}
    if len(trusted) == 1:
        return trusted.pop(), "label"
    if trusted:
        return "", "ambiguous"
    senses = list(dict.fromkeys(s for s in vocab.senses(name) if s in tree.index))
    if len(senses) == 1 and tree.checkable(senses[0]):
        return senses[0], "word"
    if len(senses) > 1:
        return "", "ambiguous"
    return "", "unplaced" if vocab.knows(name) else "unknown"


# ---------------------------------------------------------------------------------------------- the scene run
@dataclass
class Held:
    """What the paper's rule reads for one of the tracker's tracks: its sightings, and how many of the first ones came
    before its tracker confirmed it, in which the robot may not name it (:attr:`evidence.Track.quiet`)."""

    track: object
    sightings: List[Sighting] = field(default_factory=list)
    quiet: int = 0

    def add(self, sighting: Sighting, confirmed: bool) -> None:
        if not confirmed and self.quiet == len(self.sightings):
            self.quiet += 1
        self.sightings.append(sighting)


def _judged(judge: Judge, node: int, truth: str) -> str:
    return OUTCOMES[judge.relation(int(node), truth)]


def name_outcome(judge: Judge, label: Optional[str], truth: str) -> str:
    """right, finer or wrong for a label; ``no sense`` for a label without one, ``silent`` for no name."""
    if label is None:
        return "silent"
    node = judge.tree.node(label)
    return "no sense" if node < 0 else _judged(judge, node, truth)


def up_outcome(judge: Judge, label: str, truth: str) -> str:
    """The outcome of the first category above ``label``'s sense; ``silent`` when it says too little to be said."""
    chain = judge.tree.chain(label)
    if len(chain) < 2 or not judge.tree.speakable(chain[1:2])[0]:
        return "silent"
    return _judged(judge, chain[1], truth)


def track_names(obj, det, held: Held, tree: Tree, scene: str, column: int) -> dict:
    """What the robot would say for a detected object and its track at this frame, with the evidence behind it; the
    rule's name is :class:`decision.Pooled`'s at grid column ``column``."""
    sightings = tuple(held.sightings)
    track = Track(f"{scene}/{obj.track_id}", scene, "", sightings[0].stamp, sightings, held.quiet)
    said = int(Pooled(tree).said(track)[-1, column])
    evidence = Evidence(tree)
    evidence.add(sightings)
    nodes, counts, total = evidence.pooled()
    share = dict(zip(nodes.tolist(), (counts / (total + PRIOR)).tolist()))

    def of(label: str) -> Optional[float]:
        node = tree.node(label)
        return round(share.get(node, 0.0), 4) if node >= 0 else None

    committed = obj.label if obj.confirmed else None
    return {"track": int(obj.track_id), "sightings": len(sightings), "confirmed": bool(obj.confirmed),
            "frame_label": det.label, "frame_confidence": round(float(det.confidence), 4), "frame_share": of(det.label),
            "committed": committed, "committed_share": of(committed) if committed else None,
            "category": tree.nodes[said] if said != SILENT else None,
            "category_share": round(share[said], 4) if said != SILENT else None}


def outcomes(row: dict, judge: Judge, truth: str) -> dict:
    """Each name of a matched object judged against its truth, and the wrong ones one level up."""
    out = {"frame_name": name_outcome(judge, row["frame_label"], truth),
           "committed_name": name_outcome(judge, row["committed"], truth),
           "category_name": "silent" if row["category"] is None
           else _judged(judge, judge.tree.index[row["category"]], truth)}
    for key in ("frame", "committed"):
        label = row["frame_label" if key == "frame" else "committed"]
        out[f"{key}_up"] = up_outcome(judge, label, truth) if out[f"{key}_name"] in COUNTED_WRONG else None
    return out


def frame_rows(scene: str, index: int, stamp: float, frame, held: Sequence[Held], lab: Labelled, judge: Judge,
               placed: Callable[[str], Tuple[str, str]], column: int) -> List[dict]:
    """One row per labelled object of a labelled frame: its truth, and, when a detection matches it, its names (the
    rule's at grid column ``column``)."""
    best: Dict[int, Tuple[int, int]] = {}              # labelled object -> (pixels in common, detection)
    for j, (o, pixels) in enumerate(match_instances([d.mask for d in frame.detections], lab.objects)):
        if o >= 0 and pixels > best.get(o, (0, -1))[0]:
            best[o] = (pixels, j)
    rows = []
    for o, name in enumerate(lab.names):
        sense, source = placed(name)
        row = {"scene": scene, "labelled": lab.index, "frame": index, "stamp": round(stamp, 3), "object": o,
               "nyu": name, "truth": sense, "source": source, "matched": o in best}
        if o in best:
            j = best[o][1]
            row.update(track_names(frame.objects[j], frame.detections[j], held[j], judge.tree, scene, column))
            if sense:
                row.update(outcomes(row, judge, sense))
        rows.append(row)
    return rows


class Observer(Protocol):
    """What :func:`run_scene` reports as it runs, for a caller that keeps more than the rows (the paper's figures)."""

    def sighting(self, f, frame, j: int, held: Held, new: bool, measured: float, weight: float) -> None:
        """Detection ``j`` of ``frame`` (from recording frame ``f``) added to ``held``; ``new``: a new evidence life."""

    def labelled(self, rows: List[dict]) -> None:
        """The rows of a labelled frame, as :func:`run_scene` returns them."""


def run_scene(pipeline, config: TrackingConfig, frames: Iterable, labelled: Mapping[int, Labelled], judge: Judge,
              placed: Callable[[str], Tuple[str, str]], scene: str, threshold: float,
              observer: Optional[Observer] = None) -> List[dict]:
    """A recording's frames (:class:`rgbd.RGBDFrame`) through the detector and the tracker; the rows of every
    labelled frame (``labelled``: by the recording's frame number), with the rule's names at ``threshold``, a point of
    its grid (:data:`decision.SHARES`)."""
    column = SHARES.index(threshold)
    tracker, ego = ObjectTracker(config), ImageShift()
    held: Dict[int, Held] = {}
    rows: List[dict] = []
    for f in frames:
        pipeline.set_intrinsics(f.camera_matrix)
        frame = pipeline.process(f.bgr, f.depth_m, stamp=f.stamp)
        tracker.update(frame, ego.update(f.bgr))
        now = []
        for j, (obj, det, (measured, weight)) in enumerate(zip(frame.objects, frame.detections, measure(
                frame.objects, frame.width, frame.height, config))):
            track = tracker.tracks[obj.track_id]
            h = held.get(obj.track_id)
            new = h is None or h.track is not track      # a new track, or one that took over a lost track's identity
            if new:
                h = held[obj.track_id] = Held(track)
            h.add(Sighting(f.index, f.stamp, det.label, float(det.confidence), measured, weight, int(det.mask.sum())),
                  obj.confirmed)
            now.append(h)
            if observer is not None:
                observer.sighting(f, frame, j, h, new, measured, weight)
        if f.index in labelled:
            found = frame_rows(scene, f.index, f.stamp, frame, now, labelled[f.index], judge, placed, column)
            if observer is not None:
                observer.labelled(found)
            rows += found
    return rows


# ---------------------------------------------------------------------------------------------- the summary
def rate(k: int, n: int) -> dict:
    """``k`` of ``n`` with its 95 % Wilson interval."""
    if n == 0:
        return {"k": 0, "n": 0, "share": None, "low": None, "high": None}
    low, high = wilson(k, n)
    return {"k": int(k), "n": int(n), "share": round(k / n, 4), "low": low, "high": high}


def names(rows: Sequence[dict], key: str) -> dict:
    """How often a name (``key``: the outcome field) is wrong where it is said and judged."""
    said = [r for r in rows if r[key] not in NOT_SAID]
    return {"wrong": rate(sum(r[key] in COUNTED_WRONG for r in said), len(said)),
            "finer": sum(r[key] == "finer" for r in said), "silent": sum(r[key] == "silent" for r in rows),
            "no_sense": sum(r[key] == "no sense" for r in rows)}


def back_off(rows: Sequence[dict], key: str) -> dict:
    """Of the names ``key`` (frame or committed) counted wrong: how many are right one level up, and how many the
    rule's name gets right."""
    wrong = [r for r in rows if r[f"{key}_name"] in COUNTED_WRONG]
    strictly = [r for r in wrong if r[f"{key}_name"] == "wrong"]
    return {"right_one_level_up": rate(sum(r[f"{key}_up"] == "right" for r in wrong), len(wrong)),
            "silent_one_level_up": sum(r[f"{key}_up"] == "silent" for r in wrong),
            "right_one_level_up_of_strictly_wrong": rate(sum(r[f"{key}_up"] == "right" for r in strictly),
                                                        len(strictly)),
            "category_right": rate(sum(r["category_name"] == "right" for r in wrong), len(wrong)),
            "category_silent": sum(r["category_name"] == "silent" for r in wrong)}


def compare(rights: Sequence[np.ndarray], scores: Sequence[np.ndarray], scenes: np.ndarray, draws: int,
            rng: np.random.Generator) -> dict:
    """The area under the ROC curve of two scores, each for its own names' rightness (``rights``), and the second
    minus the first, with 95 % percentile bootstrap intervals over objects and over scenes."""

    def aucs(idx: np.ndarray) -> List[float]:
        return [separation(s[idx][r[idx]].tolist(), s[idx][~r[idx]].tolist()) for r, s in zip(rights, scores)]

    def interval(values: np.ndarray) -> List[Optional[float]]:
        values = values[np.isfinite(values)]
        return [round(float(v), 4) for v in np.quantile(values, [0.025, 0.975])] if values.size else [None, None]

    def rounded(value: float) -> Optional[float]:
        return None if math.isnan(value) else round(value, 4)

    n = len(scenes)
    if n == 0:
        return {"n": 0}
    point = aucs(np.arange(n))
    out = {"n": n, "right": [int(r.sum()) for r in rights], "auc": [rounded(a) for a in point],
           "difference": rounded(point[1] - point[0])}
    for unit, groups in (("objects", np.arange(n)), ("scenes", scenes)):
        _, inverse = np.unique(groups, return_inverse=True)
        members = [np.flatnonzero(inverse == g) for g in range(inverse.max() + 1)]
        samples = np.array([aucs(np.concatenate([members[p] for p in rng.integers(0, len(members), len(members))]))
                            for _ in range(draws)])
        out[f"over_{unit}"] = {"clusters": len(members), "auc": [interval(samples[:, 0]), interval(samples[:, 1])],
                               "difference": interval(samples[:, 1] - samples[:, 0])}
    return out


def demo_scenes(scenarios: Path = SCENARIOS) -> frozenset:
    """The recorded scenes the robot's demos replay (``cognitus_sim`` scenarios: the sequence each names), on which
    its perception and tracker were developed."""
    return frozenset(Path(yaml.safe_load(p.read_text())["sequence"]).name for p in sorted(scenarios.glob("*.yaml")))


def summarise(scenes: Sequence[dict], draws: int = 2000, seed: int = 0, demo: Collection[str] = ()) -> dict:
    """The pilot's measures over the scene records ``run`` wrote (module description): over all scenes (``all``) and,
    when ``demo`` names scenes, over those (``demo``) and over the others (``other``) apart, so that what holds can be
    told from what the pipeline was developed on; and the counts of each scene."""
    groups = {"all": scenes}
    if demo:
        groups["demo"] = [s for s in scenes if s["scene"] in demo]
        groups["other"] = [s for s in scenes if s["scene"] not in demo]
    report = {name: measures(group, draws, seed) for name, group in groups.items()}
    report["per_scene"] = {s["scene"]: {"demo": s["scene"] in demo, "labelled": len(s["labelled"]),
                                        "found": sum(x["frame"] >= 0 for x in s["labelled"]),
                                        "objects": len(s["objects"]),
                                        "matched": sum(bool(r["truth"]) and r["matched"] for r in s["objects"])}
                           for s in scenes}
    return report


def measures(scenes: Sequence[dict], draws: int, seed: int) -> dict:
    """Counts, the names' error rates, backing off and the separation, over ``scenes``."""
    rng = np.random.default_rng(seed)
    rows = [r for s in scenes for r in s["objects"]]
    labelled = [x for s in scenes for x in s["labelled"]]
    matched = [r for r in rows if r["truth"] and r["matched"]]
    apart: Dict[str, Counter] = {}
    for r in rows:
        if not r["truth"]:
            apart.setdefault(r["source"], Counter())[r["nyu"]] += 1
    report = {
        "counts": {"scenes": len(scenes), "scenes_with_labelled_frames": sum(bool(s["labelled"]) for s in scenes),
                   "labelled_frames": len(labelled), "found": sum(x["frame"] >= 0 for x in labelled),
                   "objects": len(rows), "truth": dict(Counter(r["source"] for r in rows)),
                   "placed": sum(bool(r["truth"]) for r in rows), "matched": len(matched),
                   "matched_any_truth": sum(r["matched"] for r in rows),
                   "confirmed": sum(r["confirmed"] for r in matched)},
        "not_placed": {k: dict(v.most_common()) for k, v in sorted(apart.items())},
        "names": {k: names(matched, f"{k}_name") for k in ("frame", "committed", "category")},
        "back_off": {k: back_off(matched, k) for k in ("frame", "committed")},
        "separation": {},
    }
    judged = [r for r in matched if r["frame_name"] not in NOT_SAID]
    own = [r for r in judged if r["committed_name"] not in NOT_SAID]
    for suffix, good in (("", ("right",)), ("_finer_right", ("right", "finer"))):
        same_right = np.array([r["frame_name"] in good for r in judged], dtype=bool)
        report["separation"]["same_names" + suffix] = compare(
            (same_right, same_right), (np.array([r["frame_confidence"] for r in judged], dtype=float),
                                       np.array([r["frame_share"] for r in judged], dtype=float)),
            np.array([r["scene"] for r in judged]), draws, rng)
        report["separation"]["own_names" + suffix] = compare(
            (np.array([r["frame_name"] in good for r in own], dtype=bool),
             np.array([r["committed_name"] in good for r in own], dtype=bool)),
            (np.array([r["frame_confidence"] for r in own], dtype=float),
             np.array([r["committed_share"] for r in own], dtype=float)),
            np.array([r["scene"] for r in own]), draws, rng)
    return report


# ---------------------------------------------------------------------------------------------- the run
def parse(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("out", type=Path)
    p.add_argument("scenes", nargs="+", type=Path)
    p.add_argument("--labelled", type=Path, required=True, help="nyu_depth_v2_labeled.mat")
    p.add_argument("--calibration", type=Path, required=True,
                   help="run_oracle.py's JSON of E2 calibrated on the development homes: the rule's threshold")
    p.add_argument("--profile", default="nyu_kinect")
    p.add_argument("--every-s", type=float, default=0.3)
    p.add_argument("--models", type=Path, default=REPO / "models")
    p.add_argument("--config", type=Path, default=REPO / "src/cognitus_perception/config/perception.yaml")
    p.add_argument("--draws", type=int, default=2000, help="bootstrap draws")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv: Optional[Iterable[str]] = None) -> dict:
    from rgbd import nyu_frames
    from run_scenes import perception

    a = parse(argv)
    threshold = calibrated(a.calibration)
    tree = Tree.from_vocabulary()
    judge = Judge(tree)
    placed = functools.lru_cache(maxsize=None)(functools.partial(place, tree=tree, vocab=vocabulary()))
    labelled_set = LabelledSet(a.labelled)
    detector, relation_engine, config = perception(a.config, a.models, a.profile)
    a.out.mkdir(parents=True, exist_ok=True)
    for scene_dir in a.scenes:
        path = a.out / f"{scene_dir.name}.json"
        if path.exists():
            continue
        started = time.perf_counter()
        labelled = [labelled_set.frame(i) for i in labelled_set.frames(scene_dir.name)]
        found = find_frames([x.image for x in labelled], scene_dir)
        at = {k: x for x, (k, _) in zip(labelled, found) if k >= 0}
        rows = run_scene(relation_engine.pipeline(a.profile, detector), config,
                         nyu_frames(scene_dir, a.every_s, keep=at), at, judge, placed, scene_dir.name,
                         threshold["value"]) if at else []
        record = {"scene": scene_dir.name, "profile": a.profile, "engine": relation_engine.name,
                  "detector": Path(detector.engine_path or detector.model_path).name, "every_s": a.every_s,
                  "threshold": threshold["value"],
                  "labelled": [{"index": x.index, "rgb": x.rgb, "frame": k, "difference": round(d, 2)}
                               for x, (k, d) in zip(labelled, found)],
                  "objects": rows, "seconds": round(time.perf_counter() - started, 1)}
        path.write_text(json.dumps(record, indent=1) + "\n")
        print(f"{scene_dir.name}: {len(at)} of {len(labelled)} labelled frames found, {len(rows)} objects, "
              f"{sum(r['matched'] for r in rows)} matched, {record['seconds']} s", flush=True)
    scenes = [json.loads(p.read_text()) for p in sorted(a.out.glob("*.json")) if p.name != "summary.json"]
    other = [s["scene"] for s in scenes if s.get("threshold") != threshold["value"]]
    if other:
        raise SystemExit(f"{a.out}: {', '.join(other)} written at another threshold than {threshold['value']}")
    report = summarise(scenes, a.draws, a.seed, demo_scenes())
    report["settings"] = {"profile": a.profile, "every_s": a.every_s, "draws": a.draws, "seed": a.seed,
                          "min_iou": 0.5, "same_image": SAME_IMAGE, "threshold": threshold, "prior": PRIOR,
                          "half_life_s": HALF_LIFE}
    (a.out / "summary.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


if __name__ == "__main__":
    main()
