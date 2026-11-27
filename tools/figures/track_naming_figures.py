"""Figures 1 and 2 of ``papers/05-hierarchical-object-naming``: one real track of a recorded NYU Depth V2
scene, replayed through the robot's own chain, and what the naming rule makes of it.

    python tools/figures/track_naming_figures.py replay <out dir> <scene dir>... --labelled nyu_depth_v2_labeled.mat
        --calibration <run_oracle's final E2 JSON> [--pilot <nyu_pilot out dir>]   (on the robot: the detector runs)
    python tools/figures/track_naming_figures.py draw <out dir> --sequences <data/sequences_full> \
        --calibration <run_oracle's final E2 JSON> --figures <dir> \
        --s5 <how the drawn track was seen to show one object> [--skip scene:life=reason]... | --list

**Replay.**  Each scene goes through the code path of the pilot (``tools/track_naming/nyu_pilot.py``): its labelled
frames found in the recording, the frames read every 0.3 s with those among them, the detector and depth pipeline
configured as the robot's perception, the product's tracker with the camera's image motion, and every detection kept
as a sighting of its track as the pilot keeps it (``nyu_pilot.Held``: a track that takes over a lost track's identity
starts afresh).  The loop is the pilot's ``run_scene``; its observer (:class:`Recorder`) keeps every sighting: the
detector's label, confidence, the depth-quality flag, whether the box is cut by the border or overlaps another box (the
partial view of :func:`evidence.measure`), the weights, the box and the outline of the mask; and per evidence life
how many of its first sightings came before its tracker confirmed it (``nyu_pilot.Held.quiet``).  The rows of the
labelled frames come from the pilot's own ``frame_rows``, with the rule's names at the threshold of ``--calibration``
as the pilot gives them, and, with ``--pilot``, are checked against the rows the pilot wrote for that scene, so the
replay is shown to be the pilot's.  Written: ``<out dir>/<scene>.json`` with every evidence life matched at a
labelled frame.

**Draw.**  The track is chosen by :data:`CRITERIA`, fixed before any candidate was looked at, extended twice
(S6 to S8: the figure illustrates the rule, whose error rate Section IV measures; S9: the name it shows is one a
person can use) and restated for the redesigned rule; every candidate and the ranking go
into the figure's record, and ``--list`` prints the candidates that pass without drawing.  The naming is the
paper's rule itself: the sightings become an :class:`evidence.Track`, :class:`decision.Pooled` names it over the
whole grid, and the column of the threshold the final calibration certified for the rule with the robot's tracker
(``--calibration``: ``tools/track_naming/run_oracle.py``'s JSON of E2 calibrated on the development homes, read by
``run_oracle.calibrated``, never a value written here) is what the robot says: silent until the tracker confirmed the
track, as in E2, then the first name the shares give, kept from then on.  The shares are
:class:`evidence.Evidence`'s pooled count of sightings, each faded by its age, over the total and
:data:`decision.PRIOR`; each name is judged by :class:`loss.Judge`, and per-frame selection is
:class:`baselines.FrameArgmax`.  Written into ``--figures``:
``track_crops.pdf`` (the crops, 300 dpi), ``track.tex`` (Fig. 1), ``pooling.tex`` (Fig. 2) and
``track_naming.json`` (every number either figure shows).  ``captions FIGURES`` writes the two figures' LaTeX and the
record's captions again from that record, after a change to :func:`captions` (nothing is measured again).
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for _folder in ("tools/figures", "tools/track_naming", "tools/answerability", "tools/scenes"):
    sys.path.insert(0, str(REPO / _folder))
from cognitus_spatial.track_naming import lemma  # noqa: E402

QUALITY = {"KNOWN": "measured", "NOISY": "noisy", "UNKNOWN": "missing"}    # the flags as the paper names them
LOAD_MB = 1800                 # available memory before the detector loads: detector and pipeline ~1.2 GB, 0.6 to spare
SCENE_MB = 700                 # available memory before each scene, the detector loaded: ~0.2 GB a scene, 0.5 to spare
MEMORY_WAIT_S = 3600           # how long the replay waits for that memory before it stops


# ---------------------------------------------------------------------------------------------- replay (robot)
def outline(mask: np.ndarray) -> List[List[List[int]]]:
    """The mask's outer outlines as pixel polygons, simplified to within a pixel."""
    import cv2

    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2).tolist() for c in contours if len(c) >= 3]


class Recorder:
    """The observer of ``nyu_pilot.run_scene`` that keeps, per evidence life (one ``nyu_pilot.Held``), its sightings
    and the labelled objects matched to it."""

    def __init__(self, config):
        self.config = config
        self.lives: List[dict] = []
        self.life_of: Dict[int, int] = {}              # track id -> index of its current life in ``lives``
        self._partial: Tuple[int, Sequence[bool]] = (-1, ())

    def sighting(self, f, frame, j: int, held, new: bool, measured: float, weight: float) -> None:
        from cognitus_spatial.tracking import partial_views, touches_border

        obj, det = frame.objects[j], frame.detections[j]
        if self._partial[0] != f.index:
            self._partial = (f.index, partial_views(frame, self.config))
        if new:
            self.life_of[obj.track_id] = len(self.lives)
            self.lives.append({"life": len(self.lives), "track": int(obj.track_id), "matched": [], "sightings": []})
        self.lives[self.life_of[obj.track_id]]["quiet"] = held.quiet
        self.lives[self.life_of[obj.track_id]]["sightings"].append({
            "frame": int(f.index), "stamp": float(f.stamp), "track": int(obj.track_id),
            "label": det.label, "confidence": float(det.confidence), "quality": QUALITY[obj.features.q.value],
            "cut": bool(touches_border(obj.bbox, frame.width, frame.height, self.config)),
            "partial": bool(self._partial[1][j]), "measured": float(measured), "weight": float(weight),
            "bbox": [round(float(v), 1) for v in obj.bbox], "pixels": int(det.mask.sum()),
            "size": [frame.width, frame.height], "outline": outline(det.mask)})

    def labelled(self, rows: List[dict]) -> None:
        for r in rows:
            if r["matched"]:
                self.lives[self.life_of[r["track"]]]["matched"].append(
                    {k: r[k] for k in ("labelled", "frame", "object", "nyu", "truth", "source")})

    def matched(self) -> List[dict]:
        return [life for life in self.lives if life["matched"]]


def free_mb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024
    return float("inf")


def wait_for_memory(mb: int, what: str) -> None:
    """Wait until ``mb`` MB are available (the robot is shared: wait, never squeeze), at most :data:`MEMORY_WAIT_S`."""
    waited = 0
    while free_mb() < mb:
        if waited >= MEMORY_WAIT_S:
            raise SystemExit(f"{what}: {free_mb():.0f} MB available, {mb} needed")
        time.sleep(10)
        waited += 10


def replay(argv: Sequence[str]) -> None:
    from cognitus_spatial.vocabulary import vocabulary
    from loss import Judge
    from nyu_pilot import LabelledSet, find_frames, place, run_scene
    from rgbd import nyu_frames
    from run_oracle import calibrated
    from run_scenes import perception
    from cognitus_spatial.track_naming import Tree

    p = argparse.ArgumentParser(prog="track_naming_figures.py replay")
    p.add_argument("out", type=Path)
    p.add_argument("scenes", nargs="+", type=Path)
    p.add_argument("--labelled", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True,
                   help="run_oracle.py's JSON of E2 calibrated on the development homes: the rule's threshold")
    p.add_argument("--pilot", type=Path, help="the pilot's out dir: its rows must equal the replay's")
    p.add_argument("--profile", default="nyu_kinect")
    p.add_argument("--every-s", type=float, default=0.3)
    p.add_argument("--models", type=Path, default=REPO / "models")
    p.add_argument("--config", type=Path, default=REPO / "src/cognitus_perception/config/perception.yaml")
    a = p.parse_args(argv)
    threshold = calibrated(a.calibration)
    tree = Tree.from_vocabulary()
    judge = Judge(tree)
    placed = functools.lru_cache(maxsize=None)(functools.partial(place, tree=tree, vocab=vocabulary()))
    labelled_set = LabelledSet(a.labelled)
    wait_for_memory(LOAD_MB, "the detector")
    detector, relation_engine, config = perception(a.config, a.models, a.profile)
    a.out.mkdir(parents=True, exist_ok=True)
    for scene_dir in a.scenes:                         # one scene at a time
        path = a.out / f"{scene_dir.name}.json"
        if path.exists():
            continue
        wait_for_memory(SCENE_MB, scene_dir.name)
        started = time.perf_counter()
        labelled = [labelled_set.frame(i) for i in labelled_set.frames(scene_dir.name)]
        found = find_frames([x.image for x in labelled], scene_dir)
        at = {k: x for x, (k, _) in zip(labelled, found) if k >= 0}
        recorder = Recorder(config)
        rows = run_scene(relation_engine.pipeline(a.profile, detector), config,
                         nyu_frames(scene_dir, a.every_s, keep=at), at, judge, placed, scene_dir.name,
                         threshold["value"], recorder)
        lives = recorder.matched()
        record = {"scene": scene_dir.name, "profile": a.profile, "engine": relation_engine.name,
                  "detector": Path(detector.engine_path or detector.model_path).name, "every_s": a.every_s,
                  "threshold": threshold,
                  "labelled": [{"index": x.index, "frame": k} for x, (k, _) in zip(labelled, found)],
                  "rows": rows, "lives": lives, "seconds": round(time.perf_counter() - started, 1)}
        if a.pilot is not None:
            pilot = json.loads((a.pilot / f"{scene_dir.name}.json").read_text())["objects"]
            record["same_as_pilot"] = {"rows": len(rows), "equal": sum(x == y for x, y in zip(rows, pilot)),
                                       "pilot_rows": len(pilot)}
        path.write_text(json.dumps(record) + "\n")
        print(f"{scene_dir.name}: {len(lives)} matched lives, {record['seconds']} s, "
              f"{record.get('same_as_pilot')}", flush=True)


# ---------------------------------------------------------------------------------------------- the track drawn
MIN_DECISIONS = 7              # S4
LUMA_FLOOR = 64                # S8: 64 of 255 in sRGB is a quarter of the code range, L* 27; darker prints near-black
LISTENER_BITS = 3.0            # S9: a name of 3 bits leaves at most an eighth of the vocabulary's label senses
CRITERIA = (                   # fixed 2026-11-15 before any candidate was looked at
    "S1 scenes: the seven scenes of the pilot run, replayed through the pilot's code path.",
    "S2 truth known: the evidence life is matched at one or more labelled frames (mask IoU >= 0.5) to a labelled "
    "object whose NYU class is placed as a label sense (source label or word), and every match agrees on the sense.",
    "S3 labels change: over its decision frames the detector gives it at least two labels of different senses, two "
    "of which share a category of at least one bit.",
    f"S4 long enough: at least {MIN_DECISIONS} decision frames.",
    "S5 one object: the crops show the same physical object at every drawn frame (an identity switch excludes it).",
    "Ranking: decision frames whose label differs from the previous decision frame's, then distinct label senses, "
    "then decision frames, most first; then scene and life. The first candidate that passes S5 is drawn.",
    # added 2026-11-15 after the first draw: the figure illustrates the rule; its error rate is measured in Section IV
    "S6 right: the rule says a name at one or more decision frames at the calibrated threshold lambda, and every "
    "name it says is right under the paper's loss (loss.Judge, a finer name counted as wrong). Reason: the figure "
    "illustrates the rule; its error rate is measured in Section IV.",
    "S7 the frame alone fails: at one or more decision frames, per-frame selection (baselines.FrameArgmax: the "
    "frame's most confident label through the same sense mapping, at its most liberal threshold, so the label as "
    "the detector gives it) says a name that is wrong under the same loss. Reason: the figure illustrates the rule; "
    "its error rate is measured in Section IV.",
    f"S8 visible: the median BT.601 luma of the pixels inside the drawn crops' mask outlines is at least "
    f"{LUMA_FLOOR} of 255 (about L* 27), so the object does not print near-black. Reason: the figure illustrates "
    "the rule; its error rate is measured in Section IV.",
    "Ranking, replacing the one above: first a back-off (at one or more decision frames the rule says a category "
    "coarser than a label sense holding evidence then), then silence at the decision frame before the first "
    "back-off, then the ranking above. The first candidate that passes S5 to S8 is drawn.",
    # 2026-11-16: the rule redesigned on the development homes, the criteria otherwise unchanged
    "From 2026-11-16 the rule is the one the paper reports: it counts sightings (no weights), commits to the first "
    "name it says, and lambda is the threshold of its final calibration with the robot's tracker, read from that "
    "run.",
    # 2026-11-17: the rule as E2 runs it on the robot's tracks, the criteria otherwise unchanged
    "From 2026-11-17 the rule is silent until the robot's tracker confirms the track, as in E2 (evidence.Track.quiet).",
    # added 2026-11-17 after the draw above said instrumentality (1.62 bits) for a box
    f"S9 a name a person can use: every name the rule says carries at least {LISTENER_BITS:g} bits, so it leaves at "
    "most an eighth of the vocabulary's label senses (instrumentality, 1.62 bits, does not; container, 3.61 bits, "
    "does). Reason: the figure illustrates the rule as a person meets it; how often the rule says broad names, and "
    "how useful they are, is measured in Section IV. The first candidate in rank order that passes S5 to S9 is drawn.",
)
CROPS = 7                      # crops drawn along the track, at most
# Okabe and Ito's colour-blind safe set without its orange and vermillion, which the paper keeps for projected values
COLOURS = {"blue": (0, 114, 178), "green": (0, 158, 115), "purple": (204, 121, 167), "sky": (86, 180, 233),
           "black": (0, 0, 0)}
SENSE_COLOURS = ("blue", "purple", "sky")      # the leading label senses, by the frames each leads
SAID_COLOURS = ("green", "black")              # categories said that are no drawn label sense
OTHER = (170, 170, 170)                        # a label whose sense is not drawn
BAND_TINT = {"sky": 35}                         # the third sense lighter in the band: purple and sky match in greyscale



def first_sightings(life: dict) -> Dict[int, dict]:
    """Frame -> the life's first sighting in it (the one a crop and its text show)."""
    out: Dict[int, dict] = {}
    for s in sorted(life["sightings"], key=lambda s: s["frame"]):
        out.setdefault(s["frame"], s)
    return out


def frame_labels(life: dict) -> List[str]:
    """The detector's label at each decision frame of a life (labels of one frame joined, in order)."""
    by: Dict[int, List[str]] = {}
    for s in life["sightings"]:
        by.setdefault(s["frame"], []).append(s["label"])
    return [" + ".join(sorted(v)) for _, v in sorted(by.items())]


def candidate(scene: str, life: dict, tree) -> dict:
    """The selection measures of one evidence life (:data:`CRITERIA`)."""
    truths = {(m["truth"], m["source"]) for m in life["matched"]}
    senses = sorted({tree.sense(s["label"]) for s in life["sightings"]} - {None})
    shared = any(bool(set(tree.chains[a]) & set(tree.chains[b]) & set(np.flatnonzero(tree.information >= 1.0)))
                 for i, a in enumerate(senses) for b in senses[i + 1:])
    labels = frame_labels(life)
    out = {"scene": scene, "life": life["life"], "track": life["track"], "decisions": len(labels),
           "changes": sum(x != y for x, y in zip(labels, labels[1:])), "senses": len(senses),
           "labels": dict(sorted({x: labels.count(x) for x in labels}.items(), key=lambda kv: -kv[1])),
           "nyu": sorted({m["nyu"] for m in life["matched"]}), "truth": sorted(t for t, _ in truths)}
    out["S2"] = len({t for t, _ in truths}) == 1 and all(t and src in ("label", "word") for t, src in truths)
    out["S3"] = len(senses) >= 2 and shared
    out["S4"] = len(labels) >= MIN_DECISIONS
    return out


def rule_checks(rows: Sequence[dict], tree) -> dict:
    """S6, S7, S9 and the ranking's back-off (:data:`CRITERIA`) of an analysed life (:func:`analyse`)."""
    said = [r for r in rows if r["said"]]
    backoff = next((k for k, r in enumerate(rows) if r["said"] and any(
        tree.sense(label) not in (None, r["said"]) and tree.index[r["said"]] in tree.chains[tree.sense(label)]
        for label in r["evidence"])), None)
    alone = [r for r in rows if r["frame_alone_outcome"] in ("wrong", "finer")]
    return {"S6": bool(said) and all(r["outcome"] == "right" for r in said),
            "S7": bool(alone),
            "S9": bool(said) and all(float(tree.information[tree.index[r["said"]]]) >= LISTENER_BITS for r in said),
            "backoff": backoff is not None,
            "silent_before": backoff is not None and backoff > 0 and rows[backoff - 1]["said"] is None,
            "says": [{"name": name, "t": rows[a]["t"]} for name, a, _ in runs([r["said"] for r in rows])],
            "frame_alone_wrong": [{"t": r["t"], "name": r["frame_alone"], "outcome": r["frame_alone_outcome"]}
                                  for r in alone]}


def candidates(records: Sequence[dict], tree, lam: float) -> List[dict]:
    """Every life that meets S2 to S4 with its S6, S7 and back-off at the threshold ``lam``, ranked
    (:data:`CRITERIA`)."""
    found = [c for r in records for c in (candidate(r["scene"], life, tree) for life in r["lives"])
             if c["S2"] and c["S3"] and c["S4"]]
    lives = {(r["scene"], life["life"]): life for r in records for life in r["lives"]}
    for c in found:
        c.update(rule_checks(analyse(c["scene"], lives[c["scene"], c["life"]], tree, lam), tree))
    return sorted(found, key=lambda c: (not c["backoff"], not c["silent_before"], -c["changes"], -c["senses"],
                                        -c["decisions"], c["scene"], c["life"]))


def analyse(scene: str, life: dict, tree, lam: float) -> List[dict]:
    """Each decision frame of the life as the paper's rule sees it: the sightings, the faded count of each label's
    sightings, every category's share and what the rule says at the threshold ``lam``, judged against the truth,
    with what per-frame selection (the frame's label as the detector gives it) would say.  The names said come from
    :class:`decision.Pooled` over its grid, silent in the life's first ``quiet`` frames (before its tracker confirmed
    it); the shares, recomputed with :class:`evidence.Evidence`, must give the same names: through
    :func:`decision.most_specific` from the first frame after those up to the first name, which is then kept."""
    from baselines import PROBABILITIES, FrameArgmax
    from decision import PRIOR, SHARES, SILENT, Pooled, most_specific
    from evidence import Evidence, Sighting, Track
    from loss import Judge

    truth = life["matched"][0]["truth"]
    raw = sorted(life["sightings"], key=lambda s: s["frame"])
    sightings = tuple(Sighting(s["frame"], s["stamp"], s["label"], s["confidence"], s["measured"], s["weight"],
                               s["pixels"]) for s in raw)
    track = Track(f"{scene}/{life['life']}", scene, truth, sightings[0].stamp, sightings, life["quiet"])
    said = Pooled(tree).said(track)[:, SHARES.index(lam)]
    alone = FrameArgmax(tree, grid=PROBABILITIES[-1:]).said(track)[:, 0]     # the frame's label as given
    evidence, judge = Evidence(tree), Judge(tree)
    labelled = {m["frame"]: m for m in life["matched"]}
    rows = []
    def outcome(node: int) -> str:
        return "silent" if node == SILENT else ("right", "finer", "wrong")[judge.relation(int(node), truth)]

    first = SILENT
    for k, ((stamp, group), node, single) in enumerate(zip(track.frames(), said, alone)):
        evidence.add(group)
        nodes, counts, total = evidence.pooled()
        shares = counts / (total + PRIOR)
        if first == SILENT and k >= track.quiet:        # until the first name; from then on it is kept
            first = int(most_specific(tree, nodes, shares, np.array([lam]))[0])
        if first != int(node):
            raise AssertionError(f"frame {group[0].frame}: the shares do not give the rule's name")
        seen = [{"label": s["label"], "sense": tree.sense(s["label"]), "confidence": s["confidence"],
                 "bbox": s["bbox"], "pixels": s["pixels"]} for s in raw if s["frame"] == group[0].frame]
        rows.append({
            "frame": group[0].frame, "stamp": stamp, "t": stamp - sightings[0].stamp, "sightings": seen,
            "evidence": dict(evidence.belief.evidence), "total": float(total),
            "shares": {tree.nodes[n]: float(v) for n, v in zip(nodes, shares)},
            "said": None if node == SILENT else tree.nodes[node], "outcome": outcome(node),
            "frame_alone": None if single == SILENT else tree.nodes[single], "frame_alone_outcome": outcome(single),
            "labelled": labelled.get(group[0].frame)})
    return rows


def runs(values: Sequence) -> List[tuple]:
    """``(value, first index, last index)`` of each run of equal neighbours."""
    out: List[list] = []
    for k, v in enumerate(values):
        if out and out[-1][0] == v:
            out[-1][2] = k
        else:
            out.append([v, k, k])
    return [tuple(r) for r in out]


def crop_frames(rows: Sequence[dict], most: int = CROPS) -> List[int]:
    """Which decision frames get a crop (indices into ``rows``), at most ``most``: the first, the labelled ones and
    the last; then the first frame of each run of one name said (silence included), longest runs first; then, while
    fewer than ``most`` are drawn, the frame nearest the middle of the widest gap in time between two drawn ones."""
    said = sorted(runs([r["said"] for r in rows]), key=lambda run: (run[1] - run[2], run[1]))
    wanted = [0] + [k for k, r in enumerate(rows) if r["labelled"]] + [len(rows) - 1] + [a for _, a, _ in said]
    chosen: List[int] = []
    for k in wanted:
        if k not in chosen and len(chosen) < most:
            chosen.append(k)
    t = np.array([r["t"] for r in rows])
    while len(chosen) < min(most, len(rows)):
        ordered = sorted(chosen)
        gaps = [(t[b] - t[a], a, b) for a, b in zip(ordered, ordered[1:]) if b - a > 1]
        if not gaps:
            break
        _, a, b = max(gaps)
        chosen.append(int(np.argmin(np.abs(t[a + 1:b] - (t[a] + t[b]) / 2))) + a + 1)
    return sorted(chosen)


def colours_for(rows: Sequence[dict], tree) -> Dict[str, str]:
    """The colour of every node the share panel draws: the label senses the detector gives most often over the
    decision frames (at most three; ties to the more evidence summed over the frames, then the name) and every
    category said."""
    given: Dict[str, int] = {}
    held: Dict[str, float] = {}
    for r in rows:
        for x in {s["sense"] for s in r["sightings"]} - {None}:
            given[x] = given.get(x, 0) + 1
        for label, e in r["evidence"].items():
            if tree.sense(label) in given:
                held[tree.sense(label)] = held.get(tree.sense(label), 0.0) + e
    out = {n: SENSE_COLOURS[i] for i, n in
           enumerate(sorted(given, key=lambda n: (-given[n], -held.get(n, 0.0), n))[:len(SENSE_COLOURS)])}
    said = sorted({r["said"] for r in rows if r["said"]} - set(out), key=lambda n: -sum(r["said"] == n for r in rows))
    for i, n in enumerate(said):
        out[n] = SAID_COLOURS[min(i, len(SAID_COLOURS) - 1)]
    return out


# ---------------------------------------------------------------------------------------------- the crops
DPI = 300
FIGURE_CM = 18.0               # the width figure 1 is drawn at (IEEEtran's text width is 18.2 cm)
TILE_CM = (2.15, 1.72)         # one crop, width and height
CROP_MARGIN = 0.15             # share of the box's width and height shown around it
OUTLINE_PX = (4, 2)            # the mask's outline at 300 dpi: white casing and coloured line (1.0 and 0.5 pt)


def px(cm: float) -> int:
    return int(round(cm / 2.54 * DPI))


def crop_window(bbox: Sequence[float], size: Sequence[int], aspect: float,
                margin: float = CROP_MARGIN) -> Tuple[float, float, float, float]:
    """The part of the image a crop shows: the box with ``margin`` around it, widened to ``aspect`` (width over
    height) and moved inside the image; it is cut to the image when the image is too small for it."""
    x0, y0, x1, y1 = bbox
    width, height = size
    w, h = (x1 - x0) * (1 + 2 * margin), (y1 - y0) * (1 + 2 * margin)
    w, h = (h * aspect, h) if w / h < aspect else (w, w / aspect)
    w, h = min(w, width), min(h, height)
    left = min(max((x0 + x1 - w) / 2, 0.0), width - w)
    top = min(max((y0 + y1 - h) / 2, 0.0), height - h)
    return left, top, left + w, top + h


def crop_tile(bgr: np.ndarray, sighting: dict, colour: Tuple[int, int, int], tile: Tuple[int, int]) -> np.ndarray:
    """One crop (RGB, ``tile`` pixels): the window of :func:`crop_window`, scaled to fit and centred on white, with
    the mask's outline in ``colour`` on a white casing."""
    import cv2

    tw, th = tile
    left, top, right, bottom = crop_window(sighting["bbox"], sighting["size"], tw / th)
    scale = min(tw / (right - left), th / (bottom - top))
    w, h = int(round((right - left) * scale)), int(round((bottom - top) * scale))
    ox, oy = (tw - w) // 2, (th - h) // 2
    tx, ty = ox - left * scale, oy - top * scale          # a pixel centre x goes to (x + 0.5) scale - 0.5 + tx
    if scale < 1:                                         # shrink by area first, then move
        image, move = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), [[1, 0, tx], [0, 1, ty]]
    else:
        image, move = bgr, [[scale, 0, 0.5 * scale - 0.5 + tx], [0, scale, 0.5 * scale - 0.5 + ty]]
    out = np.full((th, tw, 3), 255, dtype=np.uint8)
    out[oy:oy + h, ox:ox + w] = cv2.warpAffine(image, np.array(move, dtype=float), (tw, th),
                                               flags=cv2.INTER_CUBIC)[oy:oy + h, ox:ox + w]
    lines = [np.round((np.asarray(p, dtype=float) + 0.5) * scale - 0.5 + [tx, ty]).astype(np.int32)
             for p in sighting["outline"]]
    cv2.polylines(out, lines, True, (255, 255, 255), OUTLINE_PX[0], cv2.LINE_AA)
    cv2.polylines(out, lines, True, colour[::-1], OUTLINE_PX[1], cv2.LINE_AA)
    return out[:, :, ::-1]


def tile_lefts(n: int) -> List[int]:
    """The left edge (pixels at :data:`DPI`) of each of ``n`` crops spread across :data:`FIGURE_CM`."""
    gap = (px(FIGURE_CM) - n * px(TILE_CM[0])) // max(n - 1, 1)
    return [i * (px(TILE_CM[0]) + gap) for i in range(n)]


def crops_strip(sequence: Path, picks: Sequence[Tuple[int, dict, Tuple[int, int, int]]]) -> np.ndarray:
    """The crops side by side across :data:`FIGURE_CM` (RGB, at :func:`tile_lefts`); ``picks`` holds ``(recording
    frame, sighting, outline colour)``, the frame read from the file the replay read it from."""
    import cv2

    tile = (px(TILE_CM[0]), px(TILE_CM[1]))
    strip = np.full((tile[1], px(FIGURE_CM), 3), 255, dtype=np.uint8)
    for x, (frame, sighting, colour) in zip(tile_lefts(len(picks)), picks):
        bgr = cv2.imread(str(sequence / "rgb" / f"{frame:06d}.jpg"))
        if bgr is None:
            raise FileNotFoundError(f"{sequence.name}: frame {frame}")
        strip[:, x:x + tile[0]] = crop_tile(bgr, sighting, colour, tile)
    return strip


def mask_luma(sequence: Path, picks: Sequence[Tuple[int, dict]]) -> float:
    """S8: the median BT.601 luma (8-bit sRGB) of the pixels inside the mask outlines of ``picks``, ``(recording
    frame, sighting)`` pairs, read from the files the replay read."""
    import cv2

    values = []
    for frame, sighting in picks:
        bgr = cv2.imread(str(sequence / "rgb" / f"{frame:06d}.jpg"))
        if bgr is None:
            raise FileNotFoundError(f"{sequence.name}: frame {frame}")
        mask = np.zeros(bgr.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [np.asarray(p, dtype=np.int32) for p in sighting["outline"]], 1)
        values.append(bgr[mask > 0].astype(float) @ (0.114, 0.587, 0.299))
    return float(np.median(np.concatenate(values)))


# ---------------------------------------------------------------------------------------------- figure 1 (tikz)
PLOT_X = (1.75, 15.55)         # cm: the time axis; line labels to its right, row names to its left
PLOT_Y = (-3.30, -6.00)        # cm: shares 1 and 0
TEXT_TOP = -TILE_CM[1] - 0.10  # cm: the text under the crops starts here
DETECTOR_Y = (-6.22, -6.62)    # cm: the band of the detector's labels
SAID_Y = (-6.76, -7.16)        # cm: the band of what the robot says
LINE = 0.296                   # cm: one line of 7 pt text at 8.4 pt leading
CHAR = 0.118                   # cm: the mean advance of a character of 7 pt Helvetica (letters, digits, spaces)
MARK_CM = 0.2                  # cm: a run of a name said this wide holds its mark (a check or a cross at 7 pt)
TEX_HEAD = r"""\definecolor{tnBlue}{RGB}{0,114,178}\definecolor{tnGreen}{RGB}{0,158,115}%
\definecolor{tnPurple}{RGB}{204,121,167}\definecolor{tnSky}{RGB}{86,180,233}\definecolor{tnBlack}{RGB}{0,0,0}%
\definecolor{tnOther}{RGB}{170,170,170}%"""
TEX_STYLES = r"""  txt/.style={font=\fontsize{7}{8.4}\selectfont\sffamily,inner sep=0pt},
  small/.style={font=\fontsize{6.3}{7.4}\selectfont\sffamily,inner sep=0pt},
  lead/.style={draw=black!45,line width=.35pt},"""
TEX_NAMES = {"blue": "tnBlue", "green": "tnGreen", "purple": "tnPurple", "sky": "tnSky", "black": "tnBlack"}


def tex_colour(name: Optional[str], other: str = "tnOther") -> str:
    """The TeX colour of a colour name; ``other`` for a node drawn in none."""
    return TEX_NAMES.get(name or "", other)


def f(x: float) -> str:
    """A coordinate in cm for tikz."""
    return f"{x:.3f}".rstrip("0").rstrip(".") if abs(x) >= 5e-4 else "0"


def fits(text: str, width_cm: float) -> bool:
    return len(text) * CHAR + 0.12 <= width_cm


def spread(ys: Sequence[float], gap: float, low: float) -> List[float]:
    """Label heights (cm, up positive) moved apart by at least ``gap``, each as near its own as can be, none below
    ``low``."""
    order = sorted(range(len(ys)), key=lambda i: -ys[i])
    placed: List[float] = []
    for i in order:
        placed.append(ys[i] if not placed else min(ys[i], placed[-1] - gap))
    lift = max(0.0, low - placed[-1]) if placed else 0.0
    out = [0.0] * len(ys)
    for i, y in zip(order, placed):
        out[i] = y + lift
    return out


def tex(text: str) -> str:
    """Plain text for LaTeX."""
    return "".join("\\" + c if c in "&%#_$" else c for c in text)


def ticks(span: float) -> List[float]:
    step = next(s for s in (1, 2, 5, 10, 20, 50) if span / s <= 10)
    return [k * step for k in range(int(span // step) + 1)]


def track_tex(rec: dict) -> str:
    """Fig. 1: the crops with what the detector said, the shares over time with the threshold, and the bands of
    the detector's labels and of what the robot says, from the record :func:`draw` writes."""
    rows, colours, every, lam = rec["frames"], rec["colours"], rec["every_s"], rec["threshold"]["value"]
    span = rows[-1]["t"] + every
    x0, x1 = PLOT_X
    top, bottom = PLOT_Y

    def X(t: float) -> float:
        return x0 + (x1 - x0) * t / span

    def Y(share: float) -> float:
        return bottom + (top - bottom) * share

    def cell(k: int) -> float:
        return min(rows[k + 1]["t"] - rows[k]["t"], every) if k + 1 < len(rows) else every

    out = [f"% Fig. 1 (fig:track), written by tools/figures/track_naming_figures.py from track_naming.json: edit the",
           f"% script, not this file. Scene {rec['scene']}, evidence life {rec['life']} (tracker id {rec['track']}).",
           r"\begin{figure*}[t]", r"\centering", TEX_HEAD,
           r"\begin{tikzpicture}[x=1cm,y=1cm,", TEX_STYLES, "]",
           rf"\node[anchor=north west,inner sep=0pt] at (0,0) {{\includegraphics[width={f(FIGURE_CM)}cm]"
           r"{figures/track_crops.pdf}};"]
    # the crops: time, label and confidence; a lead to the time on the axis
    for c in rec["crops"]:
        r, s = rows[c["index"]], rows[c["index"]]["sightings"][0]
        xc = c["left_cm"] + TILE_CM[0] / 2
        colour = tex_colour(colours.get(s["sense"] or ""), "black")
        when = rf"{r['t']:.1f}\,s" + (", labelled frame" if r["labelled"] else "")
        out += [rf"\node[small,anchor=north west,fill=white,inner xsep=1.2pt,inner ysep=1pt] at "
                rf"({f(c['left_cm'] + 0.05)},-0.05) {{{when}}};",
                rf"\node[txt,anchor=north,text={colour}] at ({f(xc)},{f(TEXT_TOP)}) {{\textbf{{{tex(s['label'])}}}}};",
                rf"\node[txt,anchor=north] at ({f(xc)},{f(TEXT_TOP - LINE)}) "
                rf"{{$c$ {s['confidence']:.2f}}};",
                rf"\draw[lead] ({f(xc)},{f(TEXT_TOP - 2 * LINE - 0.04)}) -- ({f(X(r['t']))},{f(top)});",
                rf"\draw[black!30,line width=.3pt,densely dotted] ({f(X(r['t']))},{f(top)}) -- "
                rf"({f(X(r['t']))},{f(SAID_Y[1])});"]
    # the share panel
    for share in (0.25, 0.5, 0.75, 1.0):
        out.append(rf"\draw[black!12,line width=.3pt] ({f(x0)},{f(Y(share))}) -- ({f(x1)},{f(Y(share))});")
    for share in (0.0, 0.5, 1.0):
        out.append(rf"\node[small,anchor=east] at ({f(x0 - 0.06)},{f(Y(share))}) {{{share:g}}};")
    out += [rf"\draw[black!60,line width=.4pt] ({f(x0)},{f(top)}) -- ({f(x0)},{f(bottom)}) -- ({f(x1)},{f(bottom)});",
            rf"\node[txt,rotate=90,anchor=south] at ({f(x0 - 0.45)},{f((top + bottom) / 2)}) {{share $\pi$}};",
            rf"\draw[black,line width=.5pt,dashed] ({f(x0)},{f(Y(lam))}) -- ({f(x1)},{f(Y(lam))});",
            rf"\node[small,anchor=south west,fill=white,inner sep=1pt] at ({f(x0 + 0.06)},{f(Y(lam) + 0.04)}) "
            rf"{{threshold $\lambda = {lam:.2f}$}};"]
    star = rec["pooling"]["index"]
    out += [rf"\draw[black!75,line width=.45pt] ({f(X(rows[star]['t']))},{f(top)}) -- "
            rf"({f(X(rows[star]['t']))},{f(SAID_Y[1])});",
            rf"\node[small,anchor=north west,fill=white,inner sep=1pt] at "
            rf"({f(X(rows[star]['t']) + 0.05)},{f(top - 0.05)}) {{Fig.~\ref{{fig:pooling}}}};"]
    # the categories said first, the most general widest, so that a finer one running on it shows inside it; then
    # the label senses
    said = sorted(rec["said"], key=lambda n: rec["bits"][n])
    drawn = said + [n for n in colours if n not in said]
    ends = []
    for node in drawn:
        points = " ".join(f"({f(X(r['t']))},{f(Y(r['shares'].get(node, 0.0)))})" for r in rows)
        width = f"{0.95 + 0.85 * (len(said) - 1 - said.index(node)):.2f}pt" if node in said else ".7pt"
        out.append(rf"\draw[{tex_colour(colours[node])},line width={width},line join=round] plot coordinates "
                   rf"{{{points}}};")
        ends.append(Y(rows[-1]["shares"].get(node, 0.0)))
    for node, y in zip(drawn, spread(ends, LINE * 0.95, bottom + 0.1)):
        name = rf"\textbf{{{tex(lemma(node))}}}" if node in rec["said"] else tex(lemma(node))
        out.append(rf"\node[txt,anchor=west,text={tex_colour(colours[node])}] at ({f(x1 + 0.1)},{f(y)}) {{{name}}};")
    # the bands
    for (y0, y1), name in ((DETECTOR_Y, "detector"), (SAID_Y, "robot says")):
        out.append(rf"\node[txt,anchor=east] at ({f(x0 - 0.08)},{f((y0 + y1) / 2)}) {{{name}}};")
    labels = [" + ".join(sorted(s["label"] for s in r["sightings"])) for r in rows]
    for k, r in enumerate(rows):
        sense = r["sightings"][0]["sense"] or ""
        style = (f"fill={tex_colour(colours[sense])}!{BAND_TINT.get(colours[sense], 65)}" if sense in colours else
                 "fill=white,draw=black!30,line width=.3pt")
        out.append(rf"\path[{style}] ({f(X(r['t']))},{f(DETECTOR_Y[0])}) rectangle "
                   rf"({f(X(r['t'] + cell(k)))},{f(DETECTOR_Y[1])});")
        said = r["said"]
        fill = f"{tex_colour(colours.get(said))}!40" if said else "black!8"
        out.append(rf"\fill[{fill}] ({f(X(r['t']))},{f(SAID_Y[0])}) rectangle "
                   rf"({f(X(r['t'] + cell(k)))},{f(SAID_Y[1])});")
    seen = np.cumsum([0] + [rows[k]["t"] - rows[k - 1]["t"] > 1.5 * rec["every_s"] for k in range(1, len(rows))])
    for (label, _), a, b in runs(list(zip(labels, seen))):
        width = X(rows[b]["t"] + cell(b)) - X(rows[a]["t"])
        if fits(label, width):
            out.append(rf"\node[small] at ({f((X(rows[a]['t']) + X(rows[b]['t'] + cell(b))) / 2)},"
                       rf"{f(sum(DETECTOR_Y) / 2)}) {{{tex(label)}}};")
    # each run of one name said: the name and a mark (right, wrong, finer), or the mark alone in a run too short for
    # the name, whose colour then names it
    marks = {"right": (r"\,\checkmark", r"\checkmark"), "wrong": (r"\,$\times$", r"$\times$"),
             "finer": (" (finer)", ""), "silent": ("", "")}
    for (name, _), a, b in runs(list(zip([r["said"] for r in rows], seen))):
        width = X(rows[b]["t"] + cell(b)) - X(rows[a]["t"])
        full, short = marks[rows[a]["outcome"]]
        if not name:
            text = "silent" if fits("silent", width) else ""
        elif fits(lemma(name) + ("  " if short else full), width):
            text = tex(lemma(name)) + full
        else:
            text = short if width >= MARK_CM else ""
        if text:
            style = "txt" if name else "small,text=black!60,font=\\fontsize{6.3}{7.4}\\selectfont\\sffamily\\itshape"
            out.append(rf"\node[{style}] at ({f((X(rows[a]['t']) + X(rows[b]['t'] + cell(b))) / 2)},"
                       rf"{f(sum(SAID_Y) / 2)}) {{{text}}};")
    out.append(rf"\node[txt,anchor=west] at ({f(x1 + 0.1)},{f(sum(SAID_Y) / 2)}) {{truth: "
               rf"\textbf{{{tex(lemma(rec['truth']))}}}}};")
    # the time axis
    for t in ticks(span):
        out += [rf"\draw[black!60,line width=.4pt] ({f(X(t))},{f(SAID_Y[1])}) -- ({f(X(t))},{f(SAID_Y[1] - 0.07)});",
                rf"\node[small,anchor=north] at ({f(X(t))},{f(SAID_Y[1] - 0.11)}) {{{t:g}}};"]
    out += [rf"\node[txt,anchor=north] at ({f((x0 + x1) / 2)},{f(SAID_Y[1] - 0.40)}) "
            r"{time since the track's first detection (s)};",
            r"\end{tikzpicture}", rec["captions"]["track"], r"\label{fig:track}", r"\end{figure*}", ""]
    return wrapped("\n".join(out))


# ---------------------------------------------------------------------------------------------- figure 2 (tikz)
COLUMN_CM = 8.8                # the width figure 2 is drawn at (IEEEtran's column is 8.86 cm)
MOST_SENSES = 4                # label senses drawn as columns, at most
SENSE_FLOOR = 0.1              # a label sense drawn holds at least this share of the track's total evidence
ROW = 0.30                     # cm between the rows of figure 2
NAME_X, DOT_X, DOT_PITCH = 0.0, 2.75, 0.40     # cm: category words; the first label column, and the pitch
BITS_X = 5.30                  # cm: right edge of the information column
BAR_X = (5.45, 7.95)           # cm: share 0 and 1
HEAD = 1.15                    # cm above the first row kept for the column heads


def fragment(row: dict, tree, lam: float) -> dict:
    """The WordNet fragment of one decision frame as figure 2 draws it.  Columns: the label senses that hold at
    least :data:`SENSE_FLOOR` of the track's evidence or pool into the name said (most evidence first, at most
    :data:`MOST_SENSES`), each with the faded count of its labels' sightings; the others are summed in one column.
    Rows: every category on the drawn senses' chains, in the order in which the rule prefers them (information, then
    share, then :attr:`cognitus_spatial.track_naming.Tree.rank`), each with the columns whose chain holds it, its
    share, its information and its status: said, passes the threshold ``lam``, below it, or under one bit."""
    senses: Dict[str, Dict[str, float]] = {}
    without: Dict[str, float] = {}
    for label, e in sorted(row["evidence"].items()):
        sense = tree.sense(label)
        (senses.setdefault(sense, {}) if sense is not None else without)[label] = e
    held = sorted(senses, key=lambda x: (-sum(senses[x].values()), x))
    on = {x: set(tree.chains[x].tolist()) for x in held}
    said = tree.index[row["said"]] if row["said"] else None
    drawn = [x for x in held if sum(senses[x].values()) >= SENSE_FLOOR * row["total"] or said in on[x]][:MOST_SENSES]
    others = {label: e for x in held if x not in drawn for label, e in senses[x].items()}
    others.update(without)
    rows = []
    for i in sorted({i for x in drawn for i in on[x]}):
        n = tree.nodes[i]
        share, bits = row["shares"][n], float(tree.information[i])
        rows.append({"node": n, "word": lemma(n), "share": share, "bits": bits, "rank": int(tree.rank[i]),
                     "columns": [x for x in drawn if i in on[x]],
                     "others": sum(e for x in held if x not in drawn and i in on[x] for e in senses[x].values()),
                     "status": "said" if n == row["said"] else "under one bit" if bits < 1.0 else
                     "passes" if share >= lam else "below"})
    rows.sort(key=lambda r: (-r["bits"], -r["share"], r["rank"]))
    return {"frame": row["frame"], "t": row["t"], "total": row["total"], "said": row["said"],
            "senses": [{"sense": x, "word": lemma(x), "labels": senses[x], "evidence": sum(senses[x].values())}
                       for x in drawn],
            "others": others, "rows": rows}


SHARE_LABEL_CM = 0.5           # width of a share printed beside its bar (small font, "0.704")


def share_x(end: float, line: float) -> float:
    """Where a bar's share is printed: just after the bar, or just after the threshold line when it would cross it."""
    x = end + 0.03
    return line + 0.05 if x < line < x + SHARE_LABEL_CM else x


def pooling_tex(rec: dict) -> str:
    """Fig. 2: the fragment at the frame :func:`pooling_frame` picks, from the record :func:`draw` writes."""
    frag, colours, lam = rec["pooling"], rec["colours"], rec["threshold"]["value"]
    rows, senses = frag["rows"], frag["senses"]
    said = tex_colour(colours.get(frag["said"] or ""))
    columns = [s["sense"] for s in senses] + (["others"] if frag["others"] else [])

    def Y(k: int) -> float:
        return -HEAD - (k + 0.5) * ROW

    def B(share: float) -> float:
        return BAR_X[0] + (BAR_X[1] - BAR_X[0]) * share

    out = [f"% Fig. 2 (fig:pooling), written by tools/figures/track_naming_figures.py from track_naming.json: edit the",
           f"% script, not this file. Scene {rec['scene']}, evidence life {rec['life']}, decision frame at "
           f"{frag['t']:.1f} s.", r"\begin{figure}[t]", r"\centering", TEX_HEAD,
           r"\begin{tikzpicture}[x=1cm,y=1cm,", TEX_STYLES, "]"]
    bottom = Y(len(rows) - 1) - ROW / 2
    # the column heads: each drawn label sense with the faded count of its labels' sightings, then the other labels
    for j, col in enumerate(columns):
        x = DOT_X + j * DOT_PITCH
        if col == "others":
            n = len(frag["others"])
            head = rf"{n} other label{'s' if n > 1 else ''}, $e$ {sum(frag['others'].values()):.2f}"
            colour = "black!60"
        else:
            s = senses[j]
            labels = ", ".join(tex(label) for label in s["labels"])
            name = tex(s["word"]) if list(s["labels"]) == [s["word"]] else rf"{tex(s['word'])} ({labels})"
            head = rf"\textbf{{{name}}} $e$ {s['evidence']:.2f}"
            colour = tex_colour(colours.get(col), "black!55")
        last = max(k for k, r in enumerate(rows) if (col in r["columns"] if col != "others" else r["others"] > 0))
        out += [rf"\node[small,anchor=south west,rotate=45,text={colour}] at ({f(x - 0.05)},{f(-HEAD + 0.04)}) "
                rf"{{{head}}};",
                rf"\draw[{colour},line width=.5pt] ({f(x)},{f(-HEAD)}) -- ({f(x)},{f(Y(last))});"]
    out.append(rf"\draw[black,line width=.5pt,dashed] ({f(B(lam))},{f(-HEAD)}) -- ({f(B(lam))},{f(bottom)});")
    # the rows, in the rule's order: the first that passes the threshold is said
    for k, r in enumerate(rows):
        y = Y(k)
        text = {"said": "black", "passes": "black", "below": "black!50", "under one bit": "black!50"}[r["status"]]
        bar = {"said": said, "passes": "black!55", "below": "black!22", "under one bit": "black!22"}[r["status"]]
        name = rf"\textbf{{{tex(r['word'])}}}" if r["status"] == "said" else tex(r["word"])
        if r["status"] == "said":
            out.append(rf"\fill[{said}!14] ({f(-0.05)},{f(y - ROW / 2)}) rectangle ({f(COLUMN_CM)},{f(y + ROW / 2)});")
        out += [rf"\node[txt,anchor=west,text={text}] at ({f(NAME_X)},{f(y)}) {{{name}}};",
                rf"\node[txt,anchor=east,text={text}] at ({f(BITS_X)},{f(y)}) {{{r['bits']:.2f}}};",
                rf"\fill[{bar}] ({f(BAR_X[0])},{f(y - ROW * 0.3)}) rectangle ({f(B(r['share']))},{f(y + ROW * 0.3)});",
                rf"\node[txt,anchor=west,text={text},fill={said + '!14' if r['status'] == 'said' else 'white'},"
                rf"inner xsep=.6pt] at ({f(share_x(B(r['share']), B(lam)))},{f(y)}) {{{r['share']:.3f}}};"]
        if k and r["bits"] < 1.0 <= rows[k - 1]["bits"]:            # the rule never says what is under one bit
            out.append(rf"\draw[black!45,line width=.4pt,densely dotted] ({f(NAME_X)},{f(y + ROW / 2)}) -- "
                       rf"({f(COLUMN_CM)},{f(y + ROW / 2)});")
        for j, col in enumerate(columns):
            x = DOT_X + j * DOT_PITCH
            if col == "others":
                if r["others"] > 0:
                    out.append(rf"\draw[black!60,fill=white,line width=.5pt] ({f(x)},{f(y)}) circle (.055);")
            elif col in r["columns"]:
                out.append(rf"\fill[{tex_colour(colours.get(col), 'black!55')}] ({f(x)},{f(y)}) circle (.07);")
    out += [rf"\draw[black!60,line width=.4pt] ({f(BAR_X[0])},{f(-HEAD)}) -- ({f(BAR_X[0])},{f(bottom)});",
            rf"\node[small,anchor=north] at ({f(B(lam))},{f(bottom - 0.05)}) {{$\lambda = {lam:.2f}$}};",
            rf"\node[small,anchor=north west] at ({f(BAR_X[0])},{f(bottom - 0.05)}) {{share $\pi$}};",
            rf"\node[small,anchor=north east] at ({f(BITS_X)},{f(bottom - 0.05)}) {{$I$, bits}};",
            rf"\node[small,anchor=north west] at ({f(NAME_X)},{f(bottom - 0.05)}) {{category}};",
            rf"\node[small,anchor=north west] at ({f(NAME_X)},{f(bottom - 0.05 - LINE)}) "
            rf"{{$E$ {frag['total']:.2f},\enspace$E_0$ {rec['prior']:g},\enspace$\pi = e/(E + E_0)$}};",
            r"\end{tikzpicture}", rec["captions"]["pooling"], r"\label{fig:pooling}", r"\end{figure}", ""]
    return wrapped("\n".join(out))


# ---------------------------------------------------------------------------------------------- captions
def wrapped(text: str, width: int = 118) -> str:
    """LaTeX source broken at spaces into lines of at most ``width`` columns (the paper's limit is 120)."""
    import textwrap

    return "\n".join("\n".join(textwrap.wrap(line, width, break_long_words=False, break_on_hyphens=False,
                                             subsequent_indent="  " if line.startswith((" ", "\\", "(")) else ""))
                     or line for line in text.split("\n"))


def listed(words: Sequence[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


NUMBERS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")


def counted(n: int) -> str:
    """``n`` in words up to twelve, else in digits (the paper's style)."""
    return NUMBERS[n] if n < len(NUMBERS) else f"{n:,}"


def article(word: str) -> str:
    return ("an " if word[:1].lower() in "aeiou" else "a ") + word


def captions(rec: dict) -> Dict[str, str]:
    """The captions of both figures (UK English), from the record: what each figure shows and how to read it.  What
    happens along the track is told in the paper's text, where the figures are cited."""
    rows, frag, lam = rec["frames"], rec["pooling"], rec["threshold"]["value"]
    truth = tex(lemma(rec["truth"]))
    senses = sum(c in SENSE_COLOURS for c in rec["colours"].values())
    most = "most frequent label" if senses == 1 else f"{counted(senses)} most frequent labels"
    outcomes = {r["outcome"] for r in rows}
    marks = [f"{m} marks {what}" for m, what, o in ((r"$\checkmark$", "a correct name", "right"),
                                                     (r"$\times$", "a wrong name", "wrong"),
                                                     ("finer", "a name finer than the ground truth", "finer"))
             if o in outcomes]
    track = (
        rf"\caption{{One object tracked by the robot: {article(truth)} in an NYU Depth V2 recording, processed by the "
        rf"robot's detector and tracker. Top: {counted(len(rec['crops']))} of the {len(rows)} decision frames, each "
        rf"with its time, the detector's label and its confidence $c$. Middle: the share $\pi$ of the track's "
        rf"evidence for the detector's {most} and for the name that the robot says (bold), against the threshold "
        rf"$\lambda = {lam:.2f}$. Bottom: the detector's label and the robot's name at each decision frame. Grey is "
        rf"silence{', and ' + listed(marks) if marks else ''}. The vertical line marks the frame of "
        rf"Fig.~\ref{{fig:pooling}}.}}")
    others = frag["others"]
    rest = ("" if not others else
            rf"; the last column holds the other label, with $e = {sum(others.values()):.2f}$, and its open dots mark "
            r"the categories on its chain" if len(others) == 1 else
            rf"; the last column holds the {counted(len(others))} other labels, with $e = {sum(others.values()):.2f}$ "
            r"together, and its open dots mark the categories on their chains")
    named = next(r for r in frag["rows"] if r["node"] == frag["said"])
    pooling = (
        rf"\caption{{How the robot names the {truth} of Fig.~\ref{{fig:track}} at {frag['t']:.1f}\,s, the first frame "
        rf"at which it names it. Columns: the label senses of the track, each with its evidence $e${rest}. A dot "
        rf"marks each category on a sense's WordNet chain. Rows: these categories, most informative first, with their "
        rf"information $I$ and their share $\pi$ of the evidence. Grey rows cannot be said: their share is below the "
        rf"threshold $\lambda = {lam:.2f}$, or they carry less than one bit (below the dotted line). The first row "
        rf"that passes is \emph{{{tex(named['word'])}}}.}}")
    return {"track": wrapped(track), "pooling": wrapped(pooling)}


# ---------------------------------------------------------------------------------------------- draw
def pooling_frame(rows: Sequence[dict]) -> int:
    """The decision frame figure 2 draws: the first at which a name is said, the only frame whose shares choose the
    name (it is kept from then on); else the last frame."""
    return next((k for k, r in enumerate(rows) if r["said"]), len(rows) - 1)


def figure_record(record: dict, life: dict, tree, threshold: dict, ranked: Sequence[dict] = (),
                  skipped: Optional[Dict[str, str]] = None) -> dict:
    """Everything both figures show, for one evidence life of a replay record at the calibrated ``threshold``
    (``run_oracle.calibrated``): the JSON written next to them."""
    from decision import HALF_LIFE, PRIOR

    rows = analyse(record["scene"], life, tree, threshold["value"])
    colours = colours_for(rows, tree)
    picks = crop_frames(rows)
    star = pooling_frame(rows)
    at = first_sightings(life)
    rec = {
        "scene": record["scene"], "life": life["life"], "track": life["track"], "detector": record["detector"],
        "engine": record["engine"], "profile": record["profile"], "every_s": record["every_s"],
        "replay_equals_pilot": record.get("same_as_pilot"),
        "criteria": list(CRITERIA), "candidates": list(ranked), "skipped": dict(skipped or {}),
        "truth": life["matched"][0]["truth"], "matched": life["matched"],
        "threshold": dict(threshold), "prior": PRIOR, "half_life_s": HALF_LIFE,
        "colours": colours, "bits": {n: float(tree.information[tree.index[n]]) for n in colours},
        "said": sorted({r["said"] for r in rows if r["said"]}),
        "crops": [{"index": k, "frame": rows[k]["frame"], "t": rows[k]["t"], "left_cm": x / DPI * 2.54,
                   "window": crop_window(at[rows[k]["frame"]]["bbox"], at[rows[k]["frame"]]["size"],
                                         TILE_CM[0] / TILE_CM[1])}
                  for k, x in zip(picks, tile_lefts(len(picks)))],
        "pooling": {"index": star, **fragment(rows[star], tree, threshold["value"])},
        "frames": rows,
    }
    rec["captions"] = captions(rec)
    return rec


def draw(argv: Sequence[str]) -> Optional[dict]:
    from pointcloud import save_pdf
    from run_oracle import calibrated
    from cognitus_spatial.track_naming import Tree

    p = argparse.ArgumentParser(prog="track_naming_figures.py draw")
    p.add_argument("replay", type=Path, help="the replay's out dir")
    p.add_argument("--sequences", type=Path, required=True, help="data/sequences_full")
    p.add_argument("--calibration", type=Path, required=True,
                   help="run_oracle.py's JSON of E2 calibrated on the development homes: the rule's threshold")
    p.add_argument("--figures", type=Path, help="where the figures go (required unless --list)")
    p.add_argument("--skip", action="append", default=[], help="scene:life=reason: a candidate that fails S5")
    p.add_argument("--s5", help="how the drawn candidate was seen to pass S5 (required unless --list)")
    p.add_argument("--list", action="store_true", help="print the candidates that pass S2 to S4 and S6 to S9, in "
                   "rank order, and draw nothing")
    a = p.parse_args(argv)
    if not a.list and (a.figures is None or a.s5 is None):
        p.error("--figures and --s5 are required to draw")
    tree = Tree.from_vocabulary()
    threshold = calibrated(a.calibration)
    records = [json.loads(path.read_text()) for path in sorted(a.replay.glob("*.json"))]
    lives = {(r["scene"], life["life"]): (r, life) for r in records for life in r["lives"]}
    ranked = candidates(records, tree, threshold["value"])
    skipped = dict(x.split("=", 1) for x in a.skip)
    chosen = None
    for c in (c for c in ranked if c["S6"] and c["S7"] and c["S9"]):   # S8 in rank order, until the first passing S5 to S9
        record, life = lives[c["scene"], c["life"]]
        rows, at = analyse(c["scene"], life, tree, threshold["value"]), first_sightings(life)
        c["luma"] = round(mask_luma(a.sequences / c["scene"], [(rows[k]["frame"], at[rows[k]["frame"]])
                                                              for k in crop_frames(rows)]), 1)
        c["S8"] = c["luma"] >= LUMA_FLOOR
        if a.list and c["S8"]:
            print(json.dumps({k: c[k] for k in ("scene", "life", "truth", "backoff", "silent_before", "changes",
                                                "luma", "says", "frame_alone_wrong", "labels")}))
        elif c["S8"] and f"{c['scene']}:{c['life']}" not in skipped:
            chosen = c
            break
    if a.list:
        return None
    if chosen is None:
        raise SystemExit("no candidate passes S5 to S9")
    record, life = lives[chosen["scene"], chosen["life"]]
    rec = figure_record(record, life, tree, threshold, ranked, skipped)
    rec["S5"] = a.s5
    at = first_sightings(life)
    rgb = {k: tuple(COLOURS[c]) for k, c in rec["colours"].items()}
    picks = [(c["frame"], at[c["frame"]], rgb.get(tree.sense(at[c["frame"]]["label"]) or "", OTHER))
             for c in rec["crops"]]
    a.figures.mkdir(parents=True, exist_ok=True)
    save_pdf(a.figures / "track_crops.pdf", crops_strip(a.sequences / record["scene"], picks))
    write_figures(a.figures, rec)
    return rec


def write_figures(folder: Path, rec: dict) -> None:
    """The two figures' LaTeX and the record, into ``folder``."""
    (folder / "track.tex").write_text(track_tex(rec))
    (folder / "pooling.tex").write_text(pooling_tex(rec))
    (folder / "track_naming.json").write_text(json.dumps(rec, indent=1) + "\n")


def recaption(argv: Sequence[str]) -> None:
    """The captions written again from a figures folder's record; the drawn parts and every number stay as drawn."""
    p = argparse.ArgumentParser(prog="track_naming_figures.py captions")
    p.add_argument("figures", type=Path, help="a folder that draw wrote")
    a = p.parse_args(argv)
    rec = json.loads((a.figures / "track_naming.json").read_text())
    rec["captions"] = captions(rec)
    write_figures(a.figures, rec)


def main(argv: Optional[Sequence[str]] = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {"replay": replay, "draw": draw, "captions": recaption}
    if not argv or argv[0] not in commands:
        raise SystemExit(__doc__)
    commands[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
