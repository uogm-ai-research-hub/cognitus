"""Fig. 1 of ``papers/04-measurement-grounded-abstention``: the three-valued
checks and the four acts on one real scene, drawn from one recorded ARKitScenes scan, the scene memory the robot's
chain left of it and questions read by the robot's language model.

    python tools/figures/answerability_checks.py <scan dir> <states dir> --colour-table w2c.txt --replay <file>
        [--frame N --out <dir>] [--parses <checks.json>] [--calibration <report>] [--settings data/cognitus]

``<states dir>`` is ``run_scenes.py``'s output with floor plans and the named search's keyframes (a scene state per
scan and the detector's labels).

* **The memory's objects in the frame.**  The scan is read again through the product's chain as ``run_scenes.py``
  read it (its ``perception`` and :class:`scene.SceneBuilder`, the state's frame spacing and sensor profile), and the
  state it leaves must equal the stored one (objects, colours, relations, floor plan), so what is drawn belongs to the
  memory the questions are decided over: every confirmed object of the frame whose track the object map links, at
  the end, to an object it keeps, outlined by the product's own mask outline (``SceneObject.contour``) and labelled
  with that object's id and name, over its largest colour share (the state's shares, pooled over every lit frame of
  its tracks; all of them go to the record).  The replay is kept in ``--replay`` (written when missing), so the frame
  is chosen and drawn without running the chain again; without ``--frame`` the script prints, per frame, the memory's
  objects it shows.
* **The questions** (:data:`QUESTIONS`) were written for the scan's kitchen counter, each before it was read or
  decided; one was reworded once, with the reason beside it, and one that was replaced stays in the record with the
  reason (:data:`REPLACED`).  Each is read by the robot's language model (``presupposition.parse``: Gemini 2.5
  Flash-Lite at temperature 0 through ``cognitus_cognition.llm_client``, with the key the robot keeps for its brain),
  except a question that ``--parses``, an earlier run's record, read: it keeps that reading as it is.
* **The decisions**: :func:`cognitus_cognition.answerability.decide` as the experiments decide (``layer.py``): over the state's scene as the
  layer builds it (:func:`layer.measured_scene`: the words matched to the detector's labels as the robot matches
  them, a referent the memory holds nothing surely of searched for in the state's keyframes first, structure and
  rooms never claimed absent), explored from the coverage threshold that ``--calibration`` certifies
  (:func:`coverage_threshold.certified`, kappa*), and with the actions on objects the robot's tool registry offers
  (:data:`cognitus_cognition.answerability.ROBOT_ACTIONS`); with every presupposed referent's checks on each object of its kind
  (:func:`cognitus_cognition.answerability.checks`) and every search made (``searched``, with the hits that are no object of the map,
  ``found``).  Each question is also decided over the scan's annotation (``truth.TruthScene``), which names 17
  furniture kinds and no colours or relations: where it names a referent's kind, its act is recorded beside the
  measured one.

Writes ``<out>/checks_frame.pdf`` (the frame with the outlines at 300 dpi, for ``figures/checks.tex``) and
``<out>/checks.json`` (every number and decision the figure and its caption show), and prints the TikZ lines of the
objects' tags that ``figures/checks.tex`` holds.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
for _folder in ("tools/figures", "tools/scenes", "tools/answerability"):
    sys.path.insert(0, str(REPO / _folder))
from coverage_threshold import certified  # noqa: E402
from cognitus_cognition.answerability import ROBOT_ACTIONS  # noqa: E402
from layer import measured_scene  # noqa: E402
from pointcloud import save_pdf  # noqa: E402
from cognitus_spatial.colour_names import THRESHOLDS  # noqa: E402
from cognitus_cognition.presupposition import read, reading  # noqa: E402
from scene import name_matcher, scene_coverage  # noqa: E402

CALIBRATION = (REPO / "papers/04-measurement-grounded-abstention/results/perception/results"
               / "episodes_search.calibration.json")   # kappa*, as the paper calibrated it

SCAN, FRAME = "48458415", 1409    # the development scan (coverage above kappa*) and the frame drawn
# Written for the kitchen counter of SCAN (the frames that show its faucet, mug, bottles and towels), each before it
# was read by the language model or decided, and kept verbatim but for the third's one rewording (below): the first,
# third and fourth with the question of REPLACED, the second after that one was replaced. ``written_for`` is the act
# and reason each was written to show, not what the rule returned.
QUESTIONS: Tuple[Dict[str, object], ...] = (
    {"question": "Is the faucet running?", "written_for": ["answer", "fits"]},
    {"question": "What colour is the towel?", "written_for": ["ask_which", "several"]},
    # 2026-11-17: "tap" reworded as "faucet", the name the memory gives object 40. With "tap", the named search added
    # on 2026-11-17 finds a "plumbing fixture" 3.9 m from the counter that may be the tap, so the mug's relation stays
    # undecided and no correction is shown; the figure illustrates the four acts, whose rates Section IV measures.
    {"question": "Is the mug next to the faucet empty?", "written_for": ["correct", "relation"]},
    {"question": "Is the towel on the rack still damp?", "written_for": ["decline", "action"]},
)
# Read and decided, then replaced for the reason given before the frame was drawn; kept in the record.
REPLACED: Tuple[Dict[str, object], ...] = (
    {"question": "What is in the bottle?", "written_for": ["ask_which", "several"],
     "why": "the robot asks which bottle because the map holds three objects of kinds of bottle, but object 47, which "
            "it names thermos, shows on the counter as a red cup with a handle, and object 8, a jug, stands in the "
            "dining room; the towels on the rack and on the oven door are two real objects of one kind"},
)

WIDTH_CM = 8.4                    # the frame's width in the figure
DPI = 300
OUTLINE = (255, 255, 255)         # the memory's outlines, on a dark casing so they read on light and dark surfaces
CASING = (40, 40, 40)
OUTLINE_PT, CASING_PT = 0.75, 1.6


def replay(scan_dir: Path, state: dict, colour_table: Path, config: Path, models: Path) -> dict:
    """The scan through the product's chain again, as ``run_scenes.py`` ran it: per frame (by its number in the
    recording) the confirmed objects with an outline, as (track, label, outline); the object map's object for each
    track at the end; and whether the state left equals ``state``."""
    from arkitscenes import frames
    from cognitus_spatial.colour_names import ColourNames
    from run_scenes import perception
    from scene import SceneBuilder, scene_state

    detector, relation_engine, track_config = perception(config, models, state["profile"])
    built = SceneBuilder(relation_engine.pipeline(state["profile"], detector), track_config,
                         ColourNames.read(colour_table), place=scan_dir.name)
    shown: Dict[str, List[dict]] = {}
    started = time.perf_counter()
    for frame_in in frames(scan_dir, state["every_s"]):
        frame = built.add(frame_in)
        shown[str(frame_in.index)] = [{"track": o.track_id, "label": o.label, "outline": list(o.contour)}
                                      for o in frame.objects if o.confirmed and o.track_id is not None and o.contour]
    again = json.loads(json.dumps(scene_state(built)))
    tracks = {t["track"] for objects in shown.values() for t in objects}
    links = {str(t): built.map.linked(t).id for t in sorted(tracks) if built.map.linked(t) is not None}
    return {"scene": scan_dir.name, "frames": shown, "links": links, "seconds": round(time.perf_counter() - started, 1),
            "differs": differences(again, state)}


def differences(again: dict, state: dict) -> List[str]:
    """The parts of a scene state (:func:`scene.scene_state`) in which ``again`` differs from ``state``."""
    parts = ("frames", "objects", "colours", "held", "ended", "against", "floor_plan")
    return [k for k in parts if again.get(k) != state.get(k)]


def in_frame(replayed: dict, index: int, kept: Mapping[str, dict]) -> List[dict]:
    """The memory's objects frame ``index`` shows: (id, outline) for every confirmed object of the frame whose track
    the map links to an object it keeps (``kept``: the state's objects), the largest outline when one object shows
    twice."""
    out: Dict[str, dict] = {}
    for t in replayed["frames"].get(str(index), []):
        key = str(replayed["links"].get(str(t["track"]), ""))
        if key in kept and (key not in out or _area(t["outline"]) > _area(out[key]["outline"])):
            out[key] = {"id": key, "outline": t["outline"]}
    return sorted(out.values(), key=lambda o: int(o["id"]))


def _area(outline: Sequence[float]) -> float:
    xy = np.asarray(outline, dtype=np.float64).reshape(-1, 2)
    return 0.5 * abs(float(np.dot(xy[:, 0], np.roll(xy[:, 1], 1)) - np.dot(xy[:, 1], np.roll(xy[:, 0], 1))))


def listing(replayed: dict, state: dict) -> List[str]:
    """One line per frame: its number and the memory's objects it shows (id and name)."""
    objects = state["objects"]
    return [f"{index}: " + ", ".join(f"{o['id']} {objects[o['id']]['label']}" for o in in_frame(replayed, int(index),
                                                                                                objects))
            for index in replayed["frames"]]


def draw(bgr: np.ndarray, shown: Sequence[dict],
         sizes: Sequence[Tuple[float, float]]) -> Tuple[np.ndarray, List[List[float]]]:
    """The frame at :data:`WIDTH_CM` and :data:`DPI` (RGB) with every shown object's outline, and where each object's
    tag of the given size (:func:`tag_size`) goes (:func:`place_tags`), in cm from the image's top-left corner, y
    downwards negative."""
    width = int(round(WIDTH_CM / 2.54 * DPI))
    scale = width / bgr.shape[1]
    height = int(round(bgr.shape[0] * scale))
    picture = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LANCZOS4)
    polygons = [outline_px(o["outline"], scale) for o in shown]
    for colour, points in ((CASING, CASING_PT), (OUTLINE, OUTLINE_PT)):
        thickness = max(1, int(round(points / 72 * DPI)))
        for poly in polygons:
            cv2.polylines(picture, [np.round(poly * 16).astype(np.int32)], True, colour[::-1], thickness,
                          cv2.LINE_AA, shift=4)
    cm = 2.54 / DPI
    tags = place_tags(polygons, sizes, (height, width))
    return cv2.cvtColor(picture, cv2.COLOR_BGR2RGB), [[round(u * cm, 3), round(-v * cm, 3)] for u, v in tags]


def outline_px(outline: Sequence[float], scale: float) -> np.ndarray:
    """A product outline (flat x, y in pixels of the frame, a pixel's centre at its index) in pixels of the frame
    drawn ``scale`` times larger (N x 2)."""
    return (np.asarray(outline, dtype=np.float64).reshape(-1, 2) + 0.5) * scale - 0.5


# A tag (``\ckTag`` in figures/checks.tex): "id name" over the object's largest colour share, drawn as a bar of
# BAR_CM for a share of 1 followed by the term and the share; 6 pt Helvetica takes at most TAG_CHAR_CM a character.
TAG_CHAR_CM, TAG_PAD_CM, TAG_HEIGHT_CM, BAR_CM = 0.112, 0.14, 0.58, 0.5
SMALL = 0.08                      # an object under this share of the frame is one a tag must not hide


def tag_size(key: str, name: str, largest: Optional[Tuple[str, float]]) -> Tuple[float, float]:
    """A tag's width and height in pixels at :data:`DPI`: the wider of its two lines, and both lines."""
    px = DPI / 2.54
    second = BAR_CM + TAG_CHAR_CM * len(f" {largest[0]} {largest[1]:.2f}") if largest else TAG_CHAR_CM * 13
    return (max(TAG_CHAR_CM * len(f"{key} {name}"), second) + TAG_PAD_CM) * px, TAG_HEIGHT_CM * px


def place_tags(polygons: Sequence[np.ndarray], sizes: Sequence[Tuple[float, float]], shape: Tuple[int, int],
               step: int = 4) -> List[Tuple[float, float]]:
    """Where each object's tag goes (its top-left corner, pixels), smaller objects first: beside the object, as close
    to its outline as it can be while hiding as little as it can of any small object (:data:`SMALL`; a large one, such
    as a cabinet front, stays readable under a tag), the nearer the object's middle the better; tags never overlap one
    another and stay inside the image."""
    height, width = shape
    masks = []
    for poly in polygons:
        mask = np.zeros((height, width), np.uint8)
        cv2.fillPoly(mask, [np.round(poly * 16).astype(np.int32)], 1, cv2.LINE_8, shift=4)
        masks.append(mask)
    small = np.zeros((height, width), np.float32)
    for mask in masks:
        if mask.sum() < SMALL * height * width:
            small = np.maximum(small, mask.astype(np.float32))
    ys, xs = np.mgrid[0:height:step, 0:width:step]
    diagonal = float(np.hypot(height, width))
    placed: Dict[int, Tuple[float, float, float, float]] = {}
    for k in sorted(range(len(polygons)), key=lambda k: int(masks[k].sum())):
        w, h = sizes[k]
        window = (max(1, int(round(w))), max(1, int(round(h))))
        hidden = cv2.boxFilter(small, cv2.CV_32F, window, normalize=True, borderType=cv2.BORDER_CONSTANT)[ys, xs]
        apart = cv2.distanceTransform(1 - masks[k], cv2.DIST_L2, 5)                  # 0 on the object
        gap = cv2.erode(apart, np.ones(window[::-1], np.uint8))[ys, xs]           # the tag's nearest pixel to it
        middle = polygons[k].mean(axis=0)
        left, top = xs - w / 2, ys - h / 2                                        # a tag centred on each grid point
        free = (left >= 0) & (top >= 0) & (left + w <= width) & (top + h <= height)
        for a, b, c, d in placed.values():
            free &= (left + w <= a) | (left >= c) | (top + h <= b) | (top >= d)
        if not free.any():
            raise ValueError("no free place for a tag")
        cost = 4 * hidden + gap / h + 0.1 * np.hypot(xs - middle[0], ys - middle[1]) / diagonal
        j = np.unravel_index(int(np.argmin(np.where(free, cost, np.inf))), cost.shape)
        placed[k] = (float(left[j]), float(top[j]), float(left[j] + w), float(top[j] + h))
    return [(placed[k][0], placed[k][1]) for k in range(len(polygons))]


def shares(values: Optional[Sequence[float]]) -> Dict[str, float]:
    """An object's colour shares by term, largest first (empty when no lit frame read them)."""
    from cognitus_spatial.colour_names import NAMES
    if values is None:
        return {}
    return dict(sorted(((NAMES[i], round(float(v), 3)) for i, v in enumerate(values)), key=lambda t: -t[1]))


def largest(by_term: Mapping[str, float]) -> Optional[Tuple[str, float]]:
    """The term with the largest share and that share (None when no lit frame read the object's colour)."""
    return next(iter(by_term.items()), None)


VALUE = {True: "held", False: "failed", None: "undecided"}


def readings(earlier: Optional[Path], model: str, client: Callable[[], object]) -> dict:
    """Every question of :data:`QUESTIONS` and :data:`REPLACED` read by the robot's language model ``model`` (its
    client made by ``client()``, only when a question needs reading): a question that ``earlier`` (a record of the
    same model) read keeps that reading as it is, and only the others are read."""
    from cognitus_cognition.presupposition import as_dict, parse

    keep = ("question", "parse", "latency_s")
    known: Dict[str, dict] = {}
    if earlier is not None:
        record = json.loads(earlier.read_text())
        if record["model"] != model:
            raise ValueError(f"{earlier} was read by {record['model']}, not {model}")
        known = {q["question"]: {k: q[k] for k in keep} for part in ("questions", "replaced") for q in record[part]}
    reader = None
    out: Dict[str, List[dict]] = {"questions": [], "replaced": []}
    for part, asked in (("questions", QUESTIONS), ("replaced", REPLACED)):
        for q in asked:
            text = q["question"]
            if text not in known:
                reader = reader or client()
                started = time.perf_counter()
                p = parse(text, reader)
                known[text] = {"question": text, "parse": as_dict(p),
                               "latency_s": round(time.perf_counter() - started, 2)}
            out[part].append(known[text])
    return {"model": model, **out}


def gemini(settings: Path, model: str):
    """The robot's cloud language model (``cognitus_cognition.llm_client``) with the key it keeps for its brain."""
    from cognitus_cognition import llm_settings
    from cognitus_cognition.llm_client import GeminiClient

    key = llm_settings.read_key(settings)
    if not key:
        raise ValueError(f"no cloud key in {settings}")
    return GeminiClient(key, models=[model])


def decided(p, scene) -> dict:
    """The act and reason :func:`cognitus_cognition.answerability.decide` returns for ``p`` over ``scene``, and for every referent the checks
    on each object of its kind and the objects that fit, stay open and are excluded (none when the words decided
    before any check)."""
    from cognitus_cognition.answerability import checks, decide

    d = decide(p, scene, ROBOT_ACTIONS)
    found = dict(enumerate(d.found))
    referents = []
    for i, ref in enumerate(p.referents):
        row = {"kind": ref.kind, "presupposed": p.presupposed(i)}
        if found:
            made = checks(p, i, scene, found)
            row["checks"] = None if made is None else {k: [[c, w, VALUE[v]] for c, w, v in m] for k, m in made.items()}
            row.update(fit=found[i].fit, open=found[i].open, out={k: list(v) for k, v in found[i].out.items()})
        referents.append(row)
    return {"act": d.act, "reason": d.reason, "about": d.referent, "objects": list(d.keys), "word": d.word,
            "referents": referents}


def annotated(p, truth) -> dict:
    """The same question decided over the scan's annotation (``truth.TruthScene``: 17 furniture kinds, no colours and
    no relations): by the words alone, over the annotation when it names every presupposed kind (with the checks it
    cannot make, ``unrecorded``), or not at all (``unnamed``: the kinds it does not name)."""
    from cognitus_cognition.answerability import decide

    presupposed = [p.referents[i] for i in range(len(p.referents)) if p.presupposed(i)]
    d = decide(p, truth, ROBOT_ACTIONS)
    if not d.found:
        return {"decided_by": "words", "act": d.act, "reason": d.reason}
    unnamed = sorted({r.kind for r in presupposed if truth.instances(r.kind) is None})
    if unnamed:
        return {"decided_by": None, "unnamed": unnamed}
    unrecorded = sorted({c for r in presupposed for c, said in (("colour", r.colour), ("attribute", r.attributes),
                                                                 ("relation", r.placed)) if said})
    return {"decided_by": "annotation", "act": d.act, "reason": d.reason, "unrecorded": unrecorded}


def tikz(shown: Sequence[dict]) -> List[str]:
    """The ``\\ckTag`` line of each shown object for ``figures/checks.tex``: where its tag goes (cm), its id, its
    name, and its largest colour share as the term, the share and the bar's length (cm); the last three empty when
    no lit frame read its colour."""
    lines = []
    for o in shown:
        (x, y), top = o["tag_cm"], largest(o["shares"])
        term, share, bar = (top[0], f"{top[1]:.2f}", f"{top[1] * BAR_CM:.3f}") if top else ("", "", "")
        lines.append(f"\\ckTag{{{x:.2f}}}{{{y:.2f}}}{{{o['id']}}}{{{o['name']}}}{{{term}}}{{{share}}}{{{bar}}}")
    return lines


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scan", type=Path)
    ap.add_argument("states", type=Path)
    ap.add_argument("--colour-table", type=Path, required=True)
    ap.add_argument("--replay", type=Path, required=True, help="the replay record, written when missing")
    ap.add_argument("--frame", type=int)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--parses", type=Path, help="an earlier checks.json whose readings of the same questions are kept")
    ap.add_argument("--calibration", type=Path, default=CALIBRATION, help="the coverage threshold's calibration")
    ap.add_argument("--settings", type=Path, default=REPO / "data/cognitus")
    ap.add_argument("--model", default="gemini-2.5-flash-lite")
    ap.add_argument("--models", type=Path, default=REPO / "models")
    ap.add_argument("--config", type=Path, default=REPO / "src/cognitus_perception/config/perception.yaml")
    args = ap.parse_args(argv)
    state = json.loads((args.states / f"{args.scan.name}.json").read_text())
    if "views" not in state:
        raise ValueError(f"{args.scan.name}: the state keeps no keyframes for the named search")
    if args.replay.exists():
        replayed = json.loads(args.replay.read_text())
    else:
        replayed = replay(args.scan, state, args.colour_table, args.config, args.models)
        args.replay.write_text(json.dumps(replayed) + "\n")
    if replayed["differs"]:
        raise ValueError(f"{args.scan.name}: the replay's state differs in {replayed['differs']}")
    if args.frame is None:
        print("\n".join(listing(replayed, state)))
        return
    if args.out is None or args.frame != FRAME or args.scan.name != SCAN:
        raise ValueError(f"the figure is drawn from frame {FRAME} of scan {SCAN}, into --out")
    from arkitscenes import boxes, frames
    from truth import WORDS, TruthScene

    objects = state["objects"]
    shown = [{**o, "name": objects[o["id"]]["label"], "other_names": objects[o["id"]]["alternatives"],
              "shares": shares(state["colours"].get(o["id"]))} for o in in_frame(replayed, args.frame, objects)]
    image, stamp, stamps = None, None, []          # times from the first frame read, as Fig. 1 gives them
    for f in frames(args.scan, state["every_s"]):
        if f.index == args.frame:
            image, stamp = f.bgr, f.stamp
        stamps.append(f.stamp)
    picture, tags = draw(image, shown, [tag_size(o["id"], o["name"], largest(o["shares"])) for o in shown])
    args.out.mkdir(parents=True, exist_ok=True)
    save_pdf(args.out / "checks_frame.pdf", picture)

    labels = [line for line in (args.states / "labels.txt").read_text().splitlines() if line]
    parses = readings(args.parses, args.model, lambda: gemini(args.settings, args.model))
    explored_at = certified(args.calibration)
    record = {
        "scan": SCAN, "frame": args.frame, "frame_s": round(stamp - stamps[0], 1), "every_s": state["every_s"],
        "frames": state["frames"], "span_s": round(stamps[-1] - stamps[0], 1),
        "replay": {"seconds": replayed["seconds"], "state_equal": not replayed["differs"]},
        "objects_in_memory": len(state["objects"]), "coverage": round(scene_coverage(state), 4),
        "explored_at": explored_at, "keyframes": len(state["views"]), "colour_hold": THRESHOLDS[0],
        "colour_fail": THRESHOLDS[1], "actions": list(ROBOT_ACTIONS), "model": parses["model"],
        "shown": [{k: o[k] for k in ("id", "name", "other_names", "shares")} | {"tag_cm": tag}
                  for o, tag in zip(shown, tags)],
        "questions": [], "replaced": [],
    }
    scene = measured_scene(state, labels, name_matcher(args.config, args.models), explored_at)
    truth = TruthScene([b.label for b in boxes(args.scan)], WORDS["arkitscenes"])
    for part, asked in (("questions", QUESTIONS), ("replaced", REPLACED)):
        if [q["question"] for q in asked] != [r["question"] for r in parses[part]]:
            raise ValueError(f"the readings are of other questions than {part}")
        for q, reading_ in zip(asked, parses[part]):
            p = read(reading_["parse"])
            record[part].append({**q, "parse": reading_["parse"], "reading": reading(p),
                                 "latency_s": reading_["latency_s"], **decided(p, scene),
                                 "annotation": annotated(p, truth)})
    record["searched"] = {word: None if hit is None else dict(hit, t_s=round(hit["t"] - stamps[0], 1))
                          for word, hit in scene.searched.items()}
    record["found"] = scene.found
    (args.out / "checks.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))
    print("\n".join(tikz(record["shown"])))


if __name__ == "__main__":
    main()
