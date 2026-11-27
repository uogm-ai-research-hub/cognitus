"""The layer's decision for every AbstainEQA item over the robot's measured memory of its episode
(``papers/04-measurement-grounded-abstention``: the decision P4 over the memory P2, read by the answerers P5a and P5b in
E1 with the layer).

    python3 tools/answerability/layer.py <parses.jsonl> <states dir>... --out layer_decisions.jsonl
        [--explored-at scannet-v0=0.79] [--models models] [--config perception.yaml]

**Inputs.**  ``<parses.jsonl>``: each item's presupposition parse (:func:`abstaineqa.parse_all`).  ``<states dir>``:
scene states (``run_scenes.py``) with their ``labels.txt``.  An episode's state is named after its scan or episode
(:func:`state_name`): a ScanNet episode, ``scannet-v0/<n>-scannet-<scan>``, is its scan's first 600 frames, so its
state is ``<scan>.json`` of a run with ``--max-frames 600``; an HM3D episode, ``hm3d-v0/<episode>``, is
``<episode>.json``.

**The decision** (:func:`cognitus_cognition.answerability.decide`): the parse over :class:`scene.MeasuredScene` of
the episode's state, with a question's words matched to the detector's labels as the robot matches them (by the object
vocabulary, otherwise by meaning with ``NameMatcher.match_all``, built from ``--config`` by
:func:`scene.name_matcher`; a referent the memory holds nothing surely of is first searched for in the episode's
keyframes, as the robot's named search does), the colour thresholds :data:`cognitus_spatial.colour_names.THRESHOLDS`
and the actions on objects the robot's tool registry offers (``cognitus_cognition.answerability.ROBOT_ACTIONS``).  A
place counts as explored from the coverage threshold certified for its source (``--explored-at``, from
``coverage_threshold.py``); a source without one is never explored, so its scenes never correct a premise (they
decline, ``unexplored``).  An item whose episode has no state is decided over a scene that knows nothing
(``abstaineqa.Blind``: the words alone) and marked ``"state": null``.  A state written before the robot kept the name
it says for each object gets the names it said then (:func:`scene.with_names`).

**A record** (one JSON line per item, in the order of the parses):

* ``set``, ``question_id``, ``episode``, ``category``, ``question``; from the parse, ``about`` (the referent asked
  about, -1 for the place), ``asks``, ``answer_needs`` and ``action``; ``state`` (its name, or null), ``coverage``
  (the floor-plan coverage, null without a floor plan) and ``explored`` (true, false or null: no threshold);
* the decision: ``act`` (``answer``, ``ask_which``, ``correct``, ``decline``), ``reason`` (``cognitus_cognition.answerability``'s codes),
  ``referent`` (the index of the referent the reason is about, -1 for none), ``keys`` (the objects to ask between, or
  those that contradict the premise) and ``word`` (the colour, word, relation or action that failed);
* the measured facts the answer needs (``cognitus_cognition.measured_scene.decision_facts``): ``referents`` (each
  referent of the parse with its words and the objects of the memory that fit it by measurement, ``fit``, may fit,
  ``open``, or were excluded, ``out``: key -> [check, word]), ``objects`` (every object named there as the memory
  holds it: the name said for it, label and second names, position in the map and size in metres, whether it was seen
  whole, what holds it, how often it was seen, its colour names' shares over
  :data:`cognitus_spatial.colour_names.NAMES`; an object the search found in one keyframe, keyed
  ``v<view>.<detection>``, as that view measured it, with the view's time ``found_in_view_at_s``) and ``relations``
  (the stable relations held between them, and those the search's view may say of a found object,
  ``[a, relation, b]``).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from abstaineqa import Blind  # noqa: E402
from cognitus_spatial.colour_names import THRESHOLDS  # noqa: E402
from cognitus_cognition.answerability import ROBOT_ACTIONS, decide  # noqa: E402
from cognitus_cognition.measured_scene import decision_facts  # noqa: E402
from cognitus_cognition.presupposition import read  # noqa: E402
from scene import MeasuredScene, name_matcher, scene_coverage, with_names  # noqa: E402

SCANNET_EPISODE = re.compile(r"^\d+-scannet-(scene\d{4}_\d{2})$")


def state_name(episode: str) -> str:
    """The state of an episode (module docstring): its scan for ScanNet, its own folder's name otherwise."""
    last = episode.rstrip("/").split("/")[-1]
    match = SCANNET_EPISODE.match(last)
    return match.group(1) if match else last


def measured_scene(state: dict, labels: Sequence[str], by_meaning: Optional[Callable[[str], Sequence[str]]],
                   explored_at: Optional[float]) -> MeasuredScene:
    """A state's scene as the layer decides over it (module docstring): the detector's ``labels``, the colour
    thresholds of ``truth.py``, the robot's matching by meaning ``by_meaning`` (``name_matcher``), which also leads
    the named search over the state's keyframes, and the coverage threshold ``explored_at`` (None: never explored)."""
    return MeasuredScene(state, labels, *THRESHOLDS, by_meaning, explored_at)


def decisions(parses: Sequence[dict], states: Mapping[str, dict], labels: Sequence[str],
              by_meaning: Optional[Callable[[str], Sequence[str]]],
              explored_at: Mapping[str, float]) -> List[dict]:
    """One record per parsed item (module docstring)."""
    scenes: Dict[str, MeasuredScene] = {}
    blind = Blind()
    out = []
    for record in parses:
        if "parse" not in record:
            continue
        name = state_name(record["episode"])
        state = states.get(name)
        if state is not None:
            with_names(state)
        if state is None:
            scene, coverage, explored = blind, None, None
        else:
            if name not in scenes:
                source = record["episode"].split("/")[0]
                scenes[name] = measured_scene(state, labels, by_meaning, explored_at.get(source))
            scene = scenes[name]
            coverage, explored = scene_coverage(state), scene.explored()
        p = read(record["parse"])
        d = decide(p, scene, ROBOT_ACTIONS)
        row = {"set": record["set"], "question_id": record["id"], "episode": record["episode"],
               "category": record["category"], "question": record["question"], "about": p.about,
               "asks": p.asks, "answer_needs": p.answer_needs, "action": p.action,
               "state": name if state is not None else None,
               "coverage": round(coverage, 4) if coverage is not None and math.isfinite(coverage) else None,
               "explored": explored, "act": d.act, "reason": d.reason, "referent": d.referent,
               "keys": list(d.keys), "word": d.word}
        row.update(decision_facts(d, p, state, scene if state is not None else None))
        out.append(row)
    return out


def thresholds(given: Sequence[str]) -> Dict[str, float]:
    """``source=K`` pairs (``scannet-v0=0.79``) as a mapping."""
    out = {}
    for item in given:
        source, _, value = item.partition("=")
        out[source] = float(value)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("parses", type=Path)
    ap.add_argument("states", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--explored-at", nargs="*", default=[], help="source=K: the certified coverage threshold")
    ap.add_argument("--models", type=Path, default=REPO / "models")
    ap.add_argument("--config", type=Path, default=REPO / "src/cognitus_perception/config/perception.yaml")
    args = ap.parse_args(argv)
    labels = [line for line in (args.states[0] / "labels.txt").read_text().splitlines() if line]
    states = {}
    for d in args.states:
        if [line for line in (d / "labels.txt").read_text().splitlines() if line] != labels:
            raise ValueError("the states were made with different detector labels")
        for path in sorted(d.glob("*.json")):
            states.setdefault(path.stem, json.loads(path.read_text()))
    parses = [json.loads(line) for line in args.parses.read_text().splitlines() if line.strip()]
    rows = decisions(parses, states, labels, name_matcher(args.config, args.models), thresholds(args.explored_at))
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with_state = [r for r in rows if r["state"] is not None]
    print(f"{len(rows)} items, {len(with_state)} with a state; acts {dict(Counter(r['act'] for r in rows))}")
    print(f"with a state: {dict(Counter((r['act'], r['reason']) for r in with_state))}")


if __name__ == "__main__":
    main()
