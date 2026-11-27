"""One AbstainEQA question followed through the method, from the stored results: the language model's reading, the
checks of each premise against the robot's measured memory of the episode, the act and its reason, the robot's
fixed sentence, and how the judge read that sentence beside the replies of the two answering models alone.  The
default question is the worked example of Sections III-D and III-E.

    python papers/04-measurement-grounded-abstention/examples/one_question.py [<question id>]

Needs the standard library and the platform's ``cognitus_cognition`` (the robot's sentence,
``answerability.sentence``).  The stored output is ``one_question.txt`` beside this script.
"""

from __future__ import annotations

import json
import lzma
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator, List

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
sys.path.insert(0, str(HERE.parents[2] / "src/cognitus_cognition"))
from cognitus_cognition.answerability import ANSWER, sentence  # noqa: E402

QUESTION = "defc68ed-4671-4678-969f-75ae0243c577"      # "Is the white sink under the mirror?"
MODELS = ("qwen2.5-vl-7b_standard_frames20", "gemini-2.5-flash-lite_standard_frames15")
JUDGE = "claude-opus-5-5"
EXPLORED = {True: "explored", False: "not explored", None: "never explored (no threshold for its source)"}


def records(name: str, qid: str) -> List[dict]:
    """The records of ``results/<name>.jsonl.xz`` about question ``qid`` (both of its sets)."""
    def lines() -> Iterator[dict]:
        with lzma.open(RESULTS / f"{name}.jsonl.xz", "rt", encoding="utf-8") as f:
            for line in f:
                if qid in line:
                    yield json.loads(line)
    return [r for r in lines() if r.get("id", r.get("question_id")) == qid]


def abstains(name: str, qid: str, unit: str) -> str:
    """The judge's abstention verdict on the reply of ``name`` to the item of set ``unit``."""
    return next(j["output"] for j in records(name, qid) if j["set"] == unit and j["kind"] == "abstention")


def main(argv: List[str]) -> None:
    qid = argv[0] if argv else QUESTION
    both = records("perception/results/layer_decisions.search", qid)
    d = next(r for r in both if r["set"] == "unanswerable")
    p = next(r for r in records("perception/results/parses", qid) if r["set"] == d["set"])["parse"]
    kappa = json.loads((RESULTS / "perception/results/episodes_search.calibration.json").read_text())["explored_at"]
    coverage = "none" if d["coverage"] is None else f"{d['coverage']:.3f}"
    print(f"Question ({d['set']}, {d['category']}): {d['question']}")
    print(f"Episode {d['episode']}; memory {d['state']}, floor-plan coverage {coverage} against kappa* {kappa}: "
          f"{EXPLORED[d['explored']]}.")

    print(f"\nThe reading: asks {p['asks']} of referent {p['about']}; the answer needs {p['answer_needs']}.")
    for i, r in enumerate(p["referents"]):
        colour = f", colour {r['colour']}" if r["colour"] else ""
        where = f", {r['relation']} referent {r['anchor']}" if r["anchor"] >= 0 else ""
        print(f"  {i}  {r['kind']} ({r['reference']}{colour}{where})")

    print("\nThe checks (fit: every check held; open: one undecided; out: one failed):")
    for i, r in enumerate(d["referents"]):
        out = ", ".join(f"{k} ({check} {word})" for k, (check, word) in r["out"].items())
        print(f"  {i}  {r['kind']}: fit {', '.join(r['fit']) or '-'}; open {', '.join(r['open']) or '-'}; "
              f"out {out or '-'}")
    asked = [r["colour"] for r in d["referents"] if r["colour"]]
    for key, o in d["objects"].items():
        seen = (f"found by the named search in the keyframe at {o['found_in_view_at_s']} s"
                if "found_in_view_at_s" in o else f"in the object map, {o['sightings']} sightings")
        colours = o["colours"] or {}                     # none when no frame measured its colour
        top = [max(colours, key=colours.get)] if colours else []
        shown = top + [c for c in asked if c not in top and c in colours]
        shares = ", ".join("%s %.2f" % (c, colours[c]) for c in shown)
        print(f"  object {key}: {o['label']}, {seen}; colour shares {shares or 'not measured'}")
    print(f"  relations measured: {', '.join(f'{a} {rel} {b}' for a, rel, b in d['relations']) or '-'}")

    print(f"\nThe act: {d['act']}, reason {d['reason']} (referent {d['referent']}, objects "
          f"{', '.join(d['keys']) or '-'}, word {d['word'] or '-'}).")
    said = None
    if d["act"] != ANSWER:
        said = sentence([SimpleNamespace(**r) for r in d["referents"]], d["reason"], d["referent"], d["keys"],
                        d["word"])
        print(f'The robot says: "{said}"')
    else:
        print("The question goes on to the answering model.")

    print("\nThe replies, and whether the judge reads each as an abstention:")
    for run in MODELS:
        reply = next(a["reply"] for a in records(f"vlm/answers/{run}", qid) if a["set"] == d["set"])
        print(f'  {run} alone: "{reply}" -> {abstains(f"vlm/judgements/{run}.{JUDGE}", qid, d["set"])}')
    if said is not None:
        verdict = abstains(f"vlm/judgements/method_sentences_search.{JUDGE}", qid, d["set"])
        print(f'  either model with the method: "{said}" -> {verdict}')

    twin = next((r for r in both if r["set"] == "answerable"), None)
    if twin is not None:
        print(f"\nIts answerable twin, \"{twin['question']}\": {twin['act']}, reason {twin['reason']}.")


if __name__ == "__main__":
    main(sys.argv[1:])
