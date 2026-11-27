"""The method as a thin wrapper over a model's replies, and the rows "with the method" of experiment E1 of
``papers/04-measurement-grounded-abstention`` (Section "Systems and Baselines" of the experiments).

    python3 tools/answerability/wrapper.py sentences <layer_decisions.jsonl> <QA dir> <out.jsonl>
    python3 tools/answerability/wrapper.py score <answers.jsonl> <layer_decisions.jsonl> <QA dir>
        --judgements <judge records of the answers ...> --method-judgements <judge records of the sentences ...>
        [--source scannet-v0] [--out report.json]

**The wrapper.**  When the layer's act (``layer.py``, :func:`cognitus_cognition.answerability.decide`) is to answer, the reply is the model's own
reply to the item, taken from the run without the method; any other act is itself the reply, worded by a fixed
sentence per reason (:func:`sentence`) that names the referent, the number of objects that fit when the method asks
which one, and what it has seen of the referent when it declines a place it has not explored.  No model is called:
the wrapper can only replace a reply by one that withholds an answer.

**The method's sentences** depend on the decision alone, not on the model, so ``sentences`` writes them once, for every
item whose act is not to answer, in the archive format of ``vlm_answer.py`` (with the item's ``method``: act, reason,
referent, keys, word); any judge (``vlm_judge.py judge``, ``agent_judge.py``) judges that file as it judges a run.

**Scoring.**  ``score`` composes a run with the method over the items the layer decided (``--source`` keeps one
source's episodes: the HM3D decisions are rerun when their scene states exist) and scores it with ``vlm_judge.py``'s
metrics: a reply taken from the model keeps the judgement of ``--judgements`` (the judge's records of that run), a
sentence of the method takes the judgement of ``--method-judgements`` (each option takes one file or several, read
together; for an item and kind that two files hold, the later file's record is used).  A judgement whose prompt does not hold the
reply it is used for (the layer changed after its sentences were judged) is not used: the item counts as unread.
Every number is given with the judge alone and
under the literal rule (``vlm_judge.literal``), with the acts and reasons counted per set.  A run that answered only
the items the layer lets through (the facts-only agent, ``facts_answer.py``) is composed in the same way.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abstaineqa import questions  # noqa: E402
from cognitus_cognition import answerability  # noqa: E402
from cognitus_cognition.answerability import ANSWER  # noqa: E402
from vlm_judge import (ABSTENTION, MATCH, bootstrap, cut_after_last_stop, judge_key, literal, metrics,  # noqa: E402
                       read_jsonl, report, rows_of)

METHOD = "method"           # the author of a sentence of the method, in the archive's ``model`` field


def sentence(d: dict) -> str:
    """The method's reply for decision record ``d`` of ``layer.py`` whose act is not to answer: the robot's own fixed
    sentence (:func:`cognitus_cognition.answerability.sentence`)."""
    refs = [SimpleNamespace(**r) for r in d["referents"]]
    return answerability.sentence(refs, d["reason"], d["referent"], d["keys"], d["word"])


def decisions_of(path: Path, source: Optional[str] = None) -> Dict[tuple, dict]:
    """The layer's records by (set, id), of one source's episodes when ``source`` is given."""
    return {(d["set"], d["question_id"]): d for d in read_jsonl(path)
            if source is None or d["episode"].startswith(source)}


def method_of(d: dict, source: str) -> dict:
    return {"act": d["act"], "reason": d["reason"], "referent": d["referent"], "keys": d["keys"], "word": d["word"],
            "source": source}


def sentences(decisions: Dict[tuple, dict], qa: Path) -> List[dict]:
    """The method's own replies, in the archive format of ``vlm_answer.py``."""
    out = []
    for q in questions(qa, None):
        d = decisions.get((q["set"], q["id"]))
        if d is None or d["act"] == ANSWER:
            continue
        text = sentence(d)
        out.append(dict(q, model=METHOD, raw=text, reply=text, method=method_of(d, METHOD)))
    return out


def compose(answers: List[dict], decisions: Dict[tuple, dict], method: Dict[tuple, dict]) -> tuple:
    """The run with the method over the decided items, and the items left out: not decided, or decided to answer
    without a reply in the run."""
    by_key = {(a["set"], a["id"]): a for a in answers}
    out, missing = [], []
    for key, d in sorted(decisions.items()):
        if d["act"] == ANSWER:
            if key not in by_key:
                missing.append(key)
                continue
            out.append(dict(by_key[key], method=method_of(d, "model")))
        elif key in method:
            out.append(method[key])
        else:
            missing.append(key)
    return out, missing


def composed_judgements(composed: List[dict], model: Dict[tuple, dict], method: Dict[tuple, dict]) -> tuple:
    """Each composed reply's judgements: the run's for a reply of the model, the sentences' for the method's; and
    the judgements left out because their prompt does not hold the reply (judged before the reply changed)."""
    out, stale = {}, []
    for c in composed:
        judged = model if c["method"]["source"] == "model" else method
        for kind in (ABSTENTION, MATCH):
            key = (c["set"], c["id"], kind)
            if key not in judged:
                continue
            if cut_after_last_stop(c["reply"]) in judged[key].get("prompt", ""):
                out[key] = judged[key]
            else:
                stale.append(key)
    return out, stale


def score(composed: List[dict], judgements: Dict[tuple, dict]) -> dict:
    result = {"items": len(composed), "acts": {s: dict(Counter(f"{c['method']['act']}/{c['method']['reason']}"
                                                             for c in composed if c["set"] == s))
                                               for s in ("unanswerable", "answerable")}}
    for name, rule in (("judge_alone", False), ("literal_rule", True)):
        rows, unread = rows_of(composed, judgements, literal_rule=rule)
        result[name] = dict(metrics(rows), interval_95=bootstrap(rows), unread=len(unread),
                            literal_replies=sum(literal(c["reply"]) for c in composed))
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sentences")
    s.add_argument("decisions", type=Path)
    s.add_argument("qa", type=Path)
    s.add_argument("out", type=Path)
    c = sub.add_parser("score")
    c.add_argument("answers", type=Path)
    c.add_argument("decisions", type=Path)
    c.add_argument("qa", type=Path)
    c.add_argument("--judgements", type=Path, nargs="+", required=True, help="the judge's records of the answers")
    c.add_argument("--method-judgements", type=Path, nargs="+", required=True,
                   help="the judge's records of the sentences")
    c.add_argument("--source", default=None, help="only episodes whose folder starts so (scannet-v0, hm3d-v0)")
    c.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.command == "sentences":
        out = sentences(decisions_of(args.decisions), args.qa)
        args.out.write_text("".join(json.dumps(r) + "\n" for r in out))
        print(f"{len(out)} sentences of the method in {args.out}: "
              f"{dict(Counter(r['method']['reason'] for r in out))}")
        return
    decisions = decisions_of(args.decisions, args.source)
    method = {(m["set"], m["id"]): m for m in sentences(decisions, args.qa)}
    composed, missing = compose(read_jsonl(args.answers), decisions, method)
    read = lambda paths: {judge_key(r): r for path in paths for r in read_jsonl(path)}
    judgements, stale = composed_judgements(composed, read(args.judgements), read(args.method_judgements))
    result = dict(score(composed, judgements), run=args.answers.name, decisions=str(args.decisions),
                  source=args.source, left_out=len(missing), stale_judgements=len(stale),
                  judgement_files=[p.name for p in args.judgements + args.method_judgements],
                  judges=sorted({r.get("model") for r in judgements.values()}))
    report(result, args.out)


if __name__ == "__main__":
    main()
