"""The deployed configuration of experiment E1 of ``papers/04-measurement-grounded-abstention``: the method with Gemini
2.5 Flash-Lite answering from the facts of the robot's measured scene memory, given as text, so that no image leaves the
robot (Section "Systems and Baselines" of the experiments, answerer P5b).

    python3 tools/answerability/facts_answer.py <layer_decisions.jsonl> <states dir> <QA dir> <out.jsonl>
        [--reuse <earlier out.jsonl> ...] [--source scannet-v0] [--model gemini-2.5-flash-lite]
        [--settings data/cognitus] [--workers 8] [--limit 5]

**Which items.**  The items whose act in ``<layer_decisions.jsonl>`` (``layer.py``) is to answer, over an episode with
a scene state in ``<states dir>`` (``run_scenes.py``; the state a record names): the other acts are replies of their
own (``wrapper.py``), and an item decided over the question alone has no facts to give.

**The request is the robot's** (``cognitus_cognition.brain``): its system prompt (``SYSTEM_PROMPT``) and the user
text of its answer request (``brain.answer_text``): the scene facts, ``A person asks: "<question>"`` and
``ANSWER_INSTRUCTION``, at most 70 new tokens as its answer request, through its text-only ``GeminiClient`` at the
client's own settings (temperature 0.3, thinking off).

**The facts** are the robot's own (``cognitus_cognition.measured_scene.facts_text``): the episode's object map in the
robot's words, the objects the question names (the layer record's ``objects`` and ``relations``) and the search's hit,
at the colour check's thresholds (``cognitus_spatial.colour_names.THRESHOLDS``).  A state or record written before the
robot kept the name it says for each object gets the names it said then (``scene.with_names``,
``scene.spoken_names``).  Nothing else is given: no frame, no distance from a robot that was not there.

Every reply is appended to ``<out.jsonl>`` in the archive format of ``vlm_answer.py`` (the item, the user text as
sent, the system prompt's SHA-256, the settings, the model the client used, the reply, the tokens).  A reply is kept
for its exact request (:func:`request_key`: the item and a hash of the model, settings, system prompt and user text):
a rerun asks only the requests ``<out.jsonl>`` does not hold, so a failed call is asked again by running the command
again.  When the layer changes, its replies go to a new file and ``--reuse`` names the earlier ones: a reply to a
request that is still the same is copied over with the item's new decision, and only changed or new requests are
asked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abstaineqa import questions  # noqa: E402
from cognitus_spatial.colour_names import THRESHOLDS  # noqa: E402
from cognitus_cognition.answerability import ANSWER  # noqa: E402
from cognitus_cognition.brain import ANSWER_TOKENS as MAX_TOKENS, SYSTEM_PROMPT, answer_text  # noqa: E402
from cognitus_cognition.measured_scene import facts_text as robot_facts  # noqa: E402
from scene import spoken_names, with_names  # noqa: E402
from vlm_answer import Archive, run  # noqa: E402
from vlm_judge import read_jsonl  # noqa: E402

SYSTEM_SHA = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()


def facts_text(record: dict, state: dict) -> str:
    """The facts of an item's request (module docstring)."""
    spoken_names(o for key, o in record["objects"].items() if key not in state["objects"])     # the search's hits
    return robot_facts(record, with_names(state), *THRESHOLDS)


def user_text(record: dict, state: dict) -> str:
    return answer_text(facts_text(record, state), record["question"])


def request(q: dict, d: dict, state: dict, client) -> dict:
    """Item ``q``'s record before its reply: the item, its decision ``d``, the request as it is sent."""
    return dict(q, prompt={"system_sha256": SYSTEM_SHA, "user": user_text(d, state)}, model=client.model,
                settings={"max_tokens": MAX_TOKENS, "temperature": client.temperature, "thinking": "off",
                          "facts": "layer"},
                method={"act": d["act"], "reason": d["reason"], "state": d["state"]})


def request_key(record: dict) -> tuple:
    """The item and the SHA-256 of everything its request sent: a reply stands for this key only."""
    sent = json.dumps([record["model"], record["settings"], record["prompt"]], sort_keys=True)
    return record["set"], record["id"], hashlib.sha256(sent.encode()).hexdigest()


def to_ask(requests: List[dict], archive: Archive, earlier: Dict[tuple, dict]) -> tuple:
    """The requests still to send, and how many replies were copied: a request the archive holds is done, one an
    earlier archive answered is copied into it with the item's current decision."""
    todo, copied = [], 0
    for r in requests:
        key = request_key(r)
        if key in archive.done:
            continue
        if key in earlier:
            archive.add(dict(earlier[key], method=r["method"]))
            copied += 1
        else:
            todo.append(r)
    return todo, copied


def asker(client):
    """The model's reply to one request, as the record archived."""

    def ask(r: dict) -> dict:
        started = time.perf_counter()
        reply = client.chat(SYSTEM_PROMPT, r["prompt"]["user"], max_tokens=MAX_TOKENS)
        return dict(r, raw=reply.text, reply=reply.text.strip(),
                    tokens={"prompt": reply.prompt_tokens, "output": reply.output_tokens},
                    latency_s=round(time.perf_counter() - started, 3), time=time.strftime("%Y-%m-%dT%H:%M:%S%z"))

    return ask


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("decisions", type=Path)
    ap.add_argument("states", type=Path)
    ap.add_argument("qa", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--reuse", type=Path, nargs="*", default=[], help="earlier archives whose replies to an unchanged "
                                                                         "request are copied, not asked again")
    ap.add_argument("--source", default=None, help="only episodes whose folder starts so (scannet-v0, hm3d-v0)")
    ap.add_argument("--model", default="gemini-2.5-flash-lite")
    ap.add_argument("--settings", type=Path, default=Path("data/cognitus"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="ask at most this many items (a dry run)")
    args = ap.parse_args(argv)
    decisions = {(d["set"], d["question_id"]): d for d in map(json.loads, args.decisions.read_text().splitlines())
                 if d["act"] == ANSWER and d["state"] is not None
                 and (args.source is None or d["episode"].startswith(args.source))}
    states = {name: json.loads((args.states / f"{name}.json").read_text())
              for name in sorted({d["state"] for d in decisions.values()})}
    from cognitus_cognition import llm_settings
    from cognitus_cognition.llm_client import GeminiClient
    key = llm_settings.read_key(args.settings)
    if not key:
        sys.exit(f"no cloud key in {args.settings}")
    client = GeminiClient(key, models=[args.model])
    requests = [request(q, d, states[d["state"]], client) for q in questions(args.qa, None)
                for d in [decisions.get((q["set"], q["id"]))] if d is not None]
    earlier = {request_key(r): r for path in args.reuse for r in read_jsonl(path)}
    archive = Archive(args.out, request_key)
    todo, copied = to_ask(requests, archive, earlier)
    todo = todo[:args.limit] if args.limit is not None else todo
    failed = run(todo, asker(client), archive, args.workers)
    print(f"{len(requests)} items: {copied} replies copied from {len(args.reuse)} earlier archives, "
          f"{len(todo) - failed} of {len(todo)} asked, {len(archive.done)} in {args.out}")


if __name__ == "__main__":
    main()
