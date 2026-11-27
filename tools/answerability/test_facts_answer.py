"""The facts-only answerer (``facts_answer.py``): the facts it gives, in the robot's own words, and its request."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cognitus_spatial.colour_names import NAMES  # noqa: E402
from facts_answer import MAX_TOKENS, asker, facts_text, request, request_key, to_ask  # noqa: E402
from vlm_answer import Archive  # noqa: E402

from cognitus_cognition.brain import ANSWER_INSTRUCTION, SYSTEM_PROMPT  # noqa: E402


def state():
    obj = {"alternatives": [], "sightings": 5, "position": [0.0, 0.0, 0.0], "whole": True, "holder": -1,
           "holder_kind": "floor"}
    white = [0.0] * len(NAMES)
    white[NAMES.index("white")] = 0.9
    return {"objects": {"1": dict(obj, label="table", size=[1.2, 0.75]),
                        "2": dict(obj, label="cup", size=[0.08, 0.1], holder=1, holder_kind="object",
                                  alternatives=["mug"]),
                        "3": dict(obj, label="chair", size=[None, None], whole=False, holder_kind="surface")},
            "colours": {"2": white}, "held": [[2, "on", 1]], "ended": [], "against": []}


def record():
    return {"set": "answerable", "question_id": "q1", "episode": "scannet-v0/002-scannet-scene0001_00",
            "question": "What colour is the cup on the table?", "act": "answer", "reason": "fits",
            "state": "scene0001_00", "objects": {"1": {}, "2": {}}, "relations": [[2, "on", 1]]}


def test_the_facts_are_the_map_and_the_named_objects_in_the_robots_words():
    text = facts_text(record(), state())
    assert text.splitlines()[:4] == ["THE OBJECTS OF MY MAP OF THIS PLACE:", "- table#m1, on the floor",
                                     "- cup#m2, on the table", "- chair#m3"]
    focus = text.split("OBJECTS THE QUESTION IS ABOUT:\n")[1].splitlines()
    assert focus[0] == "- table#m1: on the floor, about 1.2 m wide and 0.8 m tall"
    assert focus[1] == "- cup#m2: on the table, about 0.1 m wide and 0.1 m tall, white, could also be a mug"
    assert focus[2] == "- cup#m2 is on table#m1"
    assert "OBJECTS THE QUESTION IS ABOUT" not in facts_text(dict(record(), objects={}, relations=[]), state())


def test_an_object_the_search_found_is_said_as_the_robot_says_a_search_hit():
    red = dict.fromkeys(NAMES, 0.0)
    red["red"] = 0.8
    found = {"label": "mug", "found_in_view_at_s": 4.2, "position": None, "size": [0.1, 0.12], "whole": True,
             "colours": red}
    seen = dict(record(), objects={"1": {}, "v3.1": found},
                relations=[["v3.1", "on", 1], ["v3.1", "on", 1], ["v3.1", "near", 3]])
    focus = facts_text(seen, state()).split("OBJECTS THE QUESTION IS ABOUT:\n")[1].splitlines()
    assert focus == ["- table#m1: on the floor, about 1.2 m wide and 0.8 m tall",
                     "- mug: FOUND by searching for it (in one of my views), about 0.1 m wide and 0.1 m tall, red; "
                     "it is on table#m1; it is within half a metre of chair#m3"]
    assert facts_text(dict(seen, objects={"v3.1": dict(found, size=[None, None], colours=None)}, relations=[]),
                      state()).endswith("- mug: FOUND by searching for it (in one of my views)")


def client(sent):
    def chat(system, user, max_tokens):
        sent.append((system, user, max_tokens))
        return SimpleNamespace(text=" It is white. ", prompt_tokens=120, output_tokens=4)

    return SimpleNamespace(chat=chat, model="gemini-2.5-flash-lite", temperature=0.3)


Q = {"set": "answerable", "id": "q1", "episode": "scannet-v0/002-scannet-scene0001_00",
     "question": "What colour is the cup on the table?", "answer": "white", "category": "attribute"}


def test_the_request_is_the_robots_answer_request_and_is_archived_whole():
    sent = []
    out = asker(client(sent))(request(Q, record(), state(), client(sent)))
    system, user, max_tokens = sent[0]
    assert system == SYSTEM_PROMPT and max_tokens == MAX_TOKENS == 70
    assert user.startswith("SCENE FACTS:\nTHE OBJECTS OF MY MAP OF THIS PLACE:\n")
    assert user.endswith(f"\n\nA person asks: \"What colour is the cup on the table?\"\n{ANSWER_INSTRUCTION}")
    assert out["reply"] == "It is white." and out["prompt"]["user"] == user and out["model"] == "gemini-2.5-flash-lite"
    assert out["method"] == {"act": "answer", "reason": "fits", "state": "scene0001_00"}
    assert out["settings"]["temperature"] == 0.3 and out["tokens"] == {"prompt": 120, "output": 4}


def test_a_reply_is_reused_only_for_the_same_request_of_the_same_item(tmp_path):
    sent = []
    ask = asker(client(sent))
    old = ask(request(Q, record(), state(), client(sent)))
    same = request(Q, dict(record(), reason="unchecked"), state(), client(sent))
    twin = request(dict(Q, set="unanswerable"), record(), state(), client(sent))
    moved = state()
    moved["objects"]["2"]["holder"] = -1
    changed = request(Q, record(), moved, client(sent))
    assert request_key(same) == request_key(old) != request_key(twin)
    assert request_key(changed)[:2] == request_key(old)[:2] and request_key(changed) != request_key(old)
    archive = Archive(tmp_path / "facts.jsonl", request_key)
    todo, copied = to_ask([same, twin], archive, {request_key(old): old})
    assert copied == 1 and todo == [twin]
    assert archive.done[request_key(old)]["reply"] == "It is white."
    assert archive.done[request_key(old)]["method"]["reason"] == "unchecked"
    assert to_ask([same, changed], Archive(tmp_path / "facts.jsonl", request_key), {})[0] == [changed]
