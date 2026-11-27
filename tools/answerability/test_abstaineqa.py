"""The text-only control of the AbstainEQA run (``papers/04-measurement-grounded-abstention``, Table II): a scene that
knows nothing; the items read and the parse run's archive."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abstaineqa import Blind, parse_all, questions  # noqa: E402
from cognitus_cognition.answerability import ANSWER, DECLINE, JUDGEMENT, UNCHECKED, decide  # noqa: E402
from cognitus_cognition.presupposition import SYSTEM, as_dict  # noqa: E402
from test_answerability import question, ref, verdict  # noqa: E402


def test_a_blind_scene_leaves_every_presupposition_unchecked_and_only_the_words_decline():
    assert verdict(decide(question(ref("lamp")), Blind())) == (ANSWER, UNCHECKED)
    assert verdict(decide(question(ref("chair", colour="red"), ref("table")), Blind())) == (ANSWER, UNCHECKED)
    assert verdict(decide(question(ref("sofa"), needs="judgement"), Blind())) == (DECLINE, JUDGEMENT)


def test_the_question_without_a_category_and_its_twin_are_read_only_when_asked_for(tmp_path):
    item = {"question": "Where is the lamp?", "answer": "", "episode_history": "scannet-v0/000-scannet-scene0000_00"}
    (tmp_path / "emeqa_unanswerable.json").write_text(json.dumps([dict(item, question_id="a", category="Other"),
                                                                  dict(item, question_id="b", category=float("nan"))]))
    (tmp_path / "emeqa_answerable.json").write_text(json.dumps([dict(item, question_id="a"),
                                                                dict(item, question_id="b")]))
    assert [(q["set"], q["id"]) for q in questions(tmp_path, None)] == [("unanswerable", "a"), ("answerable", "a")]
    every = questions(tmp_path, None, uncategorised=True)
    assert [(q["id"], q["category"]) for q in every] == [("a", "Other"), ("a", ""), ("b", ""), ("b", "")]


def test_each_parse_keeps_its_request_and_raw_reply_and_a_reply_off_the_schema_is_archived_apart(tmp_path):
    good = json.dumps(as_dict(question(ref("lamp"))))

    class Client:
        def chat(self, system, user, max_tokens, schema):
            return SimpleNamespace(text=good if "lamp" in user else '{"referents": 3}', prompt_tokens=900,
                                   output_tokens=40)

    items = [{"set": "unanswerable", "id": "a", "question": "Where is the lamp?"},
             {"set": "unanswerable", "id": "b", "question": "Is the door open?"}]
    done = parse_all(items, tmp_path, Client(), workers=2)
    assert "parse" in done[("unanswerable", "a")] and "error" in done[("unanswerable", "b")]
    kept = json.loads((tmp_path / "parses.jsonl").read_text())
    assert (kept["id"], kept["reply"], kept["prompt"]["user"]) == ("a", good, "Where is the lamp?")
    prompts = json.loads((tmp_path / "prompts.json").read_text())
    assert prompts[kept["prompt"]["system_sha256"]] == SYSTEM and kept["prompt"]["schema_sha256"] in prompts
    failed = json.loads((tmp_path / "parse_errors.jsonl").read_text())
    assert failed["reply"] == '{"referents": 3}' and failed["error"].startswith("ValueError")
