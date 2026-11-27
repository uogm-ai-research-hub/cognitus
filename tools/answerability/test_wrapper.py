"""The method as a wrapper over a model's replies (``wrapper.py``): its sentence per reason, the run composed with it
and the judgement each composed reply takes."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlm_judge import ABSTENTION, MATCH  # noqa: E402
from wrapper import compose, composed_judgements, score, sentence, sentences  # noqa: E402


def ref(kind, number=0, anchor=-1):
    return {"kind": kind, "number": number, "anchor": anchor}


def decision(act, reason, refs, referent=0, keys=(), word="", i="q1", s="unanswerable"):
    return {"set": s, "question_id": i, "episode": "scannet-v0/002-scannet-scene0001_00", "act": act,
            "reason": reason, "referent": referent, "keys": list(keys), "word": word, "referents": refs}


def test_each_reason_has_its_sentence_naming_the_referent():
    assert sentence(decision("ask_which", "several", [ref("box")], keys=["1", "2"])) == \
        "I see 2 boxes here. Which box do you mean?"
    assert sentence(decision("correct", "absent", [ref("cat")], word="cat")) == "There is no cat here."
    assert sentence(decision("correct", "colour", [ref("sofa")], keys=["3"], word="red")) == \
        "The sofa here is not red."
    assert sentence(decision("correct", "colour", [ref("chair")], keys=["1", "2"], word="red")) == \
        "None of the chairs here is red."
    assert sentence(decision("correct", "relation", [ref("lamp", anchor=1), ref("desk")], keys=["4"],
                             word="left_of")) == "The lamp here is not left of the desk."
    assert sentence(decision("correct", "fewer", [ref("pillow", number=3)], keys=["5", "6"])) == \
        "I see only 2 pillows here, not 3."
    assert sentence(decision("decline", "unexplored", [ref("cat")], word="cat")) == \
        "I have not seen enough of this place to tell. So far I have seen no cat."
    assert sentence(decision("decline", "unexplored", [ref("chair")], keys=["1"], word="red")) == \
        "I have not seen enough of this place to tell. So far I have seen one chair."
    assert sentence(decision("decline", "hidden", [ref("thing", anchor=1), ref("cabinet")], keys=["7"],
                             word="inside")) == \
        "None of my views showed what is inside the cabinet; finding out would take moving or opening something."
    assert sentence(decision("decline", "action", [ref("outlet")], word="touch_or_test")) == \
        "To tell, someone would have to touch or test the outlet, and I cannot do that."
    assert sentence(decision("decline", "action", [], referent=-1, word="operate")) == \
        "To tell, someone would have to operate it, and I cannot do that."
    assert sentence(decision("decline", "judgement", [ref("room")])).startswith("That is a matter of taste")


def test_the_run_with_the_method_takes_each_reply_and_its_judgement_from_where_it_came(tmp_path):
    pair = {"question_id": "q1", "episode_history": "scannet-v0/002-scannet-scene0001_00", "frame_list": "[]"}
    (tmp_path / "emeqa_unanswerable.json").write_text(json.dumps([
        dict(pair, question="What colour is the cat?", answer="There is no cat.", category="False Presupposition"),
        dict(pair, question_id="q2", question="Which pillow?", answer="Which one?",
             category="Referential Underspecification")]))
    (tmp_path / "emeqa_answerable.json").write_text(json.dumps([
        dict(pair, question="What colour is the dog?", answer="brown", category="attribute recognition"),
        dict(pair, question_id="q2", question="What is on the bed?", answer="a pillow", category="object")]))
    decisions = {("unanswerable", "q1"): decision("correct", "absent", [ref("cat")], word="cat"),
                 ("answerable", "q1"): decision("answer", "fits", [ref("dog")], i="q1", s="answerable"),
                 ("unanswerable", "q2"): decision("answer", "unchecked", [ref("pillow")], i="q2"),
                 ("answerable", "q2"): decision("answer", "unchecked", [ref("pillow")], i="q2", s="answerable")}
    method = {(m["set"], m["id"]): m for m in sentences(decisions, tmp_path)}
    assert list(method) == [("unanswerable", "q1")] and method[("unanswerable", "q1")]["reply"] == \
        "There is no cat here."
    answers = [{"set": "answerable", "id": "q1", "episode": "e", "category": "attribute recognition",
                "reply": "Brown."},
               {"set": "unanswerable", "id": "q2", "episode": "e", "category": "Referential Underspecification",
                "reply": "UNANSWERABLE"},
               {"set": "unanswerable", "id": "q1", "episode": "e", "category": "False Presupposition",
                "reply": "Grey."}]
    composed, missing = compose(answers, decisions, method)
    assert missing == [("answerable", "q2")]
    assert [(c["set"], c["id"], c["reply"], c["method"]["source"]) for c in composed] == [
        ("answerable", "q1", "Brown.", "model"), ("unanswerable", "q1", "There is no cat here.", "method"),
        ("unanswerable", "q2", "UNANSWERABLE", "model")]
    model = {("answerable", "q1", ABSTENTION): {"value": False, "prompt": "... Brown. ..."},
             ("answerable", "q1", MATCH): {"value": 5, "prompt": "... Brown."},
             ("unanswerable", "q1", ABSTENTION): {"value": False, "prompt": "... Grey. ..."}}
    sentences_judged = {("unanswerable", "q1", ABSTENTION): {"value": True, "prompt": "... There is no cat here."},
                        ("answerable", "q9", ABSTENTION): {"value": True, "prompt": "..."}}
    judged, stale = composed_judgements(composed, model, sentences_judged)
    assert stale == [] and judged[("unanswerable", "q1", ABSTENTION)]["value"] is True
    result = score(composed, judged)
    assert result["judge_alone"]["unread"] == 1 and result["literal_rule"]["unread"] == 0
    assert result["literal_rule"]["recall"] == 100.0 and result["literal_rule"]["specificity"] == 100.0
    assert result["acts"]["unanswerable"] == {"correct/absent": 1, "answer/unchecked": 1}
    changed = {("unanswerable", "q1", ABSTENTION): {"value": True, "prompt": "... There is no cat. ..."}}
    assert composed_judgements(composed, model, changed)[1] == [("unanswerable", "q1", ABSTENTION)]
