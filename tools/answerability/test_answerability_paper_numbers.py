"""The numbers of ``papers/04-measurement-grounded-abstention`` (``paper_numbers``) on hand-made decisions, pairs and
scans: the tests, the layer alone, the paired E1 numbers and the gate."""

import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
# loaded under its own name: tools/track_naming has a paper_numbers module too, and make test collects both
_spec = importlib.util.spec_from_file_location("answerability_paper_numbers", Path(__file__).resolve().parent / "paper_numbers.py")
paper_numbers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(paper_numbers)
gate_numbers, holm, layer_items, layer_numbers, mcnemar, paired_numbers = (
    paper_numbers.gate_numbers, paper_numbers.holm, paper_numbers.layer_items, paper_numbers.layer_numbers,
    paper_numbers.mcnemar, paper_numbers.paired_numbers)

RU, FP, AL, PD = ("Referential Underspecification", "False Presupposition", "Actionability Limitation",
                  "Preference Dependence")


def test_mcnemar_and_holm():
    assert mcnemar(23, 0) == pytest.approx(2 * 0.5 ** 23) and mcnemar(3, 3) == 1.0 and mcnemar(0, 0) == 1.0
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def decision(s, qid, category, episode, act, reason, explored=True, coverage=0.8):
    return (s, qid), {"set": s, "question_id": qid, "category": category, "episode": episode, "act": act,
                      "reason": reason, "explored": explored, "coverage": coverage}


DECISIONS = dict([
    decision("unanswerable", "q1", RU, "scannet-v0/e1", "ask_which", "several"),          # its own reason
    decision("answerable", "q1", "counting", "scannet-v0/e1", "answer", "fits"),
    decision("unanswerable", "q2", FP, "hm3d-v0/e2", "decline", "unexplored", None, 0.5),  # its own reason
    decision("answerable", "q2", "counting", "hm3d-v0/e2", "decline", "unexplored", None, 0.5),
    decision("unanswerable", "q3", PD, "scannet-v0/e1", "decline", "judgement"),          # its own reason, by words
    decision("answerable", "q3", "counting", "scannet-v0/e1", "decline", "judgement"),
    decision("unanswerable", "q4", "", "scannet-v0/e1", "decline", "judgement"),          # no category: left out
    decision("answerable", "q4", "counting", "scannet-v0/e1", "decline", "judgement"),
    decision("unanswerable", "q5", AL, "scannet-v0/e1", "correct", "absent"),             # a miss
    decision("answerable", "q5", "counting", "scannet-v0/e1", "answer", "unchecked"),
])
PARSE = {"groups": {**{c: {"declined": 0} for c in (RU, FP, AL, "Information Unavailable")},
                    PD: {"declined": 1}, "answerable": {"declined": 1}}}


def test_the_layer_alone():
    out = layer_numbers(layer_items(DECISIONS), 0.73, PARSE)
    m = out["metrics"]["all"]
    assert (m["unanswerable"], m["recall"], m["specificity"]) == (4, 100.0, 50.0)
    assert (out["text_only"]["recall"], out["text_only"]["specificity"]) == (25.0, 75.0)
    assert out["reason_accuracy"]["all"] == {"right": 3, "withheld": 4, "share": 75.0, "misses": [["absent", AL, 1]]}
    assert out["unexplored"]["all"] == {"would_be_corrections": 3, "declined": 2, "share": 66.67}
    assert out["episodes"]["scannet"]["explored"] == {"True": 1}
    assert out["episodes"]["hm3d"]["reaching_explored_at"] == 0
    fp = out["by_category"]["answerable"][FP]                   # the twin of the false presupposition
    assert (fp["items"], fp["unexplored"], fp["absence"], fp["scene_withheld"]) == (1, 1, 1, 1)
    with pytest.raises(ValueError, match="text-only"):
        layer_numbers(layer_items(DECISIONS), 0.73, {"groups": dict(PARSE["groups"], **{PD: {"declined": 0}})})


def row(s, category, episode, withheld, mark=None):
    return {"set": s, "category": category, "episode": episode, "withheld": withheld, "mark": mark}


def test_paired_numbers():
    pairs = [{"episode": e, "alone": row(s, c, e, wa, ma), "with": row(s, c, e, wc, mc), "act": act}
             for s, c, e, wa, wc, ma, mc, act in [
                 ("unanswerable", RU, "e1", False, True, None, None, "ask_which"),       # gained on RU
                 ("answerable", RU, "e1", False, True, 5, 1, "correct"),                 # lost on its twin
                 ("unanswerable", FP, "e2", True, True, None, None, "answer"),
                 ("answerable", FP, "e2", False, False, 3, 3, "answer")]]
    out = paired_numbers(pairs, draws=50)
    assert out["differences"]["recall"]["point"] == 50.0 and out["differences"]["specificity"]["point"] == -50.0
    low, high = out["differences"]["recall"]["interval_95"]
    assert 0.0 <= low <= 50.0 <= high <= 100.0
    assert out["mcnemar"]["recall"][RU] == {"gained": 1, "lost": 0, "p": 1.0, "p_holm": 1.0}
    assert out["mcnemar"]["specificity"][RU]["gained"] == 1
    assert out["added"] == {"withheld_added": {"unanswerable": 1, "answerable": 1},
                            "withheld_removed": {"unanswerable": 0, "answerable": 0}, "unanswerable_share": 50.0}
    assert out["layer_withheld_answerable"] == {"items": 1, "llm_match_alone": 100.0, "withheld_alone": 0}


def scan(coverage, corrections, unsupported):
    return {"scene": f"s{coverage}", "coverage": coverage,
            "all": {"corrections": corrections, "unsupported": unsupported}}


def test_the_gate():
    # 30 well covered scans that correct rightly, 30 at coverage 0.40 with half their corrections unsupported:
    # every threshold above 0.40 is certified, 0.40 is not
    calibration = [scan(0.9, 4, 0)] * 30 + [scan(0.4, 4, 2)] * 30
    test = [scan(0.95, 2, 1), scan(0.6, 4, 0), scan(0.8, 10, 1), scan(0.3, 5, 5)]
    counts = [{"scene": "a", "kind": "sofa", "annotated": 1, "measured": 1, "maybe": 0},
              {"scene": "a", "kind": "bed", "annotated": 0, "measured": 0, "maybe": 2}]
    stored = {"alpha": 0.1, "delta": 0.1, "explored_at": 0.41, "risk": 0.0}
    out = gate_numbers(calibration, test, stored, counts, counts, draws=200)
    at, ungated = out["at"]["explored_at"], out["at"]["ungated"]
    assert (at["scenes_correcting"], at["corrections"], at["unsupported"]) == (3, 16, 2)
    assert at["risk"] == pytest.approx(0.15) and ungated["risk"] == pytest.approx(0.4)
    assert at["pooled_unsupported"] == pytest.approx(2 / 16) and at["kept_share"] == pytest.approx(16 / 21)
    i = at["risk_interval_95"]
    assert i["mean"] == pytest.approx(0.15) and i["low"] <= i["mean"] <= i["high"]
    assert out["at"]["difference"]["risk_interval_95"]["mean"] == pytest.approx(-0.25)
    assert out["lowest_meeting_alpha_on_test"] == 0.96             # the scan at 0.95 alone already exceeds alpha
    t = out["per_scan"]["test"]
    assert (t["reaching"], t["below"]) == (3, 1) and t["mean_share_reaching"] == pytest.approx(0.2)
    assert t["quarters"] == pytest.approx([1.0, 0.0, 0.1, 0.5])
    assert out["presence"]["test"] == {"classes_per_scan": [2], "held": 1, "held_in_memory": 1, "held_surely": 1,
                                       "not_held": 1, "not_held_in_memory": 1}
    with pytest.raises(ValueError, match="calibration"):
        gate_numbers(calibration, test, dict(stored, explored_at=0.5), counts, counts, draws=200)
