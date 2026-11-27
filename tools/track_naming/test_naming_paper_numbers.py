"""The naming paper's numbers from a run's names file (``paper_numbers``): counts, home risk, first names, the check
against the run's JSON, and the lowest risk along the curves."""

import json
import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
# loaded under its own name: tools/answerability has a paper_numbers module too, and make test collects both
_spec = importlib.util.spec_from_file_location("naming_paper_numbers", Path(__file__).resolve().parent / "paper_numbers.py")
paper_numbers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(paper_numbers)
lowest_risk, run_numbers = paper_numbers.lowest_risk, paper_numbers.run_numbers
from toy_tree import TOY  # noqa: E402

NAMES = {   # per track: truth and the name said at each decision frame
    "s1/1": ("chair.n.01", [None, "seat.n.03", "seat.n.03"]),        # right, first name coarse
    "s1/2": ("table.n.02", ["chair.n.01", None]),                      # wrong
    "s1/3": ("cat.n.01", ["cat.n.01"]),                                # right
    "s2/1": ("cat.n.01", [None, None]),                                # silent
    "s2/2": ("chair.n.01", ["armchair.n.01"]),                         # finer than the truth: wrong by default
}
STORED = {"risk": 0.4, "home_risk": (1 / 3 + 1 / 2) / 2, "first_name_risk": 0.4, "tracks_named": 0.8, "finer": 1,
          "coverage": 0.3}
SILENT = {"risk": 0.0, "home_risk": 0.0, "first_name_risk": 0.0, "tracks_named": 0.0, "finer": 0, "coverage": 0.0}
CURVES = {"a": {"coverage": [0.1, 0.2], "risk": [0.05, 0.3]}, "b": {"coverage": [0.1, 0.2], "risk": [0.1, 0.1]}}


def write_run(folder: Path, stored: dict) -> Path:
    run = {"settings": {"finer_right": False, "alpha": 0.4, "delta": 0.1, "draws": 200, "seed": 0,
                        "tracks": "oracle", "bound": "wsr"},
           "test_scenes": 2, "area_up_to_coverage": 0.2,
           "methods": {"a": {"test": stored, "curve": CURVES["a"]}, "b": {"test": SILENT, "curve": CURVES["b"]}}}
    path = folder / "run.json"
    path.write_text(json.dumps(run))
    lines = [{"method": m, "track": k, "truth": truth, "frames": list(range(len(said))),
              "names": said if m == "a" else [None] * len(said)}
             for m in ("a", "b") for k, (truth, said) in NAMES.items()]
    path.with_suffix(".names.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    return path


def test_counts_home_risk_and_first_names(tmp_path):
    out = run_numbers(write_run(tmp_path, STORED), TOY)
    assert out["experiment"] == "E1" and out["tracks"] == 5 and out["median_decision_frames"] == 2
    a = out["methods"]["a"]
    assert (a["tracks"], a["named"], a["named_wrongly"]) == (5, 4, 2)
    assert a["wrong_among_named"] == pytest.approx(0.5) and a["silent"] == pytest.approx(0.2)
    assert a["home_risk"] == pytest.approx(5 / 12)
    assert 1 / 3 - 1e-12 <= a["home_risk_low"] <= a["home_risk"] <= a["home_risk_high"] <= 0.5 + 1e-12
    assert (a["homes"], a["homes_above_alpha"]) == (2, 1)                 # s2's share 0.5 exceeds alpha 0.4
    assert (a["first_names"]["fine"], a["first_names"]["coarse"]) == (3, 1)
    assert dict(a["first_names"]["most_frequent"]) == {"seat.n.03": 1, "chair.n.01": 1, "cat.n.01": 1,
                                                       "armchair.n.01": 1}
    b = out["methods"]["b"]
    assert (b["named"], b["named_wrongly"], b["wrong_among_named"], b["silent"]) == (0, 0, None, 1.0)
    assert (b["home_risk_low"], b["home_risk_high"]) == (0.0, 0.0)


def test_a_names_file_that_disagrees_with_the_run_is_refused(tmp_path):
    with pytest.raises(ValueError, match="risk"):
        run_numbers(write_run(tmp_path, dict(STORED, risk=0.2)), TOY)
    with pytest.raises(ValueError, match="finer"):
        run_numbers(write_run(tmp_path, dict(STORED, finer=0)), TOY)


def test_lowest_risk_follows_the_joined_curves():
    # a: (0, 0) -> (0.1, 0.05) -> (0.2, 0.3); b: (0, 0) -> (0.1, 0.1) -> (0.2, 0.1); they cross at 0.12
    segments = lowest_risk(CURVES, 0.2)
    assert [(s["method"], s["from"], s["to"]) for s in segments] == [("a", 0.0001, 0.12), ("b", 0.1201, 0.2)]
