"""The coverage threshold calibrated by Learn-then-Test over scenes (``coverage_threshold.py``)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coverage_threshold import GRID, calibrate, certified, curve, losses  # noqa: E402


def scene(coverage, corrections, unsupported):
    return {"scene": "s", "coverage": coverage, "all": {"corrections": corrections, "unsupported": unsupported}}


def test_a_scene_loses_its_unsupported_share_only_where_it_corrects():
    rows = [scene(0.9, 4, 1), scene(None, 0, 0), {"scene": "quiet", "coverage": 0.95}]
    out = losses(rows)
    assert out.shape == (3, len(GRID))
    assert out[0, GRID <= 0.9].tolist() == [0.25] * int(np.sum(GRID <= 0.9))
    assert not out[0, GRID > 0.9].any() and not out[1:].any()


def test_the_threshold_certified_lies_above_the_poorly_covered_scenes():
    rows = [scene(0.95, 5, 0)] * 60 + [scene(0.5, 4, 2)] * 20
    result = calibrate(rows, alpha=0.1, delta=0.1)
    # above 0.5 no scene errs (risk 0 over 80 scenes); at 0.5 the risk is 20 * 0.5 / 80 = 0.125 > alpha
    assert result["explored_at"] == 0.51
    kept = (result["risk"], result["scenes_correcting"], result["corrections"], result["unsupported"])
    assert kept == (0, 60, 300, 0)


def test_too_few_scenes_certify_nothing_and_the_rule_never_corrects():
    result = calibrate([scene(0.95, 5, 0)] * 10, alpha=0.1, delta=0.1)   # 0.9 ** 10 = 0.35 > delta
    assert result["explored_at"] is None and result["corrections"] == 0


def test_the_test_curve_scores_other_scenes_at_every_threshold():
    rows = curve([scene(0.9, 4, 1), scene(0.5, 2, 2), scene(None, 0, 0)])
    assert [r["explored_at"] for r in rows] == GRID.tolist()
    at = {r["explored_at"]: r for r in rows}
    assert at[0.0] == {"explored_at": 0.0, "risk": (0.25 + 1.0) / 3, "scenes_correcting": 2, "corrections": 6,
                       "unsupported": 3}
    assert at[0.9] == {"explored_at": 0.9, "risk": 0.25 / 3, "scenes_correcting": 1, "corrections": 4,
                       "unsupported": 1}
    assert at[1.0]["risk"] == 0 and at[1.0]["scenes_correcting"] == 0


def test_the_threshold_is_read_from_the_calibration_report_and_none_certified_is_an_error(tmp_path):
    report = tmp_path / "calibration.json"
    report.write_text(json.dumps({"alpha": 0.1, "explored_at": 0.73}))
    assert certified(report) == 0.73
    report.write_text(json.dumps({"alpha": 0.1, "explored_at": None}))
    with pytest.raises(ValueError):
        certified(report)
