"""What a method achieves (``metrics``): the per-track summary, risk-coverage area, validity, paired bootstrap."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decision import SILENT  # noqa: E402
from evidence import Track  # noqa: E402
from loss import Judge  # noqa: E402
from metrics import (Summary, area, curve, median_delay, paired_bootstrap, scene_means, summarise,  # noqa: E402
                     validity)
from toy_tree import TOY, node, sighting  # noqa: E402

CHAIR, ARMCHAIR, VESSEL = node("chair.n.01"), node("armchair.n.01"), node("drinking_vessel.n.01")
COVER_CHAIR = math.log2(13 / 3) / math.log2(13)


class Fixed:
    """A stand-in method that says given names."""

    name = "fixed"
    grid = (0.9, 0.5)

    def __init__(self, out):
        self.out = out

    def said(self, track):
        return np.array(self.out[track.key])


def tracks():
    chair = Track("t1", "s1", "chair.n.01", 0.0, (sighting(1, "chair"), sighting(3, "armchair")))
    cup = Track("t2", "s1", "cup.n.01", 0.0, (sighting(0, "mug"),))
    method = Fixed({"t1": [[SILENT, ARMCHAIR], [CHAIR, CHAIR]], "t2": [[VESSEL, SILENT]]})
    return summarise(method, [chair, cup], Judge(TOY))


def test_the_summary_counts_wrong_and_first_names_coverage_and_delay_per_track():
    s = tracks()
    assert s.wrong.tolist() == [[0.0, 1.0], [1.0, 0.0]]               # the armchair is finer than the chair
    assert s.first_wrong.tolist() == [[0.0, 1.0], [1.0, 0.0]]
    assert s.named.tolist() == [[0.5, 1.0], [1.0, 0.0]]
    assert s.coverage[0] == pytest.approx([COVER_CHAIR / 2, (1 + COVER_CHAIR) / 2])
    assert s.utility[0] == pytest.approx([COVER_CHAIR / 2, COVER_CHAIR / 2])
    assert s.utility[1].tolist() == [0.0, 0.0]
    assert s.delay[0].tolist() == [3.0, 1.0] and s.delay[1, 0] == 0.0 and np.isnan(s.delay[1, 1])
    assert s.finer.tolist() == [[0.0, 1.0], [0.0, 0.0]]
    assert s.unreviewed.tolist() == [[0.0, 0.0], [1.0, 0.0]]          # only the unreviewed mug lies below


def test_the_curve_and_delays_are_taken_over_the_chosen_tracks():
    s = tracks()
    rows = np.array([True, True])
    c = curve(s, rows)
    assert c["risk"].tolist() == [0.5, 0.5] and c["tracks_named"].tolist() == [1.0, 0.5]
    assert median_delay(s, rows, 0) == 1.5 and median_delay(s, rows, 1) == 1.0
    assert curve(s, np.array([True, False]))["risk"].tolist() == [0.0, 1.0]


def test_the_area_runs_from_the_silent_rule_and_stops_where_asked():
    assert area(np.array([0.5, 1.0]), np.array([0.1, 0.3])) == pytest.approx(0.125)
    assert area(np.array([1.0, 0.5]), np.array([0.3, 0.1])) == pytest.approx(0.125)
    assert area(np.array([0.5, 1.0]), np.array([0.1, 0.3]), upto=0.75) == pytest.approx(0.0625)
    assert math.isnan(area(np.array([0.5, 1.0]), np.array([0.1, 0.3]), upto=1.5))


def summary(wrong, coverage):
    zeros = np.zeros_like(wrong)
    return Summary(wrong, zeros, zeros, coverage, zeros, zeros, zeros, zeros)


def test_validity_calibrates_on_some_scenes_and_tests_on_the_others():
    scenes = np.array([f"s{k}" for k in range(40)])         # 20 calibration homes certify a home risk of 0 at 0.2
    wrong = np.column_stack([np.zeros(40), np.ones(40)])
    coverage = np.column_stack([np.full(40, 0.3), np.full(40, 0.9)])
    v = validity(summary(wrong, coverage), scenes, 0.2, 0.1, 20, 0.5, np.random.default_rng(0))
    assert v == {"valid_share": 1.0, "mean_test_risk": 0.0, "valid_share_scene_mean": 1.0,
                 "mean_test_risk_scene_mean": 0.0, "mean_coverage": pytest.approx(0.3), "silent_splits": 0,
                 "splits": 20}
    v = validity(summary(np.ones((40, 2)), coverage), scenes, 0.2, 0.1, 20, 0.5, np.random.default_rng(0))
    assert v["silent_splits"] == 20 and v["mean_coverage"] == 0.0


def test_a_scene_is_one_unit_with_its_share_of_wrongly_named_tracks():
    scenes = np.array(["b", "a", "a", "a", "b"])
    wrong = np.array([[1.0, 1.0], [0.0, 1.0], [0.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    assert scene_means(wrong, scenes).tolist() == [[0.0, 2 / 3], [0.5, 1.0]]
    assert scene_means(wrong[:, 0], scenes).tolist() == [0.0, 0.5]
    # one scene with fifty right tracks, nine with one wrong track each: few wrong tracks, but most scenes all wrong
    scenes = np.array(["s0"] * 50 + [f"s{k}" for k in range(1, 10)])
    wrong = np.column_stack([np.r_[np.zeros(50), np.ones(9)]] * 2)
    coverage = np.full((59, 2), 0.5)
    by_track = validity(summary(wrong, coverage), scenes, 0.3, 0.5, 10, 0.5, np.random.default_rng(1),
                        by_scene=False)
    by_scene = validity(summary(wrong, coverage), scenes, 0.3, 0.5, 10, 0.5, np.random.default_rng(1))
    assert by_track["silent_splits"] < 10 and by_scene["silent_splits"] == 10


def test_the_paired_bootstrap_brackets_the_mean_difference():
    rng = np.random.default_rng(0)
    assert paired_bootstrap(np.ones(30), np.zeros(30), 250, rng) == (1.0, 1.0, 1.0)
    mean, low, high = paired_bootstrap(np.tile([1.0, 0.0], 50), np.zeros(100), 500, rng)
    assert mean == 0.5 and 0.3 < low < mean < high < 0.7


def test_the_paired_bootstrap_draws_whole_scenes_when_given_them():
    rng = np.random.default_rng(0)
    d, scenes = np.repeat([1.0, 0.0], 50), np.repeat(["s1", "s2"], 50)
    assert paired_bootstrap(d, np.zeros(100), 1000, rng, groups=scenes) == (0.5, 0.0, 1.0)

