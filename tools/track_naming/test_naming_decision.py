"""The naming decision (``decision``): the most specific category whose smoothed share of the track's sightings
reaches the threshold, kept from the first frame it is said on."""

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decision import PRIOR, SHARES, SILENT, Pooled, keep_first, most_specific, spoken  # noqa: E402
from evidence import FULL  # noqa: E402
from toy_tree import TOY, node, sighting, track  # noqa: E402

AT_70 = SHARES.index(0.7)


def seen(frame, label, times, **kw):
    """``times`` sightings of ``label`` at ``frame``."""
    return [sighting(frame, label, **kw)] * times


def said(sightings, **switches):
    return Pooled(TOY, **switches).said(track(sightings))


def test_the_grid_runs_from_strict_to_liberal_above_one_half():
    assert SHARES[0] == 0.99 and SHARES[-1] == 0.51 and len(SHARES) == 49
    assert all(a > b for a, b in zip(SHARES, SHARES[1:]))
    assert PRIOR == 1.5


def test_evidence_split_between_two_kinds_of_chair_backs_off_to_chair():
    out = said(seen(0, "armchair", 2) + seen(0, "swivel chair", 2))
    assert out[0, AT_70] == node("chair.n.01")            # 4 / 5.5 = 0.727 on chair, 0.364 on each kind
    assert out[0, SHARES.index(0.73)] == SILENT


def test_evidence_on_one_kind_names_that_kind():
    assert said(seen(0, "armchair", 4))[0, AT_70] == node("armchair.n.01")


def test_every_sighting_counts_one_whatever_its_weight():
    faint = seen(0, "chair", 3, weight=0.1)
    assert said(faint)[0, SHARES.index(0.66)] == node("chair.n.01")         # 3 / 4.5 = 0.667
    assert (said(faint, weighting=FULL) == SILENT).all()                    # 0.3 / 1.8 with the weights


def test_one_sighting_says_nothing_whatever_the_threshold():
    assert (said(seen(0, "chair", 1)) == SILENT).all()   # 1 / 2.5 = 0.4


def test_a_stricter_threshold_or_a_larger_prior_asks_for_more_evidence():
    at_75 = SHARES.index(0.75)                            # needs 1.5 * 0.75 / 0.25 = 4.5 sightings
    assert said(seen(0, "chair", 5))[0, at_75] == node("chair.n.01")
    assert said(seen(0, "chair", 4))[0, at_75] == SILENT
    assert said(seen(0, "chair", 5), prior=3.0)[0, SHARES.index(0.62)] == node("chair.n.01")    # 5 / 8 = 0.625
    assert said(seen(0, "chair", 5), prior=3.0)[0, SHARES.index(0.63)] == SILENT


def test_a_category_that_rules_out_less_than_half_is_never_said():
    out = said(seen(0, "cat", 2) + seen(0, "table", 2))
    assert (out == SILENT).all()                          # "object" holds 0.727 but carries no bit


def test_of_two_equally_informative_names_the_label_sense_is_said():
    assert said(seen(0, "cup", 4))[0, AT_70] == node("cup.n.01")      # crockery covers the cup alone


def test_before_commitment_a_stricter_threshold_never_says_a_more_informative_name():
    rng = np.random.default_rng(3)
    labels = list(TOY.senses) + ["wall"]
    for _ in range(30):
        frames = sorted(rng.integers(0, 12, size=rng.integers(1, 9)))
        out = said([sighting(int(f), labels[rng.integers(len(labels))], weight=float(rng.uniform(0.1, 1.5)))
                    for f in frames], weighting=FULL, commit=False)
        assert (np.diff(TOY.coverage(out), axis=1) >= 0).all()


def test_no_offered_category_leaves_every_threshold_silent():
    out = most_specific(TOY, np.zeros(0, dtype=int), np.zeros(0), np.asarray(SHARES))
    assert (out == SILENT).all() and out.shape == (len(SHARES),)


def test_the_first_name_said_is_kept_in_each_column():
    out = keep_first(np.array([[SILENT, SILENT], [3, SILENT], [5, 4]]))
    assert out.tolist() == [[SILENT, SILENT], [3, SILENT], [3, 4]]


def test_the_rule_keeps_its_first_name_where_one_that_keeps_deciding_backs_off_or_falls_silent():
    sightings = seen(0, "armchair", 4) + seen(1, "swivel chair", 8)
    assert said(sightings, commit=False)[:, AT_70].tolist() == [node("armchair.n.01"), node("chair.n.01")]
    assert said(sightings, up=False, commit=False)[:, AT_70].tolist() == [node("armchair.n.01"), SILENT]
    assert said(sightings)[:, AT_70].tolist() == [node("armchair.n.01")] * 2
    assert said(sightings, up=False)[:, AT_70].tolist() == [node("armchair.n.01")] * 2


def test_before_the_robot_may_name_a_track_every_rule_is_silent_and_the_first_name_waits():
    sightings = seen(0, "armchair", 4) + seen(1, "swivel chair", 8)
    quiet = replace(track(sightings), quiet=1)                  # its tracker confirms it at the second frame
    assert spoken(Pooled(TOY, commit=False), quiet)[:, AT_70].tolist() == [SILENT, node("chair.n.01")]
    assert spoken(Pooled(TOY), quiet)[:, AT_70].tolist() == [SILENT, node("chair.n.01")]


def test_a_shorter_half_life_lets_an_older_label_fade_and_none_keeps_it():
    sightings = seen(0, "armchair", 4) + seen(4, "swivel chair", 4)
    assert said(sightings, commit=False)[1, AT_70] == node("chair.n.01")             # the armchairs keep 2 of 4
    assert said(sightings, commit=False, half_life_s=0.5)[1, AT_70] == node("swivel_chair.n.01")    # 4 / 5.52
    assert said(sightings, commit=False, half_life_s=math.inf)[1, SHARES.index(0.84)] == node("chair.n.01")  # 8/9.5
