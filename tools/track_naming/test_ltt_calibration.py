"""Learn-then-Test (``calibrate``): Hoeffding-Bentkus and betting p-values, fixed-sequence testing, the bound on fresh
data."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate import (BOUNDS, EMPIRICAL, HB, NONE, REFERENCES, WSR, betting, fixed_sequence,  # noqa: E402
                       hoeffding_bentkus, learn_then_test)


def test_the_p_value_is_the_smaller_of_the_hoeffding_and_bentkus_terms():
    n, risk, alpha = 100, 0.02, 0.1
    h1 = risk * math.log(risk / alpha) + (1 - risk) * math.log((1 - risk) / (1 - alpha))
    binomial = sum(math.comb(n, i) * alpha ** i * (1 - alpha) ** (n - i) for i in range(3))
    expected = min(math.exp(-n * h1), math.e * binomial, 1.0)
    assert hoeffding_bentkus(np.array([risk]), n, alpha)[0] == pytest.approx(expected, rel=1e-9)


def test_no_loss_gives_the_chance_that_n_units_all_avoid_a_risk_of_alpha():
    assert hoeffding_bentkus(np.array([0.0]), 50, 0.1)[0] == pytest.approx(0.9 ** 50, rel=1e-9)


def test_a_risk_at_or_above_alpha_gives_no_evidence():
    assert hoeffding_bentkus(np.array([0.1, 0.3]), 200, 0.1).tolist() == [1.0, 1.0]


def test_two_units_without_loss_each_multiply_the_wealth_by_one_plus_alpha():
    assert betting(np.zeros((2, 1)), 0.1, 0.1)[0] == pytest.approx(1 / 1.1 ** 2, rel=1e-12)   # both bets capped at 1


def test_losses_at_or_above_alpha_give_the_bet_no_evidence():
    assert betting(np.column_stack([np.full(50, 0.1), np.ones(50)]), 0.1, 0.1).tolist() == [1.0, 1.0]


def test_the_betting_p_value_is_valid_whatever_the_spread_and_follows_a_small_one():
    n, alpha, delta, sets = 100, 0.1, 0.1, 4000
    rng = np.random.default_rng(1)
    low = alpha + rng.uniform(-0.05, 0.05, size=(n, sets))           # mean alpha, spread 0.029
    high = (rng.random((n, sets)) < alpha).astype(float)            # mean alpha, the Bernoulli worst case
    for losses in (low, high):                                       # H holds at its edge: rejected at most delta
        assert np.mean(betting(losses, alpha, delta) <= delta) <= delta + 3 * math.sqrt(delta * (1 - delta) / sets)
    lower = low - 0.04                                               # mean 0.06 with the small spread
    assert np.mean(betting(lower, alpha, delta) <= delta) > 0.95
    assert np.mean(hoeffding_bentkus(lower.mean(axis=0), n, alpha) <= delta) == 0.0


def test_fixed_sequence_stops_at_the_first_hypothesis_kept():
    assert fixed_sequence(np.array([0.01, 0.05, 0.2, 0.01]), 0.1) == 1
    assert fixed_sequence(np.array([0.5, 0.01]), 0.1) == -1
    assert fixed_sequence(np.array([0.01, 0.02]), 0.1) == 1


def test_the_losses_must_be_a_non_empty_matrix_in_the_unit_interval_and_the_bound_a_known_one():
    for bad in (np.zeros((0, 3)), np.zeros(3), np.full((2, 2), 1.5)):
        with pytest.raises(ValueError):
            learn_then_test(bad, 0.1, 0.1)
    with pytest.raises(ValueError):
        learn_then_test(np.zeros((2, 2)), 0.1, 0.1, "chernoff")
    assert BOUNDS == (HB, WSR) and REFERENCES == (EMPIRICAL, NONE)


def test_the_references_without_a_guarantee_take_the_empirical_or_the_most_liberal_point():
    losses = np.array([[0.0, 0.05, 0.1, 0.3], [0.0, 0.1, 0.12, 0.3]])     # mean risks 0, 0.075, 0.11, 0.3
    assert learn_then_test(losses, 0.1, 0.1, EMPIRICAL).index == 1
    assert learn_then_test(losses, 0.1, 0.1, NONE).index == 3


@pytest.mark.parametrize("bound", BOUNDS)
def test_the_certified_point_keeps_the_risk_below_alpha_on_fresh_data_in_nearly_all_splits(bound):
    risk = np.linspace(0.0, 0.3, 31)                 # the true risk of each grid point, conservative first
    alpha, delta, splits = 0.1, 0.1, 200
    rng = np.random.default_rng(0)
    true_ok, test_ok, chosen = 0, 0, []
    for _ in range(splits):
        losses = (rng.random(1000)[:, None] < risk[None, :]).astype(float)
        c = learn_then_test(losses[:500], alpha, delta, bound)
        assert c.index >= 0 and c.units == 500
        chosen.append(risk[c.index])
        true_ok += risk[c.index] <= alpha
        test_ok += losses[500:, c.index].mean() <= alpha
    assert true_ok >= (1 - delta) * splits and test_ok >= (1 - delta) * splits
    assert np.mean(chosen) > 0.05                    # the most liberal certified point, not the most cautious
