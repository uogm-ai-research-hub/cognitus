"""The threshold of a naming rule chosen with a guarantee on its wrong names (part M4 of
``papers/05-hierarchical-object-naming``).

Learn-then-Test (Angelopoulos, Bates, Candes, Jordan and Lei, arXiv 2110.01052, "Learn then Test: Calibrating
Predictive Algorithms to Achieve Risk Control") turns the choice of a parameter into multiple testing.  For each grid
point ``j``, ordered from conservative to liberal, the null hypothesis is ``H_j: R(lambda_j) > alpha``, with ``R`` the
expected loss of one calibration unit (here a home, one scene: the share of its tracks given a wrong name at any
frame, :mod:`loss`, :func:`metrics.scene_means`).  Each hypothesis gets a p-value from one of two bounds on the
mean of losses in [0, 1] (``bound``):

* :data:`HB`, the Hoeffding-Bentkus p-value of the paper's Proposition 1, equation (1):

      p_j = min( exp(-n h1(min(R_j, alpha), alpha)),  e * P(Binomial(n, alpha) <= ceil(n R_j)) )
      h1(a, b) = a log(a / b) + (1 - a) log((1 - a) / (1 - b))

  with ``R_j`` the empirical risk over the ``n`` calibration units.  It holds for any losses in [0, 1] because it
  takes the worst case, losses of 0 or 1 (Bernoulli variance), so it is conservative when the units' losses vary
  little.
* :data:`WSR`, the betting p-value of Waudby-Smith and Ramdas (JRSSB 86(1), 2024, "Estimating means of bounded random
  variables by betting", arXiv 2010.09686) with the predictable bets that Bates, Angelopoulos, Lei, Malik and Jordan
  (JACM 68(6), 2021, "Distribution-free, risk-controlling prediction sets", arXiv 2101.02703) use for their tightest
  risk bound:

      K_i = prod_{k <= i} (1 - nu_k (L_k - alpha)),   p_j = min(1, 1 / max_i K_i)
      nu_k = min(1, sqrt(2 log(1 / delta) / (n s_{k-1})))
      m_k = (1/2 + sum_{l <= k} L_l) / (k + 1),   s_k = (1/4 + sum_{l <= k} (L_l - m_l)^2) / (k + 1),   s_0 = 1/4

  The bets are fixed before their unit is seen and every factor is at least ``alpha`` (``nu <= 1``), so under
  ``H_j`` the wealth ``K`` is a non-negative supermartingale, and Ville's inequality gives ``P(max_i K_i >= 1/u) <=
  u`` for every ``u``.  The bets grow as the spread of the losses seen so far shrinks, so the evidence follows the
  losses' own variance instead of the worst case.  The units enter in an order that does not depend on their losses
  (the homes in the order of their scene ids).

Two references without a finite-sample guarantee serve the ablation of the calibration (the paper's breakdown of
what each part of the method adds):

* :data:`EMPIRICAL`, the plug-in choice: a grid point counts as rejected while its empirical risk over the calibration
  units is at most ``alpha``, with no allowance for the sampling error of that estimate (``p_j`` is 0 or 1);
* :data:`NONE`, no calibration: every grid point counts as rejected, so the most liberal point of the grid is used
  whatever the calibration units show.

Fixed-sequence testing
(Algorithm 1 with one start, Proposition 3) rejects ``H_1, H_2, ...`` while ``p_j <= delta`` and stops at the first
acceptance; it controls the family-wise error at ``delta`` without a multiplicity correction.  The most liberal
rejected point is returned: with probability at least ``1 - delta`` over the calibration set, its risk is at most
``alpha``.  When the most conservative point is not rejected, nothing is certified and the rule stays silent.

The guarantee assumes the calibration units are i.i.d. draws from the population the rule is used on (the paper's
Section 1.1).  The tracks of one home are not independent (one room, one sensor path, one tracker's mistakes), and
with the tracks as the units the bound failed in more of the random splits of the development homes than ``delta``
allows; the units are therefore the homes, each with its share of wrongly named tracks as its loss (still in [0, 1]),
and with probability at least ``1 - delta`` the expected share of a new home's tracks named wrong is at most
``alpha``.  The bound's validity is measured over random splits of the homes (:func:`metrics.validity`).  The same
procedure calibrates every method of the paper, each over its own grid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import binom

HB, WSR = "hb", "wsr"
BOUNDS = (HB, WSR)
EMPIRICAL, NONE = "empirical", "none"
REFERENCES = (EMPIRICAL, NONE)           # the calibration's ablation: no guarantee


def hoeffding_bentkus(risks: np.ndarray, n: int, alpha: float) -> np.ndarray:
    """The Hoeffding-Bentkus p-values of ``H: R > alpha`` for empirical risks ``risks`` over ``n`` units."""
    risks = np.asarray(risks, dtype=float)
    a = np.minimum(risks, alpha)
    with np.errstate(divide="ignore", invalid="ignore"):
        h1 = np.where(a > 0, a * np.log(a / alpha), 0.0) + (1 - a) * np.log((1 - a) / (1 - alpha))
    hoeffding = np.exp(-n * h1)
    bentkus = math.e * binom.cdf(np.ceil(n * risks - 1e-9), n, alpha)
    return np.minimum(np.minimum(hoeffding, bentkus), 1.0)


def betting(losses: np.ndarray, alpha: float, delta: float) -> np.ndarray:
    """The Waudby-Smith-Ramdas betting p-values of ``H: R > alpha``, one per column of ``losses`` (units x grid, the
    units in a fixed order); ``delta`` sets the bets' size."""
    losses = np.asarray(losses, dtype=float)
    n = losses.shape[0]
    seen = np.arange(1, n + 1).reshape((-1,) + (1,) * (losses.ndim - 1))
    mean = (0.5 + np.cumsum(losses, axis=0)) / (seen + 1)
    spread = (0.25 + np.cumsum((losses - mean) ** 2, axis=0)) / (seen + 1)
    before = np.concatenate([np.full((1,) + losses.shape[1:], 0.25), spread[:-1]])
    bets = np.minimum(1.0, np.sqrt(2 * math.log(1 / delta) / (n * before)))
    wealth = np.cumsum(np.log1p(-bets * (losses - alpha)), axis=0)
    return np.minimum(1.0, np.exp(-wealth.max(axis=0)))


def fixed_sequence(pvalues: np.ndarray, delta: float) -> int:
    """The index of the last hypothesis rejected in order before the first acceptance (-1: none)."""
    accepted = np.flatnonzero(np.asarray(pvalues) > delta)
    return (int(accepted[0]) if accepted.size else len(pvalues)) - 1


@dataclass(frozen=True)
class Calibration:
    index: int                   # the grid point certified (-1: none; the rule stays silent)
    risks: np.ndarray            # empirical risk per grid point
    pvalues: np.ndarray
    units: int


def learn_then_test(losses: np.ndarray, alpha: float, delta: float, bound: str = HB) -> Calibration:
    """Calibrate over ``losses`` (calibration units x grid points, values in [0, 1], grid conservative first) with
    the p-values of ``bound``."""
    losses = np.asarray(losses, dtype=float)
    if losses.ndim != 2 or losses.shape[0] == 0:
        raise ValueError("losses must be a non-empty units x grid matrix")
    if losses.min() < 0 or losses.max() > 1:
        raise ValueError("losses must lie in [0, 1]")
    n = losses.shape[0]
    risks = losses.mean(axis=0)
    if bound == HB:
        pvalues = hoeffding_bentkus(risks, n, alpha)
    elif bound == WSR:
        pvalues = betting(losses, alpha, delta)
    elif bound == EMPIRICAL:
        pvalues = np.where(risks <= alpha, 0.0, 1.0)
    elif bound == NONE:
        pvalues = np.zeros_like(risks)
    else:
        raise ValueError(f"unknown bound {bound!r}, not one of {BOUNDS + REFERENCES}")
    return Calibration(fixed_sequence(pvalues, delta), risks, pvalues, n)
