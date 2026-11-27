"""What each naming method achieves, at every point of its grid and at its calibrated point (experiment
E1 of ``papers/05-hierarchical-object-naming``).

A method's run over the tracks is first reduced to a :class:`Summary`: per track (rows) and grid point (columns),

* ``wrong``: 1 if the track was given a wrong name at any frame (the loss the bound controls, :mod:`loss`);
* ``first_wrong``: 1 if its first name was wrong (the loss at the halting time, for the cost of the bound's
  conservatism);
* ``named``: the share of its decision frames (frames it was sighted in) at which a name was said;
* ``coverage``: the mean hierarchical coverage of what was said, silence 0 (Hierarchical Selective Classification,
  arXiv 2405.11533, Section 2, :meth:`cognitus_spatial.track_naming.Tree.coverage`);
* ``utility``: the same counting right names only: the information correctly given;
* ``delay``: seconds from the first frame the object was in view (E2: its track's first sighting) to its first name
  (NaN when never named);
* ``finer``: 1 if a name more specific than the truth was said at any frame, counted apart (:data:`loss.FINER`);
* ``unreviewed``: 1 if a wrong name was said at any frame on a category reached only through senses nobody reviewed
  (``cognitus_spatial.track_naming.Tree.reviewed``),
  counted apart because about a quarter of the detector's senses are unreviewed WordNet guesses (part M5).

From it: the risk-coverage curve over the grid (risk: the mean of ``wrong``; coverage: the mean of ``coverage``) and
the area under it up to a coverage every compared method reaches (the hAURC of arXiv 2405.11533, with the silent
rule's point (0, 0) as its start); the median time to the first name; the calibration with the homes (scenes) as the
units (:func:`calibrate`); the bound's validity over random splits of the homes into calibration and test (the share
of splits in which the test risk at the calibrated point is at most ``alpha``); and paired bootstrap intervals of a
difference between two methods over the same tracks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from calibrate import WSR, Calibration, learn_then_test
from decision import SILENT, Method, spoken
from evidence import Track
from loss import FINER, RIGHT, Judge, first_loss, track_loss

BOUND = WSR                     # the bound the paper reports (:mod:`calibrate`); Hoeffding-Bentkus is its ablation


@dataclass(frozen=True)
class Summary:
    """Per track (rows) and grid point (columns): see the module's description."""

    wrong: np.ndarray
    first_wrong: np.ndarray
    named: np.ndarray
    coverage: np.ndarray
    utility: np.ndarray
    delay: np.ndarray
    finer: np.ndarray
    unreviewed: np.ndarray


def summarise(method: Method, tracks: Sequence[Track], judge: Judge) -> Summary:
    """Run ``method`` over ``tracks`` (each sighted at least once, with a checkable truth) and reduce what it said."""
    tree = judge.tree
    rows = []
    for track in tracks:
        said = spoken(method, track)
        codes = judge.codes(said, track.truth)
        wrong = judge.wrong(codes)
        speaks = said != SILENT
        coverage = tree.coverage(said)
        stamps = np.array([stamp for stamp, _ in track.frames()])
        first = speaks.argmax(axis=0)
        delay = np.where(speaks.any(axis=0), stamps[first] - track.seen, np.nan)
        reviewed = tree.reviewed[np.maximum(said, 0)]
        rows.append((track_loss(wrong), first_loss(wrong, said), speaks.mean(axis=0), coverage.mean(axis=0),
                     (coverage * (codes == RIGHT)).mean(axis=0), delay, (codes == FINER).any(axis=0),
                     (wrong & ~reviewed).any(axis=0)))
    width = len(method.grid)
    columns = [np.array(c, dtype=float).reshape(-1, width) for c in zip(*rows)] if rows else \
        [np.zeros((0, width)) for _ in range(8)]
    return Summary(*columns)


def curve(s: Summary, rows: np.ndarray) -> Dict[str, np.ndarray]:
    """Per grid point, over the tracks ``rows`` (a boolean mask): risk, coverage, named share, utility, tracks named."""
    return {"risk": s.wrong[rows].mean(axis=0), "coverage": s.coverage[rows].mean(axis=0),
            "named": s.named[rows].mean(axis=0), "utility": s.utility[rows].mean(axis=0),
            "tracks_named": (s.named[rows] > 0).mean(axis=0)}


def area(coverage: np.ndarray, risk: np.ndarray, upto: Optional[float] = None) -> float:
    """The area under risk over coverage from 0 to ``upto`` (default: the largest coverage reached), the curve
    starting at the silent rule's (0, 0) and joined linearly; NaN when ``upto`` lies beyond the curve."""
    order = np.argsort(coverage, kind="stable")
    c = np.concatenate([[0.0], np.asarray(coverage, dtype=float)[order]])
    r = np.concatenate([[0.0], np.asarray(risk, dtype=float)[order]])
    upto = float(c[-1]) if upto is None else upto
    if upto > c[-1] + 1e-12:
        return float("nan")
    keep = c <= upto
    c_end = np.append(c[keep], upto)
    r_end = np.append(r[keep], np.interp(upto, c, r))
    return float(np.sum(np.diff(c_end) * (r_end[1:] + r_end[:-1]) / 2))


def median_delay(s: Summary, rows: np.ndarray, k: int) -> float:
    """Median seconds to the first name at grid point ``k`` over the tracks of ``rows`` that were named."""
    d = s.delay[rows, k]
    d = d[np.isfinite(d)]
    return float(np.median(d)) if d.size else float("nan")


def scene_split(scenes: np.ndarray, share: float, rng: np.random.Generator) -> np.ndarray:
    """Which tracks fall in a random ``share`` of the scenes (each track's scene in ``scenes``): the calibration side
    of a split by scene, at least one scene on each side."""
    names = np.unique(scenes)
    m = min(len(names) - 1, max(1, int(round(share * len(names)))))
    return np.isin(scenes, rng.permutation(names)[:m])


def scene_means(values: np.ndarray, scenes: np.ndarray) -> np.ndarray:
    """Per scene (rows, in the order of ``np.unique(scenes)``), the mean of the per-track ``values`` (tracks x grid):
    a scene's share of wrongly named tracks when ``values`` is ``Summary.wrong``."""
    names, group = np.unique(scenes, return_inverse=True)
    sums = np.zeros((names.size,) + values.shape[1:])
    np.add.at(sums, group, values)
    return sums / np.bincount(group, minlength=names.size).reshape((-1,) + (1,) * (values.ndim - 1))


def calibrate(s: Summary, rows: np.ndarray, scenes: np.ndarray, alpha: float, delta: float,
              by_scene: bool = True, bound: str = BOUND) -> Calibration:
    """Learn-then-Test over the tracks of ``rows`` (each track's scene in ``scenes``) with the p-values of ``bound``:
    the units are the scenes, each with its share of wrongly named tracks as its loss (:mod:`calibrate`), or with
    ``by_scene`` False the tracks, for the comparison of the two units."""
    losses = scene_means(s.wrong[rows], scenes[rows]) if by_scene else s.wrong[rows]
    return learn_then_test(losses, alpha, delta, bound)


def validity(s: Summary, scenes: np.ndarray, alpha: float, delta: float, splits: int, share: float,
             rng: np.random.Generator, by_scene: bool = True, bound: str = BOUND) -> Dict[str, float]:
    """Calibrate on a random ``share`` of the scenes and test on the rest, ``splits`` times (:func:`calibrate`, its
    units the scenes or, with ``by_scene`` False, the tracks): the share of splits whose test risk at the calibrated
    point is at most ``alpha``, the mean test risk and coverage, the splits left silent.  The test risk is given both
    ways, over the tracks and as the mean of the scenes' shares (``*_scene_mean``, the quantity the bound over scenes
    controls)."""
    risks, scene_risks, coverages, silent = [], [], [], 0
    for _ in range(splits):
        calibration = scene_split(scenes, share, rng)
        c = calibrate(s, calibration, scenes, alpha, delta, by_scene, bound)
        if c.index < 0:
            silent += 1
            risks.append(0.0)
            scene_risks.append(0.0)
            coverages.append(0.0)
            continue
        risks.append(float(s.wrong[~calibration, c.index].mean()))
        scene_risks.append(float(scene_means(s.wrong[~calibration, c.index], scenes[~calibration]).mean()))
        coverages.append(float(s.coverage[~calibration, c.index].mean()))
    risks_a, scene_risks_a = np.array(risks), np.array(scene_risks)
    return {"valid_share": float(np.mean(risks_a <= alpha)), "mean_test_risk": float(risks_a.mean()),
            "valid_share_scene_mean": float(np.mean(scene_risks_a <= alpha)),
            "mean_test_risk_scene_mean": float(scene_risks_a.mean()),
            "mean_coverage": float(np.mean(coverages)), "silent_splits": silent, "splits": splits}


def paired_bootstrap(a: np.ndarray, b: np.ndarray, draws: int, rng: np.random.Generator,
                     groups: Optional[np.ndarray] = None, level: float = 0.95) -> Tuple[float, float, float]:
    """The mean of ``a - b`` over the same tracks and its percentile bootstrap interval at ``level``. With ``groups``
    (each track's scene) whole groups are drawn, since the tracks of one scene share a room and a camera path and are
    not independent; without, each track is a group of its own."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    _, g = np.unique(np.arange(d.size) if groups is None else np.asarray(groups), return_inverse=True)
    sums, sizes = np.bincount(g, weights=d), np.bincount(g).astype(float)
    picks = [rng.integers(0, sums.size, (min(100, draws - k), sums.size)) for k in range(0, draws, 100)]
    means = np.concatenate([sums[p].sum(axis=1) / sizes[p].sum(axis=1) for p in picks])
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(d.mean()), float(lo), float(hi)
