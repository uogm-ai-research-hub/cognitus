"""When and how specifically to name a tracked object (part M3 of
``papers/05-hierarchical-object-naming``).

At every frame in which the track is sighted, until it has named the track, the rule says the most specific category
whose share of the track's evidence reaches a threshold, or nothing; from the first name on it keeps that name for the
rest of the track.  The share is smoothed:

    share(v) = e(v) / (E + k)

with ``e(v)`` the category's pooled evidence (:mod:`cognitus_spatial.track_naming`, :mod:`evidence`: every sighting
counts one), ``E`` the track's total evidence and ``k`` a fixed prior of evidence for "something else", set to the
evidence the product asks before it confirms a track (``TrackingConfig.min_evidence``, 1.5: a second sighting).  The
evidence fades with the product's half-life (``TrackingConfig.label_half_life_s``, 4 s; ``half_life_s`` for the
sensitivity of E7).  One threshold ``lambda`` is calibrated (:mod:`calibrate`); everything else is fixed.  The reasons:

* **Back-off.**  A coarser category holds the evidence of all its finer ones, so its share is never smaller: when the
  detector splits an object between two kinds of chair, neither kind may reach ``lambda`` while "chair" does.
* **Silence below a minimum total.**  With all the evidence on one category, its share is ``E / (E + k)``, which
  reaches ``lambda`` only once ``E >= k * lambda / (1 - lambda)``.  The minimum total the method asks for is therefore
  part of the same threshold, not a second parameter: a stricter ``lambda`` asks both a larger majority and more
  evidence.  It is the posterior mean of the category under a Dirichlet prior that puts ``k`` on "none of these".
* **Commitment.**  A name once said is kept (:func:`keep_first`): later evidence neither silences it nor changes it.
  A rule that keeps deciding loses its wrong names and its coverage almost wholly after its first name, by falling
  silent again and by switching to a wrong name; the committed rule keeps what its first name gained and so covers
  more for the same bound.  It is the decision at a halting time of early classification (arXiv 2402.00857) on the
  pooled evidence.
* **One parameter, one order.**  Learn-then-Test's fixed-sequence test needs the parameters ordered from conservative
  to liberal; a threshold per tree depth would need a joint order with no natural choice, and a second, separate
  minimum total likewise.  Before commitment, a stricter threshold says a category no more informative, or nothing,
  at every frame; committing keeps the first of those names, so a stricter threshold names later, and the risk falls
  nearly monotonically along the one grid, which is where fixed-sequence testing has its power.
* **Thresholds above one half.**  Two categories neither of which holds the other cannot both hold more than half of
  the evidence unless they share labels (two parents of one sense), so the passing categories are few and nested;
  among them the most informative is said (information content; ties to the larger share, then to the category
  nearer the labels, then by name: :attr:`cognitus_spatial.track_naming.Tree.rank`).  The grid runs from 0.99 down
  to 0.51 in steps of 0.01.

Categories carrying less than one bit are never said (:data:`cognitus_spatial.track_naming.MIN_INFORMATION`).

The decision is the same function for every method of the paper (:func:`most_specific`): they differ in the values
they compare and the categories they offer.  A method maps a track to the name said at each of its decision frames
for each point of its grid (:class:`Method`); :class:`Pooled` is the paper's rule and, with its switches, its
ablations: without the tree, without commitment, and with the quality weights (:mod:`baselines`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Tuple

import numpy as np

from cognitus_spatial.tracking import TrackingConfig

from evidence import UNWEIGHTED, Evidence, Track
from cognitus_spatial.track_naming import SILENT, Tree, most_specific

PRIOR = TrackingConfig().min_evidence
HALF_LIFE = TrackingConfig().label_half_life_s
SHARES = tuple(round(0.99 - 0.01 * k, 2) for k in range(49))       # 0.99 .. 0.51, conservative to liberal


def keep_first(said: np.ndarray) -> np.ndarray:
    """Each column with its first name kept from the frame it was said on (silence before it stays)."""
    out = said.copy()
    for k in range(said.shape[1]):
        spoken = np.flatnonzero(said[:, k] != SILENT)
        if spoken.size:
            out[spoken[0]:, k] = said[spoken[0], k]
    return out


class Method(Protocol):
    """A naming rule: ``said`` gives, per decision frame (rows) and grid point (columns), the node said or
    :data:`SILENT`; the grid runs from conservative to liberal."""

    name: str
    grid: Tuple[float, ...]

    def said(self, track: Track) -> np.ndarray:
        ...


def spoken(method: Method, track: Track) -> np.ndarray:
    """What ``method`` says on ``track`` (:meth:`Method.said`), silent in the decision frames before the robot may
    name the track (``Track.quiet``); the evidence of those frames still counts."""
    said = method.said(track)
    said[:track.quiet] = SILENT
    return said


@dataclass(frozen=True)
class Pooled:
    """The paper's rule: the track's fading evidence pooled up the tree, the most specific category whose smoothed
    share reaches the threshold, kept from the frame it is first said on.  ``up``, ``commit`` and ``weighting`` give
    the ablations, ``half_life_s`` how fast the evidence fades and ``prior`` the evidence for "something else"."""

    tree: Tree
    name: str = "ours"
    weighting: str = UNWEIGHTED
    up: bool = True
    commit: bool = True
    prior: float = PRIOR
    half_life_s: float = HALF_LIFE
    grid: Tuple[float, ...] = SHARES

    def said(self, track: Track) -> np.ndarray:
        evidence = Evidence(self.tree, self.weighting, self.up, self.half_life_s)
        thresholds = np.asarray(self.grid)
        rows = []
        for _, sightings in track.frames():
            evidence.add(sightings)
            nodes, weights, total = evidence.pooled()
            rows.append(most_specific(self.tree, nodes, weights / (total + self.prior), thresholds))
        said = np.array(rows, dtype=int).reshape(-1, len(self.grid))
        if not self.commit:
            return said
        said[:track.quiet] = SILENT                 # the first name kept is one the robot may say (:func:`spoken`)
        return keep_first(said)
