"""The methods the paper's rule is compared with (experiment E4 of
``papers/05-hierarchical-object-naming``).

Every method names a track at each frame it is sighted in, through the same decision (:func:`decision.most_specific`:
the most informative speakable category whose value reaches the threshold), is calibrated by the same Learn-then-Test
(:mod:`calibrate`) and judged by the same loss (:mod:`loss`); they differ only in what they compare.  A frame's
probability of a category follows Hierarchical Selective Classification (arXiv 2405.11533, Section 3: an internal
node's probability is the sum of its leaves'): the sum of the detector's scores for the frame's classes under it,
each class at its best score over the frame's detections of the object, capped at 1 because the detector's
per-class sigmoid scores do not sum to one.  With the detector's best classes per box in the detections file this is
the climbing of HSC; with one class per box it reduces to that class's confidence.

* :class:`FrameArgmax`: the frame's most confident label, said when its confidence reaches the threshold;
* :class:`FrameClimb`: per-frame hierarchical selective classification (HSC's climbing): from the frame's most probable
  sense up its chain to the first category whose probability reaches the threshold;
* :class:`TrackVote`: track majority vote with back-off: the sense that won the most frames so far (each frame votes
  for its most confident label), backed off up its chain until the category's probability, averaged over the frames
  so far, reaches the threshold (the hierarchical back-off of RCPS, arXiv 2101.02703, on the track's averaged
  probabilities: track-level confidence voting);
* :class:`MultiView`: multi-view label accumulation then argmax, after Open-YOLO 3D (arXiv 2406.02548, Section 4.5:
  the label of an instance is the most frequent label over its projected points in its views): every sighting adds
  the pixels of the object it covers to its label, the leading label is said once the track has been seen in as many
  frames as the threshold (the number of views is the parameter that method controls);
* the paper's rule without the tree, without commitment to its first name, with the quality weights, and without
  both the tree and commitment, the track's evidence alone (:class:`decision.Pooled` with its switches).

Grids run from conservative to liberal: confidences and probabilities from 0.99 down to 0.01, views from 64 down to 1.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from decision import HALF_LIFE, PRIOR, SILENT, Method, Pooled, most_specific
from evidence import FULL, Sighting, Track
from cognitus_spatial.track_naming import Tree

PROBABILITIES = tuple(round(0.99 - 0.01 * k, 2) for k in range(99))     # 0.99 .. 0.01
VIEWS = tuple(range(64, 0, -1))                                         # every number of views, 64 .. 1


def frame_scores(sightings: Sequence[Sighting]) -> Dict[str, float]:
    """Each class the detector scored for the object in one frame, at its best score."""
    best: Dict[str, float] = {}
    for s in sightings:
        for label, score in s.ranked():
            key = label.strip().lower()
            best[key] = max(best.get(key, 0.0), float(score))
    return best


def probabilities(tree: Tree, scores: Dict[str, float]) -> Dict[int, float]:
    """Each category's probability in one frame: the capped sum of its classes' scores."""
    nodes, mass, _ = tree.pool(scores)
    return dict(zip(nodes.tolist(), np.minimum(mass, 1.0).tolist()))


def leading(tree: Tree, counts: Dict[int, float]) -> int:
    """The node with the largest count, ties to the more informative, then by name."""
    return max(counts, key=lambda n: (counts[n], -tree.rank[n]))


def climb(tree: Tree, leaf: int, values: Dict[int, float], thresholds: np.ndarray) -> np.ndarray:
    """From ``leaf`` up its chain: the most specific category whose value reaches each threshold."""
    chain = tree.chains[tree.nodes[leaf]]
    return most_specific(tree, chain, np.array([values.get(int(n), 0.0) for n in chain]), thresholds)


def _rows(rows: List[np.ndarray], width: int) -> np.ndarray:
    return np.array(rows, dtype=int).reshape(-1, width)


@dataclass(frozen=True)
class FrameArgmax:
    tree: Tree
    name: str = "frame_argmax"
    grid: Tuple[float, ...] = PROBABILITIES

    def said(self, track: Track) -> np.ndarray:
        thresholds = np.asarray(self.grid)
        rows = []
        for _, sightings in track.frames():
            top = max(sightings, key=lambda s: s.confidence)
            node = self.tree.node(top.label)
            nodes = np.array([node] if node >= 0 else [], dtype=int)
            rows.append(most_specific(self.tree, nodes, np.full(nodes.size, top.confidence), thresholds))
        return _rows(rows, len(self.grid))


@dataclass(frozen=True)
class FrameClimb:
    tree: Tree
    name: str = "frame_climb"
    grid: Tuple[float, ...] = PROBABILITIES

    def said(self, track: Track) -> np.ndarray:
        thresholds = np.asarray(self.grid)
        rows = []
        for _, sightings in track.frames():
            scores = frame_scores(sightings)
            leaves, mass, _ = self.tree.pool(scores, up=False)
            if leaves.size == 0:
                rows.append(np.full(len(self.grid), SILENT))
                continue
            leaf = leading(self.tree, dict(zip(leaves.tolist(), mass.tolist())))
            rows.append(climb(self.tree, leaf, probabilities(self.tree, scores), thresholds))
        return _rows(rows, len(self.grid))


@dataclass(frozen=True)
class TrackVote:
    tree: Tree
    name: str = "track_vote"
    grid: Tuple[float, ...] = PROBABILITIES

    def said(self, track: Track) -> np.ndarray:
        thresholds = np.asarray(self.grid)
        votes: Dict[int, float] = {}
        summed: Dict[int, float] = {}
        rows = []
        for n, (_, sightings) in enumerate(track.frames(), start=1):
            node = self.tree.node(max(sightings, key=lambda s: s.confidence).label)
            if node >= 0:
                votes[node] = votes.get(node, 0.0) + 1.0
            for v, p in probabilities(self.tree, frame_scores(sightings)).items():
                summed[v] = summed.get(v, 0.0) + p
            if not votes:
                rows.append(np.full(len(self.grid), SILENT))
                continue
            leader = max(votes, key=lambda v: (votes[v], summed.get(v, 0.0), -self.tree.rank[v]))
            rows.append(climb(self.tree, leader, {v: p / n for v, p in summed.items()}, thresholds))
        return _rows(rows, len(self.grid))


@dataclass(frozen=True)
class MultiView:
    tree: Tree
    name: str = "multiview_argmax"
    grid: Tuple[float, ...] = VIEWS

    def said(self, track: Track) -> np.ndarray:
        thresholds = np.asarray(self.grid, dtype=float)
        pixels: Dict[int, float] = {}
        rows = []
        for views, (_, sightings) in enumerate(track.frames(), start=1):
            for s in sightings:
                node = self.tree.node(s.label)
                if node >= 0:
                    pixels[node] = pixels.get(node, 0.0) + s.pixels
            nodes = np.array([leading(self.tree, pixels)] if pixels else [], dtype=int)
            rows.append(most_specific(self.tree, nodes, np.full(nodes.size, float(views)), thresholds))
        return _rows(rows, len(self.grid))


def methods(tree: Tree, half_life_s: float = HALF_LIFE, prior: float = PRIOR) -> List[Method]:
    """Every method of E1 and E4: the paper's rule, its ablations, then the compared methods; ``half_life_s`` and
    ``prior`` are the fading and the prior of the rules that pool evidence over the track (the others keep no fading
    evidence)."""
    pooled = functools.partial(Pooled, tree, half_life_s=half_life_s, prior=prior)
    return [pooled(), pooled("ours_no_tree", up=False), pooled("ours_no_commitment", commit=False),
            pooled("ours_weighted", weighting=FULL), pooled("ours_no_tree_no_commitment", up=False, commit=False),
            FrameArgmax(tree), FrameClimb(tree), TrackVote(tree), MultiView(tree)]
