"""The name the robot gives a tracked object: as specific in the WordNet hierarchy as the track's evidence supports,
at a risk certified by calibration: the naming engine ``naming-v2`` (:mod:`tracking`), the method of
``papers/05-hierarchical-object-naming``.

The detector gives each detection one of its labels, and it names one object differently from frame to frame. The
robot does not say a detection's label. It follows the object (:mod:`tracking`), pools the labels its detections were
given into the categories of the WordNet hierarchy above them, and says the most specific category the pooled evidence
supports: chair when the evidence settles the kind, furniture when it only settles that much, nothing before that.

**The category tree.**  Every object label of the prompt-free detector has a WordNet sense and the chain of categories
above it in the product's vocabulary (:mod:`vocabulary`, ``data/object_vocabulary.tsv``): the sense and all its
hypernyms, nearest first, below the physical-entity level.  A chain is the whole hypernym closure: WordNet gives some
senses two parents (a cup is a container and crockery), so the categories form a directed acyclic graph, and "the
tree" means that graph.  Synonymous labels share a sense ("couch" is LVIS's sofa) and so one place in it.

**Evidence up the tree.**  A category's evidence is the sum of the evidence of every label whose chain holds it: the
fine evidence pooled, never a new query of the detector with the coarse word, which an open-vocabulary detector scores
lower than specific words.  A label without a sense (a name the vocabulary routes out as not an object, or does not
know) belongs to no category; its evidence still counts in the total, so it lowers every category's share.

**Information content.**  What a name says is measured under a uniform prior over the detector's senses:
``IC(v) = log2 N - log2 |S(v)|``, with ``N`` the number of distinct label senses and ``S(v)`` those at or below ``v``
(the information gain of Deng et al., CVPR 2012); divided by ``log2 N`` it is the hierarchical coverage of
Hierarchical Selective Classification (arXiv 2405.11533).  It needs no dataset: a name is worth the same in every home.
A name that does not at least halve what the object could be (under :data:`MIN_INFORMATION`, one bit) is never said;
on the shipped vocabulary these are "object", "whole" and "artifact".

**The rule** (``tracking.TrackName``).  Every sighting of the track counts one, faded with the tracker's half-life
(``TrackingConfig.label_half_life_s``, 4 s).  A category's share is smoothed,

    share(v) = e(v) / (E + k),

with ``e(v)`` its pooled evidence, ``E`` the track's total evidence and ``k`` the evidence the tracker asks before it
confirms a track (``TrackingConfig.min_evidence``, 1.5), a prior for "something else".  From the frame the tracker
confirms the track on, until the track is named, the rule says the most informative category whose share reaches the
threshold ``TrackingConfig.name_share`` (:func:`most_specific`: ties to the larger share, then to the category nearer
the labels, then by name, :attr:`Tree.rank`), or nothing; the first name said is kept for the rest of the track.  The
threshold, 0.78, is the one Learn-then-Test certified with the robot's own tracker on ScanNet, so that the expected
share of a home's named tracks that are named wrongly stays at most 0.10 with confidence 0.9.

**The word said** for a category (:func:`said_word`) is the detector's own word for it, a label that WordNet lists as
a word for that sense ("couch" for ``sofa.n.01``), and otherwise WordNet's first lemma for it (:func:`lemma`):
``instrumentality.n.03`` is said "instrumentality".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, FrozenSet, Mapping, Optional, Sequence, Tuple

import numpy as np

from .vocabulary import ObjectVocabulary, vocabulary

MIN_INFORMATION = 1.0      # bits: a name must at least halve what the object could be among the detector's senses
SILENT = -1                # no name


@dataclass(frozen=True)
class Tree:
    """The categories (nodes, by id) of the detector's label senses, with what each covers and says."""

    nodes: Tuple[str, ...]                    # every category on a label sense's chain
    chains: Dict[str, np.ndarray]             # label sense -> ids of the sense and every category above it
    senses: Dict[str, str]                    # detector label (lower case) -> its sense
    trusted: Dict[str, bool]                  # detector label -> its sense comes from LVIS or the reviewed list
    under: Tuple[FrozenSet[str], ...]         # node id -> label senses at or below it
    information: np.ndarray                   # node id -> information content, bits
    reviewed: np.ndarray                      # node id -> on the chain of a trusted label's sense
    rank: np.ndarray                          # node id -> place, most informative first (see :meth:`from_labels`)
    index: Dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_labels(cls, labels: Mapping[str, Tuple[str, Sequence[str], bool]]) -> "Tree":
        """From ``label -> (sense, chain, trusted)``, the chain being the sense and every category above it.

        ``rank`` orders the nodes by information content, then by their steps above the nearest label sense (a
        category with only one sense below it, like the "crockery" above "cup", says as much as that sense, which is
        the more specific word), then by name."""
        chains: Dict[str, Tuple[str, ...]] = {}
        senses: Dict[str, str] = {}
        trusted: Dict[str, bool] = {}
        for label, (sense, chain, sure) in labels.items():
            chain = tuple(chain)
            if not chain or chain[0] != sense:
                raise ValueError(f"the chain of {label!r} must start with its sense {sense!r}")
            if chains.setdefault(sense, chain) != chain:
                raise ValueError(f"two chains for the sense {sense!r}")
            senses[label.strip().lower()] = sense
            trusted[label.strip().lower()] = sure
        nodes = tuple(sorted({n for chain in chains.values() for n in chain}))
        index = {n: i for i, n in enumerate(nodes)}
        under: Dict[str, set] = {n: set() for n in nodes}
        steps: Dict[str, int] = {}
        for sense, chain in chains.items():
            for k, n in enumerate(chain):
                under[n].add(sense)
                steps[n] = min(steps.get(n, k), k)
        reviewed = np.zeros(len(nodes), dtype=bool)
        for label, sense in senses.items():
            if trusted[label]:
                reviewed[[index[n] for n in chains[sense]]] = True
        total = math.log2(len(chains)) if chains else 0.0
        information = np.array([total - math.log2(len(under[n])) for n in nodes])
        order = sorted(range(len(nodes)), key=lambda i: (-information[i], steps[nodes[i]], nodes[i]))
        rank = np.empty(len(nodes), dtype=int)
        rank[order] = np.arange(len(nodes))
        return cls(nodes, {s: np.array([index[n] for n in c]) for s, c in chains.items()}, senses, trusted,
                   tuple(frozenset(under[n]) for n in nodes), information, reviewed, rank, index)

    @classmethod
    def from_vocabulary(cls, vocab: Optional[ObjectVocabulary] = None) -> "Tree":
        """The tree of the product's detector vocabulary."""
        v = vocab or vocabulary()
        return cls.from_labels({label: (e.sense, e.path, e.trusted) for label, e in v.entries.items()})

    # ------------------------------------------------------------ labels and nodes
    def sense(self, label: str) -> Optional[str]:
        return self.senses.get(label.strip().lower())

    def node(self, label: str) -> int:
        """The node of ``label``'s sense, -1 for a label without one."""
        sense = self.sense(label)
        return -1 if sense is None else self.index[sense]

    def chain(self, label: str) -> np.ndarray:
        """Node ids of ``label``'s sense and every category above it (empty for a label without a sense)."""
        sense = self.sense(label)
        return self.chains[sense] if sense is not None else np.zeros(0, dtype=int)

    def speakable(self, nodes: np.ndarray) -> np.ndarray:
        """Which of ``nodes`` carry at least :data:`MIN_INFORMATION`."""
        return self.information[nodes] >= MIN_INFORMATION

    def coverage(self, nodes: np.ndarray) -> np.ndarray:
        """Hierarchical coverage of each node (information over that of a single sense), 0 for silence (-1)."""
        top = math.log2(len(self.chains))
        nodes = np.asarray(nodes)
        return np.where(nodes >= 0, self.information[np.maximum(nodes, 0)] / top, 0.0)

    def checkable(self, truth: str) -> bool:
        """Whether a name can be judged against ``truth``: its sense is a label sense, whose whole chain is known."""
        return truth in self.chains

    # ------------------------------------------------------------ evidence
    def pool(self, evidence: Mapping[str, float], up: bool = True) -> Tuple[np.ndarray, np.ndarray, float]:
        """``(node ids, their evidence, total)`` for evidence per label: each label's evidence goes to its sense and,
        with ``up``, to every category above it; the total counts every label, those without a sense too."""
        pooled: Dict[int, float] = {}
        total = 0.0
        for label, weight in evidence.items():
            total += weight
            ids = self.chain(label)
            for n in (ids if up else ids[:1]):
                pooled[int(n)] = pooled.get(int(n), 0.0) + weight
        nodes = np.fromiter(pooled, dtype=int, count=len(pooled))
        return nodes, np.fromiter(pooled.values(), dtype=float, count=len(pooled)), total


@lru_cache(maxsize=1)
def category_tree() -> Tree:
    """The tree of the product's vocabulary, built once."""
    return Tree.from_vocabulary()


def lemma(node: str) -> str:
    """A WordNet sense or category as its head word, WordNet's first lemma: ``swivel_chair.n.01`` is "swivel chair"."""
    return node.rsplit(".", 2)[0].replace("_", " ")


def said_word(sense: str, tree: Tree, vocab: ObjectVocabulary) -> str:
    """The word the robot says for ``sense``: the head word, or else the first trusted label WordNet lists as a word
    for the sense, when one such label exists; the head word otherwise (every category reached by pooling)."""
    head = lemma(sense)
    own = sorted(label for label, s in tree.senses.items()
                 if s == sense and tree.trusted[label] and sense in vocab.senses(label))
    return own[0] if own and head not in own else head


def word_of(handle: Optional[str]) -> Optional[str]:
    """The word said in a track's name, its handle ``<word>#<n>`` (``tracking``): "chair#2" says "chair"; None for
    a track without a name."""
    return handle.split("#")[0] if handle else None


def most_specific(tree: Tree, nodes: np.ndarray, values: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """For each threshold, the most informative speakable node whose value reaches it (:data:`SILENT` if none)."""
    out = np.full(len(thresholds), SILENT, dtype=int)
    nodes, values = np.asarray(nodes, dtype=int), np.asarray(values, dtype=float)
    keep = tree.speakable(nodes)
    nodes, values = nodes[keep], values[keep]
    if nodes.size == 0:
        return out
    order = np.lexsort((tree.rank[nodes], -values, -tree.information[nodes]))
    nodes, values = nodes[order], values[order]
    passing = values[None, :] >= np.asarray(thresholds, dtype=float)[:, None]
    first = passing.argmax(axis=1)
    hit = passing[np.arange(len(thresholds)), first]
    out[hit] = nodes[first[hit]]
    return out

