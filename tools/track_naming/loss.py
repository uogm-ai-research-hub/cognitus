"""Whether a name said for an object is right, by WordNet (part M5 of
``papers/05-hierarchical-object-naming``).

A name is a category of the tree (:mod:`cognitus_spatial.track_naming`); the truth is the sense of the object's
annotation, checkable when it is a label sense whose whole chain the vocabulary holds
(:meth:`cognitus_spatial.track_naming.Tree.checkable`).  Three outcomes:

* **right**: the name is the truth's sense or a category above it ("chair" or "furniture" for an armchair).  Synonyms
  share a sense, so "couch" is right for an annotated sofa;
* **finer**: the name is more specific than the truth ("armchair" for an object annotated "chair").  The labels cannot
  tell whether it is right (the annotator said chair; it may be an armchair), so it goes to the human check (E5).
  Here a name is finer when every label sense it covers lies below the truth: exact for a name that is itself a label
  sense, and for a category that is not, the statement that whatever the name stands for among the detector's labels
  is a kind of the truth.  It counts as wrong by default, the conservative reading under which the bound holds
  whatever the human check finds; :attr:`Judge.finer_wrong` switches that off, and finer names are counted apart;
* **wrong**: anything else.

The loss of a track is 1 when it was given a wrong name at any frame at which it spoke (:func:`track_loss`), the loss
the bound controls (M4): the loss at any single speaking time is at most this, so the bound holds whenever the robot
speaks.  The loss of the first name only (:func:`first_loss`, the halting time of arXiv 2402.00857) measures what
this conservatism costs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np

from decision import SILENT
from cognitus_spatial.track_naming import Tree

RIGHT, FINER, WRONG = 0, 1, 2


@dataclass
class Judge:
    tree: Tree
    finer_wrong: bool = True
    _seen: Dict[Tuple[int, str], int] = field(default_factory=dict, repr=False)

    def relation(self, node: int, truth: str) -> int:
        """:data:`RIGHT`, :data:`FINER` or :data:`WRONG` for name ``node`` and a checkable ``truth`` sense."""
        key = (node, truth)
        if key not in self._seen:
            tree = self.tree
            if node in tree.chains[truth]:
                self._seen[key] = RIGHT
            elif all(tree.index[truth] in tree.chains[s] for s in tree.under[node]):
                self._seen[key] = FINER
            else:
                self._seen[key] = WRONG
        return self._seen[key]

    def codes(self, said: np.ndarray, truth: str) -> np.ndarray:
        """The outcome of every name in ``said`` (any shape; :data:`decision.SILENT` stays)."""
        out = np.full(said.shape, SILENT, dtype=int)
        for node in np.unique(said[said != SILENT]):
            out[said == node] = self.relation(int(node), truth)
        return out

    def wrong(self, codes: np.ndarray) -> np.ndarray:
        """Which outcomes count as wrong names."""
        return (codes == WRONG) | ((codes == FINER) & self.finer_wrong)


def track_loss(wrong: np.ndarray) -> np.ndarray:
    """Per grid point (columns of a track's frames x grid matrix): 1 if a wrong name was said at any frame."""
    return wrong.any(axis=0).astype(float)


def first_loss(wrong: np.ndarray, said: np.ndarray) -> np.ndarray:
    """Per grid point: 1 if the first name said was wrong."""
    if not said.size:
        return np.zeros(said.shape[1])
    spoken = said != SILENT
    first = spoken.argmax(axis=0)
    columns = np.arange(said.shape[1])
    return (spoken[first, columns] & wrong[first, columns]).astype(float)
