"""What each sighting of a tracked object says about its kind, weighted by how well it was measured (part
M1 of ``papers/05-hierarchical-object-naming``).

The product already weighs every detection a track takes (``cognitus_spatial.tracking``): the weight is the detector's
confidence times the trust in its depth (``TrackingConfig.depth_trust``: 1.0 measured, 0.7 noisy, 0.5 none) times
the trust in a box cut by the image border (``border_trust``, 0.5), and the label evidence fades with a half-life
(``label_half_life_s``, 4 s) in a :class:`~cognitus_spatial.tracking.LabelBelief`.  This module uses those as they
are (:func:`~cognitus_spatial.tracking.evidence_weight`, ``LabelBelief.add``) and adds the one thing the method needs
beyond them: a box that overlaps another object's box is a partial view too (the product's own test,
:func:`~cognitus_spatial.tracking.partial_views`, which so far only keeps such a box from updating the object's
size), so it gets the partial-view trust of a box cut by the border.  One partial view is counted once: a box both
cut by the border and overlapped keeps the border's trust alone, since the product's test does not tell the two
causes apart.

Two weightings: :data:`UNWEIGHTED`, every sighting counting one, which is the paper's rule (on the development
scans the weights, alone or together, never raised the coverage reached at the bound and lowered how often the bound
held), and :data:`FULL`, the weight above, for the ablation of E4.

A :class:`Track` holds the sightings of one object (an oracle track in E1: one ground-truth instance) with its truth.
The pooled evidence of a track at any time is its belief's fading evidence pooled up the category tree
(:meth:`cognitus_spatial.track_naming.Tree.pool`); ``up=False`` keeps the label senses alone (the ablation without
the tree).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np

from cognitus_spatial.depth_features import DepthFeatures, QualityFlag
from cognitus_spatial.pipeline import SceneFrame, SceneObject
from cognitus_spatial.tracking import LabelBelief, TrackingConfig, evidence_weight, partial_views, touches_border

from cognitus_spatial.track_naming import Tree

UNWEIGHTED, FULL = "unweighted", "full"
WEIGHTINGS = (UNWEIGHTED, FULL)


@dataclass(frozen=True)
class Sighting:
    """One detection given to a track at one frame."""

    frame: int
    stamp: float                               # seconds
    label: str
    confidence: float
    measured: float                            # the product's evidence weight (:func:`evidence_weight`)
    weight: float                              # ``measured`` with an overlapped box as a partial view (:data:`FULL`)
    pixels: int = 0                            # pixels of the object's mask the detection covers
    scores: Tuple[Tuple[str, float], ...] = ()  # the detector's best classes for the box with their scores

    def value(self, weighting: str) -> float:
        """The sighting's evidence under ``weighting`` (:data:`WEIGHTINGS`)."""
        if weighting == UNWEIGHTED:
            return 1.0
        if weighting == FULL:
            return self.weight
        raise ValueError(f"unknown weighting {weighting!r}")

    def ranked(self) -> Tuple[Tuple[str, float], ...]:
        """The classes the detector scored for the box: its best ones when given, else its label alone."""
        return self.scores or ((self.label, self.confidence),)


@dataclass(frozen=True)
class Track:
    """The sightings of one object, in time order, and its truth (a sense, '' when the annotation has none);
    ``quiet``: how many of its first decision frames the robot may not name it in (its tracker had not confirmed the
    track yet: E2; none for an oracle track)."""

    key: str
    scene: str
    truth: str
    seen: float                                # stamp of the first frame the object was in view (E2: sighted)
    sightings: Tuple[Sighting, ...]
    quiet: int = 0

    def frames(self) -> Iterator[Tuple[float, List[Sighting]]]:
        """``(stamp, sightings)`` per frame with at least one sighting: the times at which the robot may speak."""
        group: List[Sighting] = []
        for s in self.sightings:
            if group and s.frame != group[0].frame:
                yield group[0].stamp, group
                group = []
            group.append(s)
        if group:
            yield group[0].stamp, group

    @property
    def decisions(self) -> int:
        return len({s.frame for s in self.sightings})


def _measured(values: Optional[Sequence[Optional[float]]], n: int) -> Tuple[float, ...]:
    return tuple(math.nan if v is None else float(v) for v in (values or (None,) * n))


def scene_object(label: str, confidence: float, bbox: Sequence[float], quality: str,
                 position: Optional[Sequence[Optional[float]]] = None,
                 size: Optional[Sequence[Optional[float]]] = None) -> SceneObject:
    """A detection as the product's tracker sees it: label, confidence, box and the depth quality flag, and where
    given its centroid in the camera's optical frame and its metric width and height (None: not measured)."""
    nan = math.nan
    features = DepthFeatures(nan, nan, nan, nan, 0.0, np.array(_measured(position, 3)), QualityFlag(quality))
    return SceneObject(label, float(confidence), tuple(float(v) for v in bbox), features,
                       size_m=_measured(size, 2))


def measure(objects: Sequence[SceneObject], width: int, height: int,
            config: TrackingConfig = TrackingConfig()) -> List[Tuple[float, float]]:
    """``(product weight, full weight)`` of each object of one frame (all of its objects, for the overlap test)."""
    partial = partial_views(SceneFrame(0.0, width, height, list(objects)), config)
    out = []
    for obj, part in zip(objects, partial):
        measured = evidence_weight(obj, width, height, config)
        cut = touches_border(obj.bbox, width, height, config)
        out.append((measured, measured * (config.border_trust if part and not cut else 1.0)))
    return out


@dataclass
class Evidence:
    """A track's label evidence as it grows: the product's fading belief, pooled over the tree on demand."""

    tree: Tree
    weighting: str = UNWEIGHTED
    up: bool = True
    half_life_s: float = TrackingConfig().label_half_life_s
    belief: LabelBelief = field(default_factory=LabelBelief)

    def add(self, sightings: Sequence[Sighting]) -> None:
        for s in sightings:
            self.belief.add(s.label, s.value(self.weighting), s.stamp, self.half_life_s)

    def pooled(self) -> Tuple[np.ndarray, np.ndarray, float]:
        """``(node ids, their evidence, total evidence)`` now."""
        return self.tree.pool(self.belief.evidence, self.up)
