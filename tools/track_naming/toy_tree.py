"""A hand-made category tree and track builders for the tests of this folder.

Thirteen label senses, so a category over six of them (furniture) carries log2(13/6) = 1.12 bits and is said, while
"object", over all of them, is not.  "couch" and "sofa" share a sense; "cup" has two parents (container and
crockery); "mug" and "abalone" are unreviewed.
"""

from __future__ import annotations

from typing import Sequence, Tuple

from evidence import Sighting, Track
from cognitus_spatial.track_naming import Tree

FURNITURE = ("furniture.n.01", "object.n.01")
SEAT = ("seat.n.03",) + FURNITURE
CHAIR = ("chair.n.01",) + SEAT
TABLE = ("table.n.02",) + FURNITURE
ANIMAL = ("animal.n.01", "object.n.01")
FOOD = ("food.n.02", "object.n.01")

LABELS = {
    "armchair": ("armchair.n.01", ("armchair.n.01",) + CHAIR, True),
    "swivel chair": ("swivel_chair.n.01", ("swivel_chair.n.01",) + CHAIR, True),
    "chair": ("chair.n.01", CHAIR, True),
    "couch": ("sofa.n.01", ("sofa.n.01",) + SEAT, True),
    "sofa": ("sofa.n.01", ("sofa.n.01",) + SEAT, True),
    "table": ("table.n.02", TABLE, True),
    "kitchen table": ("kitchen_table.n.01", ("kitchen_table.n.01",) + TABLE, True),
    "cup": ("cup.n.01", ("cup.n.01", "container.n.01", "crockery.n.01", "object.n.01"), True),
    "mug": ("mug.n.04", ("mug.n.04", "drinking_vessel.n.01", "container.n.01", "object.n.01"), False),
    "cat": ("cat.n.01", ("cat.n.01",) + ANIMAL, True),
    "dog": ("dog.n.01", ("dog.n.01",) + ANIMAL, True),
    "abalone": ("abalone.n.01", ("abalone.n.01",) + ANIMAL, False),
    "apple": ("apple.n.01", ("apple.n.01",) + FOOD, True),
    "bread": ("bread.n.01", ("bread.n.01",) + FOOD, True),
}

TOY = Tree.from_labels(LABELS)


def node(sense: str) -> int:
    return TOY.index[sense]


def sighting(frame: int, label: str, confidence: float = 0.9, weight: float = -1.0, pixels: int = 100,
             scores: Sequence[Tuple[str, float]] = ()) -> Sighting:
    """One sighting at ``frame`` (one frame per second); ``weight`` defaults to the confidence."""
    w = confidence if weight < 0 else weight
    return Sighting(frame, float(frame), label, confidence, w, w, pixels, tuple(scores))


def track(sightings: Sequence[Sighting], truth: str = "chair.n.01", scene: str = "s1", key: str = "t1") -> Track:
    return Track(key, scene, truth, float(sightings[0].stamp) if sightings else 0.0, tuple(sightings))
