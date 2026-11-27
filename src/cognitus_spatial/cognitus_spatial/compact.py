"""The relation edges a physical engine's scene graph need not carry, and their rebuild.

srm-v3 and srm-v4 decide every ordered pair, so most of a frame's edges follow from the others: a mirror label
(right_of, below, behind, occluded_by) is the transpose of its base label, and an object whose support was not
measured has every on / attached_to pair and every coplanar pair UNKNOWN (as every object has without gravity),
which its support record and the frame's gravity source already say.  The scene-graph message leaves those edges
out and every reader rebuilds them (``cognitus_perception.conversions``) in the order the engine lists them, so the
brain, the Console and the session log see the same edges as before, and old session logs are untouched.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

from .physical_relations import LABELS, MIRROR
from .relations import RelationEdge

PHYSICAL_ENGINES = frozenset({"srm-v3", "srm-v4"})
SUPPORT_ROWS = ("on", "attached_to")
_BASE = {base: mirror for mirror, base in MIRROR.items()}
_ORDER = {label: k for k, label in enumerate(LABELS)}


def _unknown(edge: RelationEdge) -> bool:
    return edge.attributes.get("state") == "unknown"


def _unmeasured(n: int, support: Sequence[Optional[dict]], gravity: str) -> List[bool]:
    """Per object: no measured support edge (or no gravity at all)."""
    if gravity == "none":
        return [True] * n
    records = list(support or ()) + [None] * n
    return [records[i] is None or not records[i].get("measured") for i in range(n)]


def _derivable(edge: RelationEdge, unmeasured: List[bool]) -> bool:
    if edge.label in MIRROR:
        return True
    if not _unknown(edge):
        return False
    if edge.label in SUPPORT_ROWS:
        return unmeasured[edge.src_idx]
    return edge.label == "coplanar" and (unmeasured[edge.src_idx] or unmeasured[edge.dst_idx])


def compact(edges: Sequence[RelationEdge], n: int, support: Sequence[Optional[dict]], gravity: str
            ) -> List[RelationEdge]:
    """The edges a reader cannot rebuild from the others, the support records and the gravity source."""
    unmeasured = _unmeasured(n, support, gravity)
    return [e for e in edges if not _derivable(e, unmeasured)]


def expand(edges: Sequence[RelationEdge], n: int, support: Sequence[Optional[dict]], gravity: str
           ) -> List[RelationEdge]:
    """Every edge again, in the engine's order: the TRUE edges then the UNKNOWN ones, label by label, pairs in
    row-major order (symmetric labels once, subject first)."""
    unmeasured = _unmeasured(n, support, gravity)
    full = list(edges)
    for e in edges:
        if e.label in _BASE:
            full.append(RelationEdge(e.dst_idx, e.src_idx, _BASE[e.label], dict(e.attributes)))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if unmeasured[i]:
                full.extend(RelationEdge(i, j, label, {"state": "unknown"}) for label in SUPPORT_ROWS)
            if i < j and (unmeasured[i] or unmeasured[j]):
                full.append(RelationEdge(i, j, "coplanar", {"state": "unknown"}))
    full.sort(key=lambda e: (_unknown(e), _ORDER.get(e.label, len(LABELS)), e.src_idx, e.dst_idx))
    return full
