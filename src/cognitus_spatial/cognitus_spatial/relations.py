"""The thirteen typed predicates and the pair loop that evaluates them.

The relations are those of the depth-aware method (srm-v2, papers/02-depth-aware-spatial-relations): the
vocabulary of Table 3, Groups A, B and C, and the gating by reliability state of Algorithm
1.  Each predicate is a pure function on
``(features_i, features_j, bbox_i, bbox_j, config)``; the driver
:func:`compute_relations` evaluates every ordered pair in a detection list
and emits a list of :class:`RelationEdge` objects.

Notes on the depth-quality preconditions
----------------------------------------
* Eq. (6), ``near_refined``: the depth disjunct requires
  ``q_i, q_j ∈ {KNOWN, NOISY}``, **not** the stricter
  ``q_i = q_j = KNOWN``.  The justification is that the 3D centroid
  ``p_i`` depends only on the rank-robust median ``d_i^{p50}``.
* Eq. (10), ``near_three_d``: the same relaxation as Eq. (6).
* The four band-based predicates (``in_front_of``, ``behind``, ``occludes``,
  ``coplanar``) keep the strict ``q_i = q_j = KNOWN`` requirement: the
  percentile band ``[p10, p90]`` is structurally untrustable under
  bbox-bleed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import SpatialConfig
from .depth_features import DepthFeatures, QualityFlag


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class RelationEdge:
    """A typed edge ``(v_i, label, v_j)`` with optional attributes.

    ``attributes`` is a free-form dictionary used to attach metadata such
    as the IoU value, the 2D distance, the depth deltas, or the
    ``overlap_refined`` sub-type label (``"foreground"`` /
    ``"background"`` / ``None``).
    """

    src_idx: int
    dst_idx: int
    label: str
    attributes: Dict[str, Any] = field(default_factory=dict)

    def to_triple(self) -> Tuple[int, str, int]:
        return (self.src_idx, self.label, self.dst_idx)


# ---------------------------------------------------------------------------
# Geometric helpers shared by the image-plane and depth-aware predicates
# ---------------------------------------------------------------------------

def _bbox_centroid_2d(bbox: Sequence[float]) -> Tuple[float, float]:
    """``(x_c, y_c)`` of an AABB."""
    x_min, y_min, x_max, y_max = bbox
    return (0.5 * (float(x_min) + float(x_max)), 0.5 * (float(y_min) + float(y_max)))


def _iou_2d(b_i: Sequence[float], b_j: Sequence[float]) -> float:
    """Image-plane IoU of two AABBs."""
    x_left = max(float(b_i[0]), float(b_j[0]))
    y_top = max(float(b_i[1]), float(b_j[1]))
    x_right = min(float(b_i[2]), float(b_j[2]))
    y_bottom = min(float(b_i[3]), float(b_j[3]))
    if x_right <= x_left or y_bottom <= y_top:
        return 0.0
    inter = (x_right - x_left) * (y_bottom - y_top)
    area_i = (float(b_i[2]) - float(b_i[0])) * (float(b_i[3]) - float(b_i[1]))
    area_j = (float(b_j[2]) - float(b_j[0])) * (float(b_j[3]) - float(b_j[1]))
    union = area_i + area_j - inter
    if union <= 0:
        return 0.0
    return inter / union


def _horizontal_overlap(b_i: Sequence[float], b_j: Sequence[float]) -> float:
    """Shared horizontal span of two boxes, in pixels."""
    alpha = min(float(b_i[2]), float(b_j[2]))
    beta = max(float(b_i[0]), float(b_j[0]))
    return max(0.0, alpha - beta)


def _euclidean_2d(b_i: Sequence[float], b_j: Sequence[float]) -> float:
    """``d_ij^2D``: the distance between the two box centroids, in pixels."""
    xi, yi = _bbox_centroid_2d(b_i)
    xj, yj = _bbox_centroid_2d(b_j)
    return math.hypot(xi - xj, yi - yj)


def _euclidean_3d(p_i: np.ndarray, p_j: np.ndarray) -> float:
    """``d_ij^3D``: the distance between the two back-projected centroids, in metres."""
    diff = np.asarray(p_i, dtype=np.float64) - np.asarray(p_j, dtype=np.float64)
    return float(np.linalg.norm(diff))


def _both_have_3d_centroid(f_i: DepthFeatures, f_j: DepthFeatures) -> bool:
    """True iff both detections have a finite back-projected centroid."""
    return bool(np.all(np.isfinite(f_i.p_3d))) and bool(np.all(np.isfinite(f_j.p_3d)))


# ---------------------------------------------------------------------------
# Group A: image-plane direction (Eq. (5) and its converses)
# ---------------------------------------------------------------------------

def left_of(
    f_i: DepthFeatures,
    f_j: DepthFeatures,
    b_i: Sequence[float],
    b_j: Sequence[float],
    cfg: SpatialConfig,
) -> bool:
    """Eq. (5), ``leftOf``."""
    xi, _ = _bbox_centroid_2d(b_i)
    xj, _ = _bbox_centroid_2d(b_j)
    return xi < xj - cfg.tau_x


def right_of(
    f_i: DepthFeatures,
    f_j: DepthFeatures,
    b_i: Sequence[float],
    b_j: Sequence[float],
    cfg: SpatialConfig,
) -> bool:
    """The converse of ``left_of``."""
    xi, _ = _bbox_centroid_2d(b_i)
    xj, _ = _bbox_centroid_2d(b_j)
    return xi > xj + cfg.tau_x


def above(
    f_i: DepthFeatures,
    f_j: DepthFeatures,
    b_i: Sequence[float],
    b_j: Sequence[float],
    cfg: SpatialConfig,
) -> bool:
    """Eq. (5), ``above``: the image y axis grows downward, so 'above' is ``yi < yj``."""
    _, yi = _bbox_centroid_2d(b_i)
    _, yj = _bbox_centroid_2d(b_j)
    return yi < yj - cfg.tau_y


def below(
    f_i: DepthFeatures,
    f_j: DepthFeatures,
    b_i: Sequence[float],
    b_j: Sequence[float],
    cfg: SpatialConfig,
) -> bool:
    """The converse of ``above``."""
    _, yi = _bbox_centroid_2d(b_i)
    _, yj = _bbox_centroid_2d(b_j)
    return yi > yj + cfg.tau_y


# ---------------------------------------------------------------------------
# Group B, refined by depth (Eqs. (6), (7)), and the image-plane overlap of Group A
# ---------------------------------------------------------------------------

def near_refined(
    f_i: DepthFeatures,
    f_j: DepthFeatures,
    b_i: Sequence[float],
    b_j: Sequence[float],
    cfg: SpatialConfig,
) -> bool:
    """Eq. (6).

    ``True`` if **either**:

    * the 2D centroid distance is below ``lambda``, **or**
    * both detections' depth-quality flags are in ``{KNOWN, NOISY}`` and
      the 3D-Euclidean centroid distance is below ``lambda_3D``.
    """
    if _euclidean_2d(b_i, b_j) < cfg.lambda_near:
        return True
    if (
        f_i.q in (QualityFlag.KNOWN, QualityFlag.NOISY)
        and f_j.q in (QualityFlag.KNOWN, QualityFlag.NOISY)
        and _both_have_3d_centroid(f_i, f_j)
        and _euclidean_3d(f_i.p_3d, f_j.p_3d) < cfg.lambda_3d
    ):
        return True
    return False


def overlap_refined(
    f_i: DepthFeatures,
    f_j: DepthFeatures,
    b_i: Sequence[float],
    b_j: Sequence[float],
    cfg: SpatialConfig,
) -> bool:
    """Eq. (5), ``overlap``: image-plane IoU above ``eta``."""
    return _iou_2d(b_i, b_j) > cfg.eta_iou


def overlap_subtype(
    f_i: DepthFeatures,
    f_j: DepthFeatures,
    cfg: SpatialConfig,
) -> Optional[str]:
    """The depth sub-type of an ``overlap`` edge.

    Returns ``"foreground"`` if ``i`` is in front of ``j`` by margin
    ``tau_d``, ``"background"`` for the mirror case, ``None`` if either
    object is not ``KNOWN`` or the depth gap is below the margin.
    """
    if f_i.q is not QualityFlag.KNOWN or f_j.q is not QualityFlag.KNOWN:
        return None
    delta = f_i.d_p50 - f_j.d_p50
    if not math.isfinite(delta):
        return None
    if abs(delta) <= cfg.tau_d:
        return None
    return "foreground" if delta < 0 else "background"


def on_2d(
    f_i: DepthFeatures,
    f_j: DepthFeatures,
    b_i: Sequence[float],
    b_j: Sequence[float],
    cfg: SpatialConfig,
) -> bool:
    """The image-plane contact rule: a small vertical gap and enough shared span."""
    y_i_max = float(b_i[3])
    y_j_min = float(b_j[1])
    v_ij = abs(y_i_max - y_j_min)
    if v_ij >= cfg.epsilon_contact:
        return False
    if _horizontal_overlap(b_i, b_j) <= cfg.delta_overlap:
        return False
    return True


def on_refined(
    f_i: DepthFeatures,
    f_j: DepthFeatures,
    b_i: Sequence[float],
    b_j: Sequence[float],
    cfg: SpatialConfig,
) -> bool:
    """Eq. (7).

    ``on_refined`` requires the image-plane rule to fire **and**, when
    both objects are ``KNOWN``, the median-depth gap to be below
    ``epsilon_on``.  When at least one object is not ``KNOWN``, the
    implication is vacuously satisfied and the predicate falls back to
    the image-plane form alone.
    """
    if not on_2d(f_i, f_j, b_i, b_j, cfg):
        return False
    if f_i.q is QualityFlag.KNOWN and f_j.q is QualityFlag.KNOWN:
        if not (math.isfinite(f_i.d_p50) and math.isfinite(f_j.d_p50)):
            return False
        return abs(f_i.d_p50 - f_j.d_p50) < cfg.epsilon_on
    return True


# ---------------------------------------------------------------------------
# Group C: depth-only relations (Eqs. (8) to (11))
# ---------------------------------------------------------------------------

def in_front_of(
    f_i: DepthFeatures,
    f_j: DepthFeatures,
    b_i: Sequence[float],
    b_j: Sequence[float],
    cfg: SpatialConfig,
) -> bool:
    """Eq. (8): strong ordering on the percentile band."""
    if f_i.q is not QualityFlag.KNOWN or f_j.q is not QualityFlag.KNOWN:
        return False
    if not (math.isfinite(f_i.d_p90) and math.isfinite(f_j.d_p10)):
        return False
    return f_i.d_p90 < f_j.d_p10 - cfg.tau_d


def behind(
    f_i: DepthFeatures,
    f_j: DepthFeatures,
    b_i: Sequence[float],
    b_j: Sequence[float],
    cfg: SpatialConfig,
) -> bool:
    """The converse of ``in_front_of``."""
    if f_i.q is not QualityFlag.KNOWN or f_j.q is not QualityFlag.KNOWN:
        return False
    if not (math.isfinite(f_i.d_p10) and math.isfinite(f_j.d_p90)):
        return False
    return f_i.d_p10 > f_j.d_p90 + cfg.tau_d


def occludes(
    f_i: DepthFeatures,
    f_j: DepthFeatures,
    b_i: Sequence[float],
    b_j: Sequence[float],
    cfg: SpatialConfig,
) -> bool:
    """Eq. (9): image-plane IoU above ``eta`` and median ordering."""
    if f_i.q is not QualityFlag.KNOWN or f_j.q is not QualityFlag.KNOWN:
        return False
    if _iou_2d(b_i, b_j) <= cfg.eta_iou:
        return False
    if not (math.isfinite(f_i.d_p50) and math.isfinite(f_j.d_p50)):
        return False
    return f_i.d_p50 < f_j.d_p50 - cfg.tau_d


def occluded_by(
    f_i: DepthFeatures,
    f_j: DepthFeatures,
    b_i: Sequence[float],
    b_j: Sequence[float],
    cfg: SpatialConfig,
) -> bool:
    """The converse of ``occludes``: ``occluded_by(i, j) := occludes(j, i)``."""
    return occludes(f_j, f_i, b_j, b_i, cfg)


def near_three_d(
    f_i: DepthFeatures,
    f_j: DepthFeatures,
    b_i: Sequence[float],
    b_j: Sequence[float],
    cfg: SpatialConfig,
) -> bool:
    """Eq. (10): purely 3D near (no 2D fallback)."""
    if f_i.q not in (QualityFlag.KNOWN, QualityFlag.NOISY):
        return False
    if f_j.q not in (QualityFlag.KNOWN, QualityFlag.NOISY):
        return False
    if not _both_have_3d_centroid(f_i, f_j):
        return False
    return _euclidean_3d(f_i.p_3d, f_j.p_3d) < cfg.lambda_3d


def coplanar(
    f_i: DepthFeatures,
    f_j: DepthFeatures,
    b_i: Sequence[float],
    b_j: Sequence[float],
    cfg: SpatialConfig,
) -> bool:
    """Eq. (11).

    Both the central depth (p50) and the back-surface depth (p90) must be
    within tolerance, ruling out the sticker-vs-cup pathology where two
    objects share a median depth but extend to wildly different distances.
    """
    if f_i.q is not QualityFlag.KNOWN or f_j.q is not QualityFlag.KNOWN:
        return False
    if not (
        math.isfinite(f_i.d_p50) and math.isfinite(f_j.d_p50)
        and math.isfinite(f_i.d_p90) and math.isfinite(f_j.d_p90)
    ):
        return False
    if abs(f_i.d_p50 - f_j.d_p50) >= cfg.epsilon_d:
        return False
    if abs(f_i.d_p90 - f_j.d_p90) >= 2.0 * cfg.epsilon_d:
        return False
    return True


# ---------------------------------------------------------------------------
# The pair loop of Algorithm 1
# ---------------------------------------------------------------------------

# Predicates in the order the pair loop emits them.  The driver
# calls each predicate function with the canonical signature
# ``(f_i, f_j, b_i, b_j, cfg) -> bool``.

_ASYMMETRIC_PREDICATES: Tuple[Tuple[str, Any], ...] = (
    ("left_of", left_of),
    ("right_of", right_of),
    ("above", above),
    ("below", below),
    # `on_refined` is asymmetric in meaning: only one ordering of a
    # given unordered pair satisfies the V_ij = |y_i^max - y_j^min| <
    # epsilon condition, so emitting it here (per ordered pair) is
    # equivalent to "once per unordered pair, in the firing direction"
    # as the scene representation requires.
    ("on_refined", on_refined),
)

_SYMMETRIC_C3_PREDICATES: Tuple[Tuple[str, Any], ...] = (
    ("near_refined", near_refined),
    ("overlap_refined", overlap_refined),
)

_ASYMMETRIC_C2_BAND_PREDICATES: Tuple[Tuple[str, Any], ...] = (
    ("in_front_of", in_front_of),
    ("behind", behind),
    ("occludes", occludes),
)

_SYMMETRIC_C2_BAND_PREDICATES: Tuple[Tuple[str, Any], ...] = (
    ("coplanar", coplanar),
)

_SYMMETRIC_C2_MEDIAN_PREDICATES: Tuple[Tuple[str, Any], ...] = (
    ("near_three_d", near_three_d),
)


def _attributes_for(label: str, f_i: DepthFeatures, f_j: DepthFeatures,
                    b_i: Sequence[float], b_j: Sequence[float],
                    cfg: SpatialConfig) -> Dict[str, Any]:
    """Compute lightweight metadata for an emitted edge."""
    attrs: Dict[str, Any] = {}
    if label == "near_refined":
        attrs["d_2d"] = _euclidean_2d(b_i, b_j)
        if _both_have_3d_centroid(f_i, f_j):
            attrs["d_3d"] = _euclidean_3d(f_i.p_3d, f_j.p_3d)
    elif label == "overlap_refined":
        attrs["iou"] = _iou_2d(b_i, b_j)
        attrs["subtype"] = overlap_subtype(f_i, f_j, cfg)
    elif label == "on_refined":
        attrs["v_ij"] = abs(float(b_i[3]) - float(b_j[1]))
        attrs["overlap_x"] = _horizontal_overlap(b_i, b_j)
        if f_i.q is QualityFlag.KNOWN and f_j.q is QualityFlag.KNOWN:
            attrs["d_delta"] = abs(f_i.d_p50 - f_j.d_p50)
    elif label in ("in_front_of", "behind"):
        attrs["d_p10_i"] = f_i.d_p10
        attrs["d_p90_i"] = f_i.d_p90
        attrs["d_p10_j"] = f_j.d_p10
        attrs["d_p90_j"] = f_j.d_p90
    elif label == "occludes":
        attrs["iou"] = _iou_2d(b_i, b_j)
        attrs["d_p50_i"] = f_i.d_p50
        attrs["d_p50_j"] = f_j.d_p50
    elif label == "near_three_d":
        if _both_have_3d_centroid(f_i, f_j):
            attrs["d_3d"] = _euclidean_3d(f_i.p_3d, f_j.p_3d)
    elif label == "coplanar":
        attrs["d_p50_delta"] = abs(f_i.d_p50 - f_j.d_p50)
        attrs["d_p90_delta"] = abs(f_i.d_p90 - f_j.d_p90)
    return attrs


def compute_relations(
    features_list: Sequence[DepthFeatures],
    bboxes: Sequence[Sequence[float]],
    config: SpatialConfig,
) -> List[RelationEdge]:
    """The box pipeline's typed relation edges for all ordered pairs: the pair loop of the depth-aware method
    (srm-v2, papers/02-depth-aware-spatial-relations).

    Parameters
    ----------
    features_list
        Per-detection :class:`DepthFeatures`, indexed in the same order as
        ``bboxes``.
    bboxes
        Per-detection AABB tuples ``(x_min, y_min, x_max, y_max)``.
    config
        Configuration carrying the relevant thresholds.

    Returns
    -------
    list of RelationEdge
        Each edge is ``(src_idx, dst_idx, label, attributes)``.  Asymmetric
        predicates (left/right/above/below, on_refined, in_front_of/behind,
        occludes and its converse occluded_by) are emitted per ordered pair
        in the direction that holds; symmetric predicates (near_refined,
        overlap_refined, near_three_d, coplanar) are emitted once per
        unordered pair with ``src_idx < dst_idx`` (the lower-index
        convention of the scene representation).
    """
    if len(features_list) != len(bboxes):
        raise ValueError(
            "features_list and bboxes must have the same length, "
            f"got {len(features_list)} and {len(bboxes)}."
        )

    edges: List[RelationEdge] = []
    n = len(features_list)
    cfg = config

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            f_i = features_list[i]
            f_j = features_list[j]
            b_i = bboxes[i]
            b_j = bboxes[j]

            # ------ asymmetric predicates: emit per ordered pair ------
            for label, fn in _ASYMMETRIC_PREDICATES:
                if fn(f_i, f_j, b_i, b_j, cfg):
                    edges.append(RelationEdge(i, j, label,
                                              _attributes_for(label, f_i, f_j, b_i, b_j, cfg)))

            # ------ symmetric Group A and B predicates: emit once per unordered pair ------
            if i < j:
                for label, fn in _SYMMETRIC_C3_PREDICATES:
                    if fn(f_i, f_j, b_i, b_j, cfg):
                        edges.append(RelationEdge(i, j, label,
                                                  _attributes_for(label, f_i, f_j, b_i, b_j, cfg)))

            # ------ asymmetric Group C band predicates: emit per ordered pair ------
            for label, fn in _ASYMMETRIC_C2_BAND_PREDICATES:
                if fn(f_i, f_j, b_i, b_j, cfg):
                    edges.append(RelationEdge(i, j, label,
                                              _attributes_for(label, f_i, f_j, b_i, b_j, cfg)))

            # ------ symmetric Group C predicates: emit once per unordered pair ------
            if i < j:
                for label, fn in _SYMMETRIC_C2_BAND_PREDICATES:
                    if fn(f_i, f_j, b_i, b_j, cfg):
                        edges.append(RelationEdge(i, j, label,
                                                  _attributes_for(label, f_i, f_j, b_i, b_j, cfg)))

                for label, fn in _SYMMETRIC_C2_MEDIAN_PREDICATES:
                    if fn(f_i, f_j, b_i, b_j, cfg):
                        edges.append(RelationEdge(i, j, label,
                                                  _attributes_for(label, f_i, f_j, b_i, b_j, cfg)))

    # ``occluded_by`` is the converse of ``occludes``.  The pair loop of
    # Algorithm 1 emits both because downstream
    # consumers asked for either form; we fold ``occluded_by`` after the
    # primary loop so the ordering does not duplicate work.
    derived: List[RelationEdge] = []
    for edge in edges:
        if edge.label == "occludes":
            derived.append(
                RelationEdge(
                    src_idx=edge.dst_idx,
                    dst_idx=edge.src_idx,
                    label="occluded_by",
                    attributes={**edge.attributes, "mirror_of": "occludes"},
                )
            )
    edges.extend(derived)
    return edges


# ---------------------------------------------------------------------------
# Public introspection helpers (used by tests and the demo)
# ---------------------------------------------------------------------------

# Labels whose truth condition is invariant under swapping the two
# objects.  ``compute_relations`` emits each of these once per *unordered*
# pair, choosing the representative by detection index.  Any consumer that
# compares two relation sets must therefore treat the endpoint pair as
# unordered for these labels: the oracle picks its representative by
# ground-truth index, and the two index spaces are unrelated.
SYMMETRIC_PREDICATE_LABELS: frozenset = frozenset({
    "near_refined", "overlap_refined", "near_three_d", "coplanar",
})

ALL_PREDICATE_LABELS: Tuple[str, ...] = (
    # Group A, Eq. (5) and its converses
    "left_of", "right_of", "above", "below",
    # Eqs. (6), (5) (overlap), (7)
    "near_refined", "overlap_refined", "on_refined",
    # Group C, Eqs. (8), (9) and their converses, (10), (11)
    "in_front_of", "behind", "occludes", "occluded_by",
    "near_three_d", "coplanar",
)


def predicate_callable(label: str):
    """Return the Python predicate function corresponding to ``label``."""
    table = {
        "left_of": left_of,
        "right_of": right_of,
        "above": above,
        "below": below,
        "near_refined": near_refined,
        "overlap_refined": overlap_refined,
        "on_refined": on_refined,
        "in_front_of": in_front_of,
        "behind": behind,
        "occludes": occludes,
        "occluded_by": occluded_by,
        "near_three_d": near_three_d,
        "coplanar": coplanar,
    }
    if label not in table:
        raise KeyError(f"Unknown predicate label: {label!r}")
    return table[label]
