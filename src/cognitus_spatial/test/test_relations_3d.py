"""Table-driven tests for the depth-aware relations of :mod:`cognitus_spatial.relations` (srm-v2, paper 02).

Each predicate has at least one positive and one negative test case.  The
critical edge cases of the method are tested explicitly:

* ``in_front_of`` negative case: depth bands overlap (abstention).
* ``coplanar`` negative case: a sticker and a cup share a median depth but
  their far-edge depths differ significantly, so the double condition
  (paper 02, Eq. (11)) excludes them.
* ``occludes`` is median-ordered (Eq. (9)), in contrast to ``in_front_of``
  which is band-ordered (Eq. (8)); the asymmetry is intended.
* ``occluded_by`` is the mirror of ``occludes``.
"""

from __future__ import annotations


import numpy as np
import pytest

from cognitus_spatial.config import SpatialConfig
from cognitus_spatial.depth_features import DepthFeatures, QualityFlag
from cognitus_spatial.relations import (
    ALL_PREDICATE_LABELS,
    RelationEdge,
    behind,
    compute_relations,
    coplanar,
    in_front_of,
    near_refined,
    near_three_d,
    occluded_by,
    occludes,
    on_refined,
    overlap_refined,
    overlap_subtype,
    predicate_callable,
)


# ---------------------------------------------------------------------------
# Helpers: build DepthFeatures and the default config
# ---------------------------------------------------------------------------

def _df(d_p10: float, d_p50: float, d_p90: float,
        rho: float = 1.0,
        q: QualityFlag = QualityFlag.KNOWN,
        p_3d=(0.0, 0.0, 0.0)) -> DepthFeatures:
    """Construct a :class:`DepthFeatures` with the given depth band."""
    sigma = 0.5 * (d_p90 - d_p10) if (np.isfinite(d_p10) and np.isfinite(d_p90)) else float("nan")
    return DepthFeatures(
        d_p10=d_p10,
        d_p50=d_p50,
        d_p90=d_p90,
        sigma=sigma,
        rho=rho,
        p_3d=np.asarray(p_3d, dtype=np.float64),
        q=q,
        n_valid=100,
    )


def _df_unknown(rho: float = 0.10) -> DepthFeatures:
    return DepthFeatures(
        d_p10=float("nan"),
        d_p50=float("nan"),
        d_p90=float("nan"),
        sigma=float("nan"),
        rho=rho,
        p_3d=np.asarray([float("nan")] * 3, dtype=np.float64),
        q=QualityFlag.UNKNOWN,
        n_valid=0,
    )


@pytest.fixture()
def cfg() -> SpatialConfig:
    """Canonical srm-v2 thresholds (papers/02-depth-aware-spatial-relations)."""
    return SpatialConfig(intrinsics=(500.0, 500.0, 320.0, 240.0))


# ---------------------------------------------------------------------------
# Group A: image-plane direction, carried over from srm-v1
# ---------------------------------------------------------------------------

def test_left_of_positive(cfg: SpatialConfig) -> None:
    """Object i to the left of object j by more than tau_x."""
    f = _df(1.0, 1.0, 1.0)
    bbox_i = (10, 100, 50, 200)   # centroid x = 30
    bbox_j = (200, 100, 260, 200)  # centroid x = 230
    fn = predicate_callable("left_of")
    assert fn(f, f, bbox_i, bbox_j, cfg) is True


def test_left_of_negative(cfg: SpatialConfig) -> None:
    """When |dx| <= tau_x the predicate must abstain."""
    f = _df(1.0, 1.0, 1.0)
    bbox_i = (100, 100, 150, 200)  # cx = 125
    bbox_j = (140, 100, 190, 200)  # cx = 165 -> dx = 40 > tau_x (30)
    # leftOf needs cx_i < cx_j - tau_x = 165 - 30 = 135; 125 < 135 -> True
    assert predicate_callable("left_of")(f, f, bbox_i, bbox_j, cfg) is True
    # Now with cx_i = 145, leftOf should be False.
    bbox_i = (120, 100, 170, 200)  # cx = 145
    assert predicate_callable("left_of")(f, f, bbox_i, bbox_j, cfg) is False


def test_right_of_positive_and_negative(cfg: SpatialConfig) -> None:
    f = _df(1.0, 1.0, 1.0)
    bbox_i = (300, 100, 360, 200)
    bbox_j = (100, 100, 150, 200)
    assert predicate_callable("right_of")(f, f, bbox_i, bbox_j, cfg) is True
    # Mirror: i and j swapped -> right_of must abstain.
    assert predicate_callable("right_of")(f, f, bbox_j, bbox_i, cfg) is False


def test_above_below_positive_and_negative(cfg: SpatialConfig) -> None:
    f = _df(1.0, 1.0, 1.0)
    bbox_high = (100, 50, 200, 100)   # cy = 75
    bbox_low = (100, 200, 200, 300)   # cy = 250
    # high object is "above" low object (image y grows downward).
    assert predicate_callable("above")(f, f, bbox_high, bbox_low, cfg) is True
    assert predicate_callable("below")(f, f, bbox_low, bbox_high, cfg) is True
    # Same y-band -> neither.
    bbox_a = (100, 100, 200, 200)
    bbox_b = (300, 100, 400, 200)  # same cy
    assert predicate_callable("above")(f, f, bbox_a, bbox_b, cfg) is False
    assert predicate_callable("below")(f, f, bbox_a, bbox_b, cfg) is False


# ---------------------------------------------------------------------------
# Group B: near, overlap and on, refined by depth
# ---------------------------------------------------------------------------

def test_near_refined_2d_only(cfg: SpatialConfig) -> None:
    """2D distance below lambda fires near_refined regardless of depth quality."""
    f_unknown = _df_unknown()
    bbox_i = (100, 100, 150, 200)
    bbox_j = (160, 100, 220, 200)  # close in 2D
    assert near_refined(f_unknown, f_unknown, bbox_i, bbox_j, cfg) is True


def test_near_refined_3d_disjunct_with_noisy(cfg: SpatialConfig) -> None:
    """3D distance below lambda_3D fires even if both objects are NOISY (Faz 3 P1)."""
    bbox_i = (10, 100, 50, 200)
    bbox_j = (1200, 100, 1250, 200)  # far in 2D
    f_i = _df(0.8, 1.0, 1.5, q=QualityFlag.NOISY, p_3d=(-1.0, 0.0, 1.0))
    f_j = _df(0.8, 1.0, 1.5, q=QualityFlag.NOISY, p_3d=(-0.7, 0.0, 1.0))
    # 2D distance >> lambda; 3D distance = 0.3 m < lambda_3d = 0.5 m.
    assert near_refined(f_i, f_j, bbox_i, bbox_j, cfg) is True


def test_near_refined_negative(cfg: SpatialConfig) -> None:
    """Far in 2D AND far in 3D AND at least one UNKNOWN => negative."""
    bbox_i = (10, 100, 50, 200)
    bbox_j = (1200, 100, 1250, 200)
    f_i = _df_unknown()
    f_j = _df_unknown()
    assert near_refined(f_i, f_j, bbox_i, bbox_j, cfg) is False


def test_overlap_refined_positive_and_subtype(cfg: SpatialConfig) -> None:
    """IoU > eta fires overlap_refined; foreground sub-type when i is in front."""
    bbox_i = (100, 100, 200, 200)
    bbox_j = (150, 150, 250, 250)
    f_i = _df(0.9, 1.0, 1.1, q=QualityFlag.KNOWN)
    f_j = _df(1.5, 1.6, 1.7, q=QualityFlag.KNOWN)
    assert overlap_refined(f_i, f_j, bbox_i, bbox_j, cfg) is True
    assert overlap_subtype(f_i, f_j, cfg) == "foreground"
    assert overlap_subtype(f_j, f_i, cfg) == "background"


def test_overlap_refined_negative(cfg: SpatialConfig) -> None:
    """Disjoint bboxes must not fire overlap_refined."""
    bbox_i = (100, 100, 150, 150)
    bbox_j = (300, 300, 400, 400)
    f = _df(1.0, 1.0, 1.0)
    assert overlap_refined(f, f, bbox_i, bbox_j, cfg) is False


def test_overlap_subtype_abstains_under_noisy(cfg: SpatialConfig) -> None:
    """Sub-typing requires both KNOWN; NOISY collapses to None."""
    f_i = _df(0.9, 1.0, 1.1, q=QualityFlag.NOISY)
    f_j = _df(1.5, 1.6, 1.7, q=QualityFlag.KNOWN)
    assert overlap_subtype(f_i, f_j, cfg) is None


def test_on_refined_positive_when_codepth(cfg: SpatialConfig) -> None:
    """on_refined fires on the 2D rule + co-depth condition."""
    bbox_i = (200, 200, 320, 290)  # i bottom y_max = 290
    bbox_j = (180, 290, 350, 360)  # j top y_min = 290 -> V_ij = 0
    f_i = _df(0.95, 1.00, 1.05, q=QualityFlag.KNOWN)
    f_j = _df(1.00, 1.05, 1.10, q=QualityFlag.KNOWN)
    assert on_refined(f_i, f_j, bbox_i, bbox_j, cfg) is True


def test_on_refined_rejects_2d_match_at_different_depths(cfg: SpatialConfig) -> None:
    """The image-plane ``on`` fires on geometry but the co-depth test rejects it."""
    bbox_i = (200, 200, 320, 290)
    bbox_j = (180, 290, 350, 360)
    f_i = _df(0.95, 1.00, 1.05, q=QualityFlag.KNOWN)  # foreground
    f_j = _df(2.40, 2.50, 2.60, q=QualityFlag.KNOWN)  # far wall
    assert on_refined(f_i, f_j, bbox_i, bbox_j, cfg) is False


def test_on_refined_falls_back_to_2d_when_unknown(cfg: SpatialConfig) -> None:
    """If at least one side is UNKNOWN, the depth implication is vacuous."""
    bbox_i = (200, 200, 320, 290)
    bbox_j = (180, 290, 350, 360)
    f_i = _df_unknown()
    f_j = _df(1.05, 1.10, 1.15, q=QualityFlag.KNOWN)
    assert on_refined(f_i, f_j, bbox_i, bbox_j, cfg) is True


# ---------------------------------------------------------------------------
# Group C: relations that need metric depth
# ---------------------------------------------------------------------------

def test_in_front_of_positive(cfg: SpatialConfig) -> None:
    """Strictly disjoint depth bands with margin tau_d=0.20 m."""
    bbox = (100, 100, 200, 200)
    f_i = _df(0.50, 0.60, 0.70, q=QualityFlag.KNOWN)
    f_j = _df(1.20, 1.30, 1.40, q=QualityFlag.KNOWN)
    assert in_front_of(f_i, f_j, bbox, bbox, cfg) is True


def test_in_front_of_negative_overlapping_bands(cfg: SpatialConfig) -> None:
    """When bands overlap, in_front_of (and behind) abstain (paper 02, Eq. (8))."""
    bbox = (100, 100, 200, 200)
    f_i = _df(0.50, 0.80, 1.10, q=QualityFlag.KNOWN)
    f_j = _df(0.90, 1.20, 1.50, q=QualityFlag.KNOWN)
    # Bands [0.50, 1.10] and [0.90, 1.50] overlap.
    assert in_front_of(f_i, f_j, bbox, bbox, cfg) is False
    assert behind(f_i, f_j, bbox, bbox, cfg) is False


def test_in_front_of_aborts_on_noisy(cfg: SpatialConfig) -> None:
    """Strong-ordering predicates require BOTH q=KNOWN."""
    bbox = (100, 100, 200, 200)
    f_i = _df(0.50, 0.60, 0.70, q=QualityFlag.NOISY)
    f_j = _df(1.20, 1.30, 1.40, q=QualityFlag.KNOWN)
    assert in_front_of(f_i, f_j, bbox, bbox, cfg) is False


def test_behind_positive(cfg: SpatialConfig) -> None:
    bbox = (100, 100, 200, 200)
    f_i = _df(2.00, 2.10, 2.20, q=QualityFlag.KNOWN)
    f_j = _df(0.50, 0.60, 0.70, q=QualityFlag.KNOWN)
    assert behind(f_i, f_j, bbox, bbox, cfg) is True


def test_behind_is_mirror_of_in_front_of(cfg: SpatialConfig) -> None:
    """``behind(i, j)`` ⇔ ``in_front_of(j, i)``."""
    bbox = (100, 100, 200, 200)
    f_i = _df(0.50, 0.60, 0.70, q=QualityFlag.KNOWN)
    f_j = _df(1.20, 1.30, 1.40, q=QualityFlag.KNOWN)
    assert in_front_of(f_i, f_j, bbox, bbox, cfg) is True
    assert behind(f_j, f_i, bbox, bbox, cfg) is True
    assert in_front_of(f_j, f_i, bbox, bbox, cfg) is False
    assert behind(f_i, f_j, bbox, bbox, cfg) is False


def test_occludes_positive(cfg: SpatialConfig) -> None:
    """IoU > eta + median ordering with margin tau_d."""
    bbox_i = (100, 100, 200, 200)
    bbox_j = (150, 150, 260, 260)
    f_i = _df(0.80, 0.90, 1.00, q=QualityFlag.KNOWN)  # foreground
    f_j = _df(1.40, 1.50, 1.60, q=QualityFlag.KNOWN)
    assert occludes(f_i, f_j, bbox_i, bbox_j, cfg) is True


def test_occludes_negative_no_overlap(cfg: SpatialConfig) -> None:
    bbox_i = (100, 100, 150, 150)
    bbox_j = (300, 300, 400, 400)
    f_i = _df(0.80, 0.90, 1.00, q=QualityFlag.KNOWN)
    f_j = _df(1.40, 1.50, 1.60, q=QualityFlag.KNOWN)
    assert occludes(f_i, f_j, bbox_i, bbox_j, cfg) is False


def test_occluded_by_is_mirror_of_occludes(cfg: SpatialConfig) -> None:
    bbox_i = (100, 100, 200, 200)
    bbox_j = (150, 150, 260, 260)
    f_i = _df(0.80, 0.90, 1.00, q=QualityFlag.KNOWN)
    f_j = _df(1.40, 1.50, 1.60, q=QualityFlag.KNOWN)
    assert occludes(f_i, f_j, bbox_i, bbox_j, cfg) is True
    # j is occluded_by i.
    assert occluded_by(f_j, f_i, bbox_j, bbox_i, cfg) is True


def test_near_three_d_positive_and_noisy_admission(cfg: SpatialConfig) -> None:
    """3D-near accepts NOISY (paper 02, Eq. (10)): the 3D centroid uses the rank-robust median."""
    bbox = (100, 100, 200, 200)
    f_i = _df(0.50, 1.00, 1.50, q=QualityFlag.NOISY, p_3d=(0.10, 0.0, 1.0))
    f_j = _df(0.50, 1.00, 1.50, q=QualityFlag.NOISY, p_3d=(0.30, 0.0, 1.0))
    assert near_three_d(f_i, f_j, bbox, bbox, cfg) is True


def test_near_three_d_negative_when_unknown(cfg: SpatialConfig) -> None:
    bbox = (100, 100, 200, 200)
    f_i = _df_unknown()
    f_j = _df(0.95, 1.00, 1.05, q=QualityFlag.KNOWN, p_3d=(0.30, 0.0, 1.0))
    assert near_three_d(f_i, f_j, bbox, bbox, cfg) is False


def test_coplanar_positive(cfg: SpatialConfig) -> None:
    """Two objects with very similar p50 and p90 fire coplanar."""
    bbox = (100, 100, 200, 200)
    f_i = _df(1.05, 1.10, 1.13, q=QualityFlag.KNOWN)
    f_j = _df(1.06, 1.12, 1.14, q=QualityFlag.KNOWN)
    assert coplanar(f_i, f_j, bbox, bbox, cfg) is True


def test_coplanar_excludes_sticker_vs_cup(cfg: SpatialConfig) -> None:
    """A sticker and a cup: shared median, very different p90 => negative (paper 02, Eq. (11))."""
    bbox = (100, 100, 200, 200)
    # Both have median ~1.20 m but the sticker is thin (p90 ~1.21) while the
    # cup has an extended depth band (p90 ~1.45).  The double condition
    # rejects this even though the median match passes.
    f_sticker = _df(1.19, 1.20, 1.21, q=QualityFlag.KNOWN)
    f_cup = _df(0.95, 1.20, 1.45, q=QualityFlag.KNOWN)
    # Confirm median-only would have matched (both equal 1.20 exactly).
    assert abs(f_sticker.d_p50 - f_cup.d_p50) < cfg.epsilon_d
    # But p90 differs by 0.24 > 2 * eps_d (= 0.20) -> coplanar abstains.
    assert coplanar(f_sticker, f_cup, bbox, bbox, cfg) is False


def test_coplanar_requires_known_known(cfg: SpatialConfig) -> None:
    bbox = (100, 100, 200, 200)
    f_i = _df(1.10, 1.10, 1.10, q=QualityFlag.NOISY)
    f_j = _df(1.10, 1.10, 1.10, q=QualityFlag.KNOWN)
    assert coplanar(f_i, f_j, bbox, bbox, cfg) is False


# ---------------------------------------------------------------------------
# The reasoning loop (paper 02, Algorithm 1)
# ---------------------------------------------------------------------------

def test_compute_relations_emits_expected_label_set(cfg: SpatialConfig) -> None:
    """Driver pair-loop emits the correct label set on a small handcrafted scene."""
    # Scene:
    #   obj 0: foreground, bottom-left
    #   obj 1: behind 0, top-right (in-front-of/behind expected)
    #   obj 2: same plane as 0, near 0
    bboxes = [
        (50, 250, 150, 350),    # obj 0  centroid (100, 300)
        (400, 50, 500, 150),    # obj 1  centroid (450, 100)  -> right & above of 0
        (170, 250, 270, 350),   # obj 2  centroid (220, 300)  -> right of 0, same y
    ]
    f = [
        _df(0.50, 0.60, 0.70, q=QualityFlag.KNOWN, p_3d=(-0.20, 0.0, 0.60)),
        _df(2.20, 2.30, 2.40, q=QualityFlag.KNOWN, p_3d=(0.50, -0.30, 2.30)),
        _df(0.50, 0.60, 0.70, q=QualityFlag.KNOWN, p_3d=(-0.05, 0.0, 0.60)),
    ]

    edges = compute_relations(f, bboxes, cfg)
    triples = {(e.src_idx, e.label, e.dst_idx) for e in edges}

    # 2D directional carry-overs.
    assert (0, "left_of", 1) in triples
    assert (1, "right_of", 0) in triples
    assert (1, "above", 0) in triples
    assert (0, "below", 1) in triples
    assert (0, "left_of", 2) in triples
    assert (2, "right_of", 0) in triples

    # in_front_of / behind on the (0, 1) pair; obj 0 closer than obj 1.
    assert (0, "in_front_of", 1) in triples
    assert (1, "behind", 0) in triples

    # Coplanar fires on (0, 2).
    assert (0, "coplanar", 2) in triples
    # near_refined fires on (0, 2): close in 3D and 2D.
    assert (0, "near_refined", 2) in triples
    # nearThreeD fires on (0, 2) symmetrically.
    assert (0, "near_three_d", 2) in triples


def test_compute_relations_label_universe(cfg: SpatialConfig) -> None:
    """Every emitted label is in the srm-v2 relation set."""
    bboxes = [
        (100, 100, 200, 200),
        (150, 150, 260, 260),
        (300, 100, 400, 200),
    ]
    f = [
        _df(0.80, 0.90, 1.00, q=QualityFlag.KNOWN, p_3d=(0.0, 0.0, 0.9)),
        _df(1.40, 1.50, 1.60, q=QualityFlag.KNOWN, p_3d=(0.1, 0.1, 1.5)),
        _df(0.80, 0.90, 1.00, q=QualityFlag.KNOWN, p_3d=(0.5, 0.0, 0.9)),
    ]
    edges = compute_relations(f, bboxes, cfg)
    labels = {e.label for e in edges}
    assert labels.issubset(set(ALL_PREDICATE_LABELS))
    # The handcrafted scene is rich enough to fire at least eight different labels.
    assert len(labels) >= 8


def test_compute_relations_unknown_pair_falls_back_to_2d(cfg: SpatialConfig) -> None:
    """When both detections are UNKNOWN the framework collapses to its image-plane set."""
    bboxes = [
        (50, 100, 150, 200),
        (300, 100, 400, 200),
    ]
    f = [_df_unknown(), _df_unknown()]
    edges = compute_relations(f, bboxes, cfg)
    labels = {e.label for e in edges}
    # No depth-only predicates.
    assert "in_front_of" not in labels
    assert "behind" not in labels
    assert "occludes" not in labels
    assert "occluded_by" not in labels
    assert "coplanar" not in labels
    assert "near_three_d" not in labels
    # 2D directionals + 2D-only near_refined still fire.
    assert "left_of" in labels
    assert "right_of" in labels
    # In this scene |dx| = 250 > lambda_near=200, so near_refined should NOT fire.
    assert "near_refined" not in labels


def test_compute_relations_length_mismatch_raises(cfg: SpatialConfig) -> None:
    with pytest.raises(ValueError):
        compute_relations([_df(1, 1, 1)], [(0, 0, 1, 1), (0, 0, 1, 1)], cfg)


def test_relation_edge_to_triple() -> None:
    e = RelationEdge(2, 5, "left_of", {"dx": 10})
    assert e.to_triple() == (2, "left_of", 5)
