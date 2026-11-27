"""What the calibration, the evaluation and the measurements share: the corpora, the split, one pass of the
pipeline and the reference over a list of frames, the threshold grids and the calibration objective
(``papers/02-depth-aware-spatial-relations``).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from cognitus_spatial.relations import RelationEdge, compute_relations

from matching import match_detected_to_gt
from nyu_v2 import NYUDepthV2Loader
from oracle import RelationOracle
from relation_metrics import RelationEvaluator
from sun_rgbd import SUNRGBDLoader
from support_reference import SupportReference, support_pairs
from variants import DEPTH_RANGE, FITTED, EvalConfig, extract

DATASETS = ("sun_rgbd", "nyu_v2")
_LOADERS = {"sun_rgbd": SUNRGBDLoader, "nyu_v2": NYUDepthV2Loader}
CALIBRATION_FRACTION = 0.10
SPLIT_SEED = 42
IOU_MATCH = 0.5


# ---------------------------------------------------------------------------
# Corpora and the split
# ---------------------------------------------------------------------------


def load_dataset(name: str, root: str):
    """The loader of corpus ``name`` over every frame under ``root``, depth outside the trusted range discarded."""
    if name not in _LOADERS:
        raise ValueError(f"unknown dataset {name!r}; expected one of {DATASETS}")
    return _LOADERS[name](root_dir=root, depth_range=DEPTH_RANGE)


def calibration_split(n_samples: int, calibration_fraction: float = CALIBRATION_FRACTION,
                      seed: int = SPLIT_SEED) -> Tuple[List[int], List[int]]:
    """Disjoint calibration and test indices: one uniform shuffle at ``seed``, the first tenth for calibration.

    The split is not stratified by scene type or sensor.  Both lists are returned in shuffled order, so a caller
    that takes the first ``k`` frames of either draws a random subset; :func:`cap_indices` truncates first and
    sorts afterwards, which keeps that property.
    """
    if n_samples <= 0:
        return [], []
    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError(f"calibration_fraction must be in (0, 1), got {calibration_fraction}.")
    rng = np.random.default_rng(seed)
    indices = np.arange(n_samples)
    rng.shuffle(indices)
    n_cal = max(1, int(round(calibration_fraction * n_samples)))
    n_cal = min(n_cal, n_samples - 1) if n_samples > 1 else n_cal
    return [int(i) for i in indices[:n_cal]], [int(i) for i in indices[n_cal:]]


def cap_indices(indices: List[int], cap: Optional[int]) -> List[int]:
    """The first ``cap`` entries of a shuffled index list, sorted (sorting only orders the reads on disk)."""
    subset = indices if cap is None else indices[:cap]
    return sorted(subset)


# ---------------------------------------------------------------------------
# One pass over a list of frames
# ---------------------------------------------------------------------------


@dataclass
class SampleResult:
    """What the scoring needs from one frame."""

    image_id: str
    detected_bboxes: List[Tuple[int, int, int, int]]
    gt_bboxes: List[Tuple[int, int, int, int]]
    detected_to_gt: Dict[int, int]
    predicted: List[RelationEdge]
    oracle: List[RelationEdge]
    # The physical support reference (the pairs it establishes, the objects it cannot judge), or None when the
    # frame carries no geometry to decide from.
    support_reference: Optional[SupportReference] = None


def _safe_bbox(bbox) -> Optional[Tuple[int, int, int, int]]:
    if bbox is None:
        return None
    try:
        x_min, y_min, x_max, y_max = (int(round(float(v))) for v in bbox)
    except (TypeError, ValueError):
        return None
    if x_max <= x_min or y_max <= y_min:
        return None
    return (x_min, y_min, x_max, y_max)


def sample_intrinsics(sample) -> Optional[Tuple[float, float, float, float]]:
    """``(fx, fy, cx, cy)`` of a frame's 3 x 3 camera matrix, or None."""
    k = np.asarray(sample.intrinsics, dtype=np.float64)
    if k.shape != (3, 3):
        return None
    return (float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2]))


def predict(sample, config: EvalConfig, detections) -> Tuple[list, List[RelationEdge]]:
    """The platform's descriptors and relations for one frame's detections, with the frame's own intrinsics."""
    intrinsics = sample_intrinsics(sample)
    local = replace(config, intrinsics=intrinsics) if intrinsics is not None else config
    boxes = [obj.bbox for obj in detections]
    features = extract(local, sample.depth, boxes)
    return features, compute_relations(features, boxes, local)


def run_pipeline(samples: Sequence, config: EvalConfig, detector_adapter, seed: Optional[int] = None,
                 oracle_config: Optional[EvalConfig] = None,
                 with_support_reference: bool = False) -> List[SampleResult]:
    """The prediction and the reference over ``samples``.

    ``oracle_config`` parameterises the reference relation set and defaults to ``config``.  During calibration
    and in every comparison of configurations it is pinned to one fixed reference: the reference applies the
    same thresholds to the annotated geometry that the prediction applies to the detections, so if it moved with
    the thresholds under test, tightening a threshold would silence a relation on both sides at once and the
    objective could not see the loss.  With a pinned reference a threshold that silences a relation loses recall
    against instances that are still there.

    ``with_support_reference`` also builds the physical support reference of every frame
    (:mod:`support_reference`), which scores ``on`` against annotated geometry and gravity.
    """
    oracle = RelationOracle(oracle_config if oracle_config is not None else config)
    out: List[SampleResult] = []
    for sample in samples:
        detections = detector_adapter.run(sample, seed=seed)
        _, predicted = predict(sample, config, detections)
        det_bboxes_int: List[Tuple[int, int, int, int]] = []
        for obj in detections:
            bb = _safe_bbox(obj.bbox)
            if bb is not None:
                det_bboxes_int.append(bb)

        gt_bboxes_int: List[Tuple[int, int, int, int]] = []
        for gt in sample.gt_objects:
            bb = _safe_bbox(gt.get("bbox_2d"))
            gt_bboxes_int.append(bb if bb is not None else (0, 0, 0, 0))

        # Annotated objects without a usable box take no part in the matching; the matched indices are mapped
        # back to the order of ``sample.gt_objects``, which the reference uses.
        valid_gt = [(idx, bb) for idx, bb in enumerate(gt_bboxes_int) if bb != (0, 0, 0, 0)]
        gt_bboxes_pruned = [bb for _, bb in valid_gt]
        gt_index_remap = {pruned: orig for pruned, (orig, _) in enumerate(valid_gt)}
        match = match_detected_to_gt(det_bboxes_int, gt_bboxes_pruned, iou_threshold=IOU_MATCH)
        match_remapped = {det: gt_index_remap[gt] for det, gt in match.items()}

        out.append(SampleResult(
            image_id=getattr(sample, "image_id", "<unknown>"),
            detected_bboxes=det_bboxes_int,
            gt_bboxes=gt_bboxes_int,
            detected_to_gt=match_remapped,
            predicted=list(predicted),
            oracle=list(oracle.oracle_for_sample(sample)),
            support_reference=support_pairs(sample) if with_support_reference else None,
        ))
    return out


def scores_for_config(samples: Sequence, config: EvalConfig, detector_adapter, seed: Optional[int] = None,
                      oracle_config: Optional[EvalConfig] = None) -> Dict[str, Dict[str, float]]:
    """Per-relation precision, recall and F1 over ``samples`` under ``config``."""
    results = run_pipeline(samples, config, detector_adapter, seed=seed, oracle_config=oracle_config)
    evaluator = RelationEvaluator()
    return evaluator.aggregate([evaluator.evaluate(s.predicted, s.oracle, s.detected_to_gt) for s in results])


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------


# The search grids of the six fitted thresholds.  Each grid reaches past the value the fit selects, so a value
# at an end of its grid carries information (Table 4 marks it).
THRESHOLD_RANGES: Dict[str, Tuple[float, ...]] = {
    "tau_d":      (0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.70),
    "lambda_3d":  (0.20, 0.30, 0.40, 0.50, 0.70, 1.00, 1.50, 2.00, 2.70),
    "epsilon_d":  (0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.45, 0.60),
    # A contact tolerance: two touching objects cannot be further apart in depth than a large object is deep.
    "epsilon_on": (0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40),
    "rho_min":    (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.75, 0.90),
    # A half-band width: the trusted range is 2.70 m wide, so above about 0.90 m the gate accepts any band.
    "sigma_max":  (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.90),
}
assert tuple(THRESHOLD_RANGES) == FITTED

METRIC_DEPTH_THRESHOLDS = ("tau_d", "lambda_3d", "epsilon_d", "epsilon_on")
QUALITY_THRESHOLDS = ("rho_min", "sigma_max")


def with_threshold(config: EvalConfig, name: str, value: float) -> EvalConfig:
    """``config`` with one fitted threshold set to ``value`` (the image-plane thresholds are never fitted)."""
    if name not in THRESHOLD_RANGES:
        raise KeyError(f"Unknown calibratable threshold: {name!r}")
    return replace(config, **{name: float(value)})


def load_calibrated_thresholds(path: Path) -> Dict[str, float]:
    """The fitted thresholds of a ``calibrated_thresholds.json`` (``calibrate.py``)."""
    payload = json.loads(Path(path).read_text())
    candidate = payload.get("calibrated_thresholds", payload)
    out: Dict[str, float] = {}
    for key, value in candidate.items():
        if key in FITTED:
            try:
                out[key] = float(value)
            except (TypeError, ValueError):
                continue
    return out


# ---------------------------------------------------------------------------
# The calibration objective (Eq. (12))
# ---------------------------------------------------------------------------


def supported_labels(metrics: Dict[str, Dict[str, float]]) -> Tuple[str, ...]:
    """Labels with at least one reference instance under ``metrics``."""
    return tuple(lab for lab, m in metrics.items() if (float(m.get("tp", 0.0)) + float(m.get("fn", 0.0))) > 0)


def balanced_objective(metrics: Dict[str, Dict[str, float]], precision_floor: float = 0.40, kappa: float = 1.0,
                       label_set: Optional[Sequence[str]] = None) -> float:
    """Mean F1 minus ``kappa`` times the mean shortfall of precision below ``precision_floor``, minus ``kappa``
    times the shortfall of the pooled precision.

    The relations averaged over are ``label_set``, fixed once from a reference configuration, so the objective
    never rewards a threshold for making a relation unmeasurable; without it, the relations with reference
    instances.  A relation with no reference instance has no F1, but its false positives still count through the
    pooled precision of the whole prediction set.  Both penalties are averages, so they share the [0, 1] scale of
    the F1 term and ``kappa = 1`` weighs them equally.
    """
    if label_set is None:
        scored = [m for m in metrics.values() if (float(m.get("tp", 0.0)) + float(m.get("fn", 0.0))) > 0]
    else:
        scored = [metrics[lab] for lab in label_set if lab in metrics]
    if not scored:
        return 0.0
    mean_f1 = sum(float(m.get("f1", 0.0)) for m in scored) / float(len(scored))
    penalty = 0.0
    for m in scored:
        p = float(m.get("precision", 0.0))
        if not math.isfinite(p):
            p = 0.0
        penalty += max(0.0, precision_floor - p)
    penalty /= float(len(scored))
    pooled_tp = sum(float(m.get("tp", 0.0)) for m in metrics.values())
    pooled_fp = sum(float(m.get("fp", 0.0)) for m in metrics.values())
    pooled_precision = pooled_tp / (pooled_tp + pooled_fp) if (pooled_tp + pooled_fp) else 0.0
    pooled_penalty = max(0.0, precision_floor - pooled_precision)
    return mean_f1 - kappa * penalty - kappa * pooled_penalty
