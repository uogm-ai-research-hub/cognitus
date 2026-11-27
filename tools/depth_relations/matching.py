"""Greedy IoU-based matching from detected bboxes to ground-truth bboxes.

Greedy max-IoU selection at ``IoU >= 0.5`` is the standard convention
for this kind of evaluation.  It matters here that a single matcher is
used by every configuration, so that a difference between configurations
can never come from the assignment.

The function is intentionally pure (no class state) so that callers can
compose it freely with whatever bbox container they prefer.
"""

from __future__ import annotations

from typing import Dict, Sequence


def _iou_pair(b_i, b_j) -> float:
    """IoU of two AABBs ``(x_min, y_min, x_max, y_max)``."""
    xi = max(float(b_i[0]), float(b_j[0]))
    yi = max(float(b_i[1]), float(b_j[1]))
    xa = min(float(b_i[2]), float(b_j[2]))
    ya = min(float(b_i[3]), float(b_j[3]))
    if xa <= xi or ya <= yi:
        return 0.0
    inter = (xa - xi) * (ya - yi)
    area_i = max(0.0, float(b_i[2]) - float(b_i[0])) * max(0.0, float(b_i[3]) - float(b_i[1]))
    area_j = max(0.0, float(b_j[2]) - float(b_j[0])) * max(0.0, float(b_j[3]) - float(b_j[1]))
    union = area_i + area_j - inter
    if union <= 0:
        return 0.0
    return float(inter / union)


def match_detected_to_gt(
    detected_bboxes: Sequence[Sequence[float]],
    gt_bboxes: Sequence[Sequence[float]],
    iou_threshold: float = 0.5,
) -> Dict[int, int]:
    """Greedy IoU-based matching.

    Returns a dict ``{detected_idx: gt_idx}`` covering only the matched
    pairs.  Detected indices that fail to find a GT box with IoU above
    ``iou_threshold`` are left out of the dict.

    The algorithm:

    1. Compute the IoU of every (det, gt) pair.
    2. Repeatedly select the highest-IoU unmatched pair, register it,
       and exclude both endpoints from further consideration.
    3. Stop when every remaining pair falls below ``iou_threshold``.

    Globally greedy: the highest-IoU pair anywhere is taken first.  This
    is the single matcher used by every evaluation arm in this work, so
    that a difference between arms cannot come from the assignment.  For
    crowded scenes a Hungarian assignment yields identical results when
    the IoU values are well separated.
    """
    if iou_threshold <= 0.0 or iou_threshold > 1.0:
        raise ValueError(f"iou_threshold must be in (0, 1], got {iou_threshold}.")

    n_det = len(detected_bboxes)
    n_gt = len(gt_bboxes)
    if n_det == 0 or n_gt == 0:
        return {}

    iou_grid = [
        [_iou_pair(detected_bboxes[i], gt_bboxes[j]) for j in range(n_gt)]
        for i in range(n_det)
    ]

    used_det: set = set()
    used_gt: set = set()
    matches: Dict[int, int] = {}

    while True:
        best_iou = iou_threshold
        best_pair = None
        for i in range(n_det):
            if i in used_det:
                continue
            row = iou_grid[i]
            for j in range(n_gt):
                if j in used_gt:
                    continue
                if row[j] >= best_iou:
                    # Strictly-greater on subsequent iterations would
                    # break ties via row order; we use >= and the
                    # implicit numeric ordering for determinism.
                    if row[j] > best_iou or best_pair is None:
                        best_iou = row[j]
                        best_pair = (i, j)
        if best_pair is None:
            break
        i, j = best_pair
        matches[i] = j
        used_det.add(i)
        used_gt.add(j)

    return matches
