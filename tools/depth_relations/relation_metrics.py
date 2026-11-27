"""Per-relation precision / recall / F1 evaluator.

The evaluator is detector-agnostic: it consumes whatever the method
emits as ``RelationEdge`` and compares against an oracle
``RelationEdge`` set, mediated by a detection-to-GT match dict produced
by :func:`matching.match_detected_to_gt`.

Per-relation breakdown: each of the 13 typed labels gets its own
(TP, FP, FN, P, R, F1) tuple.  The
aggregator merges per-sample tallies before computing rates so that
small samples do not bias the averages (micro-averaging across
samples).

Notes
-----
* "TP" is defined as: a predicted edge ``(src_det, label, dst_det)``
  where both endpoints map to GT objects via ``detected_to_gt`` AND
  the oracle contains an edge ``(src_gt, label, dst_gt)`` for the
  same label and the same GT pair.
* "FP" is a predicted edge with both endpoints matched but the oracle
  has no corresponding label for the GT pair.  Predicted edges with
  unmatched endpoints are *not* scored: they are detector errors,
  measured separately by the detector benchmark.
* "FN" is an oracle edge (covering a GT pair both of whose endpoints
  appear in ``detected_to_gt``) for which the prediction did not
  produce the corresponding label.
* Oracle pairs whose GT objects are not detected at all (no entry in
  ``detected_to_gt``) are also excluded; again, missing detections
  are scored separately by the detector benchmark.

This is an oracle-matched protocol in the spirit of PredCls: relation
quality is measured only where object localisation succeeded, so that
the score reflects the reasoning stage rather than the detector's
verbosity.  It is not the Visual Genome SGG protocol, which ranks
triplets by confidence and scores Recall@K; there, a triplet with an
unmatched box still consumes a slot in the top-K budget.  The choice is
stated here because it determines what the reported numbers mean: every
evaluation arm in this work uses it, and comparisons against numbers
produced under a different convention are not meaningful.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

from cognitus_spatial.relations import (
    ALL_PREDICATE_LABELS,
    SYMMETRIC_PREDICATE_LABELS,
    RelationEdge,
)


def _pair_key(label: str, a: int, b: int) -> Tuple[int, int]:
    """Comparison key for one relation instance.

    Asymmetric labels keep their direction.  Symmetric labels are stored
    once per unordered pair, so the key is order-independent; otherwise
    the prediction side and the oracle side, which choose their
    representative in different index spaces, would never agree.
    """
    if label in SYMMETRIC_PREDICATE_LABELS:
        return (a, b) if a <= b else (b, a)
    return (a, b)


@dataclass
class RelationCounts:
    """Per-relation tally used during aggregation."""

    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, other: "RelationCounts") -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn

    def to_metrics(self) -> Dict[str, float]:
        precision = self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 0.0
        recall = self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2.0 * precision * recall / (precision + recall)
        return {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "tp": int(self.tp),
            "fp": int(self.fp),
            "fn": int(self.fn),
        }


class RelationEvaluator:
    """Per-relation precision / recall / F1 evaluator.

    Usage
    -----
    >>> ev = RelationEvaluator()
    >>> per_sample = []
    >>> for sample, predicted, oracle in iterator:
    ...     match = match_detected_to_gt(...)
    ...     per_sample.append(ev.evaluate(predicted, oracle, match))
    >>> aggregated = ev.aggregate(per_sample)
    """

    def __init__(self, labels: Optional[Sequence[str]] = None):
        self.labels: Tuple[str, ...] = tuple(labels) if labels else tuple(ALL_PREDICATE_LABELS)

    # -- per-sample evaluation --------------------------------------------

    def evaluate(
        self,
        predicted: Iterable[RelationEdge],
        oracle: Iterable[RelationEdge],
        detected_to_gt: Mapping[int, int],
    ) -> Dict[str, Dict[str, float]]:
        """Evaluate one (detected, oracle, match) triplet.

        Returns a dict ``{label: {precision, recall, f1, tp, fp, fn}}``
        covering every label in :attr:`labels`.  Labels that did not
        appear at all in either ``predicted`` or ``oracle`` still get
        a zero-filled entry so the downstream aggregator has a stable
        schema.
        """
        counts = self._counts_for_sample(predicted, oracle, detected_to_gt)
        return {
            label: counts.get(label, RelationCounts()).to_metrics()
            for label in self.labels
        }

    def evaluate_counts(
        self,
        predicted: Iterable[RelationEdge],
        oracle: Iterable[RelationEdge],
        detected_to_gt: Mapping[int, int],
    ) -> Dict[str, RelationCounts]:
        """Variant of :meth:`evaluate` that returns the raw tallies.

        Useful when the caller wants to aggregate manually.
        """
        return self._counts_for_sample(predicted, oracle, detected_to_gt)

    # -- batch aggregation ------------------------------------------------

    def aggregate(
        self, per_sample_results: Sequence[Dict[str, Dict[str, float]]],
    ) -> Dict[str, Dict[str, float]]:
        """Merge per-sample dicts into a single per-label tally.

        The merge re-derives precision / recall / F1 from the summed
        TP / FP / FN to avoid the precision-of-precision pitfall.
        """
        totals: Dict[str, RelationCounts] = {label: RelationCounts() for label in self.labels}
        for sample_metrics in per_sample_results:
            for label, m in sample_metrics.items():
                if label not in totals:
                    totals[label] = RelationCounts()
                totals[label].tp += int(m.get("tp", 0))
                totals[label].fp += int(m.get("fp", 0))
                totals[label].fn += int(m.get("fn", 0))
        return {label: counts.to_metrics() for label, counts in totals.items()}

    def aggregate_from_counts(
        self, per_sample_counts: Sequence[Dict[str, RelationCounts]],
    ) -> Dict[str, Dict[str, float]]:
        """Same as :meth:`aggregate` but operates on raw count dicts."""
        totals: Dict[str, RelationCounts] = {label: RelationCounts() for label in self.labels}
        for sample_counts in per_sample_counts:
            for label, counts in sample_counts.items():
                if label not in totals:
                    totals[label] = RelationCounts()
                totals[label].add(counts)
        return {label: counts.to_metrics() for label, counts in totals.items()}

    # -- core counting ----------------------------------------------------

    def _counts_for_sample(
        self,
        predicted: Iterable[RelationEdge],
        oracle: Iterable[RelationEdge],
        detected_to_gt: Mapping[int, int],
    ) -> Dict[str, RelationCounts]:
        """Compute (TP, FP, FN) per label for a single image.

        We project both predicted and oracle edges onto the GT-pair
        space ``(gt_src, gt_dst, label)`` using ``detected_to_gt``.
        Predicted edges whose endpoints are not both matched are
        skipped.  Oracle edges over GT objects that no detection
        matched are likewise excluded: they are detector misses, not
        relation misses.
        """
        # Predicted set: project to GT-pair space.
        #
        # Symmetric predicates are emitted once per unordered pair, and the
        # method picks the representative by *detection* index while the
        # oracle picks it by *ground-truth* index.  Those two orderings are
        # unrelated, so comparing the ordered tuples directly would lose
        # roughly half of the matches for every symmetric label.  Both sides are
        # therefore canonicalised to the sorted pair before comparison.
        predicted_set: Dict[str, set] = {label: set() for label in self.labels}
        for edge in predicted:
            label = edge.label
            if label not in predicted_set:
                # Labels outside the evaluated set are skipped: the scope
                # is the method's typed predicate set.
                continue
            src_gt = detected_to_gt.get(edge.src_idx)
            dst_gt = detected_to_gt.get(edge.dst_idx)
            if src_gt is None or dst_gt is None:
                continue
            predicted_set[label].add(_pair_key(label, src_gt, dst_gt))

        # Oracle set: which GT objects are "in scope" for this sample?
        in_scope_gt = set(detected_to_gt.values())
        oracle_set: Dict[str, set] = {label: set() for label in self.labels}
        for edge in oracle:
            label = edge.label
            if label not in oracle_set:
                continue
            if edge.src_idx not in in_scope_gt or edge.dst_idx not in in_scope_gt:
                # Oracle edge over an undetected GT object: skipped.
                continue
            oracle_set[label].add(
                _pair_key(label, edge.src_idx, edge.dst_idx)
            )

        out: Dict[str, RelationCounts] = {}
        for label in self.labels:
            pred = predicted_set.get(label, set())
            ora = oracle_set.get(label, set())
            tp = len(pred & ora)
            fp = len(pred - ora)
            fn = len(ora - pred)
            out[label] = RelationCounts(tp=tp, fp=fp, fn=fn)
        return out

    # -- helpers ----------------------------------------------------------

    @staticmethod
    def macro_f1(metrics: Mapping[str, Mapping[str, float]]) -> float:
        """Compute the unweighted macro F1 across all labels."""
        labels = [label for label in metrics if "f1" in metrics[label]]
        if not labels:
            return 0.0
        total = sum(float(metrics[label]["f1"]) for label in labels)
        return total / float(len(labels))

    @staticmethod
    def macro_precision(metrics: Mapping[str, Mapping[str, float]]) -> float:
        labels = [label for label in metrics if "precision" in metrics[label]]
        if not labels:
            return 0.0
        return sum(float(metrics[label]["precision"]) for label in labels) / float(len(labels))

    @staticmethod
    def precision_floor_violations(
        metrics: Mapping[str, Mapping[str, float]],
        precision_floor: float,
    ) -> Dict[str, float]:
        """Return the {label: shortfall} dict for labels below the floor.

        Helper for the calibration objective, which penalises every label
        whose precision falls below the floor.
        """
        out: Dict[str, float] = {}
        for label, m in metrics.items():
            p = float(m.get("precision", 0.0))
            if not math.isfinite(p):
                p = 0.0
            short = max(0.0, precision_floor - p)
            if short > 0:
                out[label] = short
        return out
