"""Score one cell (dataset, detector, configuration) on the test split (Tables 5, 6, 7;
Fig. 2).

    python tools/depth_relations/evaluate.py --dataset nyu_v2 --dataset-root <nyu> --detector faster_rcnn \\
        --variant full --thresholds <cal>/nyu_v2/full/calibrated_thresholds.json \\
        --oracle-thresholds <cal>/nyu_v2/full/calibrated_thresholds.json --num-test-images 200 \\
        --output <out>/eval/nyu_v2/faster_rcnn/full

1. The test split is the 90 % complement of the calibration split (same seed).  Its shuffled order is cut into
   ``--n-replicates`` disjoint blocks of ``--num-test-images`` frames; the spread across blocks is the
   uncertainty the paper reports (every +- value).
2. Each block runs through the detector, the platform's pipeline under ``--variant`` and the reference.  The
   reference is the full framework at the thresholds of ``--oracle-thresholds`` (the full framework's fitted
   values for every configuration), so all three configurations are scored against one fixed definition.
3. Per block: per-relation counts, precision, recall and F1 on the matched pairs, the macro F1 over the
   relations with reference instances in that block, a bootstrap of the frames (``--n-boot`` resamples from the
   fixed root entropy :data:`BOOTSTRAP_SEEDS`), and ``on`` against the physical support reference.
4. Across blocks: mean and standard deviation of the macro F1 and of every relation's F1.

Writes ``results.json``, which also holds the per-frame count matrices from which every statistic can be
rebuilt.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cognitus_spatial.relations import ALL_PREDICATE_LABELS, on_2d  # noqa: E402

from common import (  # noqa: E402
    CALIBRATION_FRACTION, DATASETS, SPLIT_SEED, calibration_split, load_calibrated_thresholds, load_dataset,
    run_pipeline,
)
from detector_adapter import make_detector_adapter  # noqa: E402
from relation_metrics import RelationEvaluator  # noqa: E402
from support_reference import score_on_against_support  # noqa: E402
from variants import FULL, MEDIAN, VARIANTS, EvalConfig, config_for  # noqa: E402

logger = logging.getLogger("evaluate")

BOOTSTRAP_SEEDS: Tuple[int, ...] = (42, 123, 2024, 7, 99)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--detector", required=True, help="ssd300 / yolov8s / faster_rcnn / gt_boxes")
    parser.add_argument("--variant", default=FULL, choices=VARIANTS)
    parser.add_argument("--thresholds", required=True, help="calibrated_thresholds.json of the cell's configuration")
    parser.add_argument("--oracle-variant", default=FULL, choices=(FULL, MEDIAN, "same"),
                        help="the configuration that defines the reference (same: the one under test)")
    parser.add_argument("--oracle-thresholds", default=None,
                        help="thresholds of the reference (default: --thresholds, right only when the cell under "
                             "test is itself the reference)")
    parser.add_argument("--calibration-fraction", type=float, default=CALIBRATION_FRACTION)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED, help="split seed (as in the calibration)")
    parser.add_argument("--n-replicates", type=int, default=3, help="disjoint test blocks")
    parser.add_argument("--num-test-images", type=int, default=None, help="frames per block (default: all)")
    parser.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples per block")
    parser.add_argument("--output", required=True, help="output directory")
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Counts, bootstrap and summaries
# ---------------------------------------------------------------------------


def per_sample_metrics(sample_results) -> List[Dict[str, Dict[str, float]]]:
    evaluator = RelationEvaluator()
    return [evaluator.evaluate(s.predicted, s.oracle, s.detected_to_gt) for s in sample_results]


def _counts_array(per_sample: Sequence[Dict[str, Dict[str, float]]], labels: Sequence[str]) -> np.ndarray:
    """Per-frame (tp, fp, fn) counts as an ``(n, n_labels, 3)`` array."""
    arr = np.zeros((len(per_sample), len(labels), 3), dtype=np.int64)
    for i, sample in enumerate(per_sample):
        for j, lab in enumerate(labels):
            m = sample.get(lab)
            if m is None:
                continue
            arr[i, j, 0] = int(m.get("tp", 0))
            arr[i, j, 1] = int(m.get("fp", 0))
            arr[i, j, 2] = int(m.get("fn", 0))
    return arr


def _metrics_from_counts(totals: np.ndarray, labels: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """Per-label precision, recall and F1 from an ``(n_labels, 3)`` count matrix."""
    tp = totals[:, 0].astype(np.float64)
    fp = totals[:, 1].astype(np.float64)
    fn = totals[:, 2].astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        recall = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        denom = precision + recall
        f1 = np.where(denom > 0, 2.0 * precision * recall / denom, 0.0)
    return {lab: {"precision": float(precision[j]), "recall": float(recall[j]), "f1": float(f1[j]),
                  "tp": int(totals[j, 0]), "fp": int(totals[j, 1]), "fn": int(totals[j, 2])}
            for j, lab in enumerate(labels)}


def bootstrap_metrics(per_sample: Sequence[Dict[str, Dict[str, float]]], n_boot: int,
                      seeds: Sequence[int]) -> List[Dict[str, Dict[str, float]]]:
    """``n_boot`` resamples of the frames with replacement, each from its own stream spawned from ``seeds``.

    The resampling sums integer count arrays, which gives the same numbers as aggregating the per-frame
    dictionaries.
    """
    n = len(per_sample)
    if n == 0:
        return []
    labels = list(ALL_PREDICATE_LABELS)
    counts = _counts_array(per_sample, labels)
    out: List[Dict[str, Dict[str, float]]] = []
    for child in np.random.SeedSequence(list(seeds)).spawn(n_boot):
        idx = np.random.default_rng(child).integers(0, n, size=n)
        out.append(_metrics_from_counts(counts[idx].sum(axis=0), labels))
    return out


def test_blocks(test_indices: Sequence[int], block_size: int, n_blocks: int) -> List[List[int]]:
    """Consecutive disjoint blocks of the shuffled test pool (each an independent random draw), each sorted."""
    blocks: List[List[int]] = []
    for b in range(n_blocks):
        chunk = list(test_indices[b * block_size:(b + 1) * block_size])
        if len(chunk) < max(2, block_size // 2):
            break
        blocks.append(sorted(chunk))
    return blocks


def label_support(base_per_sample: Sequence[Dict[str, Dict[str, float]]]) -> Dict[str, float]:
    """Reference instances per label on the block itself: the one definition of whether a label is scored."""
    if not base_per_sample:
        return {}
    aggregated = RelationEvaluator().aggregate(list(base_per_sample))
    return {label: float(m.get("tp", 0.0)) + float(m.get("fn", 0.0)) for label, m in aggregated.items()}


def summarise_bootstrap(bootstrap_results: Sequence[Dict[str, Dict[str, float]]],
                        support_by_label: Dict[str, float], metric_key: str = "f1") -> Dict[str, Dict[str, float]]:
    """Mean, standard deviation and 95 % percentile interval of one metric per relation over the resamples.

    Whether a relation is defined is decided on the block (``support_by_label``), never on a resample: a resample
    can miss a rare relation by chance.  The per-resample support is reported for context.
    """
    if not bootstrap_results:
        return {}
    out: Dict[str, Dict[str, float]] = {}
    for label in bootstrap_results[0].keys():
        values = np.array([float(r[label].get(metric_key, 0.0)) for r in bootstrap_results], dtype=np.float64)
        if values.size == 0:
            continue
        support = np.array([float(r[label].get("tp", 0.0)) + float(r[label].get("fn", 0.0))
                            for r in bootstrap_results], dtype=np.float64)
        out[label] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if values.size >= 2 else 0.0,
            "ci95_lo": float(np.percentile(values, 2.5)),
            "ci95_hi": float(np.percentile(values, 97.5)),
            "n": int(values.size),
            "support_mean": float(support.mean()),
            "support_min": float(support.min()),
            "support": float(support_by_label.get(label, 0.0)),
            "defined": bool(support_by_label.get(label, 0.0) > 0),
        }
    return out


def macro_summary(bootstrap_results: Sequence[Dict[str, Dict[str, float]]], support_by_label: Dict[str, float],
                  metric_key: str = "f1") -> Dict[str, Any]:
    """The macro score recomputed inside each resample, over the fixed set of relations defined on the block.

    A defined relation that one resample happens to miss contributes that resample's F1 (0.0): part of the
    resampling variance.
    """
    if not bootstrap_results:
        return {}
    labels = [lab for lab in bootstrap_results[0].keys() if support_by_label.get(lab, 0.0) > 0]
    if not labels:
        return {}
    values = np.asarray([sum(float(run[lab].get(metric_key, 0.0)) for lab in labels) / len(labels)
                         for run in bootstrap_results], dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if values.size >= 2 else 0.0,
        "ci95_lo": float(np.percentile(values, 2.5)),
        "ci95_hi": float(np.percentile(values, 97.5)),
        "n": int(values.size),
        "labels": labels,
        "n_labels_used": len(labels),
        "n_labels_total": len(bootstrap_results[0]),
    }


def plugin_macro(base_per_sample: Sequence[Dict[str, Dict[str, float]]], metric_key: str = "f1") -> Dict[str, Any]:
    """The point estimate on the block itself: per-relation values, the macro over the defined relations, and the
    pooled (micro) scores, which also charge false positives of relations without reference instances."""
    if not base_per_sample:
        return {}
    aggregated = RelationEvaluator().aggregate(list(base_per_sample))
    per_label = {label: {"value": float(m.get(metric_key, 0.0)),
                         "support": float(m.get("tp", 0.0)) + float(m.get("fn", 0.0))}
                 for label, m in aggregated.items()}
    defined = [v["value"] for v in per_label.values() if v["support"] > 0]
    tp = sum(float(m.get("tp", 0.0)) for m in aggregated.values())
    fp = sum(float(m.get("fp", 0.0)) for m in aggregated.values())
    fn = sum(float(m.get("fn", 0.0)) for m in aggregated.values())
    micro_p = tp / (tp + fp) if (tp + fp) else 0.0
    micro_r = tp / (tp + fn) if (tp + fn) else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) else 0.0
    return {
        "per_label": per_label,
        "macro": (sum(defined) / len(defined)) if defined else 0.0,
        "n_labels_used": len(defined),
        "n_labels_total": len(per_label),
        "micro_f1": micro_f1,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "pooled_tp": tp, "pooled_fp": fp, "pooled_fn": fn,
    }


# ---------------------------------------------------------------------------
# on against the physical support reference
# ---------------------------------------------------------------------------


def support_counts(sample_results, config: EvalConfig) -> Dict[str, Any]:
    """``on`` against the physical support reference for one block: per-frame (TP, FP, FN) of the predicted
    ``on`` pairs, the frames the reference covers, how many matched support pairs the image-plane contact rule can
    reach on the detected boxes (the ceiling of any rule built on it), and the reference relation set's own
    agreement with the support reference."""
    per_frame: List[Tuple[int, int, int]] = []
    covered = reachable = matched_support = 0
    o_tp = o_fp = o_fn = 0
    for s in sample_results:
        ref = s.support_reference
        if ref is None:
            continue
        covered += 1
        to_gt = s.detected_to_gt
        predicted = {(to_gt[e.src_idx], to_gt[e.dst_idx]) for e in s.predicted
                     if e.label == "on_refined" and e.src_idx in to_gt and e.dst_idx in to_gt}
        per_frame.append(score_on_against_support(predicted, ref, set(to_gt.values())))
        det_of = {g: d for d, g in to_gt.items()}
        for a, b in ref.pairs:
            if a in det_of and b in det_of:
                matched_support += 1
                reachable += bool(on_2d(None, None, s.detected_bboxes[det_of[a]], s.detected_bboxes[det_of[b]],
                                        config))
        oracle = {(e.src_idx, e.dst_idx) for e in s.oracle
                  if e.label == "on_refined" and ref.decided(e.src_idx, e.dst_idx)}
        o_tp += len(oracle & ref.pairs)
        o_fp += len(oracle - ref.pairs)
        o_fn += len(ref.pairs - oracle)
    return {"per_frame": per_frame, "frames_covered": covered, "frames": len(sample_results),
            "matched_support_pairs": matched_support, "reachable_by_image_rule": reachable,
            "oracle_counts": [o_tp, o_fp, o_fn]}


def _prf(tp: int, fp: int, fn: int) -> Dict[str, Optional[float]]:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if (p is not None and r is not None) else None)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f}


def support_summary(blocks: List[Dict[str, Any]], n_boot: int) -> Dict[str, Any]:
    """Per-block and across-block ``on`` scores against the physical support reference."""
    reps = []
    for b in blocks:
        counts = np.asarray(b["per_frame"], dtype=np.int64).reshape(-1, 3)
        point = _prf(*(int(v) for v in counts.sum(axis=0)))
        boot = []
        if len(counts):
            for child in np.random.SeedSequence(list(BOOTSTRAP_SEEDS)).spawn(n_boot):
                idx = np.random.default_rng(child).integers(0, len(counts), size=len(counts))
                f1 = _prf(*(int(v) for v in counts[idx].sum(axis=0)))["f1"]
                if f1 is not None:
                    boot.append(f1)
        reps.append({
            **point,
            "f1_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))] if boot else None,
            "frames_covered": b["frames_covered"], "frames": b["frames"],
            "matched_support_pairs": b["matched_support_pairs"],
            "reachable_by_image_rule": b["reachable_by_image_rule"],
            "oracle_vs_reference": _prf(*b["oracle_counts"]),
        })
    across = {}
    for key in ("precision", "recall", "f1"):
        vals = np.asarray([r[key] for r in reps if r[key] is not None], dtype=np.float64)
        across[key] = {"mean": float(vals.mean()) if vals.size else None,
                       "std": float(vals.std(ddof=1)) if vals.size >= 2 else None,
                       "values": [float(v) for v in vals]}
    return {"replicates": reps, "across_replicates": across}


def _count_rows(per_sample: Sequence[Dict[str, Dict[str, float]]]) -> List[Dict[str, List[int]]]:
    return [{lab: [int(m[lab]["tp"]), int(m[lab]["fp"]), int(m[lab]["fn"])] for lab in ALL_PREDICATE_LABELS}
            for m in per_sample]


# ---------------------------------------------------------------------------
# One cell
# ---------------------------------------------------------------------------


def evaluate(args: argparse.Namespace) -> Dict[str, Any]:
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    thresholds_path = Path(args.thresholds).expanduser().resolve()
    if not thresholds_path.is_file():
        raise FileNotFoundError(f"Thresholds file not found: {thresholds_path}.  Run calibrate.py first.")
    thresholds = load_calibrated_thresholds(thresholds_path)
    config = config_for(args.variant, thresholds)
    logger.info("Thresholds %s (variant %s)", thresholds, args.variant)

    loader = load_dataset(args.dataset, args.dataset_root)
    _, test_indices = calibration_split(len(loader), calibration_fraction=args.calibration_fraction, seed=args.seed)
    block_size = args.num_test_images if args.num_test_images is not None else len(test_indices)
    blocks = test_blocks(test_indices, block_size, max(1, args.n_replicates))
    if not blocks:
        raise RuntimeError("The test pool is too small for one block; check the dataset root.")
    logger.info("Test pool %d frames -> %d disjoint block(s) of %d frames", len(test_indices), len(blocks),
                len(blocks[0]))

    detector = make_detector_adapter(args.detector)
    if args.oracle_variant == "same":
        oracle_config, oracle_thresholds = config, thresholds
    else:
        if args.oracle_thresholds:
            oracle_path = Path(args.oracle_thresholds).expanduser().resolve()
            if not oracle_path.is_file():
                raise SystemExit(f"Oracle thresholds file not found: {oracle_path}.")
            oracle_thresholds = load_calibrated_thresholds(oracle_path)
        else:
            oracle_thresholds = thresholds
        oracle_config = config_for(args.oracle_variant, oracle_thresholds)

    replicates: List[Dict[str, Any]] = []
    per_sample_by_replicate: List[List[Dict[str, Dict[str, float]]]] = []
    support_blocks: List[Dict[str, Any]] = []
    for r, block in enumerate(blocks):
        res = run_pipeline([loader[i] for i in block], config, detector, oracle_config=oracle_config,
                           with_support_reference=True)
        support_blocks.append(support_counts(res, config))
        per_sample = per_sample_metrics(res)
        per_sample_by_replicate.append(per_sample)
        rep_support = label_support(per_sample)
        rep_boot = bootstrap_metrics(per_sample, n_boot=args.n_boot, seeds=BOOTSTRAP_SEEDS)
        replicates.append({
            "replicate": r,
            "n_samples": len(block),
            "label_support": rep_support,
            "point_estimate": plugin_macro(per_sample, metric_key="f1"),
            "f1_summary": summarise_bootstrap(rep_boot, rep_support, "f1"),
            "macro_f1": macro_summary(rep_boot, rep_support, "f1"),
            "per_sample_counts": _count_rows(per_sample),
        })
        logger.info("  block %d: macro F1 = %.4f over %d defined relations", r,
                    replicates[-1]["point_estimate"]["macro"], replicates[-1]["point_estimate"]["n_labels_used"])

    # The first block also gets the per-relation bootstrap summaries; the spread across blocks below is the
    # repeatability the paper reports.
    base_per_sample = per_sample_by_replicate[0]
    bootstrap_runs = bootstrap_metrics(base_per_sample, n_boot=args.n_boot, seeds=BOOTSTRAP_SEEDS)
    support = label_support(base_per_sample)

    across: Dict[str, Any] = {}
    if len(replicates) >= 2:
        macro_vals = np.asarray([rep["point_estimate"]["macro"] for rep in replicates], dtype=np.float64)
        across["macro_f1"] = {"mean": float(macro_vals.mean()), "std": float(macro_vals.std(ddof=1)),
                              "values": [float(v) for v in macro_vals], "n_replicates": int(macro_vals.size)}
        per_label: Dict[str, Any] = {}
        for lab in ALL_PREDICATE_LABELS:
            vals, sups = [], []
            for rep in replicates:
                if rep["label_support"].get(lab, 0.0) > 0:
                    vals.append(rep["point_estimate"]["per_label"][lab]["value"])
                sups.append(rep["label_support"].get(lab, 0.0))
            arr = np.asarray(vals, dtype=np.float64)
            per_label[lab] = {
                "mean": float(arr.mean()) if arr.size else None,
                "std": float(arr.std(ddof=1)) if arr.size >= 2 else None,
                "n_replicates_defined": int(arr.size),
                "support_per_replicate": [float(x) for x in sups],
                "support_total": float(sum(sups)),
            }
        across["per_relation"] = per_label

    payload: Dict[str, Any] = {
        "dataset": args.dataset,
        "detector": detector.name(),
        "variant": args.variant,
        "n_test_samples": len(blocks[0]),
        "n_boot": args.n_boot,
        "bootstrap_seed_entropy": list(BOOTSTRAP_SEEDS),
        "calibrated_thresholds": thresholds,
        "support_reference": support_summary(support_blocks, args.n_boot),
        "oracle_variant": args.oracle_variant,
        "oracle_thresholds": oracle_thresholds,
        "f1_summary": summarise_bootstrap(bootstrap_runs, support, "f1"),
        "precision_summary": summarise_bootstrap(bootstrap_runs, support, "precision"),
        "recall_summary": summarise_bootstrap(bootstrap_runs, support, "recall"),
        "macro_f1": macro_summary(bootstrap_runs, support, "f1"),
        "point_estimate": plugin_macro(base_per_sample, metric_key="f1"),
        "label_support": support,
        "n_replicates": len(replicates),
        "across_replicates": across,
        "replicates": replicates,
        "per_sample_counts": _count_rows(base_per_sample),
    }
    out_path = output_dir / "results.json"
    out_path.write_text(json.dumps(payload, indent=2))
    logger.info("Wrote %s", out_path)
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
    payload = evaluate(args)
    across = payload["across_replicates"].get("macro_f1")
    if across:
        print(f"{payload['dataset']} / {payload['detector']} / {payload['variant']}: macro F1 "
              f"{across['mean']:.3f} +- {across['std']:.3f} over {across['n_replicates']} blocks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
