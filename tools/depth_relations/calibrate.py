"""Fit the six depth and quality thresholds of one configuration on the calibration split (Table 4).

    python tools/depth_relations/calibrate.py --dataset nyu_v2 --dataset-root <nyu> --variant full \\
        --num-calib-images 150 --output <out>/calibration/nyu_v2/full

1. Split the corpus once, 10 % calibration and 90 % test, with the fixed seed (:func:`common.calibration_split`),
   and keep the first ``--num-calib-images`` calibration frames.
2. Run the pipeline on the annotated boxes (detector ``gt_boxes``) and score it against the reference built at
   the default thresholds of Table 2 with the full framework, for both variants: the median variant
   approximates the same definition, so it is fitted to recover it.
3. Sweep each threshold over its grid (:data:`common.THRESHOLD_RANGES`) with the others at their defaults,
   scoring the objective of Eq. (12) (:func:`common.balanced_objective`, precision floor 0.40,
   kappa 1.0) over the relations that have reference instances at the defaults; take each best value.
4. Refine the four metric depth thresholds by coordinate descent (two passes at most).

The image-plane thresholds are never fitted.  ``sigma_max`` has no effect in the median variant (its dispersion
is zero) and is not swept there.  Writes ``calibrated_thresholds.json`` (the fitted values, the objective before
and after, which values lie at an end of their grid) and ``sweep_log.json`` (every evaluation of the search).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CALIBRATION_FRACTION, DATASETS, METRIC_DEPTH_THRESHOLDS, QUALITY_THRESHOLDS, SPLIT_SEED, THRESHOLD_RANGES,
    balanced_objective, calibration_split, cap_indices, load_dataset, scores_for_config, supported_labels,
    with_threshold,
)
from detector_adapter import make_detector_adapter  # noqa: E402
from variants import FITTED, FULL, MEDIAN, EvalConfig, config_for  # noqa: E402

logger = logging.getLogger("calibrate")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--detector", default="gt_boxes",
                        help="gt_boxes (the paper), or ssd300 / yolov8s / faster_rcnn")
    parser.add_argument("--variant", default=FULL, choices=(FULL, MEDIAN))
    parser.add_argument("--calibration-fraction", type=float, default=CALIBRATION_FRACTION)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED, help="split seed")
    parser.add_argument("--precision-floor", type=float, default=0.40, help="P* of Eq. (12)")
    parser.add_argument("--kappa", type=float, default=1.0, help="penalty weight of Eq. (12)")
    parser.add_argument("--coordinate-descent-iters", type=int, default=2,
                        help="refinement passes over the four metric depth thresholds")
    parser.add_argument("--num-calib-images", type=int, default=None,
                        help="the first N frames of the calibration split (default: all of them)")
    parser.add_argument("--output", required=True, help="output directory")
    return parser.parse_args(argv)


def _record_sweep_step(config: EvalConfig, samples, detector, name: str, value: float, precision_floor: float,
                       kappa: float, label_set: Optional[Sequence[str]] = None,
                       oracle_config: Optional[EvalConfig] = None) -> Dict[str, Any]:
    cfg = with_threshold(config, name, value)
    metrics = scores_for_config(samples, cfg, detector, oracle_config=oracle_config)
    obj = balanced_objective(metrics, precision_floor=precision_floor, kappa=kappa, label_set=label_set)
    return {"name": name, "value": float(value), "objective": float(obj), "metrics": metrics}


def univariate_sweep(base_config: EvalConfig, samples, detector, name: str, precision_floor: float, kappa: float,
                     label_set: Optional[Sequence[str]] = None,
                     oracle_config: Optional[EvalConfig] = None) -> Tuple[float, List[Dict[str, Any]]]:
    """Sweep one threshold over its grid; returns ``(best_value, log)`` (the first value wins a tie)."""
    log: List[Dict[str, Any]] = []
    best_value = getattr(base_config, name)
    best_obj = float("-inf")
    for value in THRESHOLD_RANGES[name]:
        rec = _record_sweep_step(base_config, samples, detector, name, value, precision_floor, kappa,
                                 label_set=label_set, oracle_config=oracle_config)
        log.append(rec)
        if rec["objective"] > best_obj:
            best_obj = rec["objective"]
            best_value = float(value)
    return best_value, log


def coordinate_descent(base_config: EvalConfig, samples, detector, names: Sequence[str], precision_floor: float,
                       kappa: float, max_iters: int, label_set: Optional[Sequence[str]] = None,
                       oracle_config: Optional[EvalConfig] = None) -> Tuple[EvalConfig, List[Dict[str, Any]]]:
    """Coordinate descent over ``names``: a threshold moves only when the objective rises."""
    cfg = base_config
    log: List[Dict[str, Any]] = []
    best_obj = balanced_objective(scores_for_config(samples, cfg, detector, oracle_config=oracle_config),
                                  precision_floor=precision_floor, kappa=kappa, label_set=label_set)
    for iteration in range(max_iters):
        improved = False
        for name in names:
            best_value, sub_log = univariate_sweep(cfg, samples, detector, name=name,
                                                   precision_floor=precision_floor, kappa=kappa,
                                                   label_set=label_set, oracle_config=oracle_config)
            for entry in sub_log:
                entry["iteration"] = iteration
            log.extend(sub_log)
            cfg_candidate = with_threshold(cfg, name, best_value)
            metrics = scores_for_config(samples, cfg_candidate, detector, oracle_config=oracle_config)
            obj = balanced_objective(metrics, precision_floor=precision_floor, kappa=kappa, label_set=label_set)
            if obj > best_obj + 1e-9:
                cfg = cfg_candidate
                best_obj = obj
                improved = True
                logger.info("CD iter %d: %s -> %.4f (obj=%.4f)", iteration, name, best_value, obj)
        if not improved:
            break
    return cfg, log


def calibrate(args: argparse.Namespace) -> Dict[str, Any]:
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    loader = load_dataset(args.dataset, args.dataset_root)
    logger.info("Loaded %d frames of %s", len(loader), args.dataset)

    cal_indices, _ = calibration_split(len(loader), calibration_fraction=args.calibration_fraction, seed=args.seed)
    cal_indices = cap_indices(cal_indices, args.num_calib_images)
    if not cal_indices:
        raise RuntimeError("The calibration split is empty; check the dataset root.")
    cal_samples = [loader[i] for i in cal_indices]
    logger.info("Calibration split: %d frames (indices=%s)", len(cal_samples), cal_indices)

    detector = make_detector_adapter(args.detector)
    base_config = config_for(args.variant)
    oracle_config = config_for(FULL)
    initial_metrics = scores_for_config(cal_samples, base_config, detector, oracle_config=oracle_config)
    # The relations averaged over are fixed here, at the defaults, for the whole search.
    objective_labels = supported_labels(initial_metrics)
    logger.info("Objective averages over %d relations: %s", len(objective_labels), ", ".join(objective_labels))
    initial_obj = balanced_objective(initial_metrics, precision_floor=args.precision_floor, kappa=args.kappa,
                                     label_set=objective_labels)
    logger.info("Initial objective J = %.4f", initial_obj)

    full_sweep_log: List[Dict[str, Any]] = []
    best_per_threshold: Dict[str, float] = {}
    inert = ("sigma_max",) if args.variant == MEDIAN else ()
    sweep_names = [n for n in (*METRIC_DEPTH_THRESHOLDS, *QUALITY_THRESHOLDS) if n not in inert]
    for name in sweep_names:
        best_value, sweep_log = univariate_sweep(base_config, cal_samples, detector, name,
                                                 precision_floor=args.precision_floor, kappa=args.kappa,
                                                 label_set=objective_labels, oracle_config=oracle_config)
        full_sweep_log.extend(sweep_log)
        best_per_threshold[name] = best_value
        logger.info("Univariate sweep %s -> best=%g", name, best_value)

    cd_config = base_config
    for name, value in best_per_threshold.items():
        cd_config = with_threshold(cd_config, name, value)
    cd_config, cd_log = coordinate_descent(cd_config, cal_samples, detector, names=METRIC_DEPTH_THRESHOLDS,
                                           precision_floor=args.precision_floor, kappa=args.kappa,
                                           max_iters=args.coordinate_descent_iters, label_set=objective_labels,
                                           oracle_config=oracle_config)
    full_sweep_log.extend(cd_log)

    final_metrics = scores_for_config(cal_samples, cd_config, detector, oracle_config=oracle_config)
    final_obj = balanced_objective(final_metrics, precision_floor=args.precision_floor, kappa=args.kappa,
                                   label_set=objective_labels)
    logger.info("Final objective J = %.4f (was %.4f at defaults)", final_obj, initial_obj)

    payload = {
        "dataset": args.dataset,
        "detector": detector.name(),
        "variant": args.variant,
        "n_calibration_samples": len(cal_samples),
        "precision_floor": args.precision_floor,
        "kappa": args.kappa,
        "initial_objective": initial_obj,
        "final_objective": final_obj,
        "calibrated_thresholds": {n: getattr(cd_config, n) for n in FITTED},
        "per_relation_metrics": final_metrics,
        "univariate_best": best_per_threshold,
        "oracle_reference": "full framework at the default thresholds (fixed during the search)",
        "objective_labels": list(objective_labels),
        "n_objective_labels": len(objective_labels),
        "thresholds_swept": list(sweep_names),
        "thresholds_inapplicable": list(inert),
        "sweep_grids": {n: list(THRESHOLD_RANGES[n]) for n in sweep_names},
        # A value at an end of its grid: the optimum may lie outside the searched range.
        "on_grid_boundary": {n: bool(getattr(cd_config, n) in (THRESHOLD_RANGES[n][0], THRESHOLD_RANGES[n][-1]))
                             for n in sweep_names},
    }
    out_json = output_dir / "calibrated_thresholds.json"
    out_json.write_text(json.dumps(payload, indent=2))
    (output_dir / "sweep_log.json").write_text(json.dumps({"log": full_sweep_log}, indent=2))
    logger.info("Wrote %s and sweep_log.json", out_json)
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
    payload = calibrate(args)
    print(json.dumps({"calibrated_thresholds": payload["calibrated_thresholds"],
                      "final_objective": payload["final_objective"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
