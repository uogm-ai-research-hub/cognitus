#!/usr/bin/env bash
# Reproduce "A Real-time Spatial Relationship Modelling Framework for Autonomous Systems on Edge Devices".
#
#   reproduce.sh numbers
#       A CPU, no dataset: checks the stored results against results/SHA256SUMS and recomputes every number the
#       paper derives from them: precision, recall and F1 per relation and overall from the TP, FP and FN counts,
#       the match rate and the frame rate of Table 1, the F1 matrix of Fig. 2,
#       the pair counts and totals of Fig. 6, and the agreement of every table with its raw file.
#   reproduce.sh parity
#       The platform's engine srm-v1 against the relations of the original implementation on the parity fixture
#       (200 scenes, every relation compared), with pytest.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
PY=${PYTHON:-python3}

numbers() {
    echo "== stored results against results/SHA256SUMS"
    (cd "$HERE/results" && sha256sum -c --quiet SHA256SUMS) && echo "  all files intact"
    "$PY" - "$HERE/results" <<'PYEOF'
import csv, json, sys
from pathlib import Path

R = Path(sys.argv[1])
failures = []


def check(ok, what):
    if not ok:
        failures.append(what)


def close(a, b, tol):
    return abs(float(a) - float(b)) <= tol


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


full = json.loads((R / "coco_evaluation/full_results.json").read_text())
comparison = {row["Model"]: row for row in rows(R / "coco_evaluation/model_comparison.csv")}
for model, res in full.items():
    totals = [0, 0, 0]
    table = {row["Relation"]: row for row in rows(R / f"coco_evaluation/per_relation_{model}.csv")}
    for label, c in res["per_type"].items():
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        totals = [totals[0] + tp, totals[1] + fp, totals[2] + fn]
        for name, value in zip(("precision", "recall", "f1"), prf(tp, fp, fn)):
            check(close(value, c[name], 6e-5), f"{model}/{label}: {name} from the counts")
        check(c["gt_count"] == tp + fn and c["det_count"] == tp + fp, f"{model}/{label}: instance counts")
        row = table[label]
        check([int(row["TP"]), int(row["FP"]), int(row["FN"])] == [tp, fp, fn], f"{model}/{label}: CSV counts")
        check(all(close(row[k], c[n], 6e-5) for k, n in (("P", "precision"), ("R", "recall"), ("F1", "f1"))),
              f"{model}/{label}: CSV metrics")
    for name, value in zip(("precision", "recall", "f1"), prf(*totals)):
        check(close(value, res["overall"][name], 6e-5), f"{model}: overall {name} from the summed counts")
    check(close(res["total_matched"] / res["total_gt_objects"], res["match_rate"], 6e-4), f"{model}: match rate")
    check(close(1000.0 / res["avg_detection_ms"], res["avg_fps"], 0.051), f"{model}: frame rate")
    row = comparison[model]
    check(int(row["Images"]) == res["images_processed"], f"{model}: table images")
    check(close(row["Match Rate"], res["match_rate"], 6e-4) and close(row["Det (ms)"], res["avg_detection_ms"], 6e-3)
          and close(row["FPS"], res["avg_fps"], 0.051), f"{model}: table speed and match rate")
    check(all(close(row[k], res["overall"][n], 6e-5) for k, n in (("Precision", "precision"), ("Recall", "recall"),
                                                                 ("F1", "f1"))), f"{model}: table metrics")
    print(f"  {model:10s} P {res['overall']['precision']:.3f}  R {res['overall']['recall']:.3f}  "
          f"F1 {res['overall']['f1']:.3f}  {res['avg_detection_ms']:.0f} ms  {res['avg_fps']:.1f} FPS")

scaling = json.loads((R / "performance/complexity_scaling.json").read_text())
for i, n in enumerate(scaling["n"]):
    check(scaling["pairs"][i] == n * (n - 1), f"scaling n={n}: ordered pairs")
    check(close(scaling["reasoning_ms"][i] + scaling["representation_ms"][i], scaling["total_ms"][i], 1.5e-3),
          f"scaling n={n}: total")
for row, n in zip(rows(R / "performance/complexity_scaling.csv"), scaling["n"]):
    check(int(row["Objects (n)"]) == n, f"scaling n={n}: CSV order")

bench = json.loads((R / "performance/model_benchmark.json").read_text())
for row in rows(R / "performance/model_benchmark.csv"):
    b = bench[row["Model"]]
    check(close(row["Detection (ms)"], b["avg_detection_ms"], 0.051) and close(row["Reasoning (ms)"],
          b["avg_reasoning_ms"], 6e-3) and close(row["Representation (ms)"], b["avg_representation_ms"], 6e-3)
          and close(row["Total (ms)"], b["avg_total_ms"], 0.051) and close(row["FPS"], b["avg_fps"], 0.051),
          f"benchmark {row['Model']}: CSV against JSON")

sensitivity = json.loads((R / "threshold_sensitivity/sensitivity_data.json").read_text())
for name, s in sensitivity.items():
    table = rows(R / f"threshold_sensitivity/sensitivity_{name}.csv")
    check(len(table) == len(s["values"]), f"sensitivity {name}: rows")
    for row, v, p, r, f in zip(table, s["values"], s["precision"], s["recall"], s["f1"]):
        check(close(row[name], v, 1e-9) and close(row["Precision"], p, 6e-4) and close(row["Recall"], r, 6e-4)
              and close(row["F1"], f, 6e-4), f"sensitivity {name}={v}: CSV against JSON")

if failures:
    print("\n".join(["DIFFERENCES:"] + [f"  {f}" for f in failures]))
    sys.exit(1)
print("Every derived number agrees with the stored counts and tables.")
PYEOF
}

parity() {
    cd "$REPO"
    PYTHONPATH=src/cognitus_spatial${PYTHONPATH:+:$PYTHONPATH} \
        "$PY" -m pytest -q src/cognitus_spatial/test/test_srm_v1_parity.py
}

case "${1:-}" in
    numbers|parity) "$1" ;;
    *) echo "usage: $0 {numbers|parity}" >&2; exit 2 ;;
esac
