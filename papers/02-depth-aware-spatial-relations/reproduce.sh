#!/usr/bin/env bash
# Reproduce "Depth-Aware Spatial Relationship Modelling Framework for Real-time Perception and Decision".
# Run from anywhere; outputs go to papers/02-depth-aware-spatial-relations/out/ (OUT=... to change).
#
#   reproduce.sh example <nyu_v2>
#       The worked example of Section III (NYU Depth V2 frame 395, Fig. 1): every annotated
#       object's descriptor from the platform's extractor, compared value by value with examples/.
#   reproduce.sh experiments <sun_rgbd> <nyu_v2> [<stage>]
#       Every experiment of Section V (tools/depth_relations/run.sh): calibration, the evaluation of the
#       three configurations with three detectors on both datasets, the cost per frame, the setup facts, the
#       figures.  <stage> runs one stage (calibrate, evaluate, latency, analysis, figures); default all.
#       A CPU suffices; the three detectors download their COCO weights on first use.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
OUT=${OUT:-$HERE/out}
PY=${PYTHON:-python3}
export PYTHONPATH=$REPO/src/cognitus_spatial${PYTHONPATH:+:$PYTHONPATH}

example() {
    mkdir -p "$OUT"
    "$PY" "$REPO/tools/depth_relations/worked_example.py" --dataset-root "$1" --frame 395 \
        --output "$OUT/worked_example_frame395.json"
    "$PY" - "$OUT/worked_example_frame395.json" "$HERE/examples/worked_example_frame395.json" <<'PYEOF'
import json, math, sys

new, stored = (json.load(open(p)) for p in sys.argv[1:3])


def same(a, b):
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or abs(a - b) <= 1e-9 * max(1.0, abs(b))
    return a == b


if not same(new, stored):
    sys.exit("the worked example differs from examples/worked_example_frame395.json")
print(f"worked example reproduced: {len(stored['objects'])} objects, every value equal")
PYEOF
}

experiments() {
    cd "$REPO"
    SUN_RGBD=$1 NYU_V2=$2 OUT=$OUT bash tools/depth_relations/run.sh "${3:-all}"
}

case "${1:-}" in
    example) example "${2:?NYU Depth V2 folder}" ;;
    experiments) experiments "${2:?SUN RGB-D root}" "${3:?NYU Depth V2 folder}" "${4:-}" ;;
    *) echo "usage: $0 {example <nyu_v2> | experiments <sun_rgbd> <nyu_v2> [<stage>]}" >&2; exit 2 ;;
esac
