#!/usr/bin/env bash
# The experiments of the depth-aware paper, stage by stage.
#
#   SUN_RGBD=<sun root> NYU_V2=<nyu folder> OUT=<output> bash tools/depth_relations/run.sh <stage>
#
# Stages, in order (each reads what the previous ones wrote):
#   calibrate   fit the six thresholds of the full and median configurations on the annotated boxes
#   evaluate    three detectors x three configurations x two corpora, three test blocks each
#   latency     per-frame cost of each detector and of the added stages (run alone on the machine)
#   analysis    parity check, factsheet, extent agreement, detection effect, protocol facts
#   figures     the result figures and the framework overview
#   all         every stage above
#
# Run from the repository root; the platform is imported from src/cognitus_spatial.
set -euo pipefail

: "${SUN_RGBD:?set SUN_RGBD to the SUN RGB-D root}"
: "${NYU_V2:?set NYU_V2 to the folder holding nyu_depth_v2_labeled.mat}"
: "${OUT:?set OUT to the output directory}"
CALIB_N="${CALIB_N:-150}"
TEST_N="${TEST_N:-200}"
N_BOOT="${N_BOOT:-1000}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONPATH="src/cognitus_spatial${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg

HERE="tools/depth_relations"
DATASETS=(sun_rgbd nyu_v2)
DETECTORS=(ssd300 yolov8s faster_rcnn)
CAL="$OUT/calibration"
EVAL="$OUT/eval"

root_of() { if [ "$1" = sun_rgbd ]; then echo "$SUN_RGBD"; else echo "$NYU_V2"; fi; }

calibrate() {
  for ds in "${DATASETS[@]}"; do
    for variant in full median; do
      python "$HERE/calibrate.py" --dataset "$ds" --dataset-root "$(root_of "$ds")" --detector gt_boxes \
        --variant "$variant" --num-calib-images "$CALIB_N" --output "$CAL/$ds/$variant"
    done
  done
}

evaluate() {
  for ds in "${DATASETS[@]}"; do
    # Every configuration is scored against the reference built at the full configuration's fitted thresholds.
    local oracle="$CAL/$ds/full/calibrated_thresholds.json"
    for det in "${DETECTORS[@]}"; do
      for variant in full median depth_off; do
        local thr="$CAL/$ds/$variant/calibrated_thresholds.json"
        [ "$variant" = depth_off ] && thr="$oracle"
        python "$HERE/evaluate.py" --dataset "$ds" --dataset-root "$(root_of "$ds")" --detector "$det" \
          --variant "$variant" --thresholds "$thr" --oracle-variant full --oracle-thresholds "$oracle" \
          --num-test-images "$TEST_N" --n-boot "$N_BOOT" --output "$EVAL/$ds/$det/$variant"
      done
    done
  done
}

latency() {
  for ds in "${DATASETS[@]}"; do
    python "$HERE/latency.py" --dataset "$ds" --dataset-root "$(root_of "$ds")" \
      --detectors "$(IFS=,; echo "${DETECTORS[*]}")" --num-frames 50 --warmup 3 --torch-threads 4 \
      --thresholds "$CAL/$ds/full/calibrated_thresholds.json" --output "$OUT/latency"
  done
}

analysis() {
  python "$HERE/check_parity.py" --results-root "$EVAL" --variant full
  python "$HERE/factsheet.py" --results-root "$EVAL" --json-out "$OUT/factsheet.json"
  python "$HERE/extent_agreement.py" --sun-rgbd "$SUN_RGBD" --nyu-v2 "$NYU_V2" --calibration-root "$CAL" \
    --output "$OUT/extent_agreement.json"
  for ds in "${DATASETS[@]}"; do
    python "$HERE/detection_effect.py" --dataset "$ds" --dataset-root "$(root_of "$ds")" --detector faster_rcnn \
      --calibration-root "$CAL" --output "$OUT/detection_effect_$ds.json"
  done
  python "$HERE/protocol_facts.py" --sun-rgbd "$SUN_RGBD" --nyu-v2 "$NYU_V2" --output "$OUT/protocol_facts.json"
}

figures() {
  python "$HERE/worked_example.py" --dataset-root "$NYU_V2" --frame 395 --output "$OUT/worked_example_frame395.json"
  python "$HERE/figures.py" --results-root "$EVAL" --extent "$OUT/extent_agreement.json" --calibration-root "$CAL" \
    --output "$OUT/figures"
  python "$HERE/figure_framework.py" --nyu-v2 "$NYU_V2" --example "$OUT/worked_example_frame395.json" \
    --output "$OUT/figures"
}

case "${1:-}" in
  calibrate|evaluate|latency|analysis|figures) "$1" ;;
  all) calibrate; evaluate; latency; analysis; figures ;;
  *) echo "usage: $0 {calibrate|evaluate|latency|analysis|figures|all}" >&2; exit 2 ;;
esac
