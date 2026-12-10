#!/usr/bin/env bash
# Reproduce "Risk-Controlled Hierarchical Object Naming for Trustworthy Open-Vocabulary Perception".
# Run from anywhere; outputs go to papers/05-hierarchical-object-naming/out/ (OUT=... to change).
#
#   reproduce.sh numbers
#       Level 1, a CPU, no dataset: checks the stored results, recomputes every derived number of the
#       paper from them (the derived columns of Tables I and III, Section IV-G), redraws the three
#       figures' LaTeX, and compares each output with the stored one byte for byte.
#   reproduce.sh runs <test_inputs> <calibration_inputs>
#       Level 2, a CPU: calibration and test of every method again (E1, E2, the sensitivity rows E7 and
#       their validity, the calibration checks, the thresholds without a guarantee of the component breakdown)
#       from the detections and the ScanNet annotations, then compares the new runs with the stored ones.  Each
#       inputs folder holds detections/, scannet_annotations/ and scannet200/
#       (data/prepare_scannet.sh, data/fetch_scannet200_ids.sh; the detections from level 3 or from the release).
#   reproduce.sh detect <scans_dir> <scene_list> <inputs_dir>
#       Level 3, a GPU: ScanNet's .sens frames through the robot's detector, perception chain and tracker, writing
#       <inputs_dir>/detections/ (the detector weights in models/, see the repository README).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
OUT=${OUT:-$HERE/out}
R=$HERE/results
PY=${PYTHON:-python3}
export PYTHONPATH=$REPO/src/cognitus_spatial${PYTHONPATH:+:$PYTHONPATH}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
JOBS=${JOBS:-4}

same() {  # same <new> <stored>: byte-equal, or the first differences
    if cmp -s "$1" "$2"; then echo "  equal: ${2#$HERE/}"; else echo "  DIFFERENT: ${2#$HERE/}"; diff "$1" "$2" | head -20; FAIL=1; fi
}

numbers() {
    FAIL=0
    echo "== stored results against results/SHA256SUMS"
    (cd "$R" && sha256sum -c --quiet SHA256SUMS) && echo "  all files intact"
    mkdir -p "$OUT/runs" "$OUT/figures" "$OUT/human_check"
    for f in "$R"/runs/final_*.json; do
        cp "$f" "$OUT/runs/"
        xz -dc "${f%.json}.names.jsonl.xz" > "$OUT/runs/$(basename "${f%.json}").names.jsonl"
    done
    echo "== derived numbers (E1, E2: home risk intervals, named counts, first names, lowest-risk segments)"
    "$PY" "$REPO/tools/track_naming/paper_numbers.py" "$OUT"/runs/final_e{1,2}_{wsr,hb}.json \
        --out "$OUT/paper_numbers.json" > /dev/null
    same "$OUT/paper_numbers.json" "$R/runs/paper_numbers.json"
    echo "== E5: the judge's two passes scored against the WordNet loss"
    cp "$R"/human_check/{items.jsonl,wordnet_key.jsonl,export.json,judgements.jsonl} "$OUT/human_check/"
    "$PY" "$REPO/tools/track_naming/name_judge.py" score --out "$OUT/human_check" > /dev/null
    same "$OUT/human_check/score.json" "$R/human_check/score.json"
    echo "== figures"
    "$PY" "$REPO/tools/figures/track_naming_curves.py" "$R/runs/final_e1_wsr.json" --out "$OUT/figures/curves.tex"
    same "$OUT/figures/curves.tex" "$HERE/figures/curves.tex"
    cp "$HERE/figures/track_naming.json" "$OUT/figures/"
    "$PY" "$REPO/tools/figures/track_naming_figures.py" captions "$OUT/figures"
    for f in naming.tex track_naming.json; do same "$OUT/figures/$f" "$HERE/figures/$f"; done
    cp "$HERE/figures/robot_frames.json" "$OUT/figures/"
    "$PY" "$REPO/tools/figures/track_naming_robot_frames.py" tex "$OUT/figures"
    same "$OUT/figures/robot_frames.tex" "$HERE/figures/robot_frames.tex"
    echo "== example"
    "$PY" "$HERE/examples/one_track.py" > "$OUT/one_track.txt"
    same "$OUT/one_track.txt" "$HERE/examples/one_track.txt"
    [ "$FAIL" = 0 ] && echo "Level 1 reproduced: every output equals the stored one." || { echo "Level 1: differences above."; exit 1; }
}

run_oracle() {  # run_oracle <name> <test inputs> <calibration inputs or -> [options...]
    local name=$1 test=$2 cal=$3; shift 3
    local calibration=()
    [ "$cal" != - ] && calibration=(--calibration-scenes "$cal/scannet_annotations/scenes" --calibration-detections "$cal/detections")
    "$PY" "$REPO/tools/track_naming/run_oracle.py" --stride 10 --scenes "$test/scannet_annotations/scenes" \
        --labels "$test/scannet_annotations/scannetv2-labels.combined.tsv" --detections "$test/detections" \
        --keep-ids "$test/scannet200/scannet200_ids.txt" "${calibration[@]}" --out "$OUT/$name.json" "$@" \
        > "$OUT/logs/$name.log" 2>&1 && echo "  $name done" || { echo "  $name FAILED (log: $OUT/logs/$name.log)"; return 1; }
}
export -f run_oracle
export PY REPO OUT

runs() {
    local test=$(cd "$1" && pwd) cal=$(cd "$2" && pwd)
    (cd "$test" && sha256sum -c --quiet "$HERE/data/test_inputs.sha256") && echo "test inputs match the paper's"
    (cd "$cal" && sha256sum -c --quiet "$HERE/data/calibration_inputs.sha256") && echo "calibration inputs match the paper's"
    mkdir -p "$OUT/logs" "$OUT/sensitivity/validity" "$OUT/calibration_checks" "$OUT/ablation"
    # name, test inputs, calibration inputs (- : the test set split 100 times), options; as the paper's runs
    xargs -P "$JOBS" -L 1 bash -c 'run_oracle "$@"' _ <<JOBS
final_e1_wsr $test $cal --bound wsr
final_e1_hb $test $cal --bound hb
final_e2_wsr $test $cal --tracks tracker --bound wsr
final_e2_hb $test $cal --tracks tracker --bound hb
sensitivity/e7_alpha0.05 $test $cal --bound wsr --alpha 0.05
sensitivity/e7_alpha0.2 $test $cal --bound wsr --alpha 0.2
sensitivity/e7_delta0.05 $test $cal --bound wsr --delta 0.05
sensitivity/e7_delta0.2 $test $cal --bound wsr --delta 0.2
sensitivity/e7_halflife2 $test $cal --bound wsr --half-life 2
sensitivity/e7_halflife8 $test $cal --bound wsr --half-life 8
sensitivity/e7_finer_right $test $cal --bound wsr --finer-right
sensitivity/e7_scannet_senses $test $cal --bound wsr --scannet-senses
sensitivity/validity/check_e7_alpha0.05 $cal - --bound wsr --alpha 0.05
sensitivity/validity/check_e7_alpha0.2 $cal - --bound wsr --alpha 0.2
sensitivity/validity/check_e7_delta0.05 $cal - --bound wsr --delta 0.05
sensitivity/validity/check_e7_delta0.2 $cal - --bound wsr --delta 0.2
sensitivity/validity/check_e7_halflife2 $cal - --bound wsr --half-life 2
sensitivity/validity/check_e7_halflife8 $cal - --bound wsr --half-life 8
sensitivity/validity/check_e7_finer_right $cal - --bound wsr --finer-right
sensitivity/validity/check_e7_scannet_senses $cal - --bound wsr --scannet-senses
calibration_checks/check_e1 $cal - --bound hb
calibration_checks/check_e2 $cal - --tracks tracker --bound hb
calibration_checks/check_e1_wsr $cal - --bound wsr
calibration_checks/check_e2_wsr $cal - --tracks tracker --bound wsr
ablation/final_e1_empirical $test $cal --bound empirical
ablation/final_e1_none $test $cal --bound none
ablation/final_e2_empirical $test $cal --tracks tracker --bound empirical
ablation/final_e2_none $test $cal --tracks tracker --bound none
ablation/check_e1_empirical $cal - --bound empirical
ablation/check_e1_none $cal - --bound none
ablation/check_e2_empirical $cal - --tracks tracker --bound empirical
ablation/check_e2_none $cal - --tracks tracker --bound none
JOBS
    echo "== new runs against the stored ones (every field but the input and output folders)"
    "$PY" - "$OUT" "$R" <<'EOF'
import json, sys
from pathlib import Path
out, stored = Path(sys.argv[1]), Path(sys.argv[2])
bad = 0
for new in sorted(out.rglob("*.json")):
    rel = new.relative_to(out)
    old = stored / ("runs" / rel if rel.parent == Path(".") else rel)
    if not old.exists() or rel.name == "paper_numbers.json":
        continue
    a, b = json.loads(new.read_text()), json.loads(old.read_text())
    for d in (a, b):
        for k in ("scenes", "labels", "detections", "out", "keep_ids", "calibration_scenes", "calibration_detections"):
            d["settings"].pop(k, None)
    b["settings"].setdefault("bound", "hb")   # the HB checks ran before the bound was an option (HB was the only one)
    ok = a == b
    bad += not ok
    print(f"  {'equal' if ok else 'DIFFERENT'}: {rel}")
sys.exit(1 if bad else 0)
EOF
    echo "Level 2 reproduced: every run equals the stored one."
}

detect() {
    local scans=$1 list=$2 inputs=$3
    mkdir -p "$inputs/detections"
    "$PY" "$REPO/tools/track_naming/detect_scannet.py" "$inputs/detections" \
        $(sed "s|^|$scans/|" "$list") --stride 10 --top 5 --profile scannet_structure --models "$REPO/models"
    echo "detections written to $inputs/detections; check them with sha256sum -c against data/*_inputs.sha256"
}

case ${1:-} in
    numbers) numbers ;;
    runs) [ $# -eq 3 ] || { sed -n 2,20p "$0"; exit 2; }; runs "$2" "$3" ;;
    detect) [ $# -eq 4 ] || { sed -n 2,20p "$0"; exit 2; }; detect "$2" "$3" "$4" ;;
    *) sed -n 2,20p "$0"; exit 2 ;;
esac
