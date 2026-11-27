#!/usr/bin/env bash
# Reproduce "Measurement-Grounded Abstention for Trustworthy Embodied Question Answering in Ambient Intelligence
# Environments".  Run from anywhere; outputs go to papers/04-measurement-grounded-abstention/out/ (OUT=... to change).
#
#   reproduce.sh numbers
#       Level 1, a CPU, no dataset: checks the stored results, recomputes every derived number of the paper from the
#       answers, the judgements, the readings and the decisions (Tables II and III, Sections IV-D,
#       IV-E and IV-F), scores every run alone and with the method, reruns the example, and compares each output with
#       the stored one.
#   reproduce.sh rules [<scannet_states> <hm3d_states>]
#       Level 2, a CPU: calibrates the coverage threshold kappa* again from the stored truth reports and tests it on
#       the held-out scans; given the scene states of level 3, decides every question again from the stored readings
#       at that kappa* (the name index in models/, see the README) and compares the decisions with the stored ones.
#   reproduce.sh scenes <scannet_root> <w2c.txt> <scannet_states>
#       Level 3, a GPU: the first 600 frames of each of the 289 scans (<scannet_root>/scans, with
#       scannetv2-labels.combined.tsv beside it) through the robot's detector, perception chain and scene memory,
#       writing <scannet_states>; then the annotated instances and the truth reports, compared with the stored ones
#       (the detector weights in models/, see the repository README).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
OUT=${OUT:-$HERE/out}
R=$HERE/results
P=perception/results
PY=${PYTHON:-python3}
export PYTHONPATH=$REPO/src/cognitus_cognition:$REPO/src/cognitus_spatial${PYTHONPATH:+:$PYTHONPATH}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
JOBS=${JOBS:-4}
RUNS="qwen2.5-vl-7b_standard_frames20 qwen2.5-vl-7b_abstention_fine_frames20 gemini-2.5-flash-lite_standard_frames15"
COMPOSED="qwen2.5-vl-7b_standard_frames20 gemini-2.5-flash-lite_standard_frames15 gemini-2.5-flash-lite_facts_search"
JUDGE=claude-opus-5-5

same() {  # same <new> <stored>: byte-equal, or the first differences
    if cmp -s "$1" "$2"; then echo "  equal: ${2#$HERE/}"
    else echo "  DIFFERENT: ${2#$HERE/}"; diff "$1" "$2" | head -20; FAIL=1; fi
}

same_json() {  # same_json <new> <stored> [key...]: equal as JSON, but for the keys given (local paths)
    if "$PY" - "$@" <<'EOF'
import json, sys
new, old = (json.loads(open(p).read()) for p in sys.argv[1:3])
for d in (new, old):
    for k in sys.argv[3:]:
        d.pop(k, None)
sys.exit(0 if new == old else 1)
EOF
    then echo "  equal: ${2#$HERE/}"; else echo "  DIFFERENT: ${2#$HERE/}"; FAIL=1; fi
}

numbers() {
    FAIL=0
    local O=$OUT/results
    echo "== stored results against results/SHA256SUMS"
    (cd "$R" && sha256sum -c --quiet SHA256SUMS) && echo "  all files intact"
    rm -rf "$O" && mkdir -p "$O" "$OUT/reports" && cp -r "$R/." "$O/"
    find "$O" -name '*.xz' -exec xz -d {} +
    echo "== derived numbers (E1 differences and tests, the method's acts, the absence gate)"
    "$PY" "$REPO/tools/answerability/paper_numbers.py" --root "$O" --out "$OUT/paper_numbers.json" > /dev/null
    same "$OUT/paper_numbers.json" "$R/paper_numbers.json"
    echo "== the runs alone (Table II)"
    for run in $RUNS; do
        "$PY" "$REPO/tools/answerability/vlm_judge.py" score "$O/vlm/answers/$run.jsonl" \
            "$O/vlm/judgements/$run.$JUDGE.jsonl" --out "$OUT/reports/$run.json" > /dev/null
        same_json "$OUT/reports/$run.json" "$R/vlm/reports/claude/$run.json"
    done
    echo "== the runs with the method, all episodes and per source (Table II)"
    for run in $COMPOSED; do
        for scope in all scannet-v0 hm3d-v0; do
            local source=()
            [ "$scope" != all ] && source=(--source "$scope")
            "$PY" "$REPO/tools/answerability/wrapper.py" score "$O/vlm/answers/$run.jsonl" \
                "$O/$P/layer_decisions.search.jsonl" "$O/vlm/abstaineqa" \
                --judgements "$O/vlm/judgements/$run.$JUDGE.jsonl" \
                --method-judgements "$O/vlm/judgements/method_sentences_search.$JUDGE.jsonl" "${source[@]}" \
                --out "$OUT/reports/with_method.search.$run.$scope.json" > /dev/null
            same_json "$OUT/reports/with_method.search.$run.$scope.json" \
                "$R/vlm/reports/claude/with_method.search.$run.$scope.json" decisions
        done
    done
    echo "== the models alone, all episodes and per source"
    "$PY" - "$O" "$R/vlm/reports/claude" "$JUDGE" "$REPO/tools/answerability" <<'EOF' || FAIL=1
import json, sys
from pathlib import Path
root, stored, judge = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, sys.argv[4])
from vlm_judge import bootstrap, judge_key, metrics, read_jsonl, rows_of
bad = 0
for run in ("qwen2.5-vl-7b_standard_frames20", "gemini-2.5-flash-lite_standard_frames15"):
    answers = read_jsonl(root / "vlm/answers" / f"{run}.jsonl")
    judged = {judge_key(r): r for r in read_jsonl(root / "vlm/judgements" / f"{run}.{judge}.jsonl")}
    for scope in ("all", "scannet-v0", "hm3d-v0"):
        mine = [a for a in answers if scope == "all" or a["episode"].startswith(scope + "/")]
        rows, unread = rows_of(mine, judged)
        new = dict(metrics(rows), interval_95=bootstrap(rows), unread=len(unread))
        old = json.loads((stored / f"model_alone.{run}.{scope}.json").read_text())
        ok = all(old.get(k) == v for k, v in new.items())
        bad += not ok
        print(f"  {'equal' if ok else 'DIFFERENT'}: results/vlm/reports/claude/model_alone.{run}.{scope}.json")
sys.exit(1 if bad else 0)
EOF
    echo "== example"
    "$PY" "$HERE/examples/one_question.py" > "$OUT/one_question.txt"
    same "$OUT/one_question.txt" "$HERE/examples/one_question.txt"
    [ "$FAIL" = 0 ] && echo "Level 1 reproduced: every output equals the stored one." \
        || { echo "Level 1: differences above."; exit 1; }
}

rules() {
    FAIL=0
    mkdir -p "$OUT"
    echo "== kappa*: Learn-then-Test on the 200 calibration scans, tested on the 79 held-out scans"
    "$PY" "$REPO/tools/answerability/coverage_threshold.py" "$R/$P/episodes_search.truth_calibration.json" \
        --test "$R/$P/episodes_search.truth_test.json" --out "$OUT/calibration.json" > /dev/null
    same_json "$OUT/calibration.json" "$R/$P/episodes_search.calibration.json"
    if [ $# -eq 2 ]; then
        local k
        k=$("$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['explored_at'])" "$OUT/calibration.json")
        echo "== the method's decisions over the scene states, ScanNet explored from kappa* = $k"
        xz -dc "$R/$P/parses.jsonl.xz" > "$OUT/parses.jsonl"
        xz -dc "$R/$P/layer_decisions.search.jsonl.xz" > "$OUT/layer_decisions.stored.jsonl"
        "$PY" "$REPO/tools/answerability/layer.py" "$OUT/parses.jsonl" "$1" "$2" --explored-at "scannet-v0=$k" \
            --models "$REPO/models" --out "$OUT/layer_decisions.search.jsonl" > /dev/null
        same "$OUT/layer_decisions.search.jsonl" "$OUT/layer_decisions.stored.jsonl"
    fi
    [ "$FAIL" = 0 ] && echo "Level 2 reproduced: every output equals the stored one." \
        || { echo "Level 2: differences above."; exit 1; }
}

check_input() {  # check_input <file>: its SHA-256 against data/inputs.sha256, by file name
    local want
    want=$(awk -v f="$(basename "$1")" '$2 == f {print $1}' "$HERE/data/inputs.sha256")
    [ "$(sha256sum < "$1" | cut -d' ' -f1)" = "$want" ] && echo "  $(basename "$1") matches the paper's" \
        || { echo "  $(basename "$1") differs from the paper's"; exit 1; }
}

run_scan() {  # run_scan <scan dir>: one scan's scene state
    local log=$OUT/logs/$(basename "$1").log
    "$PY" "$REPO/tools/answerability/run_scenes.py" scannet "$STATES" "$1" --profile scannet_structure \
        --colour-table "$W2C" --max-frames 600 --models "$REPO/models" > "$log" 2>&1 \
        && echo "  $(basename "$1") done" || { echo "  $(basename "$1") FAILED (log: $log)"; return 1; }
}
export -f run_scan
export PY REPO OUT

scenes() {
    FAIL=0
    local scans=$1/scans labels=$1/scannetv2-labels.combined.tsv
    export W2C=$2 STATES=$3
    echo "== inputs"
    check_input "$labels"
    check_input "$W2C"
    mkdir -p "$STATES" "$OUT/logs" "$OUT/truth"
    echo "== scene states of the 89 episode scans and the 200 calibration scans"
    sed "s|^|$scans/|" "$HERE/data/episode_scans.txt" "$HERE/data/calibration_scans.txt" \
        | xargs -P "$JOBS" -I{} bash -c 'run_scan {}'
    annotated() {  # the scans of a list that carry ScanNet's annotation
        while read -r s; do [ -f "$scans/$s/$s.aggregation.json" ] && echo "$scans/$s"; done < "$1"; return 0
    }
    local cal test
    cal=$(annotated "$HERE/data/calibration_scans.txt")
    test=$(annotated "$HERE/data/episode_scans.txt")    # 79 annotated; ten are in ScanNet's test split
    echo "== annotated instances and the truth of every correction"
    "$PY" "$REPO/tools/scenes/scannet_sens.py" $cal $test --labels "$labels" --out "$OUT/annotations" > /dev/null
    "$PY" "$REPO/tools/answerability/truth.py" scannet "$STATES" $cal --annotations "$OUT/annotations" \
        --models "$REPO/models" --out "$OUT/truth/truth_calibration.json" > /dev/null
    "$PY" "$REPO/tools/answerability/truth.py" scannet "$STATES" $test --annotations "$OUT/annotations" \
        --models "$REPO/models" --out "$OUT/truth/truth_test.json" > /dev/null
    same_json "$OUT/truth/truth_calibration.json" "$R/$P/episodes_search.truth_calibration.json"
    same_json "$OUT/truth/truth_test.json" "$R/$P/episodes_search.truth_test.json"
    [ "$FAIL" = 0 ] && echo "Level 3 reproduced: both truth reports equal the stored ones." \
        || { echo "Level 3: differences above."; exit 1; }
}

case ${1:-} in
    numbers) numbers ;;
    rules) [ $# -eq 1 ] || [ $# -eq 3 ] || { sed -n 2,19p "$0"; exit 2; }; shift; rules "$@" ;;
    scenes) [ $# -eq 4 ] || { sed -n 2,19p "$0"; exit 2; }; scenes "$2" "$3" "$4" ;;
    *) sed -n 2,19p "$0"; exit 2 ;;
esac
