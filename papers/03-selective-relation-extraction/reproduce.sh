#!/usr/bin/env bash
# Reproduce "Measured or Unknown: Selective Extraction of Spatial Relations between Objects from a Single RGB-D Image".
# Run from anywhere; outputs go to papers/03-selective-relation-extraction/out/ (OUT=... to change).
#
#   reproduce.sh numbers [<questions>]
#       Level 1, a CPU, no dataset: checks the stored results, writes the tables from them, rescores E1 (support)
#       and E4 (ablation) from the stored per-frame records, checks the coordinates of Fig. 4 against the
#       tables, reruns the example, and compares each output with the stored one.  With <questions> (a folder of
#       the two benchmarks' answer files: data/fetch_benchmarks.sh <questions> --questions) also rescores E2.
#   reproduce.sh nyu <nyu> <or> <nyu_detections>
#       Level 2, a CPU: E1, E4 and E3 (occlusion) again from NYU Depth V2, NYUv2-OR and the detections, and the
#       record and drawing of Fig. S1 (data/fetch_nyu.sh; the detections from level 3).
#   reproduce.sh benchmarks <bench> <bench_detections>
#       Level 2, a CPU: E2 again from the benchmarks, their frames and the detections (data/fetch_benchmarks.sh).
#   reproduce.sh detect <nyu> <bench> <nyu_detections> <bench_detections>
#       Level 3, a GPU: the detector over the 1,449 NYU frames and the 554 benchmark frames (weights in models/).
#   reproduce.sh overview <sequence>
#       A GPU: the run and drawing of Fig. 1 on frame 400 of the converted raw scene reception_room_0003.
#   reproduce.sh latency <nyu>
#       The robot's computer (Jetson Orin Nano 8 GB, 15 W mode, the TensorRT engine built): the latency of E7.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
OUT=${OUT:-$HERE/out}
R=$HERE/results
T=$REPO/tools/relation_extraction
PY=${PYTHON:-python3}
export PYTHONPATH=$REPO/src/cognitus_spatial${PYTHONPATH:+:$PYTHONPATH}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
JOBS=${JOBS:-4}                  # workers of the benchmarks' geometry
SHARDS=4                        # the paper's runs used four shards; the bootstrap reads the frames in shard order
FAIL=0

same() {  # same <new> <stored>: byte-equal, or the first differences
    if cmp -s "$1" "$2"; then echo "  equal: ${2#$HERE/}"
    else echo "  DIFFERENT: ${2#$HERE/}"; diff "$1" "$2" | head -20; FAIL=1; fi
}

same_json() {  # same_json <new> <stored>: equal in every field of the stored file but the commit of the run
    if "$PY" - "$1" "$2" <<'EOF'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:])
for d in (a, b):
    d.pop("commit", None)
for k in sorted(set(a) - set(b)):    # written by the scorer since the stored run was scored (E4 has no "paths")
    print(f"  (not in the stored file: {k})")
    a.pop(k)
sys.exit(0 if a == b else 1)
EOF
    then echo "  equal: ${2#$HERE/}"; else echo "  DIFFERENT: ${2#$HERE/}"; FAIL=1; fi
}

verdict() {
    if [ "$FAIL" = 0 ]; then echo "$1 reproduced: every output equals the stored one."
    else echo "$1: differences above."; exit 1; fi
}

hashes() {  # hashes <dir> <file pattern>: the files in <dir> against data/inputs.sha256
    (cd "$1" && grep -E "  ($2)\$" "$HERE/data/inputs.sha256" | sha256sum -c --quiet) \
        || { echo "input files in $1 differ from the paper's"; exit 1; }
}

numbers() {
    local questions=${1:-}
    echo "== stored results against results/SHA256SUMS"
    (cd "$R" && sha256sum -c --quiet SHA256SUMS) || { echo "stored results changed"; exit 1; }
    echo "  all files intact"
    mkdir -p "$OUT/e1" "$OUT/e4"
    echo "== tables from the stored results (Tables IV to VI, S2 to S5 and S7)"
    "$PY" "$T/report.py" "$R" --out "$OUT/tables.md" > /dev/null
    same "$OUT/tables.md" "$R/tables.md"
    echo "== Fig. 4: its coordinates against the cumulative columns of the tables"
    if "$PY" - "$OUT/tables.md" "$HERE/figures/risk.tex" <<'EOF'
import re, sys
tables, risk = (open(p).read() for p in sys.argv[1:])
expected = []
for key in ("every/raw/srm-v4", "every/raw/srm-v3", "detector/raw/srm-v4", "detector/raw/srm-v3"):
    rows = [[c.strip() for c in line.strip("|").split("|")]
            for line in tables.split(f"**{key}** ", 1)[1].split("\n\n", 2)[1].splitlines()[2:]]
    measured = [(float(r[4]), float(r[5])) for r in rows if r[1] == "yes"]
    expected += [measured, measured[-1:] + [(float(r[4]), float(r[5])) for r in rows if r[1] == "no"]]
drawn = [[(float(x), float(y)) for x, y in re.findall(r"\(([\d.]+),([\d.]+)\)", block)]
         for block in re.findall(r"coordinates\s*\{([^}]*)\}", risk)]
sys.exit(0 if drawn == expected else 1)
EOF
    then echo "  equal: figures/risk.tex"; else echo "  DIFFERENT: figures/risk.tex"; FAIL=1; fi
    echo "== E1 and E4 rescored from the per-frame records"
    for i in $(seq 0 $((SHARDS - 1))); do
        xz -dc "$R/e1_frames/test_$i.jsonl.xz" > "$OUT/e1/test_$i.jsonl"
        xz -dc "$R/e4_frames/abl_$i.jsonl.xz" > "$OUT/e4/abl_$i.jsonl"
    done
    "$PY" "$T/support.py" score "$OUT"/e1/test_{0..3}.jsonl --out "$OUT/e1_support_final_test454.json" > /dev/null
    same_json "$OUT/e1_support_final_test454.json" "$R/e1_support_final_test454.json"
    "$PY" "$T/support.py" score "$OUT"/e4/abl_{0..3}.jsonl --out "$OUT/e4_support_ablation_test454.json" > /dev/null
    same_json "$OUT/e4_support_ablation_test454.json" "$R/e4_support_ablation_test454.json"
    if [ -n "$questions" ]; then
        echo "== E2 rescored from the geometry records and the benchmarks' answers"
        hashes "$questions" 'SpatialRGPT-Bench_v1\.json|test_3d\.jsonl'
        xz -dc "$R/e2_geometry.jsonl.xz" > "$OUT/e2_geometry.jsonl"
        "$PY" "$T/benchmarks.py" score "$OUT/e2_geometry.jsonl" --data "$questions" \
            --out "$OUT/e2_benchmarks_all.json" > /dev/null
        same_json "$OUT/e2_benchmarks_all.json" "$R/e2_benchmarks_all.json"
    fi
    echo "== example"
    "$PY" "$HERE/examples/one_frame.py" > "$OUT/one_frame.txt"
    same "$OUT/one_frame.txt" "$HERE/examples/one_frame.txt"
    verdict "Level 1"
}

shards() {  # shards <name> <command...>: the command once per shard, in parallel, logs in $OUT/logs
    local name=$1 i pids=(); shift
    mkdir -p "$OUT/logs" "$(dirname "$OUT/$name")"
    for i in $(seq 0 $((SHARDS - 1))); do
        "$@" --shard "$i/$SHARDS" --out "$OUT/${name}_$i.jsonl" > "$OUT/logs/${name//\//_}_$i.log" 2>&1 &
        pids+=($!)
    done
    for i in "${pids[@]}"; do wait "$i"; done
    echo "  $name: $SHARDS shards done"
}

nyu() {
    local nyu=$(cd "$1" && pwd) or=$(cd "$2" && pwd) dets=$(cd "$3" && pwd)
    hashes "$nyu" '(nyu_depth_v2_labeled|splits|support_labels)\.mat'
    echo "NYU Depth V2 files match the paper's"
    local L=$nyu/nyu_depth_v2_labeled.mat S=$nyu/support_labels.mat
    echo "== E1, E4 (support) and E3 (occlusion) on the test frames"
    shards e1/test "$PY" "$T/support.py" run --nyu "$L" --support "$S" --splits "$nyu/splits.mat" --dets "$dets" \
        --split test --verified
    shards e4/abl "$PY" "$T/support.py" run --nyu "$L" --support "$S" --splits "$nyu/splits.mat" --dets "$dets" \
        --split test --verified --ablate --settings every/raw detector/raw
    shards e3/test "$PY" "$T/occlusion.py" run --nyu "$L" --or "$or" --dets "$dets" --ablate
    "$PY" "$T/support.py" score "$OUT"/e1/test_{0..3}.jsonl --out "$OUT/e1_support_final_test454.json" > /dev/null
    same_json "$OUT/e1_support_final_test454.json" "$R/e1_support_final_test454.json"
    "$PY" "$T/support.py" score "$OUT"/e4/abl_{0..3}.jsonl --out "$OUT/e4_support_ablation_test454.json" > /dev/null
    same_json "$OUT/e4_support_ablation_test454.json" "$R/e4_support_ablation_test454.json"
    "$PY" "$T/occlusion.py" score "$OUT"/e3/test_{0..3}.jsonl --out "$OUT/e3_occlusion_test654.json" > /dev/null
    same_json "$OUT/e3_occlusion_test654.json" "$R/e3_occlusion_test654.json"
    echo "== Fig. S1 (frames 557, 1146 and 966)"
    "$PY" "$T/figure_support.py" --nyu "$L" --support "$S" --frames 557 1146 966 \
        --pdf "$OUT/figures/support_examples.pdf" --out "$OUT/figures/e8_support_examples.json" > /dev/null
    same_json "$OUT/figures/e8_support_examples.json" "$HERE/figures/e8_support_examples.json"
    verdict "Level 2 (NYU Depth V2)"
}

benchmarks() {
    local bench=$(cd "$1" && pwd) dets=$(cd "$2" && pwd)
    hashes "$bench" 'SpatialRGPT-Bench_v1\.json|test_3d\.jsonl|SUNRGBD\.zip'
    echo "benchmark files match the paper's"
    mkdir -p "$OUT/logs"
    echo "== E2: the regions of every question decided by srm-v4 and srm-v3, then scored"
    "$PY" "$T/benchmarks.py" geometry --data "$bench" --dets "$dets" --workers "$JOBS" \
        --out "$OUT/e2_geometry.jsonl" > "$OUT/logs/e2_geometry.log" 2>&1
    "$PY" "$T/benchmarks.py" score "$OUT/e2_geometry.jsonl" --data "$bench" \
        --out "$OUT/e2_benchmarks_all.json" > /dev/null
    same_json "$OUT/e2_benchmarks_all.json" "$R/e2_benchmarks_all.json"
    verdict "Level 2 (benchmarks)"
}

detect() {
    local nyu=$1 bench=$2
    mkdir -p "$OUT"
    "$PY" "$T/detect.py" nyu --nyu "$nyu/nyu_depth_v2_labeled.mat" --out "$3"
    "$PY" "$T/benchmarks.py" images --data "$bench" --out "$OUT/bench_images.txt"
    same "$OUT/bench_images.txt" "$HERE/data/bench_images.txt"
    "$PY" "$T/detect.py" images --list "$OUT/bench_images.txt" --root "$bench" --out "$4"
    echo "detections written to $3 and $4"
}

overview() {
    "$PY" "$T/figure_scene.py" run --seq "$1" --frames 0:2000:40 --out "$OUT/overview"
    "$PY" "$T/figure_scene.py" draw --run "$OUT/overview/frame_000400.npz" --pdf "$OUT/figures/overview.pdf" \
        --out "$OUT/figures/e9_scene_overview.json"
    same_json "$OUT/figures/e9_scene_overview.json" "$HERE/figures/e9_scene_overview.json"
    verdict "Fig. 1"
}

latency() {
    mkdir -p "$OUT"
    "$PY" "$T/latency.py" --nyu "$1/nyu_depth_v2_labeled.mat" --splits "$1/splits.mat" \
        --out "$OUT/e7_latency_nyu.json"
    "$PY" - "$OUT/e7_latency_nyu.json" "$R/e7_latency_nyu.json" <<'EOF'
import json, sys
new, stored = (json.load(open(p)) for p in sys.argv[1:])
print(f"power mode: {new['power_mode'].splitlines()[0]} (paper: {stored['power_mode'].splitlines()[0]})")
for name, v in new["engines"].items():
    a, b = v["all"]["wall"], stored["engines"][name]["all"]["wall"]
    print(f"  {name}: end to end p50 / p95 {a['p50']:.0f} / {a['p95']:.0f} ms (paper: {b['p50']:.0f} / {b['p95']:.0f})")
EOF
}

case ${1:-} in
    numbers) [ $# -le 2 ] || { sed -n 2,21p "$0"; exit 2; }; numbers "${2:-}" ;;
    nyu) [ $# -eq 4 ] || { sed -n 2,21p "$0"; exit 2; }; nyu "$2" "$3" "$4" ;;
    benchmarks) [ $# -eq 3 ] || { sed -n 2,21p "$0"; exit 2; }; benchmarks "$2" "$3" ;;
    detect) [ $# -eq 5 ] || { sed -n 2,21p "$0"; exit 2; }; detect "$2" "$3" "$4" "$5" ;;
    overview) [ $# -eq 2 ] || { sed -n 2,21p "$0"; exit 2; }; overview "$2" ;;
    latency) [ $# -eq 2 ] || { sed -n 2,21p "$0"; exit 2; }; latency "$2" ;;
    *) sed -n 2,21p "$0"; exit 2 ;;
esac
