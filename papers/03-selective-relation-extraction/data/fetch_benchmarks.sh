#!/usr/bin/env bash
# Fetch the external benchmarks and their frames into <bench>, and check them against inputs.sha256:
# SpatialRGPT-Bench and CV-Bench from their Hugging Face dataset repositories, SUN RGB-D from its official site
# (unpacked to <bench>/SUNRGBD/), and the Hypersim frames the questions use from Apple's official archives
# (tools/relation_extraction/hypersim.py fetch: only the members a question needs, by HTTP range requests).
# With --questions, only the two benchmarks' question files (enough to rescore E2 from the stored records).
#   papers/03-selective-relation-extraction/data/fetch_benchmarks.sh <bench> [--questions]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
[ $# -eq 1 ] || { [ $# -eq 2 ] && [ "$2" = --questions ]; } || { sed -n 2,7p "$0"; exit 2; }
B=$1
mkdir -p "$B"
get() { [ -f "$B/$2" ] || curl -fL "$1" -o "$B/$2"; }
check() { (cd "$B" && grep -E "  ($1)\$" "$HERE/inputs.sha256" | sha256sum -c); }
get https://huggingface.co/datasets/a8cheng/SpatialRGPT-Bench/resolve/main/SpatialRGPT-Bench_v1.json \
    SpatialRGPT-Bench_v1.json
get https://huggingface.co/datasets/nyu-visionx/CV-Bench/resolve/main/test_3d.jsonl test_3d.jsonl
check 'SpatialRGPT-Bench_v1\.json|test_3d\.jsonl'
[ $# -eq 1 ] || exit 0
get https://rgbd.cs.princeton.edu/data/SUNRGBD.zip SUNRGBD.zip
check 'SUNRGBD\.zip'
[ -d "$B/SUNRGBD" ] || unzip -q "$B/SUNRGBD.zip" -d "$B"
python3 "$REPO/tools/relation_extraction/hypersim.py" fetch --data "$B"
