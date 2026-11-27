#!/usr/bin/env bash
# Fetch the labelled set of NYU Depth V2 (1,449 frames with instance masks) from the official site and check it
# against the file the experiments read.
#   papers/02-depth-aware-spatial-relations/data/fetch_nyu.sh [<out_dir>]   (default: data/nyu_v2)
# The harness takes <out_dir> as its NYU root (NYU_V2=<out_dir>).  It reads every frame in the file's order; the
# official train and test split file is not used.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-data/nyu_v2}
mkdir -p "$OUT"
cd "$OUT"
[ -s nyu_depth_v2_labeled.mat ] || \
    curl -fL --retry 3 http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat \
        -o nyu_depth_v2_labeled.mat
grep ' nyu_depth_v2_labeled.mat$' "$HERE/inputs.sha256" | sha256sum -c
