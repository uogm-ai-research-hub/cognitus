#!/usr/bin/env bash
# Fetch SUN RGB-D (10,335 frames from four sensors, with their 3D boxes) from the official site, check the archive
# against the one the experiments read, and unpack it.
#   papers/02-depth-aware-spatial-relations/data/fetch_sun_rgbd.sh [<out_dir>]   (default: data/sun_rgbd)
# The harness takes <out_dir> as its SUN RGB-D root (SUN_RGBD=<out_dir>, which then holds SUNRGBD/).  Every frame
# is read, in sorted path order; the 3D boxes come from each frame's annotation3Dfinal/ file.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-data/sun_rgbd}
mkdir -p "$OUT"
cd "$OUT"
[ -s SUNRGBD.zip ] || curl -fL --retry 3 http://rgbd.cs.princeton.edu/data/SUNRGBD.zip -o SUNRGBD.zip
grep ' SUNRGBD.zip$' "$HERE/inputs.sha256" | sha256sum -c
[ -d SUNRGBD ] || unzip -q SUNRGBD.zip
n=$(find SUNRGBD -type d -name image | wc -l)
[ "$n" = 10335 ] || { echo "SUNRGBD: $n frames, expected 10335" >&2; exit 1; }
echo "SUNRGBD: 10335 frames"
