#!/usr/bin/env bash
# Lay out the ScanNet v2 files that the naming runs read, for one scene list, and check them against the hashes the
# paper's runs used.  ScanNet is distributed under its Terms of Use: request access at http://www.scan-net.org/ and
# download, per scene, <scene>.aggregation.json and <scene>_2d-instance-filt.zip, plus the label file
# scannetv2-labels.combined.tsv.  For a full rerun of detection (level 3) also <scene>.sens.
#
#   papers/05-hierarchical-object-naming/data/prepare_scannet.sh <scans_dir> <labels_tsv> <scene_list> <inputs_dir>
#
#   <scans_dir>    ScanNet's scans folder: <scans_dir>/<scene>/<scene>.aggregation.json and _2d-instance-filt.zip
#   <scene_list>   data/test_scenes.txt (100 ScanNet v2 val scans) or data/calibration_scenes.txt (200 train scans)
#   <inputs_dir>   written: <inputs_dir>/scannet_annotations/{scannetv2-labels.combined.tsv,scenes/<scene>/...}
#
# The hashes are checked against data/test_inputs.sha256 or data/calibration_inputs.sha256 (chosen by the scene list).
set -euo pipefail
SCANS=$1 LABELS=$2 LIST=$3 OUT=$4
HERE=$(cd "$(dirname "$0")" && pwd)
case $(basename "$LIST") in
  test_scenes.txt) SUMS=$HERE/test_inputs.sha256 ;;
  calibration_scenes.txt) SUMS=$HERE/calibration_inputs.sha256 ;;
  *) echo "scene list must be data/test_scenes.txt or data/calibration_scenes.txt" >&2; exit 2 ;;
esac
A=$OUT/scannet_annotations
mkdir -p "$A/scenes"
cp "$LABELS" "$A/scannetv2-labels.combined.tsv"
while read -r s; do
  [ -n "$s" ] || continue
  d=$A/scenes/$s
  mkdir -p "$d"
  cp "$SCANS/$s/$s.aggregation.json" "$d/"
  if [ ! -e "$d/instance-filt/.complete" ]; then
    python3 -I -m zipfile -e "$SCANS/$s/${s}_2d-instance-filt.zip" "$d/"
    touch "$d/instance-filt/.complete"
  fi
done < "$LIST"
cd "$OUT"
grep "scannet_annotations/" "$SUMS" | sha256sum -c --quiet && echo "ScanNet annotations match the paper's inputs"
