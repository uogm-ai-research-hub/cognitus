#!/usr/bin/env bash
# Fetch the NYU Depth V2 inputs from the official server and check them against inputs.sha256: the labelled set and
# the support labels of Silberman et al. (tools/srm_v4/measure.py fetch) and the official train/test split.  Given
# the NYUv2-OR archive (downloaded by hand from the link in the P2ORM repository), also check it and unpack it.
#   papers/03-selective-relation-extraction/data/fetch_nyu.sh <nyu> [<NYUv2_OR.zip> <or>]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
[ $# -eq 1 ] || [ $# -eq 3 ] || { sed -n 2,5p "$0"; exit 2; }
NYU=$1
python3 "$REPO/tools/srm_v4/measure.py" fetch --dir "$NYU"
[ -f "$NYU/splits.mat" ] \
    || curl -fL http://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat -o "$NYU/splits.mat"
(cd "$NYU" && grep -E '  (nyu_depth_v2_labeled|splits|support_labels)\.mat$' "$HERE/inputs.sha256" | sha256sum -c)
if [ $# -eq 3 ]; then
    echo "$(grep '  NYUv2_OR.zip$' "$HERE/inputs.sha256" | cut -d' ' -f1)  $2" | sha256sum -c
    mkdir -p "$3" && unzip -q -n "$2" -d "$3"
    echo "NYUv2-OR unpacked into $3: pass occlusion.py --or the folder that holds test_iids.txt and data/"
fi
