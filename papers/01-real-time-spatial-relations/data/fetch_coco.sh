#!/usr/bin/env bash
# Fetch COCO val2017 (images and instance annotations) and the six detectors' weights from their official sources,
# and check them against the files the stored results were computed from.
#   papers/01-real-time-spatial-relations/data/fetch_coco.sh [<out_dir>]   (default: data/coco)
# <out_dir>/val2017/ holds the 5,000 images (814,705,164 bytes), <out_dir>/annotations/instances_val2017.json the
# boxes, <out_dir>/weights/ the detector weights; data/inputs.sha256 holds their hashes.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-data/coco}
mkdir -p "$OUT/weights"
cd "$OUT"
fetch() { [ -s "$2" ] || curl -fL --retry 3 "$1" -o "$2"; }

fetch http://images.cocodataset.org/zips/val2017.zip val2017.zip
fetch http://images.cocodataset.org/annotations/annotations_trainval2017.zip annotations_trainval2017.zip
unzip -qn val2017.zip
unzip -qn annotations_trainval2017.zip annotations/instances_val2017.json

# The YOLOv8 files are fetched from an Ultralytics assets release (YOLO_RELEASE to choose another); the hash check
# below decides whether they are the files of the stored runs.
YOLO=${YOLO_RELEASE:-https://github.com/ultralytics/assets/releases/download/v8.2.0}
for m in yolov8n yolov8s yolov8m yolov8l; do fetch "$YOLO/$m.pt" "weights/$m.pt"; done
for f in fasterrcnn_resnet50_fpn_coco-258fb6c6.pth ssd300_vgg16_coco-b556d3b4.pth; do
    fetch "https://download.pytorch.org/models/$f" "weights/$f"
done

sha256sum -c "$HERE/inputs.sha256"
n=$(find val2017 -maxdepth 1 -name '*.jpg' | wc -l)
bytes=$(find val2017 -maxdepth 1 -name '*.jpg' -printf '%s\n' | awk '{s += $1} END {print s}')
[ "$n" = 5000 ] && [ "$bytes" = 814705164 ] || {
    echo "val2017: $n files, $bytes bytes; expected 5000, 814705164" >&2
    exit 1
}
echo "val2017: 5000 images, 814705164 bytes"
