"""The detections file (``detect_scannet``) as ``run_oracle`` reads it: one line per detection, the mask exact, the
tracker's fields along."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cognitus_spatial.tracking import TrackingConfig  # noqa: E402

from detect_scannet import detection_line  # noqa: E402
from run_oracle import frame_sightings, read_detections  # noqa: E402
from scannet import decode_mask  # noqa: E402

H, W = 48, 64


def test_a_written_scene_reads_back_with_its_masks_quality_and_classes(tmp_path):
    pytest.importorskip("pycocotools")                               # the masks are COCO run-length encodings
    instances = np.zeros((H, W), dtype=np.uint8)
    instances[10:30, 5:25] = 1                                       # objectId 0
    chair = np.zeros((H, W), dtype=bool)
    chair[11:30, 5:23] = True
    chair[12, 23:26] = True                                          # not a box: runs cross columns unevenly
    wall = np.zeros((H, W), dtype=bool)
    wall[:5] = True
    lines = [detection_line(20, "chair", 0.8, (5.0, 11.0, 26.0, 30.0), "NOISY", chair,
                            [("chair", 0.8), ("armchair", 0.3)], 3, "chair", (0.1, -0.2, 1.5), (0.5, 0.9)),
             detection_line(20, "wall", 0.9, (0.0, 0.0, 64.0, 5.0), "UNKNOWN", wall, [("wall", 0.9)], 4, None,
                            (np.nan,) * 3, (np.nan, np.nan))]
    path = tmp_path / "scene0000_00.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))

    read = read_detections(path)
    assert list(read) == [20] and [d["q"] for d in read[20]] == ["NOISY", "UNKNOWN"]
    assert [(d["track"], d["track_label"]) for d in read[20]] == [(3, "chair"), (4, None)]
    assert [(d["position"], d["size_m"]) for d in read[20]] == [([0.1, -0.2, 1.5], [0.5, 0.9]),
                                                                ([None] * 3, [None, None])]
    assert np.array_equal(decode_mask(read[20][0]["mask"], (H, W)), chair)
    assert np.array_equal(decode_mask(read[20][1]["mask"], (H, W)), wall)
    found = frame_sightings(read[20], instances, 20, TrackingConfig(), 0.5)          # the wall is routed out
    assert [(oid, s.label, s.scores, line["track"]) for oid, s, line in found] == \
        [(0, "chair", (("chair", 0.8), ("armchair", 0.3)), 3)]
    assert found[0][1].measured == pytest.approx(0.8 * dict(TrackingConfig().depth_trust)["NOISY"])
