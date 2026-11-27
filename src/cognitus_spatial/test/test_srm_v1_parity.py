"""srm-v1 reproduces the reference implementation of SRM v1 exactly.

The fixture holds 200 random scenes and every relation the original 2D
implementation produced for them (near and overlap are emitted for both
orderings there, once per unordered pair here; they are compared unordered).
"""

import json
from pathlib import Path

import numpy as np

from cognitus_spatial import DepthFeatureExtractor, compute_relations
from cognitus_spatial.engines import engine

REFERENCE = json.loads((Path(__file__).parent / "data" / "srm_v1_reference.json").read_text())
LABEL = {"near": "near_refined", "overlap": "overlap_refined", "on": "on_refined"}
SYMMETRIC = {"near_refined", "overlap_refined"}


def key(i, label, j):
    return (min(i, j), label, max(i, j)) if label in SYMMETRIC else (i, label, j)


def test_srm_v1_matches_the_reference_implementation_on_every_scene():
    config = engine("srm-v1").configure("nyu_kinect", intrinsics=(520.0, 520.0, 320.0, 240.0))
    extractor = DepthFeatureExtractor(config)
    depth = np.full((480, 640), 2.0, np.float32)
    for scene in REFERENCE["scenes"]:
        boxes = [tuple(b) for b in scene["boxes"]]
        expected = {key(i, LABEL.get(r, r), j) for i, r, j in scene["relations"]}
        produced = {key(e.src_idx, e.label, e.dst_idx)
                    for e in compute_relations([extractor.extract(depth, b) for b in boxes], boxes, config)}
        assert produced == expected
