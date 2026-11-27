"""Versioned relation engines: the 2D baseline never reads depth; the depth-aware engines do."""

import numpy as np

from cognitus_spatial import DepthFeatureExtractor, compute_relations
from cognitus_spatial.engines import ENGINES, LATEST, engine


def relations_with(name):
    config = engine(name).configure("nyu_kinect", intrinsics=(520.0, 520.0, 320.0, 240.0))
    depth = np.full((480, 640), 3.0, np.float32)
    depth[100:300, 100:200] = 1.0                       # a near object
    depth[120:280, 400:500] = 2.5                       # a far one, beside it
    boxes = [(100, 100, 200, 300), (400, 120, 500, 280)]
    extractor = DepthFeatureExtractor(config)
    return {e.label for e in compute_relations([extractor.extract(depth, b) for b in boxes], boxes, config)}


def test_engines_are_registered_with_their_relation_sets():
    assert LATEST == "srm-v4"
    assert len(ENGINES["srm-v1"].relations) == 7 and len(ENGINES["srm-v2"].relations) == 13
    assert len(ENGINES["srm-v3"].relations) == 13 and ENGINES["srm-v3"].physical


def test_srm_v1_is_image_plane_only_and_srm_v2_adds_depth_relations():
    v1, v2 = relations_with("srm-v1"), relations_with("srm-v2")
    assert v1 <= set(ENGINES["srm-v1"].relations)
    assert {"in_front_of", "behind"} <= v2
    assert v1 <= v2
