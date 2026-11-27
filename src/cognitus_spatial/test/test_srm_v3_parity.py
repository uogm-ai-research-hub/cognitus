"""srm-v3 decides exactly as the frozen prototypes of the method.

The fixture (``data/srm_v3``) holds NYU Depth V2 TRAIN frames with YOLOE-11s-seg masks and every decision the
frozen prototypes made on them, composed as srm-v3 composes them (``tools/srm_v3/reference.py``, run once on
the robot): gravity, object points, structure layer, region map, support forest (holder, type and deciding test
of every region), the TRUE pairs of left_of / above / in_front_of / near, and the occlusion votes.  The ten frames
cover 1 to 23 objects, floor, table and wall support, a broken support cycle and occlusion.

The prototypes are two-valued; srm-v3 abstains (UNKNOWN) by design where the sensor cannot decide (thin columns, a
region not seen, an inferred support edge).  Where it abstains on these frames is pinned too (``abstentions.json``,
taken from srm-v3 itself on 2026-10-10): a change in a shared helper that turned a decision into an abstention, or
the reverse, would otherwise pass as "allowed" (and move srm-v4's all-off parity with it).
"""

import json
from pathlib import Path

import numpy as np
import pytest

from cognitus_spatial.physical_relations import TRUE, UNKNOWN
from cognitus_spatial.srm3 import analyse

DATA = Path(__file__).parent / "data" / "srm_v3"
REFERENCE = json.loads((DATA / "reference.json").read_text())
ABSTENTIONS = json.loads((DATA / "abstentions.json").read_text())
ARRAYS = np.load(DATA / "frames.npz")
TYPE = {"ground": 0, "below": 1, "behind": 2}


def frame_inputs(index: int):
    rec = REFERENCE["frames"][index]
    H, W = REFERENCE["shape"]
    grid_mm = ARRAYS["depth_grid_mm"][index]
    depth = np.repeat(np.repeat(grid_mm, 2, 0), 2, 1).astype(np.float32) / np.float32(1000.0)
    depth[depth <= 0] = np.nan
    first = rec["first_mask"]
    masks = [np.unpackbits(ARRAYS["masks"][first + k])[:H * W].reshape(H, W).astype(bool)
             for k in range(len(rec["boxes"]))]
    return rec, depth, np.array(REFERENCE["K"]), masks


def pairs(R, label, state):
    ii, jj = np.nonzero(R.state[label] == state)
    return sorted([int(i), int(j)] for i, j in zip(ii, jj))


@pytest.mark.parametrize("index", range(len(REFERENCE["frames"])))
def test_srm_v3_reproduces_the_frozen_prototypes(index):
    rec, depth, K, masks = frame_inputs(index)
    scene = analyse(depth, K, masks, rec["boxes"])
    assert np.allclose(scene.up, rec["up"], rtol=0, atol=1e-12)
    assert [None if o is None else len(o.P) for o in scene.objects] == rec["n_points"]
    assert [None if o is None else len(o.S) for o in scene.objects] == rec["near_set"]
    assert [[s.kind, s.size] for s in scene.surfaces] == [rec["structure"][s] for s in rec["surface_nodes"]]
    assert np.bincount(scene.regions.labels.ravel(), minlength=scene.regions.n_regions + 1)[1:].tolist() == \
        rec["region_sizes"]
    assert sorted(scene.forest.ground) == rec["ground"]
    forest = {str(k): [e.holder, TYPE[e.type], e.path] for k, e in scene.forest.edges.items()}
    assert {str(i + 1) for i in range(len(masks))} <= set(forest)       # every object and its support chain
    assert forest == {k: rec["forest"][k] for k in forest}
    for label, ref in rec["relations"].items():
        # the frozen relations are two-valued: where srm-v3 abstains (an inferred support edge links the pair)
        # the reference may say TRUE; everywhere else the decisions are identical
        unknown = pairs(scene.relations, label, UNKNOWN)
        assert pairs(scene.relations, label, TRUE) == [p for p in ref if p not in unknown], label
    for label in scene.relations.state:                # where it abstains, exactly as pinned
        assert pairs(scene.relations, label, UNKNOWN) == ABSTENTIONS[index][label], label
    assert {f"{i},{j}": [v.valid, v.plus, v.minus] for (i, j), v in scene.occlusion.items()} == rec["occlusion"]
