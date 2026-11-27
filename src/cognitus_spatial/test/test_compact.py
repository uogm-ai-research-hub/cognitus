"""The scene graph of a physical engine travels without the edges a reader can rebuild, and the reader rebuilds
them exactly: the same edges, states, values and order, on the srm-v3 parity frames, for srm-v3 and srm-v4."""

import math

import pytest

from cognitus_spatial import srm3, srm4
from cognitus_spatial.compact import compact, expand
from cognitus_spatial.physical_relations import TRUE, UNKNOWN
from cognitus_spatial.pipeline import support_record
from cognitus_spatial.relations import RelationEdge

from test_srm_v3_parity import frame_inputs


def graph(scene, n):
    """Edges and support records as the pipeline puts them in a SceneFrame."""
    edges = [RelationEdge(i, j, label, {"value": v}) for i, j, label, v in scene.relations.edges(TRUE)]
    edges += [RelationEdge(i, j, label, {"state": "unknown"}) for i, j, label, _ in scene.relations.edges(UNKNOWN)]
    ground = scene.forest.ground if scene.forest else set()
    support = [support_record(scene.forest.edges.get(i + 1) if scene.forest else None, n, ground) for i in range(n)]
    return edges, support, scene.gravity_source


def over_the_wire(edges):
    """What a reader gets back from the message: the value, or the unknown flag (msg_to_frame)."""
    return [RelationEdge(e.src_idx, e.dst_idx, e.label, {"state": "unknown"} if e.attributes.get("state") == "unknown"
                         else {"value": float(e.attributes["value"])}) for e in edges]


def key(e):
    v = e.attributes.get("value", float("nan"))
    return e.src_idx, e.dst_idx, e.label, e.attributes.get("state"), None if math.isnan(v) else round(v, 12)


@pytest.mark.parametrize("analyse", [srm3.analyse, srm4.analyse], ids=["srm-v3", "srm-v4"])
@pytest.mark.parametrize("index", [0, 2, 7, 9])
def test_the_rebuilt_edges_are_the_engines_edges(analyse, index):
    rec, depth, K, masks = frame_inputs(index)
    n = len(masks)
    edges, support, gravity = graph(analyse(depth, K, masks, rec["boxes"]), n)
    sent = compact(edges, n, support, gravity)
    assert len(sent) < len(edges)
    rebuilt = expand(over_the_wire(sent), n, support, gravity)
    assert [key(e) for e in rebuilt] == [key(e) for e in over_the_wire(edges)]


def test_without_gravity_every_support_pair_is_rebuilt_unknown():
    rebuilt = expand([RelationEdge(0, 1, "near", {"value": 0.2})], 2, [], "none")
    assert {(e.src_idx, e.dst_idx, e.label) for e in rebuilt if e.attributes.get("state") == "unknown"} == \
        {(0, 1, "on"), (0, 1, "attached_to"), (1, 0, "on"), (1, 0, "attached_to"), (0, 1, "coplanar")}
