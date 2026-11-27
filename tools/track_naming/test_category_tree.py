"""The category tree over the detector's labels (``cognitus_spatial.track_naming.Tree``): pooling, information
content, truths."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toy_tree import LABELS, TOY, node  # noqa: E402
from cognitus_spatial.track_naming import MIN_INFORMATION, Tree  # noqa: E402


def test_a_category_holds_the_evidence_of_every_label_below_it():
    nodes, evidence, total = TOY.pool({"armchair": 1.0, "swivel chair": 0.5, "table": 0.25})
    pooled = dict(zip(nodes.tolist(), evidence.tolist()))
    assert pooled[node("armchair.n.01")] == 1.0
    assert pooled[node("chair.n.01")] == 1.5
    assert pooled[node("seat.n.03")] == 1.5
    assert pooled[node("furniture.n.01")] == 1.75
    assert pooled[node("object.n.01")] == 1.75
    assert total == 1.75


def test_without_the_tree_only_the_label_senses_get_evidence():
    nodes, evidence, total = TOY.pool({"armchair": 1.0, "swivel chair": 0.5}, up=False)
    assert dict(zip(nodes.tolist(), evidence.tolist())) == {node("armchair.n.01"): 1.0, node("swivel_chair.n.01"): 0.5}
    assert total == 1.5


def test_a_label_without_a_sense_counts_in_the_total_only():
    nodes, evidence, total = TOY.pool({"chair": 1.0, "wall": 0.5})
    assert node("chair.n.01") in nodes.tolist()
    assert total == 1.5
    assert TOY.node("wall") == -1 and TOY.chain("wall").size == 0


def test_synonyms_share_one_place_and_a_sense_with_two_parents_reaches_both():
    assert TOY.node("couch") == TOY.node("Sofa ") == node("sofa.n.01")
    nodes, _, _ = TOY.pool({"cup": 1.0})
    assert {node("container.n.01"), node("crockery.n.01")} <= set(nodes.tolist())


def test_information_is_what_a_name_rules_out_among_the_label_senses():
    assert len(TOY.chains) == 13
    assert TOY.information[node("furniture.n.01")] == pytest.approx(math.log2(13 / 6))
    assert TOY.information[node("chair.n.01")] == pytest.approx(math.log2(13 / 3))
    assert TOY.information[node("object.n.01")] == 0.0
    assert TOY.speakable(np.array([node("furniture.n.01"), node("object.n.01")])).tolist() == [True, False]
    assert TOY.coverage(np.array([-1, node("armchair.n.01"), node("object.n.01")])).tolist() == [0.0, 1.0, 0.0]


def test_a_category_over_a_single_sense_ranks_after_that_sense():
    assert TOY.information[node("crockery.n.01")] == TOY.information[node("cup.n.01")]
    assert TOY.rank[node("cup.n.01")] < TOY.rank[node("crockery.n.01")]
    assert TOY.rank[node("chair.n.01")] < TOY.rank[node("seat.n.03")] < TOY.rank[node("furniture.n.01")]


def test_reviewed_categories_are_those_on_a_trusted_label_chain():
    assert TOY.reviewed[node("container.n.01")]
    assert not TOY.reviewed[node("drinking_vessel.n.01")]
    assert not TOY.reviewed[node("abalone.n.01")]
    assert TOY.reviewed[node("animal.n.01")]


def test_only_a_label_sense_is_a_checkable_truth():
    assert TOY.checkable("chair.n.01")
    assert not TOY.checkable("furniture.n.01")
    assert not TOY.checkable("")


def test_a_chain_must_start_with_its_sense_and_a_sense_has_one_chain():
    with pytest.raises(ValueError):
        Tree.from_labels({"chair": ("chair.n.01", ("seat.n.03", "object.n.01"), True)})
    with pytest.raises(ValueError):
        Tree.from_labels({"chair": ("chair.n.01", ("chair.n.01", "seat.n.03"), True),
                          "seat": ("chair.n.01", ("chair.n.01", "object.n.01"), True)})
    assert len(Tree.from_labels(LABELS).nodes) == len(TOY.nodes)


def test_the_product_vocabulary_says_nothing_only_with_object_whole_and_artifact():
    tree = Tree.from_vocabulary()
    assert {"chair.n.01", "seat.n.03", "furniture.n.01"} <= {tree.nodes[n] for n in tree.chain("armchair")}
    assert tree.node("swivel chair") != tree.node("chair")
    quiet = {tree.nodes[i] for i in np.flatnonzero(tree.information < MIN_INFORMATION)}
    assert quiet == {"object.n.01", "whole.n.02", "artifact.n.01"}
