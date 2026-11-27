"""A track's evidence (``evidence``): the product's weights, an overlapped box as a partial view, fading, pooling."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence import FULL, UNWEIGHTED, Evidence, Sighting, measure, scene_object  # noqa: E402
from toy_tree import TOY, node, sighting, track  # noqa: E402

W, H = 640, 480


def test_a_clear_measured_box_weighs_its_confidence_and_noisy_depth_less():
    weights = measure([scene_object("chair", 0.8, (100, 100, 200, 200), "KNOWN")], W, H)
    assert weights == [pytest.approx((0.8, 0.8))]
    weights = measure([scene_object("chair", 0.8, (100, 100, 200, 200), "NOISY")], W, H)
    assert weights == [pytest.approx((0.56, 0.56))]


def test_an_overlapped_box_is_a_partial_view_in_the_full_weighting_only():
    objects = [scene_object("chair", 0.8, (100, 100, 200, 200), "KNOWN"),
               scene_object("table", 0.6, (150, 150, 250, 250), "KNOWN"),
               scene_object("cup", 0.5, (400, 300, 450, 350), "KNOWN")]
    assert measure(objects, W, H) == [pytest.approx((0.8, 0.4)), pytest.approx((0.6, 0.3)), pytest.approx((0.5, 0.5))]


def test_a_box_cut_by_the_border_and_overlapped_is_one_partial_view():
    objects = [scene_object("chair", 0.8, (0, 100, 200, 200), "KNOWN"),
               scene_object("table", 0.6, (150, 150, 250, 250), "KNOWN")]
    assert measure(objects, W, H)[0] == pytest.approx((0.4, 0.4))


def test_each_weighting_takes_its_own_value():
    s = Sighting(0, 0.0, "chair", 0.9, 0.45, 0.225)
    assert [s.value(w) for w in (UNWEIGHTED, FULL)] == [1.0, 0.225]
    with pytest.raises(ValueError):
        s.value("pixels")
    assert s.ranked() == (("chair", 0.9),)


def test_evidence_fades_with_the_product_half_life_and_pools_up_the_tree():
    evidence = Evidence(TOY)
    evidence.add([sighting(0, "chair", weight=1.0)])
    evidence.add([sighting(4, "armchair", weight=1.0)])
    nodes, weights, total = evidence.pooled()
    pooled = dict(zip(nodes.tolist(), weights.tolist()))
    assert pooled[node("chair.n.01")] == pytest.approx(1.5)
    assert pooled[node("armchair.n.01")] == pytest.approx(1.0)
    assert total == pytest.approx(1.5)


def test_the_ablations_switch_on_the_weights_or_off_the_tree():
    s = Sighting(0, 0.0, "armchair", 0.9, 0.45, 0.225)
    for weighting, value in ((UNWEIGHTED, 1.0), (FULL, 0.225)):
        evidence = Evidence(TOY, weighting)
        evidence.add([s])
        assert evidence.pooled()[2] == pytest.approx(value)
    flat = Evidence(TOY, up=False)
    flat.add([s])
    assert flat.pooled()[0].tolist() == [node("armchair.n.01")]


def test_a_track_speaks_once_per_frame_it_was_sighted_in():
    t = track([sighting(0, "chair"), sighting(0, "table"), sighting(2, "chair")])
    frames = list(t.frames())
    assert [stamp for stamp, _ in frames] == [0.0, 2.0]
    assert [len(group) for _, group in frames] == [2, 1]
    assert t.decisions == 2
