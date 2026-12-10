"""The compared methods (``baselines``): per-frame argmax and climbing, track vote, multi-view accumulation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import PROBABILITIES, VIEWS, FrameArgmax, FrameClimb, MultiView, TrackVote, methods  # noqa: E402
from decision import HALF_LIFE, PRIOR, SILENT, Pooled  # noqa: E402
from evidence import FULL, UNWEIGHTED  # noqa: E402
from toy_tree import TOY, node, sighting, track  # noqa: E402

ARMCHAIR = node("armchair.n.01")


def p(value):
    return PROBABILITIES.index(value)


def test_frame_argmax_says_the_top_label_once_its_confidence_reaches_the_threshold():
    out = FrameArgmax(TOY).said(track([sighting(0, "armchair", 0.6)]))
    assert (out[0, :p(0.6)] == SILENT).all() and (out[0, p(0.6):] == ARMCHAIR).all()
    out = FrameArgmax(TOY).said(track([sighting(0, "wall", 0.95), sighting(0, "chair", 0.5)]))
    assert (out == SILENT).all()                     # the frame's top label names no object


def test_frame_climbing_backs_off_from_split_scores_to_their_parent():
    scores = (("armchair", 0.4), ("swivel chair", 0.35))
    out = FrameClimb(TOY).said(track([sighting(0, "armchair", 0.4, scores=scores)]))
    assert out[0, p(0.4)] == ARMCHAIR
    assert out[0, p(0.7)] == node("chair.n.01")      # 0.4 + 0.35
    assert out[0, p(0.8)] == SILENT
    assert (FrameClimb(TOY).said(track([sighting(0, "wall", 0.9)])) == SILENT).all()


def test_frame_climbing_caps_a_category_probability_at_one():
    scores = (("armchair", 0.8), ("swivel chair", 0.7))
    out = FrameClimb(TOY).said(track([sighting(0, "armchair", 0.8, scores=scores)]))
    assert out[0, 0] == node("chair.n.01")


def test_the_track_vote_backs_off_the_winning_kind_on_averaged_probabilities():
    out = TrackVote(TOY).said(track([sighting(0, "armchair", 0.9), sighting(1, "armchair", 0.9),
                                     sighting(2, "table", 0.95)]))
    assert out[0, p(0.9)] == ARMCHAIR
    assert out[2, p(0.6)] == ARMCHAIR                # 1.8 / 3 frames
    assert out[2, p(0.9)] == node("furniture.n.01")  # 2.75 / 3
    assert out[2, p(0.95)] == SILENT


def test_multi_view_says_the_label_with_most_pixels_once_seen_in_enough_views():
    out = MultiView(TOY).said(track([sighting(0, "armchair", pixels=100), sighting(1, "table", pixels=300),
                                     sighting(2, "armchair", pixels=250)]))
    assert out[0].tolist() == [SILENT] * (len(VIEWS) - 1) + [ARMCHAIR]
    assert out[1, VIEWS.index(2)] == node("table.n.02")
    assert out[2, VIEWS.index(3)] == ARMCHAIR and out[2, VIEWS.index(4)] == SILENT


def test_every_method_names_each_decision_frame_over_its_own_grid_with_ours_first():
    all_methods = methods(TOY)
    assert all_methods[0].name == "ours"
    assert len({m.name for m in all_methods}) == len(all_methods)
    t = track([sighting(0, "armchair"), sighting(0, "wall"), sighting(1, "wall"), sighting(3, "chair")])
    for m in all_methods:
        assert all(a > b for a, b in zip(m.grid, m.grid[1:]))
        assert m.said(t).shape == (3, len(m.grid))


def test_the_paper_rule_and_its_ablations_pool_evidence_with_the_half_life_and_prior_given():
    pooled = [m for m in methods(TOY, 2.0, 3.0) if isinstance(m, Pooled)]
    assert [(m.name, m.up, m.commit, m.weighting) for m in pooled] == [
        ("ours", True, True, UNWEIGHTED), ("ours_no_tree", False, True, UNWEIGHTED),
        ("ours_no_commitment", True, False, UNWEIGHTED), ("ours_weighted", True, True, FULL),
        ("ours_no_tree_no_commitment", False, False, UNWEIGHTED)]
    assert all(m.half_life_s == 2.0 and m.prior == 3.0 for m in pooled)
    assert all(m.half_life_s == HALF_LIFE == 4.0 and m.prior == PRIOR for m in methods(TOY) if isinstance(m, Pooled))
