"""Whether a name is right (``loss``): the truth or a category above it; finer names apart; the track's loss."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decision import SILENT  # noqa: E402
from loss import FINER, RIGHT, WRONG, Judge, first_loss, track_loss  # noqa: E402
from toy_tree import TOY, node  # noqa: E402

CHAIR, ARMCHAIR, TABLE = node("chair.n.01"), node("armchair.n.01"), node("table.n.02")


def test_the_truth_or_any_category_above_it_is_right():
    judge = Judge(TOY)
    assert judge.relation(CHAIR, "armchair.n.01") == RIGHT
    assert judge.relation(node("furniture.n.01"), "armchair.n.01") == RIGHT
    assert judge.relation(node("seat.n.03"), "chair.n.01") == RIGHT
    assert judge.relation(TOY.node("couch"), "sofa.n.01") == RIGHT


def test_a_name_below_the_truth_is_finer_and_a_name_beside_it_wrong():
    judge = Judge(TOY)
    assert judge.relation(ARMCHAIR, "chair.n.01") == FINER
    assert judge.relation(TABLE, "chair.n.01") == WRONG
    assert judge.relation(node("sofa.n.01"), "chair.n.01") == WRONG
    assert judge.relation(node("container.n.01"), "cup.n.01") == RIGHT
    assert judge.relation(node("drinking_vessel.n.01"), "cup.n.01") == WRONG


def test_finer_names_count_as_wrong_unless_switched_off():
    said = np.array([[SILENT, CHAIR], [ARMCHAIR, TABLE]])
    codes = Judge(TOY).codes(said, "chair.n.01")
    assert codes.tolist() == [[SILENT, RIGHT], [FINER, WRONG]]
    assert Judge(TOY).wrong(codes).tolist() == [[False, False], [True, True]]
    assert Judge(TOY, finer_wrong=False).wrong(codes).tolist() == [[False, False], [False, True]]


def test_a_track_is_wrong_when_any_frame_said_a_wrong_name():
    said = np.array([[SILENT, CHAIR, CHAIR], [ARMCHAIR, CHAIR, TABLE], [CHAIR, CHAIR, CHAIR]])
    wrong = Judge(TOY).wrong(Judge(TOY).codes(said, "chair.n.01"))
    assert track_loss(wrong).tolist() == [1.0, 0.0, 1.0]
    assert first_loss(wrong, said).tolist() == [1.0, 0.0, 0.0]


def test_a_silent_track_loses_nothing():
    said = np.full((3, 2), SILENT)
    wrong = Judge(TOY).wrong(Judge(TOY).codes(said, "chair.n.01"))
    assert track_loss(wrong).tolist() == [0.0, 0.0]
    assert first_loss(wrong, said).tolist() == [0.0, 0.0]
    empty = np.zeros((0, 4), dtype=int)
    assert first_loss(empty.astype(bool), empty).tolist() == [0.0] * 4
