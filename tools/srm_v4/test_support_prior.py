"""Support knowledge (``support_prior.py``, a contestant of ``measure.py``) holds back a support people rarely see."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from support_prior import SupportPrior, support_prior  # noqa: E402

# 30 frames with a cup on a table in 10 of them; chairs and tables together in all 30, a chair drawn on a table once
FRAMES = ([("kitchen_0001", frozenset({"cup", "table", "chair"}), frozenset({("cup", "table")})) for _ in range(10)]
          + [("kitchen_0002", frozenset({"cup", "table", "chair"}), frozenset()) for _ in range(19)]
          + [("kitchen_0003", frozenset({"cup", "table", "chair"}), frozenset({("chair", "table")}))])
PRIOR = SupportPrior(FRAMES)


def test_a_support_people_rarely_draw_is_held_back_and_one_they_draw_is_kept():
    assert PRIOR.withheld("chair", "table")                      # 1 of 30 frames together
    assert not PRIOR.withheld("cup", "table")                     # 10 of 30
    assert not PRIOR.withheld("chair", "floor") and not PRIOR.withheld("table", "table")


def test_too_few_frames_together_say_nothing_and_a_recording_can_be_left_out():
    assert not SupportPrior(FRAMES[:15]).withheld("chair", "table")      # 15 frames: below 20
    assert not PRIOR.withheld("chair", "table", exclude_scene="kitchen_0002")   # 11 frames left


def test_the_shipped_statistics_hold_back_a_chair_on_a_table_but_not_a_cup():
    assert support_prior().withheld("chair", "table") and not support_prior().withheld("cup", "table")
