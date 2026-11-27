"""Missions as navigation actions for each kind of drive, and who goes first: stop over a person's command over
exploring."""

import math

import pytest

from cognitus_motion.commands import Step
from cognitus_motion.missions import Action, Arbiter, actions_for

POSE = (1.0, 2.0, math.pi / 2)
MIN_TURN = 0.24 * 0.27                  # rad: what the LIMO Pro turns on by after a stop at a look's rate


def test_a_turn_is_a_rotation_on_the_spot_the_way_asked_or_a_planned_manoeuvre():
    assert actions_for(Step("turn", 90.0), POSE, True) == [Action("rotate", math.radians(90))]
    assert actions_for(Step("turn", -270.0), POSE, True) == [Action("rotate", math.radians(-270))]   # the long way
    face = actions_for(Step("face", aim=(0.0, 2.0), target="tv#1"), POSE, True)                  # on its left
    assert len(face) == 1 and face[0].kind == "rotate" and face[0].value == pytest.approx(math.pi / 2)
    car = actions_for(Step("turn", 180.0), POSE, False)
    assert len(car) == 1 and car[0].kind == "navigate" and car[0].pose[:2] == POSE[:2]
    assert car[0].pose[2] == pytest.approx(-math.pi / 2)                 # a U-turn: the same place, facing back
    assert actions_for(Step("face", aim=(1.0, 5.0), target="tv#1"), POSE, True, min_turn=MIN_TURN) == []  # facing it
    assert actions_for(Step("turn", 3.0), POSE, True, min_turn=MIN_TURN) == []    # less than the base coasts by
    full = actions_for(Step("turn", 360.0), POSE, False, switch_help="Please switch me to four-wheel mode.",
                       min_turn=MIN_TURN)
    assert "all the way round" in full and full.endswith("four-wheel mode.")   # no heading to plan: said, not faked


def test_looking_around_needs_a_base_that_turns_in_place_and_backing_up_is_a_backup():
    looks = actions_for(Step("look_around"), POSE, True, look_rate=0.24)
    assert looks == [Action("look"), Action("rotate", 2 * math.pi, rate=0.24), Action("look")]   # here, all round,
                                                                                  # and the last frames measured
    assert "hasn't said how fast" in actions_for(Step("look_around"), POSE, True)   # perception's limit not known
    assert "steered like a car" in actions_for(Step("look_around"), POSE, False)
    assert "four-wheel" in actions_for(Step("look_around"), POSE, False, switch_help="Switch me to four-wheel mode.")
    assert actions_for(Step("back_up", 0.3), POSE, False) == [Action("backup", 0.3)]


def test_an_approach_plans_to_where_the_camera_guides_then_crawls_and_a_near_one_only_turns_and_crawls():
    goal = (1.0, 3.0, math.pi / 2)
    far = actions_for(Step("approach", 0.02, goal=goal, aim=(1.0, 3.5), target="box#1", limit=0.48), POSE, True)
    assert far == [Action("navigate", pose=goal), Action("crawl", 0.48)]
    near = actions_for(Step("approach", 0.02, goal=POSE, aim=(0.7, 2.3), target="box#1", limit=0.3), POSE, True)
    assert [a.kind for a in near] == ["rotate", "crawl"] and math.degrees(near[0].value) == pytest.approx(45)


def test_an_approach_s_crawl_is_measured_from_where_navigation_stopped():
    from cognitus_motion.missions import crawl_from_here
    step = Step("approach", 0.02, goal=(1.0, 0.0, 0.0), aim=(1.5, 0.0), target="box#1", limit=0.43)
    assert crawl_from_here(step, (0.94, 0.0, 0.0), 0.13) == (pytest.approx(0.49), pytest.approx(0.0))   # 6 cm short
    assert crawl_from_here(step, (1.03, 0.0, 0.0), 0.13)[0] == pytest.approx(0.40)                      # 3 cm beyond
    assert crawl_from_here(step, (0.50, 0.0, 0.0), 0.13)[0] == pytest.approx(0.56)        # no more than the bound
    length, facing = crawl_from_here(step, (0.94, 0.05, 0.1), 0.13)     # off the line, turned: face the box first
    assert length == pytest.approx(0.49) and facing == pytest.approx(math.atan2(-0.05, 0.56) - 0.1)


def test_stop_comes_before_a_command_which_comes_before_exploring():
    a = Arbiter(active=True, ready=True, seeing=True, located=True, wheels=True)
    assert a.wanted() is None
    a.give(Step("explore"), 1.0)
    assert a.wanted() == "explore"
    a.give(Step("turn", 90.0), 2.0)
    assert a.wanted() == "command"                                        # a person's command preempts exploring
    a.finished("command")
    assert a.wanted() == "explore"                                        # ... which goes on afterwards
    a.stop(3.0)
    assert a.wanted() is None and not a.exploring                         # stop: everything off, exploring paused
    assert not a.resume(2.5) and a.latched                                # asked before the stop: it holds
    assert a.resume(3.5)
    assert a.wanted() is None                                             # not resumed by itself
    a.give(Step("go_home", goal=None), 3.5)
    assert a.wanted() == "command"


def test_a_request_s_steps_run_in_their_order_and_a_newer_request_replaces_it():
    a = Arbiter(active=True, ready=True, seeing=True, located=True, wheels=True)
    assert not a.give(Step("turn", 180.0), 5.0)
    assert not a.give(Step("approach", 0.02, target="chair#1"), 5.0)      # "turn round and come to the chair"
    assert a.command.kind == "turn"
    a.finished("command")
    assert a.command.kind == "approach"                                   # then the next step of it
    assert a.give(Step("face", target="door#1"), 6.0)                     # "no, face the door": it replaces it
    assert [s.kind for s in a.commands] == ["face"]
    a.abandon()
    assert a.command is None


def test_nothing_runs_unless_activated_with_the_wheels_on_navigation_up_the_camera_the_input_and_the_place_known():
    a = Arbiter(ready=True, seeing=True, located=True, exploring=True)
    assert a.wanted() is None
    a.activate()
    assert a.wanted() is None                                             # the governor keeps the wheels off
    a.wheels = True
    a.ready = False
    assert a.wanted() is None                                             # navigation restarting for a new drive
    a.ready, a.seeing = True, False
    assert a.wanted() is None                                             # a recorded scene is the input
    a.seeing, a.located = True, False
    assert a.wanted() is None                                             # finding out where it is, or carried
    a.located = True
    assert a.wanted() == "explore"
    a.sleep()
    assert a.wanted() is None and not a.exploring
    a.stop(10.0)
    a.activate()
    a.give(Step("turn", 90.0), 9.0)
    assert a.wanted() == "command"                                        # an Activate starts afresh
