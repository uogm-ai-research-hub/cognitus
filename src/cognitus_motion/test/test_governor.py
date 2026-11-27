"""The motion governor, the last gate before the wheels: zero on any doubt, speed limits, a stop latch that holds,
activation, watchdogs on the obstacle sensors, the drive the base is in (a made-up robot, so nothing here depends on
one robot model)."""

import math

import pytest

from cognitus_motion.governor import Governor, GovernorConfig
from cognitus_motion.robot import BaseState, RobotProfile

ROBOT = RobotProfile.from_dict({
    "name": "test_bot", "footprint": {"front": 0.18, "rear": 0.18, "half_width": 0.125}, "height": 0.3,
    "drives": {"differential": {"max_forward": 0.25, "max_reverse": 0.10, "max_turn": 0.6, "reaction_s": 0.3,
                                "brake_decel": 1.0},
               "ackermann": {"max_forward": 0.25, "max_reverse": 0.10, "max_turn": 0.6, "min_turn_radius": 0.5,
                             "reaction_s": 0.3, "brake_decel": 1.0}},
    "preferred": "differential"})
CONFIG = GovernorConfig(robot=ROBOT)
DIFF = ROBOT.drive("differential")
MAX_FORWARD, MAX_REVERSE, MAX_TURN = CONFIG.limits(DIFF)
SOURCES = ("odometry", "fused", "lidar", "depth", "drops")    # the watched inputs (the drop check: drops)


def base(drive="differential", commanded=True, fault=None):
    return BaseState(drive, commanded, fault, 12.0)


def fresh(g, t, drive=None):
    """Every input of the governor arrives at ``t``."""
    g.set_base(base(drive or g.base.value.drive) if drive or g.base else base(), t)
    for source in SOURCES:
        g.heard(source, t)


def ready(now=10.0, config=None, drive="differential"):
    """An enabled, activated governor with every input fresh at ``now``."""
    g = Governor(config or CONFIG)
    g.enabled = g.active = True
    fresh(g, now, drive)
    return g


def drive(g, linear, angular, now=10.0, steps=40, dt=0.05, keep=()):
    """Hold a request for ``steps`` steps, every input fresh except ``keep`` (left as it was); the last output."""
    out = None
    for k in range(steps):
        t = now + k * dt
        g.set_request(linear, angular, t)
        g.set_base(g.base.value, t)
        for source in SOURCES:
            if source not in keep:
                g.heard(source, t)
        out = g.step(t, dt)
    return out


def test_nothing_moves_unless_enabled_activated_and_every_input_is_fresh():
    g = Governor(CONFIG)
    g.set_request(0.2, 0.0, 10.0)
    assert g.step(10.0, 0.05) == (0.0, 0.0) and g.reason == "disabled"
    g = ready()
    g.active = False
    g.set_request(0.2, 0.0, 10.0)
    assert g.step(10.0, 0.05) == (0.0, 0.0) and g.reason == "not activated"
    for missing, reason in (("odometry", "no odometry"), ("fused", "no fused odometry"), ("lidar", "no lidar scan")):
        g = ready()
        g.seen[missing] = -math.inf
        g.set_request(0.2, 0.0, 10.0)
        assert g.step(10.0, 0.05) == (0.0, 0.0) and g.reason == reason
    g = ready()
    g.base = None
    g.set_request(0.2, 0.0, 10.0)
    assert g.step(10.0, 0.05) == (0.0, 0.0) and g.reason == "no base status"
    g = ready()
    assert g.step(10.0, 0.05) == (0.0, 0.0) and g.reason == "idle"


def test_a_silent_sensor_stops_the_robot_within_its_timeout():
    g = ready()
    assert drive(g, 0.2, 0.0)[0] > 0.1
    assert drive(g, 0.2, 0.0, now=12.0, steps=10, keep=("lidar",)) == (0.0, 0.0) and g.reason == "no lidar scan"
    g = ready()
    drive(g, 0.2, 0.0)
    assert drive(g, 0.2, 0.0, now=12.0, steps=15, keep=("depth",)) == (0.0, 0.0) and g.reason == "no depth camera"
    assert drive(g, -0.05, 0.0, now=14.0, steps=10, keep=("depth",))[0] < 0      # backwards needs no camera
    g = ready()
    drive(g, 0.2, 0.0)
    assert drive(g, 0.2, 0.0, now=12.0, steps=15, keep=("drops",)) == (0.0, 0.0) and g.reason == "no drop check"
    g = ready()
    v, _ = drive(g, 0.2, 0.0)
    t = 10.0 + 40 * 0.05
    fresh(g, t + 0.5)
    assert g.step(t + 0.5, 0.05) == (0.0, 0.0) and g.reason == "idle"           # the request is 0.55 s old


def test_the_base_must_be_commanded_without_fault_and_in_a_drive_of_the_profile():
    for state, reason in ((base("omni"), "drive I can't use (omni)"), (base(commanded=False), "commanded"),
                          (base(fault="base error 0x0004"), "error 0x0004"), (base("unknown"), "can't use")):
        g = ready()
        g.set_base(state, 10.0)
        g.set_request(0.2, 0.0, 10.0)
        assert g.step(10.0, 0.05) == (0.0, 0.0) and reason in g.reason


def test_the_stop_latch_holds_until_resumed_and_a_bad_number_latches_it():
    g = ready()
    drive(g, 0.2, 0.0)
    g.stop("the person said stop")
    assert drive(g, 0.2, 0.0, now=12.0) == (0.0, 0.0) and "the person said stop" in g.reason
    g.resume()
    assert drive(g, 0.2, 0.0, now=14.0)[0] > 0.1
    g.set_request(float("nan"), 0.0, 16.0)
    assert g.latched and g.step(16.0, 0.05) == (0.0, 0.0)


def test_speeds_are_capped_scaled_for_a_slow_run_and_rise_gradually_but_fall_at_once():
    g = ready()
    g.set_request(5.0, 5.0, 10.0)
    v, w = g.step(10.0, 0.05)
    assert v == pytest.approx(CONFIG.max_accel * 0.05) and w == pytest.approx(CONFIG.max_turn_accel * 0.05)
    v, w = drive(g, 5.0, 5.0)
    assert v == pytest.approx(MAX_FORWARD) and w == pytest.approx(MAX_TURN)
    g.set_request(0.0, 0.0, 13.0)
    fresh(g, 13.0)
    assert g.step(13.0, 0.05) == (0.0, 0.0)                 # a stop is never ramped
    assert drive(ready(), -5.0, 0.0)[0] == pytest.approx(-MAX_REVERSE)
    slow = GovernorConfig(robot=ROBOT, speed_scale=0.4)       # a slow run: 40 % of the drive's limits
    assert drive(ready(config=slow), 5.0, 0.0)[0] == pytest.approx(0.4 * MAX_FORWARD)


def test_a_change_of_direction_passes_through_zero():
    g = ready()
    drive(g, 0.2, 0.0)
    v, _ = drive(g, -0.1, 0.0, steps=1)
    assert -0.03 <= v <= 0.0


def test_a_car_like_drive_never_turns_in_place_and_turns_no_tighter_than_its_radius():
    g = ready(drive="ackermann")
    assert drive(g, 0.0, 0.5) == (0.0, 0.0) and g.reason == "can't turn in place"
    v, w = drive(ready(drive="ackermann"), 0.2, 0.6)
    assert v == pytest.approx(0.2) and w == pytest.approx(0.2 / 0.5)        # the yaw rate of its tightest arc
    v, w = drive(ready(drive="ackermann"), -0.1, 0.6)
    assert v == pytest.approx(-0.1) and w == pytest.approx(0.1 / 0.5)       # backwards too
    assert drive(ready(), 0.0, 0.5)[1] == pytest.approx(0.5)                 # a differential base turns in place
    g = ready(drive="ackermann")
    for k in range(6):                                                       # from rest: the speed rises ...
        v, w = drive(g, 0.2, 0.6, now=10.0 + 0.05 * k, steps=1)
        assert 0.0 < v < 0.2 and abs(w) <= v / 0.5 + 1e-9                   # ... and the arc is never tighter


def test_data_that_comes_late_counts_as_none_and_never_takes_back_newer_data():
    g = ready()
    g.heard("lidar", 9.0)                                    # an old scan arriving now does not refresh it ...
    assert g.seen["lidar"] == 10.0
    g = Governor(CONFIG)
    g.enabled = g.active = True
    fresh(g, 10.0)
    g.seen["lidar"] = -math.inf
    g.heard("lidar", 10.0 - CONFIG.scan_timeout - 0.01)       # ... and one taken too long ago is no scan
    g.set_request(0.2, 0.0, 10.0)
    assert g.step(10.0, 0.05) == (0.0, 0.0) and g.reason == "no lidar scan"

