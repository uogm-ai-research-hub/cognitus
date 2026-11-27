"""The fixed command set: what the language model may ask for, and what code lets through."""

import math

import pytest

from cognitus_motion.commands import (Command, MotionLimits, Plan, Refusal, Target, names_a_distance, parse,
                                      plan_from_json, plan_to_json, validate)

CHAIR = Target("chair#2", "chair", True, 0.0, 1.6, -20.0, world=(2.0, 1.0))
HERE = (0.0, 1.0, 0.0)                     # the robot in the map


def test_the_model_reply_is_read_into_one_of_the_commands_or_rejected():
    assert parse({"command": "approach", "target": "Chair "}) == Command("approach", "chair")
    assert parse({"command": "turn", "angle_deg": -90}) == Command("turn", "", -90.0, None)
    assert parse({"command": "explore"}) == Command("explore")
    assert parse({"command": "dance"}) is None and parse({}) is None
    assert parse({"command": "back_off", "distance_m": "far"}) == Command("back_off")     # not a number: default


def test_stop_turns_back_offs_and_the_robot_s_own_missions_are_bounded():
    assert validate(Command("stop"), []).steps[0].kind == "stop"
    plan = validate(Command("back_off"), [])
    assert isinstance(plan, Plan) and plan.steps[0].kind == "back_up" and plan.steps[0].value == 0.3
    assert isinstance(validate(Command("back_off", distance_m=2.0), []), Refusal)
    assert validate(Command("turn", angle_deg=90), []).steps[0].value == 90
    assert validate(Command("turn", angle_deg=180), []).said == "Turning around."            # a U-turn
    assert isinstance(validate(Command("turn", angle_deg=5), []), Refusal)
    assert isinstance(validate(Command("turn"), []), Refusal)
    assert [validate(Command(k), []).steps[0].kind for k in ("explore", "look_around", "return_home")] == \
        ["explore", "look_around", "go_home"]


def test_a_distance_counts_only_when_the_person_names_one():
    for said in ("back off 20 centimetres", "go back half a metre", "move back one step", "back up 0.4"):
        assert names_a_distance(said), said
    for said in ("go back", "go back a bit", "back off please", "come closer to the table"):
        assert not names_a_distance(said), said
    reply = {"command": "back_off", "distance_m": 1.0}
    assert parse(reply, "go back").distance_m is None and parse(reply, "go back a metre").distance_m == 1.0
    assert parse(reply).distance_m == 1.0                       # the words unknown: as the model wrote it


def test_an_object_must_be_measured_and_the_robot_placed_to_be_a_target():
    assert "haven't seen a lamp" in validate(Command("approach", "lamp"), [], pose=HERE).said
    assert "where I am" in validate(Command("go_to", "chair"), [CHAIR]).said             # no place in the map yet
    unmeasured = Target("chair#2", "chair", True, 0.0, float("nan"), float("nan"))
    assert isinstance(validate(Command("turn_toward", "chair"), [unmeasured], pose=HERE), Refusal)
    assert isinstance(validate(Command("approach", "chair"), [unmeasured], pose=HERE), Refusal)
    gone = Target("chair#2", "chair", False, 30.0, 1.6, -20.0, world=(2.0, 1.0))
    assert "can't see the chair" in validate(Command("approach", "chair"), [gone], pose=HERE).said


def test_an_approach_goes_where_the_camera_guides_then_crawls_to_the_gap_but_never_close_to_a_person():
    # a person or an animal by its category, whatever the word: a man, a child, a dog
    plan = validate(Command("approach", "chair"), [CHAIR], pose=HERE)
    step = plan.steps[0]
    assert step.kind == "approach" and step.value == MotionLimits().standoff and step.limit == 0.0
    assert math.dist(step.goal[:2], HERE[:2]) == pytest.approx(1.6 - 0.5)                 # to the standoff
    assert step.goal[2] == pytest.approx(math.radians(20.0))                              # facing it (20 deg left)
    close = validate(Command("approach", "chair", distance_m=0.02), [CHAIR], pose=HERE).steps[0]
    assert close.value == 0.02 and math.dist(close.goal[:2], HERE[:2]) == pytest.approx(1.6 - 0.45)
    assert close.limit == pytest.approx(0.45 - 0.02)                    # the crawl ends at the gap measured
    for word, kinds in (("person", ("person.n.01",)), ("man", ("person.n.01", "causal_agent.n.01")),
                        ("dog", ("dog.n.01", "canine.n.02", "domestic_animal.n.01", "animal.n.01"))):
        living = Target(f"{word}#1", word, True, 0.0, 1.5, 0.0, world=(1.5, 1.0), kinds=kinds)
        assert "keep at least" in validate(Command("approach", word, distance_m=0.1), [living], pose=HERE).said
        assert isinstance(validate(Command("approach", word), [living], pose=HERE), Plan)    # to the standoff
    assert close.aim == CHAIR.world                                      # faced where the camera placed it
    far = Target("chair#2", "chair", True, 0.0, 4.0, 0.0)
    assert "too far" in validate(Command("approach", "chair"), [far], pose=HERE).said
    near = Target("chair#2", "chair", True, 0.0, 0.52, 0.0)
    assert "already close" in validate(Command("approach", "chair"), [near], pose=HERE).said
    wide = validate(Command("approach", "chair", distance_m=1.5), [CHAIR], pose=HERE)   # beyond what it keeps
    assert isinstance(wide, Refusal) and "go to it" in wide.said
    plan = validate(Command("approach", "chair", distance_m=1.0), [CHAIR], pose=HERE)   # the bound itself is planned
    assert plan_from_json(plan_to_json(plan)).steps[0].value == 1.0                     # and taken by the mission


def test_an_approach_asked_while_the_robot_turns_goes_where_the_object_was_measured():
    from dataclasses import replace
    still = validate(Command("approach", "chair"), [CHAIR], pose=HERE).steps[0]
    turned = (HERE[0], HERE[1], math.radians(40.0))         # turned 40 degrees since the chair was measured
    late = validate(Command("approach", "chair"), [replace(CHAIR, measured_from=HERE)], pose=turned).steps[0]
    assert late.goal[:2] == pytest.approx(still.goal[:2]) and late.goal[2] == pytest.approx(still.goal[2])
    stale = validate(Command("approach", "chair"), [CHAIR], pose=turned).steps[0]
    assert abs(math.degrees(stale.goal[2] - still.goal[2])) == pytest.approx(40.0)     # as it was: 40 degrees off


def test_an_approach_keeps_the_gap_from_the_robot_s_front_when_its_camera_sits_behind_it():
    flush, behind = MotionLimits(), MotionLimits(front=0.2, camera_lead=0.1)
    box = Target("box#1", "box", True, 0.0, 1.5, 0.0, world=(1.5, 1.0))
    a = validate(Command("approach", "box", distance_m=0.02), [box], flush, pose=HERE).steps[0]
    b = validate(Command("approach", "box", distance_m=0.02), [box], behind, pose=HERE).steps[0]
    assert a.goal == b.goal                                  # both guided to the camera's gap ...
    assert b.limit == pytest.approx(a.limit - 0.1)           # ... the crawl stops 0.1 m sooner: the front 2 cm away


def test_go_to_stops_short_of_the_object_and_turn_toward_faces_it():
    plan = validate(Command("go_to", "chair"), [CHAIR], pose=HERE)
    gx, gy, yaw = plan.steps[0].goal
    assert math.isclose(gx, 1.5) and math.isclose(gy, 1.0) and math.isclose(yaw, 0.0)
    assert isinstance(validate(Command("go_to", "chair"), [CHAIR], pose=(-20.0, 1.0, 0.0)), Refusal)
    face = validate(Command("turn_toward", "chair"), [CHAIR], pose=HERE).steps[0]
    assert face.kind == "face" and face.aim == (2.0, 1.0)


def test_go_to_keeps_the_standoff_from_the_robot_s_front_as_an_approach_does():
    from cognitus_motion.robot import load_profile
    robot = load_profile("limo_pro")
    limits = MotionLimits.for_robot(robot)
    person = Target("person#1", "person", True, 0.0, 2.0, 0.0, world=(2.0, 1.0), kinds=("person.n.01",))
    gx, _, _ = validate(Command("go_to", "person"), [person], limits, pose=HERE).steps[0].goal
    assert math.isclose(2.0 - gx - robot.footprint.front, limits.standoff)       # the front 0.5 m from the person
    assert isinstance(validate(Command("go_to", "person"), [person], limits, pose=(1.3, 1.0, 0.0)), Refusal)


def test_a_plan_travels_as_json_and_nothing_else_does():
    for plan in (validate(Command("go_to", "chair"), [CHAIR], pose=HERE),
                 validate(Command("approach", "chair", distance_m=0.02), [CHAIR], pose=HERE),
                 validate(Command("back_off"), []), validate(Command("turn", angle_deg=-180), []),
                 validate(Command("explore"), []), validate(Command("stop"), [])):
        assert isinstance(plan, Plan) and plan_from_json(plan_to_json(plan)) == plan
    step = '{"command": {"kind": "turn"}, "steps": [%s]}'
    for bad in ('{"command": {"kind": "dance"}, "steps": [{"kind": "stop"}]}',
                '{"command": {"kind": "stop"}, "steps": [{"kind": "spin_forever"}]}',
                '{"command": {"kind": "stop"}, "steps": []}', "[]", "{}",
                step % '{"kind": "turn", "value": NaN}', step % '{"kind": "turn", "value": 720}',
                step % '{"kind": "back_up", "value": 5.0}', step % '{"kind": "face"}',
                step % '{"kind": "approach", "value": 0.02, "aim": [1, 1], "target": "box#1"}',      # no goal
                step % '{"kind": "approach", "value": 0.02, "goal": [0, 0, 0], "aim": [1, 1], "target": "box#1",'
                       ' "limit": 3.0}',                                                          # a crawl too long
                step % '{"kind": "navigate", "target": "chair#2"}'):
        try:
            plan_from_json(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")
