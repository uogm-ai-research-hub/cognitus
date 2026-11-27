"""Robot profiles and motion models: the motion layer is configured by data, and every shipped profile is usable."""

import types
from pathlib import Path

import pytest

from cognitus_motion.adapters import adapter
from cognitus_motion.kinematics import Ackermann, Differential, kinematics
from cognitus_motion.robot import ROBOTS, BaseState, RobotProfile, load_profile

TEST_BOT = Path(__file__).parent / "data" / "test_bot.yaml"


def test_a_profile_file_gives_the_robot_and_bad_profiles_are_refused():
    robot = load_profile(str(TEST_BOT))
    assert robot.name == "test_bot" and robot.preferred == "differential" and robot.lidar.frame == "test_laser"
    assert robot.drive("ackermann").min_turn_radius == 0.5 and robot.drive("omni") is None
    assert robot.drivers[0].cmd_vel == "/base_cmd" and robot.folder == TEST_BOT.parent
    with pytest.raises(ValueError, match="unknown drive"):
        RobotProfile.from_dict({"name": "x", "footprint": {"front": 0.1, "rear": 0.1, "half_width": 0.1}, "height": 0.2,
                                "drives": {"hover": {"max_forward": 1, "max_reverse": 1, "max_turn": 1}}})
    with pytest.raises(ValueError, match="brake_decel"):
        RobotProfile.from_dict({"name": "x", "footprint": {"front": 0.1, "rear": 0.1, "half_width": 0.1}, "height": 0.2,
                                "drives": {"differential": {"max_forward": 1, "max_reverse": 1, "max_turn": 1,
                                                            "reaction_s": 0.2, "brake_decel": 0.0}}})
    for kind, radius in (("ackermann", 0.0), ("differential", 0.5)):     # a car needs its turning circle, a spinner none
        with pytest.raises(ValueError, match="min_turn_radius"):
            RobotProfile.from_dict({"name": "x", "footprint": {"front": 0.1, "rear": 0.1, "half_width": 0.1},
                                    "height": 0.2, "drives": {kind: {"max_forward": 1, "max_reverse": 1, "max_turn": 1,
                                                                     "reaction_s": 0.2, "brake_decel": 1.0,
                                                                     "min_turn_radius": radius}}})
    with pytest.raises(FileNotFoundError):
        load_profile("no_such_robot")


def test_a_drive_stops_after_its_reaction_time_at_its_braking_deceleration():
    drive = load_profile(str(TEST_BOT)).drive("differential")              # 0.3 s, 1.0 m/s^2
    assert drive.stopping(0.2) == pytest.approx(0.2 * 0.3 + 0.04 / 2.0)
    assert drive.stopping(0.2, to=0.1) == pytest.approx(0.2 * 0.3 + (0.04 - 0.01) / 2.0)
    assert drive.stopping(0.0) == 0.0


@pytest.mark.parametrize("folder", sorted(p.name for p in ROBOTS.iterdir() if p.is_dir()))
def test_every_shipped_profile_is_complete(folder):
    robot = load_profile(folder)
    assert robot.name == folder and robot.drive(robot.preferred) is not None
    assert robot.lidar and robot.camera and robot.camera.depth_topic and robot.camera.depth_info_topic
    assert 0.0 < robot.camera.min_range < robot.camera.max_range
    assert any(d.cmd_vel for d in robot.drivers)                          # the governor can be put in front of it
    assert all((robot.folder / d.parameters_file).is_file() for d in robot.drivers if d.parameters_file)
    module = adapter(robot.adapter)
    assert module.TOPIC and ":" in module.MESSAGE and callable(module.to_state)
    for drive in robot.drives.values():
        kinematics(drive)                                                 # every drive has a motion model
    assert robot.preferred in robot.switch_help or len(robot.drives) == 1


def test_the_agilex_limo_adapter_reads_its_status_codes():
    module = adapter("agilex_limo")
    msg = lambda **k: types.SimpleNamespace(**{"motion_mode": 0, "control_mode": 1, "error_code": 0,  # noqa: E731
                                               "vehicle_state": 0, "battery_voltage": 12.4, **k})
    assert module.to_state(msg()) == BaseState("differential", True, None, 12.4)
    assert module.to_state(msg(motion_mode=1)).drive == "ackermann"
    assert module.to_state(msg(control_mode=2)).commanded is False
    assert module.to_state(msg(error_code=4)).fault == "base error 0x0004"
    assert module.to_state(msg(vehicle_state=1)).fault.startswith("base not in its normal state")
    with pytest.raises(ValueError):
        adapter("../governor")


def test_a_car_like_drive_never_turns_in_place_and_turns_no_tighter_than_its_radius():
    robot = load_profile(str(TEST_BOT))
    car, diff = kinematics(robot.drive("ackermann")), kinematics(robot.drive("differential"))
    assert isinstance(car, Ackermann) and isinstance(diff, Differential)
    assert diff.turns_in_place and not car.turns_in_place
    assert car.shape(0.0, 0.3)[2] == "can't turn in place" and car.shape(0.2, 1.0)[1] == pytest.approx(0.4)
    assert diff.shape(0.0, 0.3) == (0.0, 0.3, None)


def test_the_description_follows_a_measured_camera_mount_that_moved_more_than_its_spread():
    import math
    from cognitus_motion.description import camera_tilt, urdf
    from cognitus_motion.description_node import mount_to_apply
    robot = load_profile(str(TEST_BOT))
    measured = {"state": "set", "pitch_deg": -2.0, "roll_deg": -0.6, "height_m": 0.23,
                "spread": {"pitch_deg": 0.07, "roll_deg": 0.03, "height_m": 0.002}}
    mount = mount_to_apply(measured, None)
    assert mount[:2] == pytest.approx(camera_tilt(-2.0, -0.6)) and mount[2] == 0.23
    assert mount[:2] == pytest.approx((math.radians(0.6), math.radians(-2.0)))   # roll's sign flipped, pitch as is
    assert mount_to_apply(dict(measured, pitch_deg=-2.05), mount) is None        # within its own spread
    assert mount_to_apply(dict(measured, pitch_deg=-1.0), mount) is not None     # moved: written
    assert mount_to_apply(dict(measured, height_m=0.24), mount) is not None      # 1 cm higher: written
    assert mount_to_apply(dict(measured, state="measuring"), None) is None       # only a finished measurement
    assert mount_to_apply({"state": "set"}, None) is None
    joint = urdf(robot, *mount)
    assert f'rpy="{mount[0]:.6f} {mount[1]:.6f}' in joint and f' 0.2300" rpy' in joint   # tilt and height
    assert f' {robot.camera.z:.4f}" rpy="0.000000 0.000000' in urdf(robot)       # the profile's until measured
