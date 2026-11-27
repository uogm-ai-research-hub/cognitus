"""Nav2 and the Collision Monitor configured from a robot profile: each drive gets its planner and controller, the
robot's outline and speeds reach every node, nothing robot-specific is left from the templates."""

from pathlib import Path

import pytest

from cognitus_motion.navigation import (CONFIG, NAV_SHARE, STOP_MARGIN, arrival_tolerance, collision_monitor_params,
                                       goal_tolerance, kept_near, nav2_params, write, write_tree, zone_margins)
from cognitus_motion.kinematics import kinematics
from cognitus_motion.robot import load_profile

ROBOT = load_profile(str(Path(__file__).parent / "data" / "test_bot.yaml"))


def test_a_base_that_turns_in_place_gets_the_outline_checking_lattice_planner_and_rotates_onto_its_path():
    p = nav2_params(ROBOT, "differential", 0.5, CONFIG)
    planner = p["planner_server"]["ros__parameters"]["GridBased"]
    assert planner["plugin"] == "nav2_smac_planner/SmacPlannerLattice" and not planner["allow_reverse_expansion"]
    primitives = Path(planner["lattice_filepath"])                       # Nav2's, at the global costmap's 5 cm
    assert primitives.is_file() and primitives.parts[-4:-2] == ("5cm_resolution", "0.5m_turning_radius")
    assert primitives.parent.name == "diff"
    follow = p["controller_server"]["ros__parameters"]["FollowPath"]
    assert follow["use_rotate_to_heading"] and not follow["allow_reversing"]
    assert follow["desired_linear_vel"] == pytest.approx(0.25 * 0.5 * NAV_SHARE)
    bt = p["bt_navigator"]["ros__parameters"]
    assert bt["default_nav_to_pose_bt_xml"].endswith("behavior_trees/differential.xml") and "behavior_tree" not in bt
    progress = p["controller_server"]["ros__parameters"]["progress_checker"]
    assert progress["plugin"] == "nav2_controller::PoseProgressChecker" and progress["required_movement_angle"] > 0
    tree = Path(bt["default_nav_to_pose_bt_xml"]).read_text()
    assert "<IsPathValid" in tree and "<GlobalUpdatedGoal" in tree      # planned again only when it must be
    assert "<Spin" not in tree and "<BackUp" not in tree                 # recoveries that work with a blind rear


def test_a_car_like_base_gets_hybrid_a_star_within_its_turning_radius_reverses_and_never_spins():
    p = nav2_params(ROBOT, "ackermann", 0.5, CONFIG)
    planner = p["planner_server"]["ros__parameters"]["GridBased"]
    assert planner["plugin"] == "nav2_smac_planner/SmacPlannerHybrid"
    assert planner["motion_model_for_search"] == "REEDS_SHEPP" and planner["minimum_turning_radius"] >= 0.5
    follow = p["controller_server"]["ros__parameters"]["FollowPath"]
    assert follow["allow_reversing"] and not follow["use_rotate_to_heading"]
    tree = Path(p["bt_navigator"]["ros__parameters"]["default_nav_to_pose_bt_xml"]).read_text()
    assert "<Spin" not in tree and "<BackUp" not in tree           # both refuse the unseen space behind the robot
    assert planner["allow_unknown"] is False                  # its paths reverse where nothing looks: seen space only
    assert nav2_params(ROBOT, "differential", 0.5, CONFIG)["planner_server"]["ros__parameters"]["GridBased"][
        "allow_unknown"] is True                              # forward only, where the sensors look


def test_a_reversing_arc_keeps_its_radius_through_the_smoother_and_the_drive():
    p = nav2_params(ROBOT, "ackermann", 1.0, CONFIG)
    speed = p["controller_server"]["ros__parameters"]["FollowPath"]["desired_linear_vel"]
    smoother = p["velocity_smoother"]["ros__parameters"]
    radius = p["planner_server"]["ros__parameters"]["GridBased"]["minimum_turning_radius"]
    for linear in (speed, -speed):                       # the controller asks the same speed forward and in reverse
        angular = linear / radius                        # on the tightest arc the planner draws
        limited = [min(max(value, low), high) for value, low, high in
                   ((linear, smoother["min_velocity"][0], smoother["max_velocity"][0]),
                    (angular, smoother["min_velocity"][2], smoother["max_velocity"][2]))]
        driven, turn, why_not = kinematics(ROBOT.drive("ackermann")).shape(*limited)
        assert why_not is None and driven == pytest.approx(linear) and driven / turn == pytest.approx(radius)


def test_the_outline_speeds_height_and_camera_view_reach_every_node():
    p = nav2_params(ROBOT, "differential", 1.0, CONFIG)
    for costmap in ("local_costmap", "global_costmap"):
        c = p[costmap][costmap]["ros__parameters"]
        assert c["footprint"] == "[[0.1800, 0.1250], [0.1800, -0.1250], [-0.1800, -0.1250], [-0.1800, 0.1250]]"
        assert c["voxel_layer"]["depth"]["max_obstacle_height"] == pytest.approx(0.35)
        assert c["voxel_layer"]["depth"]["min_z"] == 0.3 and c["voxel_layer"]["depth"]["max_z"] == 2.5
        assert c["voxel_layer"]["depth"]["filter"] == "voxel" and "voxel_filter" not in c["voxel_layer"]["depth"]
        # 60 deg over 640 / 4 points: 6.5 mrad; a 5 cm voxel at 2.5 m spans 3.06 points: half of 9.3
        assert c["voxel_layer"]["depth"]["voxel_min_points"] == 4
        assert c["filters"] == ["drop_keepout"]               # the remembered edges of drops over every layer
        assert c["drop_keepout"]["filter_info_topic"] == "/cognitus/drop/filter_info"
    assert p["velocity_smoother"]["ros__parameters"]["max_velocity"][0] == pytest.approx(0.25 * NAV_SHARE)
    assert p["velocity_smoother"]["ros__parameters"]["min_velocity"][0] == pytest.approx(-0.10 * NAV_SHARE)
    with pytest.raises(ValueError, match="no 'omni' drive"):
        nav2_params(ROBOT, "omni", 1.0, CONFIG)


def test_the_collision_monitor_zones_are_the_distances_the_robot_needs_to_stop():
    # test_bot: 0.25 m/s forward, 0.10 back, 0.6 rad/s, an outline 0.36 x 0.25 m; reacts in 0.3 s, brakes at 1 m/s^2
    m = zone_margins(ROBOT, 1.0, slowdown=0.5)
    ahead = 0.125 * 0.3 + 0.125 ** 2 / 2.0                                  # stops from half speed ...
    assert m["stop"][0] == pytest.approx(ahead, abs=1e-4)
    assert m["slow"][0] == pytest.approx(ahead + 0.25 * 0.3 + (0.25 ** 2 - 0.125 ** 2) / 2.0, abs=1e-4)   # ... halved
    corner = 0.6 * ROBOT.footprint.radius                                   # the outline's corner turning on the spot
    assert m["stop"][1] == pytest.approx(max(STOP_MARGIN, 0.5 * corner * 0.3 + (0.5 * corner) ** 2 / 2.0), abs=1e-4)
    assert m["stop"][2] == pytest.approx(0.05 * 0.3 + 0.05 ** 2 / 2.0, abs=1e-4) and m["slow"][2] > m["stop"][2]
    assert zone_margins(ROBOT, 0.1, slowdown=0.5)["stop"] == [STOP_MARGIN] * 3    # slow enough: the noise floor
    slow_run = zone_margins(ROBOT, 0.2, slowdown=0.5)
    assert all(a < b for a, b in zip(slow_run["slow"], m["slow"]))          # a slower run needs less room


def test_the_inflation_keeps_the_cost_high_out_to_the_circle_the_outline_sweeps():
    import math
    from cognitus_motion.navigation import INSCRIBED_COST, TURN_RISK_COST, inflation
    k, radius = inflation(ROBOT, 0.05)
    r, big = 0.125, ROBOT.footprint.radius                                  # inscribed, circumscribed
    assert INSCRIBED_COST * math.exp(-k * (big - r)) == pytest.approx(TURN_RISK_COST, rel=0.01)
    assert radius == pytest.approx(r + 3.0 / k, abs=0.002)
    p = nav2_params(ROBOT, "differential", 1.0, CONFIG)
    for costmap in ("local_costmap", "global_costmap"):
        layer = p[costmap][costmap]["ros__parameters"]["inflation_layer"]
        assert (layer["cost_scaling_factor"], layer["inflation_radius"]) == (k, radius)
    assert p["controller_server"]["ros__parameters"]["FollowPath"]["inflation_cost_scaling_factor"] == k


def test_nav2_may_report_a_goal_reached_within_the_planner_s_and_the_goal_checker_s_tolerances():
    import math
    xy, yaw = arrival_tolerance(ROBOT, "differential", 1.0, CONFIG)
    # the lattice's path ends on its heading nearest the goal's: at most half of 26.6 degrees (atan(1/2)) off
    assert xy == pytest.approx(0.15 + 0.08) and yaw == pytest.approx(0.15 + math.atan(0.5) / 2, abs=1e-4)
    xy, yaw = arrival_tolerance(ROBOT, "ackermann", 1.0, CONFIG)
    assert yaw == pytest.approx(goal_tolerance(ROBOT, "ackermann", 1.0, CONFIG)[1])      # Hybrid-A* ends on the goal


def test_the_collision_monitor_zones_are_grown_from_the_outline_and_written_as_plain_numbers(tmp_path):
    p = collision_monitor_params(ROBOT, 1.0, CONFIG)["collision_monitor"]["ros__parameters"]
    assert p["Stop"]["points"][0] == pytest.approx(0.18 + zone_margins(ROBOT, 1.0, 0.5)["stop"][0])
    assert p["Approach"]["time_before_collision"] == pytest.approx(2 * (0.3 + 0.25 / 1.0))
    assert "points" not in p["Approach"] and p["Approach"]["footprint_topic"] == "/local_costmap/published_footprint"
    assert p["Slow"]["points"][0] > p["Stop"]["points"][0]
    assert p["cmd_vel_in_topic"] == "/cognitus/motion/cmd" and p["cmd_vel_out_topic"] == "/cognitus/motion/request"
    import yaml
    path = write(collision_monitor_params(ROBOT, 1.0, CONFIG), tmp_path / "cognitus" / "collision_monitor.yaml")
    written = yaml.safe_load(path.read_text())["collision_monitor"]["ros__parameters"]
    assert written["Stop"]["points"] == p["Stop"]["points"]


def test_a_clearing_keeps_what_the_depth_camera_cannot_see_again_round_the_robot(tmp_path):
    import math
    cam = ROBOT.camera
    floor = cam.z / math.tan(math.radians(cam.fov_deg[1]) / 2)               # where its lowest ray meets the floor
    assert kept_near(ROBOT) == pytest.approx(2 * (max(cam.min_range, floor) + math.hypot(cam.x, cam.y)), abs=1e-3)
    for drive in ("differential", "ackermann"):
        p = nav2_params(ROBOT, drive, 1.0, CONFIG)
        written = write_tree(p, ROBOT, tmp_path / f"{drive}.xml")
        tree = written.read_text()
        assert p["bt_navigator"]["ros__parameters"]["default_nav_to_pose_bt_xml"] == str(written)
        assert "KEPT_NEAR" not in tree and "ClearEntireCostmap" not in tree     # no clearing empties all of it
        assert tree.count(f'reset_distance="{kept_near(ROBOT):.3f}"') == tree.count("<ClearCostmapExceptRegion") == 4

