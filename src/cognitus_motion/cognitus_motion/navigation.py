"""Nav2 and the Collision Monitor configured for a robot: the shared parameters (``config/nav2/base.yaml``), the
drive's own (``differential.yaml`` for a base that turns in place, ``ackermann.yaml`` for one steered like a car) and
the robot's values from its profile, written where the templates mark ``profile``:

* the outline (every costmap's footprint, which the local costmap publishes as the collision monitor's approach
  zone, and the inflation round obstacles, :func:`inflation`; the collision monitor's stop and slowdown zones grown
  from it by the distances the robot needs to stop, :func:`collision_monitor_params`; the square round the robot a
  costmap clearing keeps, :func:`kept_near`);
* the speeds: the controller, the velocity smoother and the behaviours at ``NAV_SHARE`` of the governor's limits
  for the run (``speed_scale``), so the governor's caps are never what shapes a path;
* the drive's minimum turning radius (Hybrid-A*), the robot's height (what counts as in the way in 3D) and the depth
  camera's view and range (the voxel layer's clearing frustum), and how many of its points a voxel needs to be an
  obstacle (:func:`voxel_min_points`).

The result is plain data, written to a YAML file every Nav2 node reads (``write``)."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .kinematics import kinematics
from .robot import RobotProfile

CONFIG = Path(__file__).resolve().parents[1] / "config" / "nav2"      # the source tree's templates
NAV_SHARE = 0.8                 # Nav2 plans and drives at this share of the governor's limits
STOP_MARGIN = 0.015             # m: the stop zone is never closer to the outline than the lidar's range noise
APPROACH_FACTOR = 2.0           # the approach zone looks ahead twice the time the robot needs to stop
DEPTH_DECIMATION = 4            # the depth image is decimated by this before it becomes the point cloud (motion.launch)
INSCRIBED_COST = 253            # Nav2's cost where the outline's inscribed circle touches an obstacle
TURN_RISK_COST = 200            # the cost where the circle the outline sweeps turning on the spot touches one
TURN_RADIUS_MARGIN = 1.05       # the planner keeps the turning radius this much wider than the base's tightest
# The container every C++ part of motion runs in.  Humble's component_container_isolated can hang on its way out (its
# destructor waits for each component's executor to be spinning, and after a SIGINT they have already stopped), so a
# stopped stack would leave it running, still publishing; the multi-threaded container exits, and still runs the
# components side by side, which Nav2's lifecycle manager needs (it waits on the servers' services from a callback).
CONTAINER = "component_container_mt"


def installed_config() -> Path:
    """The templates of the installed package, or the source tree's when it is not installed."""
    try:
        from ament_index_python.packages import get_package_share_directory
        share = Path(get_package_share_directory("cognitus_motion")) / "config" / "nav2"
        if share.is_dir():
            return share
    except Exception:                                   # no ROS environment (unit tests): the source tree
        pass
    return CONFIG


def lattice_primitives(resolution: float, drive: str = "diff") -> str:
    """Nav2's state-lattice primitives for a base that turns in place at the global costmap's ``resolution`` (m): the
    set with the tightest arcs Nav2 ships (rooms), or FileNotFoundError when none fits the resolution."""
    from ament_index_python.packages import get_package_share_directory
    root = Path(get_package_share_directory("nav2_smac_planner")) / "sample_primitives" / \
        f"{round(resolution * 100):g}cm_resolution"
    sets = sorted(root.glob(f"*m_turning_radius/{drive}/output.json"),
                  key=lambda f: float(f.parent.parent.name.split("m_")[0]))
    if not sets:
        raise FileNotFoundError(f"no {drive} lattice primitives for a {resolution} m costmap in {root}")
    return str(sets[0])


def lattice_heading_error(primitives: str) -> float:
    """How far (rad) the heading a state-lattice path ends with may be from its goal's: the path ends on the
    primitives' heading nearest the goal's (measured on the robot, 2026-10-26: 5 to 12 degrees off), at most half the
    widest gap between two of them (Nav2's 16 headings for a differential base lie on the grid's directions, 26.6
    and 18.4 degrees apart)."""
    with open(primitives) as f:
        angles = sorted(json.load(f)["lattice_metadata"]["heading_angles"])
    return max(b - a for a, b in zip(angles, angles[1:] + [angles[0] + 2 * math.pi])) / 2


def merge(base: dict, over: dict) -> dict:
    """``base`` with ``over`` written into it, dictionaries merged key by key."""
    out = copy.deepcopy(base)
    for key, value in over.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def outline(robot: RobotProfile, ahead: float = 0.0, side: float = 0.0, behind: float = 0.0) -> List[List[float]]:
    """The robot's outline grown by ``ahead``, ``side`` and ``behind`` metres: corners in ``base_link``."""
    fp = robot.footprint
    f, r, h = fp.front + ahead, fp.rear + behind, fp.half_width + side
    return [[f, h], [f, -h], [-r, -h], [-r, h]]


def flat(points: List[List[float]]) -> List[float]:
    return [round(c, 4) for p in points for c in p]


def footprint(robot: RobotProfile) -> str:
    return "[" + ", ".join(f"[{x:.4f}, {y:.4f}]" for x, y in outline(robot)) + "]"


def inflation(robot: RobotProfile, resolution: float) -> Tuple[float, float]:
    """The inflation layer's cost scaling factor (1/m) and radius (m) for ``robot``'s outline.  Nav2 costs a cell
    253 e^(-k (d - r)) at a distance d from an obstacle beyond the inscribed radius r; the outline's corners reach the
    circumscribed radius R, the circle it sweeps turning on the spot.  The cost is still ``TURN_RISK_COST`` at R
    (k = ln(253 / 200) / (R - r), at least one cell between them): the planners, which check the real outline where
    the cost says it may touch something, keep the robot that far from obstacles wherever there is room, and the cost
    falls by three e-foldings (to 13) over the radius, so paths keep to the middle of the free space."""
    fp = robot.footprint
    inscribed = min(fp.front, fp.rear, fp.half_width)
    k = math.log(INSCRIBED_COST / TURN_RISK_COST) / max(fp.radius - inscribed, resolution)
    return round(k, 3), round(inscribed + 3.0 / k, 3)


def voxel_min_points(camera, voxel: float, reach: float) -> int:
    """The depth points a voxel needs to be an obstacle: half of those a surface facing the camera fills it with at the
    farthest range marked (one point per pixel of the decimated depth image); a voxel holding fewer is the speckle of
    single pixels, which in the dark room (2026-10-09) scattered lethal cells round the robot that it could not turn
    among."""
    if camera is None or camera.depth_px[0] <= 0 or camera.fov_deg[0] <= 0 or reach <= 0:
        return 0
    pixel = math.radians(camera.fov_deg[0]) / (camera.depth_px[0] / DEPTH_DECIMATION)      # rad per point
    across = voxel / (reach * pixel)
    return max(1, int(0.5 * across * across))


def load_template(path: Path) -> dict:
    """A parameter template (YAML) as data."""
    import yaml
    return yaml.safe_load(path.read_text())


def nav2_params(robot: RobotProfile, drive: str, speed_scale: float, config: Optional[Path] = None) -> Dict:
    """The parameters of every Nav2 node for ``robot`` in its ``drive``, at ``speed_scale`` of its limits."""
    config = config or installed_config()
    limits = robot.drive(drive)
    if limits is None:
        raise ValueError(f"the {robot.name} has no {drive!r} drive")
    turns_in_place = kinematics(limits).turns_in_place      # the drive's kind, as everywhere else
    params = merge(load_template(config / "base.yaml"), load_template(config / ("differential.yaml" if turns_in_place
                                                                  else "ackermann.yaml")))
    k = NAV_SHARE * max(0.0, min(1.0, speed_scale))
    v, back, w = limits.max_forward * k, limits.max_reverse * k, limits.max_turn * k
    # a controller whose paths reverse asks one speed both ways (Humble's RPP): the slower of the two, or the
    # smoother's reverse limit would cut the speed and leave the turn rate, tightening a reversing arc (2.5 times on
    # the LIMO)
    ask = v if turns_in_place else min(v, back)

    bt = params["bt_navigator"]["ros__parameters"]
    bt["default_nav_to_pose_bt_xml"] = str(config / "behavior_trees" / bt.pop("behavior_tree"))
    follow = params["controller_server"]["ros__parameters"]["FollowPath"]
    follow["desired_linear_vel"] = round(ask, 4)
    follow["rotate_to_heading_angular_vel"] = round(w, 4)
    follow["min_approach_linear_velocity"] = round(min(0.03, ask / 2), 4)
    follow["regulated_linear_scaling_min_speed"] = round(min(0.05, ask / 2), 4)
    scaling, _ = inflation(robot, float(params["global_costmap"]["global_costmap"]["ros__parameters"]["resolution"]))
    follow["inflation_cost_scaling_factor"] = scaling           # RPP reads distances from the local costmap's costs
    smoother = params["velocity_smoother"]["ros__parameters"]
    smoother["max_velocity"] = [round(v, 4), 0.0, round(w, 4)]
    smoother["min_velocity"] = [round(-back, 4), 0.0, round(-w, 4)]
    behaviours = params["behavior_server"]["ros__parameters"]
    behaviours["max_rotational_vel"] = round(w, 4)
    behaviours["min_rotational_vel"] = round(min(0.15, w / 2), 4)
    planner = params["planner_server"]["ros__parameters"]["GridBased"]
    if turns_in_place:
        planner["lattice_filepath"] = lattice_primitives(
            float(params["global_costmap"]["global_costmap"]["ros__parameters"]["resolution"]))
    else:
        planner["minimum_turning_radius"] = round(limits.min_turn_radius * TURN_RADIUS_MARGIN, 4)

    camera = robot.camera
    for costmap in ("local_costmap", "global_costmap"):
        p = params[costmap][costmap]["ros__parameters"]
        p["footprint"] = footprint(robot)
        scaling, radius = inflation(robot, float(params["global_costmap"]["global_costmap"]["ros__parameters"][
            "resolution"]))
        p["inflation_layer"]["cost_scaling_factor"], p["inflation_layer"]["inflation_radius"] = scaling, radius
        depth = p["voxel_layer"]["depth"]
        depth["max_obstacle_height"] = round(robot.height + 0.05, 4)
        if camera is not None and camera.fov_deg[0] > 0:
            depth["horizontal_fov_angle"] = round(math.radians(camera.fov_deg[0]), 4)
            depth["vertical_fov_angle"] = round(math.radians(camera.fov_deg[1]), 4)
        if camera is not None and camera.max_range > 0:
            depth["min_z"] = camera.min_range
            depth["max_z"] = min(camera.max_range, 2.5)
        depth["voxel_min_points"] = voxel_min_points(camera, float(p["voxel_layer"]["voxel_size"]), depth["max_z"])
    return params


def goal_tolerance(robot: RobotProfile, drive: str, speed_scale: float, config: Optional[Path] = None
                   ) -> Tuple[float, float]:
    """How near a goal (m, rad) Nav2's goal checker counts it reached."""
    checker = nav2_params(robot, drive, speed_scale, config)["controller_server"]["ros__parameters"]["goal_checker"]
    return float(checker["xy_goal_tolerance"]), float(checker["yaw_goal_tolerance"])


def arrival_tolerance(robot: RobotProfile, drive: str, speed_scale: float, config: Optional[Path] = None
                      ) -> Tuple[float, float]:
    """How far from a goal (m, rad) Nav2 may stop and report it reached: the planner's goal tolerance (a goal on an
    obstacle is planned to the nearest free point that close) plus the goal checker's, and the goal checker's heading
    tolerance plus how far a state lattice's path may end turned from the goal's heading (the goal checker checks
    the path's end, :func:`lattice_heading_error`)."""
    planner = nav2_params(robot, drive, speed_scale, config)["planner_server"]["ros__parameters"]["GridBased"]
    xy, yaw = goal_tolerance(robot, drive, speed_scale, config)
    lattice = planner.get("lattice_filepath")
    return float(planner.get("tolerance", 0.0)) + xy, yaw + (lattice_heading_error(lattice) if lattice else 0.0)


def smoother_timeout(robot: RobotProfile, drive: str, speed_scale: float, config: Optional[Path] = None) -> float:
    """How long (s) Nav2's velocity smoother goes on publishing after the last command it was given (its velocity
    timeout: zeros, decelerating, once a goal ends), on the topic a mission's own request shares."""
    smoother = nav2_params(robot, drive, speed_scale, config)["velocity_smoother"]["ros__parameters"]
    return float(smoother["velocity_timeout"])


def monitor_tolerances(config: Optional[Path] = None) -> Tuple[float, float]:
    """How stale the collision monitor lets its inputs be before it no longer checks them (and lets a request
    through): the robot's transform at the time of a check (``transform_tolerance``) and a source's data
    (``source_timeout``), s."""
    params = load_template((config or installed_config()) / "collision_monitor.yaml")
    p = params["collision_monitor"]["ros__parameters"]
    return float(p["transform_tolerance"]), float(p["source_timeout"])


def slowdown_ratio(config: Optional[Path] = None) -> float:
    """The share of the asked speed the collision monitor lets the robot go at with something in its slowdown zone."""
    params = load_template((config or installed_config()) / "collision_monitor.yaml")
    return float(params["collision_monitor"]["ros__parameters"]["Slow"]["slowdown_ratio"])


def zone_margins(robot: RobotProfile, speed_scale: float, slowdown: float) -> Dict[str, List[float]]:
    """How far beyond the outline (m: ahead, beside, behind) the stop and slowdown zones reach, from the distances the
    robot needs to stop (:meth:`Drive.stopping`: its reaction time and braking deceleration) at the fastest the
    governor lets any of its drives go in the run (``speed_scale`` of the limits): forward, backward, and sideways the
    speed of the outline's corner turning on the spot.  Anything entering the slowdown zone is braked to ``slowdown``
    of that speed before it can reach the stop zone, and from that speed the robot stops within the stop zone, which
    is never closer to the outline than ``STOP_MARGIN``."""
    k = max(0.0, min(1.0, speed_scale))
    stop, slow = [STOP_MARGIN] * 3, [STOP_MARGIN] * 3
    for d in robot.drives.values():
        for i, v in enumerate((d.max_forward * k, d.max_turn * k * robot.footprint.radius, d.max_reverse * k)):
            near = max(STOP_MARGIN, d.stopping(slowdown * v))
            stop[i] = max(stop[i], near)
            slow[i] = max(slow[i], near + d.stopping(v, to=slowdown * v))
    return {"stop": [round(m, 4) for m in stop], "slow": [round(m, 4) for m in slow]}


def collision_monitor_params(robot: RobotProfile, speed_scale: float, config: Optional[Path] = None) -> Dict:
    """The collision monitor's parameters: its stop and slowdown zones grown from the robot's outline by the distances
    it needs to stop (:func:`zone_margins`), and the approach zone (the outline itself, as the local costmap
    publishes it) looking ``APPROACH_FACTOR`` times the time to stop from its top speed ahead."""
    params = load_template((config or installed_config()) / "collision_monitor.yaml")
    p = params["collision_monitor"]["ros__parameters"]
    margins = zone_margins(robot, speed_scale, float(p["Slow"]["slowdown_ratio"]))
    ahead, beside, behind = margins["stop"]
    p["Stop"]["points"] = flat(outline(robot, ahead, beside, behind))
    ahead, beside, behind = margins["slow"]
    p["Slow"]["points"] = flat(outline(robot, ahead, beside, behind))
    k = max(0.0, min(1.0, speed_scale))
    p["Approach"]["time_before_collision"] = round(APPROACH_FACTOR * max(
        d.reaction_s + d.max_forward * k / d.brake_decel for d in robot.drives.values()), 3)
    p["depth"]["max_height"] = round(robot.height + 0.05, 4)
    return params


def kept_near(robot: RobotProfile) -> float:
    """The side (m) of the square round the robot a costmap clearing keeps (Nav2's ``reset_distance``): the region
    in which the depth camera, the only sensor of obstacles below the lidar's plane, cannot see them again from where
    the robot stands: nearer than its minimum range or than where its lowest ray meets the floor (a level camera; one
    pitched down sees nearer, so it keeps more than it needs), from where it sits, and all round (beside and behind
    it the camera sees nothing at all).  Without a depth camera: the circle the outline sweeps."""
    cam = robot.camera
    if cam is None or cam.max_range <= 0.0 or cam.fov_deg[1] <= 0.0:
        return round(2.0 * robot.footprint.radius, 3)
    floor = cam.z / math.tan(math.radians(cam.fov_deg[1]) / 2.0)
    return round(2.0 * (max(cam.min_range, floor) + math.hypot(cam.x, cam.y)), 3)


def write_tree(params: Dict, robot: RobotProfile, path: Path) -> Path:
    """The drive's behaviour tree (``params``' template) with the region its clearings keep (:func:`kept_near`)
    written to ``path``, and ``params`` pointed at it."""
    bt = params["bt_navigator"]["ros__parameters"]
    text = Path(bt["default_nav_to_pose_bt_xml"]).read_text().replace("KEPT_NEAR", f"{kept_near(robot):.3f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(path)
    bt["default_nav_to_pose_bt_xml"] = str(path)
    return path


def write(params: Dict, path: Path) -> Path:
    """``params`` as the YAML file the nodes read."""
    import yaml
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump(params, sort_keys=False))
    tmp.replace(path)
    return path
