"""COGNITUS motion (stage 3) for the robot a profile describes: everything that runs for the whole of a run.

    ros2 launch cognitus_motion motion.launch.py robot:=<profile>                  # the governor disabled
    ros2 launch cognitus_motion motion.launch.py robot:=<profile> enabled:=true speed_scale:=1.0

``robot`` names ``config/robots/<profile>/profile.yaml`` (:mod:`cognitus_motion.robot`).  Started (architecture in
``docs/MODULES.md``, module 6):

* the profile's vendor drivers, the base driver's velocity input remapped to ``/cognitus/base/cmd_vel``, which only
  the governor publishes;
* the robot's description (``description.py``: a URDF from the profile, the camera with the pitch and roll perception
  measured from the floor) published by ``robot_state_publisher``: every fixed transform of the base;
* sensing: the lidar without the robot's own body (``laser_filters`` box filter from the outline:
  ``/scan_filtered``), the depth camera as a decimated cloud (``image_proc`` + ``depth_image_proc`` in one
  container: ``/cognitus/depth/points``), the IMU thinned for the place manager (``topic_tools`` throttle:
  ``IMU_THROTTLED``), the drop detector (``/cognitus/drop/points``);
* pose and map: the EKF (``odom -> base_link``); RTAB-Map (``map -> odom``, ``/map``), its database
  ``<data_dir>/cognitus/rtabmap.db`` holding every map the robot has made: each start is a new map, joined to an
  older one when RTAB-Map recognises the place (``mapping.py``), with the camera's registered colour and depth
  synchronised for it by ``rgbd_sync``, both components of the mapping container (in the ``rtabmap`` namespace);
* the safety chain: the collision monitor (its own lifecycle manager: it stays up while navigation restarts) and
  the governor (disabled unless ``enabled:=true``, at ``speed_scale`` of the profile's limits), alone in its process;
* the helper nodes in one process (``support_node.py``): the base adapter (``/cognitus/base/state``), the drop
  detector, the navigation supervisor, which runs Nav2 (``navigation.launch.py``) for the drive the base reports,
  the place manager (``/cognitus/place``: RTAB-Map's maps as the robot's places) and the mission manager (a
  person's commands and exploring).

Every process is started again when it ends (the governor after half a second, the helper process after one,
everything else after ``RESPAWN_S``, as the core stack's nodes are): a robot left exploring must not stay without
its lidar or its map because one process crashed; meanwhile the governor holds the wheels still.  A component
container is the exception (:func:`stops_motion_when_it_ends`): launch_ros loads its components once, and loaded
again into a respawned container they never came (the respawned container's load service is called before the
graph knows the new one, and Humble's loader waits for its answer for ever: measured on the robot), so a container
that ends stops the whole motion launch, and the motion unit starts it again, its components loaded and the
governor disabled (``deploy/systemd/cognitus-motion.service``).

The C++ parts that run all along are components of containers, as Nav2's own bring-up does on small computers: the
description, the depth cloud and the safety layer (the collision monitor and its lifecycle manager) in one, the
mapping in another, so that a fault in mapping cannot take the safety layer down.  Every container is the
multi-threaded one (``navigation.CONTAINER``: the isolated one can hang when stopped).
"""

import math
import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction, RegisterEventHandler, Shutdown
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode

BODY_MARGIN = 0.01          # m around the outline: lidar returns inside are the robot's own body
CAMERA = {"color": "/camera/color/image_raw", "depth": "/camera/depth/image_raw",     # the core stack's registered
          "info": "/camera/color/camera_info"}                                          # camera (its contract)
IMU_THROTTLED = "/cognitus/imu/throttled"     # the IMU as the place manager hears it (lifted, set down) ...
IMU_RATE_HZ = 20.0                            # ... enough for its 0.1 s smoothing and 0.3 s hold, a third of the
                                              # base's rate: each message costs a Python process a wake-up
RESPAWN_S = 10.0            # s before a process that ended is started again (cognitus_core.launch.py's)


def measured_mount(path: str):
    """``(roll, pitch)`` in radians of the camera link on the base (ROS: pitch + nose down, roll + left side up) and
    its height above the floor (m) from the mount perception measured (``pitch_deg`` down, ``roll_deg`` as
    :func:`cognitus_spatial.gravity.mount_up` defines it), and why; level at the profile's height when there is
    none (height None)."""
    from cognitus_motion.description import camera_tilt
    from cognitus_spatial.mount import load_mount
    mount, why = load_mount(path)
    if mount is None:
        return 0.0, 0.0, None, f"{why}: the camera is taken as level at the profile's height"
    return (*camera_tilt(mount.pitch_deg, mount.roll_deg), mount.height_m, "measured")


def components(robot, description: str, safety: str):
    """The container of the C++ parts that run all along: the robot's description, the depth cloud (decimated, then
    back-projected), the IMU thinned, the collision monitor and its lifecycle manager."""
    from cognitus_motion.navigation import CONTAINER, DEPTH_DECIMATION
    camera = robot.camera
    small = "/cognitus/depth/small"
    intra = [{"use_intra_process_comms": True}]
    return stops_motion_when_it_ends("motion_container", ComposableNodeContainer(
        name="motion_container", namespace="", package="rclcpp_components", executable=CONTAINER, output="screen",
        composable_node_descriptions=[
            ComposableNode(package="robot_state_publisher", plugin="robot_state_publisher::RobotStatePublisher",
                           name="robot_state_publisher", parameters=[{"robot_description": description}]),
            ComposableNode(package="image_proc", plugin="image_proc::CropDecimateNode", name="depth_decimate",
                           parameters=[{"decimation_x": DEPTH_DECIMATION, "decimation_y": DEPTH_DECIMATION,
                                        "interpolation": 0}],
                           remappings=[("in/image_raw", camera.depth_topic),
                                       ("in/camera_info", camera.depth_info_topic),
                                       ("out/image_raw", f"{small}/image_raw"),
                                       ("out/camera_info", f"{small}/camera_info")],
                           extra_arguments=intra),
            ComposableNode(package="depth_image_proc", plugin="depth_image_proc::PointCloudXyzNode",
                           name="depth_points",
                           remappings=[("image_rect", f"{small}/image_raw"), ("camera_info", f"{small}/camera_info"),
                                       ("points", "/cognitus/depth/points")],
                           extra_arguments=intra),
            ComposableNode(package="topic_tools", plugin="topic_tools::ThrottleNode", name="imu_throttle",
                           parameters=[{"input_topic": "/imu", "output_topic": IMU_THROTTLED,
                                        "throttle_type": "messages", "msgs_per_sec": IMU_RATE_HZ}]),
            ComposableNode(package="nav2_collision_monitor", plugin="nav2_collision_monitor::CollisionMonitor",
                           name="collision_monitor", parameters=[safety]),
            ComposableNode(package="nav2_lifecycle_manager", plugin="nav2_lifecycle_manager::LifecycleManager",
                           name="lifecycle_manager_safety", parameters=[safety]),
        ]))


def stops_motion_when_it_ends(name: str, container: ComposableNodeContainer) -> list:
    """``container`` (called ``name``), and the whole motion launch ended when it ends by itself (a crash): no motion
    goes on without its components, and the motion unit starts everything again with them (a respawned container came
    back empty).  A container ended by the launch's own stop asks nothing more: a second shutdown fails in launch_ros
    ("Cannot shutdown a ROS adapter that is not running") and the unit ended failed after every stop (2026-10-10)."""
    def ended(_event, context):
        if context.is_shutdown:
            return None
        return [LogInfo(msg=f"the {name} container ended: motion stops, and its unit starts it again with the "
                            "governor disabled"),
                Shutdown(reason=f"the {name} container ended")]
    return [container, RegisterEventHandler(OnProcessExit(target_action=container, on_exit=ended))]


def mapping(robot, params: str):
    """The mapping container: RTAB-Map, and the synchronisation of the camera's registered images for it."""
    remap = {"rgbd_sync": [("rgb/image", CAMERA["color"]), ("depth/image", CAMERA["depth"]),
                           ("rgb/camera_info", CAMERA["info"])],
             "rtabmap": [("scan", "/scan_filtered"), ("map", "/map")]}
    parts = [("rtabmap_sync", "rtabmap_sync::RGBDSync", "rgbd_sync")] if robot.camera is not None else []
    parts.append(("rtabmap_slam", "rtabmap_slam::CoreWrapper", "rtabmap"))
    from cognitus_motion.mapping import NAMESPACE
    from cognitus_motion.navigation import CONTAINER
    return stops_motion_when_it_ends("mapping_container", ComposableNodeContainer(
        name="mapping_container", namespace=NAMESPACE, package="rclcpp_components", executable=CONTAINER,
        output="screen", composable_node_descriptions=[
            ComposableNode(package=package, plugin=plugin, name=name, namespace=NAMESPACE, parameters=[params],
                           remappings=remap[name]) for package, plugin, name in parts]))


def body_filter(robot):
    """The lidar's scan without the robot's own body."""
    fp = robot.footprint
    box = {"filter1.name": "body", "filter1.type": "laser_filters/LaserScanBoxFilter",
           "filter1.params.box_frame": "base_link",
           "filter1.params.min_x": -(fp.rear + BODY_MARGIN), "filter1.params.max_x": fp.front + BODY_MARGIN,
           "filter1.params.min_y": -(fp.half_width + BODY_MARGIN), "filter1.params.max_y": fp.half_width + BODY_MARGIN,
           "filter1.params.min_z": -1.0, "filter1.params.max_z": 2.0, "filter1.params.invert": False}
    return Node(package="laser_filters", executable="scan_to_scan_filter_chain", name="lidar_body_filter",
                parameters=[box], remappings=[("scan", "/scan"), ("scan_filtered", "/scan_filtered")],
                respawn=True, respawn_delay=RESPAWN_S)


def nodes(context):
    name = LaunchConfiguration("robot").perform(context)
    if not name:
        raise RuntimeError("name the robot: robot:=<profile> (config/robots/<profile>/profile.yaml)")
    enabled = LaunchConfiguration("enabled").perform(context).lower() == "true"
    speed_scale = float(LaunchConfiguration("speed_scale").perform(context))
    data_dir = os.path.expanduser(LaunchConfiguration("data_dir").perform(context))
    share = get_package_share_directory("cognitus_motion")
    config = lambda name: os.path.join(share, "config", name)       # noqa: E731
    from cognitus_motion.description import urdf
    from cognitus_motion.mapping import rtabmap_params
    from cognitus_motion.navigation import collision_monitor_params, write
    from cognitus_motion.robot import load_profile
    robot = load_profile(name, Path(share) / "config" / "robots")
    if robot.lidar is None or robot.camera is None or not robot.camera.depth_topic:
        raise RuntimeError(f"the {robot.name} profile places no lidar or no depth camera on the base")
    if not any(d.cmd_vel for d in robot.drivers):
        raise RuntimeError(f"the {robot.name} profile names no driver that takes velocities (cmd_vel)")
    roll, pitch, height, tilt = measured_mount(os.path.join(data_dir, "cognitus", "camera_mount.json"))
    safety = write(collision_monitor_params(robot, speed_scale, Path(share) / "config" / "nav2"),
                   Path(data_dir) / "cognitus" / "collision_monitor.yaml")
    maps = write(rtabmap_params(robot, data_dir, Path(share) / "config"), Path(data_dir) / "cognitus" / "rtabmap.yaml")
    out = [
        LogInfo(msg=f"{robot.description or robot.name}: camera on the base: pitch {math.degrees(pitch):.1f} "
                    f"deg, roll {math.degrees(roll):.1f} deg, "
                    f"{robot.camera.z if height is None else height:.3f} m above the floor ({tilt}); speed limits at "
                    f"{speed_scale:.0%}; maps in "
                    f"{Path(data_dir) / 'cognitus' / 'rtabmap.db'}"),
        *components(robot, urdf(robot, roll, pitch, height), str(safety)),
        *mapping(robot, str(maps)),
        body_filter(robot),
    ]
    for d in robot.drivers:                         # the vendor drivers; the velocity input hears only the governor
        params = [d.parameters] if d.parameters else []
        if d.parameters_file:
            params.append(str(robot.folder / d.parameters_file))
        remaps = list(d.remappings.items()) + ([(d.cmd_vel, "/cognitus/base/cmd_vel")] if d.cmd_vel else [])
        out.append(Node(package=d.package, executable=d.executable, name=d.name, output="screen", parameters=params,
                        remappings=remaps, respawn=True, respawn_delay=RESPAWN_S))
    out += [
        Node(package="robot_localization", executable="ekf_node", name="ekf_filter_node",
             parameters=[config("ekf.yaml")], respawn=True, respawn_delay=RESPAWN_S),
        Node(package="cognitus_motion", executable="governor", name="motion_governor", output="screen",
             respawn=True, respawn_delay=0.5,
             parameters=[{"enabled": enabled, "robot": robot.name, "speed_scale": speed_scale}]),
        # no name: the process holds six nodes, and a name given here would be given to each of them; on a stop the
        # launch waits 20 s before SIGTERM: the supervisor's stop of Nav2 takes up to 17 s (GroupStop)
        Node(package="cognitus_motion", executable="motion_support", output="screen",
             respawn=True, respawn_delay=1.0, sigterm_timeout="20", sigkill_timeout="5",
             parameters=[{"robot": robot.name, "speed_scale": speed_scale, "data_dir": data_dir,
                          "depth_topic": "/cognitus/depth/small/image_raw",
                          "depth_info_topic": "/cognitus/depth/small/camera_info", "imu_topic": IMU_THROTTLED}]),
    ]
    return out


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("robot", default_value="",
                              description="the robot profile: config/robots/<robot>/profile.yaml"),
        DeclareLaunchArgument("enabled", default_value="false", description="the governor's master switch"),
        DeclareLaunchArgument("speed_scale", default_value="1.0",
                              description="share of the profile's speed limits the governor allows (0-1)"),
        DeclareLaunchArgument("data_dir", default_value="~/projects/cognitus/data"),
        OpaqueFunction(function=nodes),
    ])
