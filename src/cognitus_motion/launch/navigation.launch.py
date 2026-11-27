"""Nav2 for the drive the base is in, started (and started again when the drive changes) by the navigation
supervisor (``nav_supervisor.py``), not by hand:

    ros2 launch cognitus_motion navigation.launch.py robot:=<profile> drive:=<drive> speed_scale:=1.0 data_dir:=...

The parameters come from :func:`cognitus_motion.navigation.nav2_params` (the templates in ``config/nav2`` with the
robot's outline, speeds and turning radius) and are written to ``<data_dir>/cognitus/nav2_<drive>.yaml``.  Every
velocity Nav2 produces is a request to the collision monitor (``/cognitus/motion/cmd``): the controller's through
the velocity smoother, the behaviours' directly.  The servers and their lifecycle manager are components of one
container.  The container process is given the parameter file too, as Nav2's own bring-up does: the costmaps are
nodes the controller and planner servers create inside it, and they read their parameters only from the process's
arguments (a component's parameters reach that component alone).
"""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode

# Nav2's servers as components of one container (Nav2's own bring-up does so on small computers): name -> (package,
# plugin)
SERVERS = {"controller_server": ("nav2_controller", "nav2_controller::ControllerServer"),
           "planner_server": ("nav2_planner", "nav2_planner::PlannerServer"),
           "behavior_server": ("nav2_behaviors", "behavior_server::BehaviorServer"),
           "bt_navigator": ("nav2_bt_navigator", "nav2_bt_navigator::BtNavigator"),
           "velocity_smoother": ("nav2_velocity_smoother", "nav2_velocity_smoother::VelocitySmoother"),
           "lifecycle_manager_navigation": ("nav2_lifecycle_manager", "nav2_lifecycle_manager::LifecycleManager")}
REQUEST = "/cognitus/motion/cmd"
REMAPS = {"controller_server": [("cmd_vel", "cmd_vel_nav")],
          "behavior_server": [("cmd_vel", REQUEST)],
          "velocity_smoother": [("cmd_vel", "cmd_vel_nav"), ("cmd_vel_smoothed", REQUEST)]}


def nodes(context):
    get = lambda name: LaunchConfiguration(name).perform(context)    # noqa: E731
    from cognitus_motion.navigation import CONTAINER, nav2_params, write, write_tree
    from cognitus_motion.robot import load_profile
    share = Path(get_package_share_directory("cognitus_motion")) / "config"
    robot = load_profile(get("robot"), share / "robots")
    drive = get("drive")
    out = Path(os.path.expanduser(get("data_dir"))) / "cognitus"
    values = nav2_params(robot, drive, float(get("speed_scale")), share / "nav2")
    write_tree(values, robot, out / f"nav2_{drive}_tree.xml")
    params = write(values, out / f"nav2_{drive}.yaml")
    return [ComposableNodeContainer(
        name="nav2_container", namespace="", package="rclcpp_components", executable=CONTAINER,
        output="screen", parameters=[str(params)],
        composable_node_descriptions=[ComposableNode(package=package, plugin=plugin, name=name,
                                                     parameters=[str(params)], remappings=REMAPS.get(name, []))
                                      for name, (package, plugin) in SERVERS.items()])]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("robot", description="the robot profile"),
        DeclareLaunchArgument("drive", description="the drive the base is in"),
        DeclareLaunchArgument("speed_scale", default_value="1.0"),
        DeclareLaunchArgument("data_dir", default_value="~/projects/cognitus/data"),
        OpaqueFunction(function=nodes),
    ])
