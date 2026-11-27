"""The LIMO Pro's ORBBEC Dabai DC1 as an aligned RGB-D camera: the vendor driver plus software registration.

    ros2 launch cognitus_integration camera_dabai.launch.py

Starts only the camera: the ORBBEC driver (``orbbec_camera``, built by ``scripts/install.sh`` in ``vendor_ws/``,
which ``scripts/run_stack.sh`` sources underneath this workspace) streams colour (UVC, 640 x 480 MJPEG) and depth
(640 x 400) under ``/<camera_name>``, with point clouds, infrared and IMU switched off; ``depth_registration`` of
``cognitus_perception`` maps depth into the colour camera with the factory calibration and publishes
``/camera/color/image_raw``, ``/camera/depth/image_raw`` (16UC1 mm, colour resolution) and
``/camera/color/camera_info``, the topics perception's ``camera`` input reads, and ``/camera/color/preview`` (the
colour at the camera's rate while the Console shows it).  Every image is stamped on the system clock (the driver's
``time_domain: system``; its default stamps with the camera's own clock): the stack compares the stamps with its own
clock and with the robot's transforms (perception's scene resets, transform lookups at the image's time, the costmaps'
and the collision monitor's freshness).  In ``limo_pro.launch.py`` the camera
supervisor (``cognitus_perception``) launches it while the camera is perception's input and stops it otherwise
(``camera_launch:=<path of this file>``).

Nothing here starts a base, motor or navigation driver, and nothing publishes ``cmd_vel``.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration as Arg
from launch.substitutions import PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


# a camera node that dies is started again after this, as the stack's own are (cognitus_core.launch.py's respawn
# delay); the camera supervisor stops the whole group when the camera is no longer the input
RESPAWN_S = 10.0


def generate_launch_description():
    name = Arg("camera_name")
    driver = Node(
        package="orbbec_camera", executable="orbbec_camera_node", name="ob_camera_node", namespace=name,
        output="screen", respawn=True, respawn_delay=RESPAWN_S,
        parameters=[{
            "camera_name": name,
            "enable_color": True, "color_width": 640, "color_height": 480, "color_fps": Arg("fps"),
            "color_format": "MJPG",
            "enable_depth": True, "depth_width": 640, "depth_height": 400, "depth_fps": Arg("fps"),
            "depth_format": "Y11",
            "depth_registration": False,       # the colour sensor is a separate UVC device: registered in software
            "enable_ir": False, "enable_point_cloud": False, "enable_colored_point_cloud": False,
            "enable_accel": False, "enable_gyro": False, "enable_sync_output_accel_gyro": False,
            "enable_frame_sync": False,        # not supported by the DC1
            "publish_tf": True,                # with its static TFs the driver publishes the factory extrinsics
            "tf_publish_rate": 0.0,
            "diagnostic_period": 0.0,          # the DC1 has no temperature readout to diagnose
            "log_level": "error",
            "time_domain": "system",           # stamps on the system clock, as the stack's are (the docstring)
        }])
    registration = Node(
        package="cognitus_perception", executable="registration_node", name="depth_registration", output="screen",
        respawn=True, respawn_delay=RESPAWN_S,
        parameters=[{
            "input.color_topic": PythonExpression(["'/", name, "/color/image_raw'"]),
            "input.color_info_topic": PythonExpression(["'/", name, "/color/camera_info'"]),
            "input.depth_topic": PythonExpression(["'/", name, "/depth/image_raw'"]),
            "input.depth_info_topic": PythonExpression(["'/", name, "/depth/camera_info'"]),
            "input.extrinsics_topic": PythonExpression(["'/", name, "/depth_to_color'"]),
            "output.color_topic": Arg("color_topic"), "output.depth_topic": Arg("depth_topic"),
            "output.camera_info_topic": Arg("camera_info_topic"), "output.preview_topic": Arg("preview_topic"),
            "rectify_color": Arg("rectify_color"), "max_rate_hz": ParameterValue(Arg("max_rate_hz"), value_type=float),
            "ready_topic": Arg("ready_topic"),
        }])
    return LaunchDescription([
        DeclareLaunchArgument("camera_name", default_value="dabai",
                              description="namespace of the driver's own (unregistered) topics"),
        DeclareLaunchArgument("fps", default_value="15", description="colour and depth frame rate of the driver"),
        DeclareLaunchArgument("max_rate_hz", default_value="2.0",
                              description="registered pairs per second at most: perception's rate (0 = no cap)"),
        DeclareLaunchArgument("ready_topic", default_value="/cognitus/perception/ready",
                              description="a pair is registered once perception has finished the previous one "
                                          "(processed, skipped or failed); empty = a fixed max_rate_hz schedule"),
        DeclareLaunchArgument("rectify_color", default_value="true",
                              description="remove the colour lens distortion (the pair becomes an ideal pinhole)"),
        DeclareLaunchArgument("color_topic", default_value="/camera/color/image_raw"),
        DeclareLaunchArgument("depth_topic", default_value="/camera/depth/image_raw"),
        DeclareLaunchArgument("camera_info_topic", default_value="/camera/color/camera_info"),
        DeclareLaunchArgument("preview_topic", default_value="/camera/color/preview",
                              description="the colour at the camera's rate, for the Console's camera view"),
        driver, registration,
    ])
