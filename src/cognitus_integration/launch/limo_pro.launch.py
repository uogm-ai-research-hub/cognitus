"""The robot: AgileX LIMO Pro with its ORBBEC Dabai camera and a Jetson Orin Nano.

    ros2 launch cognitus_integration limo_pro.launch.py

Two inputs, switched at run time from the COGNITUS Console (``/cognitus/input/select``): ``dataset``, the recorded
scenes of the dataset player (scenarios whose sequence is under ``dataset_root``, the repository root; idle until a
scene is loaded; a simulated person asks each scene's questions), and ``camera``, the Dabai driver's
``/camera/color/image_raw``, a depth image registered to colour on ``/camera/depth/image_raw`` and
``/camera/color/camera_info`` (``scripts/doctor.sh`` checks this; other topic names are passed as
``color_topic:=...`` etc.).  ``input`` is the one perception reads at start.  ``perception`` and ``brain_voice``
select the half to run; ``dataset`` and ``console`` start the dataset player and the Console server (port
``console_port``).  The camera runs only while it is perception's input: ``camera_supervisor`` (with perception)
starts ``camera_launch`` when the camera is selected and stops it when another input is (default
``camera_dabai.launch.py``: the ORBBEC Dabai driver plus software depth registration, when the
``orbbec_camera`` package is found; ``camera_launch:=''`` when the host starts the camera itself) and latches the
camera's state on ``/cognitus/camera/state``.
``models_dir`` and ``data_dir`` default to the containers' mounts; the native install passes its own folders.

Hardware discovery (``cognitus_platform``) runs first and latches its report on ``/cognitus/platform``: the camera's
sensor profile follows it (``spatial_profile`` names one explicitly; the stored override is
``<data_dir>/platform_override.yaml``), the brain introduces the robot from it on Activate, and the Console shows it.
``robot`` names the body the installation declares (its profile in ``cognitus_motion/config/robots/``), whose lidar,
drive base, IMU and battery discovery checks on the host.
``site`` names the place whose onboarding profile (``<data_dir>/cognitus/profiles/<site>.json``) the brain uses.
``record`` starts the recorder (``cognitus_sim``): one session per dataset scene in ``<data_dir>/sessions/<scene>/``,
a light record of each live run in ``<data_dir>/live/`` (no pictures or sound), and a full session with pictures in
``<data_dir>/sessions/live-<time>/`` while the Console's Record toggle is on.
Every node is respawned after ``respawn_delay`` seconds when it dies (crash, out-of-memory kill): the systemd unit
sees only ``ros2 launch``, which keeps running, so without this a dead node would stay dead.

Nothing here starts a base, motor or navigation driver, and nothing publishes ``cmd_vel``.
"""

import os

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration as Arg
from launch.substitutions import PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

RESPAWN_DELAY_S = 10.0


def _camera_launch() -> str:
    """``camera_dabai.launch.py`` when the ORBBEC driver is installed (its workspace sourced), else ''."""
    try:
        get_package_share_directory("orbbec_camera")
    except PackageNotFoundError:
        return ""
    return os.path.join(get_package_share_directory("cognitus_integration"), "launch", "camera_dabai.launch.py")


def generate_launch_description():
    def node(**kwargs):
        return Node(output="screen", respawn=True, respawn_delay=RESPAWN_DELAY_S, **kwargs)

    camera = node(package="cognitus_perception", executable="camera_supervisor", name="camera_supervisor",
                  condition=IfCondition(Arg("perception")),
                  parameters=[{"camera_launch": ParameterValue(Arg("camera_launch"), value_type=str),
                               "color_topic": Arg("color_topic"), "depth_topic": Arg("depth_topic"),
                               "camera_info_topic": Arg("camera_info_topic"),
                               "max_rate_hz": ParameterValue(Arg("perception_rate"), value_type=float)}])
    core = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [FindPackageShare("cognitus_integration"), "launch", "cognitus_core.launch.py"])),
        launch_arguments={
            "spatial_profile": Arg("spatial_profile"), "relation_engine": Arg("relation_engine"),
            "naming_engine": Arg("naming_engine"), "answer_engine": Arg("answer_engine"),
            "input": Arg("input"), "site": Arg("site"),
            "robot_profile": PathJoinSubstitution([FindPackageShare("cognitus_motion"), "config", "robots", Arg("robot"),
                                                   "profile.yaml"]),
            "models_dir": Arg("models_dir"), "data_dir": Arg("data_dir"), "detector": Arg("detector"),
            "llm_url": Arg("llm_url"), "llm_model": Arg("llm_model"), "voice_output": "speaker", "microphone": "true",
            "perception": Arg("perception"), "brain_voice": Arg("brain_voice"),
            "color_topic": Arg("color_topic"), "depth_topic": Arg("depth_topic"),
            "camera_info_topic": Arg("camera_info_topic"), "perception_rate": Arg("perception_rate"),
            "respawn": "true", "respawn_delay": str(RESPAWN_DELAY_S),
        }.items())
    platform = node(package="cognitus_platform", executable="platform_node", name="platform",
                    parameters=[{"root": Arg("dataset_root"),
                                 "robot_profile": PathJoinSubstitution([FindPackageShare("cognitus_motion"), "config",
                                                                        "robots", Arg("robot"), "profile.yaml"]),
                                 "override_path": PathJoinSubstitution([Arg("data_dir"), "platform_override.yaml"])}])
    player = node(package="cognitus_sim", executable="dataset_player", name="dataset_player",
                  condition=IfCondition(Arg("dataset")),
                  parameters=[{"data_root": Arg("dataset_root"),
                               "max_rate_hz": ParameterValue(Arg("perception_rate"), value_type=float)}])
    people = node(package="cognitus_sim", executable="scenario_node", name="scenario",
                  condition=IfCondition(Arg("dataset")),
                  parameters=[{"voice_model": PathJoinSubstitution([Arg("models_dir"), "piper",
                                                                    "en_US-amy-medium.onnx"]),
                               "audio_dir": PathJoinSubstitution([Arg("data_dir"), "cognitus", "questions"])}])
    recorder = node(package="cognitus_sim", executable="recorder_node", name="recorder",
                    condition=IfCondition(Arg("record")),
                    parameters=[{"sessions_dir": PathJoinSubstitution([Arg("data_dir"), "sessions"]),
                                 "live_dir": PathJoinSubstitution([Arg("data_dir"), "live"]),
                                 "llm_model": Arg("llm_model"), "detector": Arg("detector"),
                                 "relation_engine": Arg("relation_engine"), "naming_engine": Arg("naming_engine"),
                                 "answer_engine": Arg("answer_engine"), "voice": "en_US-ryan-medium",
                                 "voice_effect": "subtle", "camera_info_topic": Arg("camera_info_topic")}])
    console = node(package="cognitus_console", executable="console_live", name="console",
                   condition=IfCondition(Arg("console")),
                   parameters=[{"port": Arg("console_port"), "llm": Arg("llm_model"),
                                "settings_dir": PathJoinSubstitution([Arg("data_dir"), "cognitus"]),
                                "detector": PythonExpression(["'", Arg("detector"),
                                                              "'.rsplit('/', 1)[-1].rsplit('.', 1)[0]"]),
                                "camera_info_topic": Arg("camera_info_topic")}])
    return LaunchDescription([
        DeclareLaunchArgument("relation_engine", default_value="srm-v4"),
        DeclareLaunchArgument("naming_engine", default_value="naming-v2"),
        DeclareLaunchArgument("answer_engine", default_value="answer-v2"),
        DeclareLaunchArgument("spatial_profile", default_value="",
                              description="camera sensor profile; empty: the one hardware discovery chose"),
        DeclareLaunchArgument("robot", default_value="limo_pro",
                              description="the body the installation declares (cognitus_motion/config/robots/)"),
        DeclareLaunchArgument("site", default_value="home"),
        DeclareLaunchArgument("input", default_value="dataset",
                              description="what perception reads at start: dataset (recorded scenes) or camera"),
        DeclareLaunchArgument("perception", default_value="true"),
        DeclareLaunchArgument("perception_rate", default_value="2.0",
                              description="frames perception processes per second at most (0 = as many as it can)"),
        DeclareLaunchArgument("brain_voice", default_value="true"),
        DeclareLaunchArgument("dataset", default_value="true",
                              description="start the dataset player and the simulated person of its scenes"),
        DeclareLaunchArgument("dataset_root", default_value="/workspace",
                              description="the folder scenario sequence paths are relative to (repository root)"),
        DeclareLaunchArgument("console", default_value="true", description="start the COGNITUS Console server"),
        DeclareLaunchArgument("record", default_value="true",
                              description="keep sessions of dataset runs and light records of live runs"),
        DeclareLaunchArgument("console_port", default_value="8080"),
        DeclareLaunchArgument("color_topic", default_value="/camera/color/image_raw"),
        DeclareLaunchArgument("depth_topic", default_value="/camera/depth/image_raw"),
        DeclareLaunchArgument("camera_info_topic", default_value="/camera/color/camera_info"),
        DeclareLaunchArgument("camera_launch", default_value=_camera_launch(),
                              description="the camera's launch file (the Dabai driver with software registration), "
                                          "started only while the camera is the input; empty when the host starts "
                                          "the camera itself"),
        DeclareLaunchArgument("models_dir", default_value="/models"),
        DeclareLaunchArgument("data_dir", default_value="/workspace/data"),
        DeclareLaunchArgument("detector",
                              default_value=PathJoinSubstitution([Arg("models_dir"), "yolo", "yoloe-26s-seg-pf.pt"])),
        DeclareLaunchArgument("llm_url", default_value="http://localhost:11434"),
        DeclareLaunchArgument("llm_model", default_value="qwen3:1.7b"),
        platform, camera, core, player, people, recorder, console,
    ])
