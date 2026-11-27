"""Perception, brain and voice: the part that is identical on the robot and in simulation.

``perception`` and ``brain_voice`` select which half to start, so the two
halves can run as separate processes (or machines) from the same description.
``input`` is what perception reads at start: ``camera`` (the robot's camera
topics, measured with ``spatial_profile``; empty = the profile hardware discovery
chose) or ``dataset`` (the recorded scenes
of ``cognitus_sim``'s dataset player); ``/cognitus/input/select`` switches at
run time.
``models_dir`` holds every model file (default ``/models``, the containers'
mount) and ``data_dir`` the robot's persistent data (episodic memory, the site
profiles onboarding fills in); the
native install on the robot passes its own folders.
``respawn:=true`` (the robot) restarts a node that dies, after ``respawn_delay``
seconds (a crash or an out-of-memory kill would otherwise leave the robot blind
or mute until someone restarts the stack); a perception started again reads the input chosen at run time, kept under
this launch's id in ``data_dir``, not ``input``.
"""

import getpass
import tempfile
import uuid
from pathlib import Path

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration as Arg
from launch.substitutions import PathJoinSubstitution, TextSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def config(package, name):
    return PathJoinSubstitution([FindPackageShare(package), "config", name])


def model(*parts):
    return PathJoinSubstitution([Arg("models_dir"), *parts])


def _typed(text):
    """A launch-argument string as the parameter value launch_ros would make of it (bool, int, float or text)."""
    value = yaml.safe_load(text) if text else text
    return value if isinstance(value, (bool, int, float)) else text


def node_parameters(context, node, values):
    """Write the parameters set by the launch arguments into a file under ``node``'s name; returns its path.

    The packaged configuration names its node (``perception:``, ``tts:``, ...).  ROS 2 Foxy ranks a node's own section
    of a parameter file above the ``/**`` section launch_ros writes for a dict, whatever their order, so overrides
    given as a dict would be ignored there; written under the node's name, the later file wins on every distribution.
    """
    evaluated = {name: _typed(value.perform(context)) for name, value in values.items()}
    folder = Path(tempfile.gettempdir()) / f"cognitus-{getpass.getuser()}"     # one file per node, rewritten each start
    folder.mkdir(mode=0o700, exist_ok=True)
    path = folder / f"{node}.yaml"
    path.write_text(yaml.safe_dump({node: {"ros__parameters": evaluated}}))
    return str(path)


def _nodes(context):
    respawn = bool(_typed(Arg("respawn").perform(context)))
    delay = float(Arg("respawn_delay").perform(context))
    launch_id = TextSubstitution(text=f"launch-{uuid.uuid4().hex}")    # the same for every respawn of this launch

    def node(package, executable, name, switch, packaged, overrides):
        return Node(package=package, executable=executable, name=name, output="screen", condition=IfCondition(switch),
                    parameters=[config(package, packaged), node_parameters(context, name, overrides)],
                    respawn=respawn, respawn_delay=delay)
    return [
        node("cognitus_perception", "perception_node", "perception", Arg("perception"), "perception.yaml",
             {"relation_engine": Arg("relation_engine"), "naming_engine": Arg("naming_engine"), "input": Arg("input"),
              "camera.spatial_profile": Arg("spatial_profile"),
              "detector.model": Arg("detector"), "search.text_encoder": model("yolo", "mobileclip_blt.ts"),
              "search.name_index": model("yolo", "name_index"),
              "camera.color_topic": Arg("color_topic"), "camera.depth_topic": Arg("depth_topic"),
              "camera.camera_info_topic": Arg("camera_info_topic"), "cpu_threads": Arg("perception_threads"),
              "max_rate_hz": Arg("perception_rate"), "camera.mount_file": Arg("mount_file"),
              "input_file": PathJoinSubstitution([Arg("data_dir"), "cognitus", "perception_input.json"]),
              "launch_id": launch_id}),
        node("cognitus_cognition", "brain_node", "brain", Arg("brain_voice"), "brain.yaml",
             {"llm_url": Arg("llm_url"), "llm_model": Arg("llm_model"), "llm_threads": Arg("llm_threads"),
              "episodic_db": Arg("episodic_db"), "object_db": Arg("object_db"), "site": Arg("site"),
              "profile_dir": Arg("profile_dir"), "llm_mode_default": Arg("llm_mode_default"),
              "robot_profile": Arg("robot_profile"), "answer_engine": Arg("answer_engine"),
              "settings_dir": PathJoinSubstitution([Arg("data_dir"), "cognitus"])}),
        node("cognitus_voice", "tts_node", "tts", Arg("brain_voice"), "voice.yaml",
             {"voice_model": model("piper", "en_US-ryan-medium.onnx"), "output": Arg("voice_output"),
              "save_dir": Arg("voice_save_dir"), "effect": Arg("voice_effect")}),
        node("cognitus_voice", "stt_node", "stt", Arg("brain_voice"), "voice.yaml",
             {"model": model("whisper", "small.en"), "microphone": Arg("microphone"),
              "stop_model": model("wakeword"), "stop_features": model("openwakeword")}),
    ]


def generate_launch_description():
    args = [
        DeclareLaunchArgument("perception", default_value="true"),
        DeclareLaunchArgument("brain_voice", default_value="true"),
        DeclareLaunchArgument("models_dir", default_value="/models"),
        DeclareLaunchArgument("data_dir", default_value="/workspace/data"),
        DeclareLaunchArgument("input", default_value="camera"),
        DeclareLaunchArgument("color_topic", default_value="/camera/color/image_raw"),
        DeclareLaunchArgument("depth_topic", default_value="/camera/depth/image_raw"),
        DeclareLaunchArgument("camera_info_topic", default_value="/camera/color/camera_info"),
        DeclareLaunchArgument("relation_engine", default_value="srm-v4"),
        DeclareLaunchArgument("naming_engine", default_value="naming-v2"),
        DeclareLaunchArgument("answer_engine", default_value="answer-v2"),
        DeclareLaunchArgument("spatial_profile", default_value="",
                              description="camera sensor profile; empty: the one hardware discovery chose"),
        DeclareLaunchArgument("detector", default_value=model("yolo", "yoloe-26s-seg-pf.pt")),
        DeclareLaunchArgument("llm_url", default_value="http://localhost:11434"),
        DeclareLaunchArgument("llm_model", default_value="qwen3:1.7b"),
        DeclareLaunchArgument("llm_mode_default", default_value="cloud",
                              description="the language model's mode before one is chosen in the Console"),
        DeclareLaunchArgument("llm_threads", default_value="0"),
        DeclareLaunchArgument("episodic_db",
                              default_value=PathJoinSubstitution([Arg("data_dir"), "cognitus", "episodes.sqlite"])),
        DeclareLaunchArgument("object_db",
                              default_value=PathJoinSubstitution([Arg("data_dir"), "cognitus", "objects.sqlite"])),
        DeclareLaunchArgument("site", default_value="home",
                              description="where the robot is; onboarding keeps one profile per site"),
        DeclareLaunchArgument("profile_dir",
                              default_value=PathJoinSubstitution([Arg("data_dir"), "cognitus", "profiles"])),
        DeclareLaunchArgument("robot_profile", default_value="",
                              description="the robot's profile (cognitus_motion): its outline for motion commands; "
                                          "empty without a robot"),
        DeclareLaunchArgument("mount_file",
                              default_value=PathJoinSubstitution([Arg("data_dir"), "cognitus", "camera_mount.json"]),
                              description="the camera mount measured from the floor (pitch, roll, height, noise)"),
        DeclareLaunchArgument("voice_output", default_value="speaker"),
        DeclareLaunchArgument("voice_save_dir", default_value=""),
        DeclareLaunchArgument("voice_effect", default_value="subtle"),
        DeclareLaunchArgument("microphone", default_value="true"),
        DeclareLaunchArgument("perception_threads", default_value="0"),
        DeclareLaunchArgument("perception_rate", default_value="0.0"),
        DeclareLaunchArgument("respawn", default_value="false",
                              description="restart a node that dies (the robot); off in simulation"),
        DeclareLaunchArgument("respawn_delay", default_value="10.0"),
    ]
    return LaunchDescription(args + [OpaqueFunction(function=_nodes)])
