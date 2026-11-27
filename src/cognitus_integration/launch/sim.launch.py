"""Simulation on a PC: a recorded RGB-D sequence stands in for the camera.

    ros2 launch cognitus_integration sim.launch.py \\
        scenario:=/workspace/src/cognitus_sim/scenarios/kitchen_0010.yaml session:=/workspace/sessions/kitchen

The dataset player plays the scenario's sequence on the dataset topics and
perception reads them (``input:=dataset``, measured with the Kinect's depth
profile); the core (perception, brain, voice) is the robot's.  Sequence paths
are relative to ``data_root`` (the repository root) and model files live in
``models_dir``; both default to the container's paths.  The launch ends by
itself when the sequence is over and the session is saved; the session records
the hardware report of the machine it ran on (``cognitus_platform``).
"""

import os

import yaml
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription, OpaqueFunction,
                            RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

ARGS = {
    "scenario": None,
    "session": None,
    "data_root": "/workspace",
    "models_dir": "/models",
    "detector": PathJoinSubstitution([LaunchConfiguration("models_dir"), "yolo", "yoloe-26s-seg-pf.pt"]),
    "relation_engine": "srm-v4",
    "naming_engine": "naming-v2",
    "answer_engine": "answer-v2",
    "llm_url": "http://localhost:11434",
    "llm_model": "qwen3:1.7b",
    "llm_threads": "0",
    "perception_threads": "0",
    "perception_rate": "0.0",
    "voice_effect": "subtle",
    "human_voice": PathJoinSubstitution([LaunchConfiguration("models_dir"), "piper", "en_US-amy-medium.onnx"]),
    "start_delay": "8.0",
}


def _setup(context):
    a = {name: LaunchConfiguration(name).perform(context) for name in ARGS}
    with open(a["scenario"]) as f:
        scenario = yaml.safe_load(f)
    sequence = os.path.join(a["data_root"], scenario["sequence"])
    rate = float(scenario.get("playback_rate", 0.5))
    audio = os.path.join(a["session"], "audio")
    os.makedirs(audio, exist_ok=True)

    core = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [FindPackageShare("cognitus_integration"), "launch", "cognitus_core.launch.py"])),
        launch_arguments={
            "input": "dataset", "relation_engine": a["relation_engine"], "naming_engine": a["naming_engine"],
            "answer_engine": a["answer_engine"], "models_dir": a["models_dir"],
            "detector": a["detector"], "llm_url": a["llm_url"],
            "llm_model": a["llm_model"], "llm_threads": a["llm_threads"], "llm_mode_default": "local",
            "episodic_db": os.path.join(a["session"], "episodes.sqlite"),
            "object_db": os.path.join(a["session"], "objects.sqlite"), "voice_output": "none",
            "voice_save_dir": audio, "voice_effect": a["voice_effect"], "microphone": "false",
            "perception_threads": a["perception_threads"], "perception_rate": a["perception_rate"],
        }.items())
    player = Node(package="cognitus_sim", executable="dataset_player", name="dataset_player", output="screen",
                  parameters=[{"scenario": a["scenario"], "data_root": a["data_root"],
                               "start_delay_s": float(a["start_delay"]),
                               "max_rate_hz": float(a["perception_rate"])}])
    people = Node(package="cognitus_sim", executable="scenario_node", name="scenario", output="screen",
                  parameters=[{"audio_dir": audio, "voice_model": a["human_voice"]}])
    recorder = Node(package="cognitus_sim", executable="recorder_node", name="recorder", output="screen",
                    parameters=[{"session_dir": a["session"], "scene": scenario["scene"],
                                 "title": scenario.get("title", scenario["scene"]), "sequence": sequence,
                                 "playback_rate": rate, "llm_model": a["llm_model"], "detector": a["detector"],
                                 "voice": "en_US-ryan-medium", "voice_effect": a["voice_effect"],
                                 "relation_engine": a["relation_engine"], "naming_engine": a["naming_engine"],
                                 "answer_engine": a["answer_engine"]}])
    platform = Node(package="cognitus_platform", executable="platform_node", name="platform", output="screen",
                    parameters=[{"root": a["data_root"], "rescan_s": 0.0}])
    stop = RegisterEventHandler(OnProcessExit(target_action=recorder, on_exit=[EmitEvent(event=Shutdown())]))
    return [platform, core, player, people, recorder, stop]


def generate_launch_description():
    declared = [DeclareLaunchArgument(name) if default is None else DeclareLaunchArgument(name, default_value=default)
                for name, default in ARGS.items()]
    return LaunchDescription(declared + [OpaqueFunction(function=_setup)])
