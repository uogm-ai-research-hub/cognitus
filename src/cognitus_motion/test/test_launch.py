"""The motion and navigation launches, described without starting anything, for a made-up robot profile: the base
hears only the governor, the governor is off unless enabled, drivers, frames and sensing come from the profile, the
collision monitor sits between every velocity source and the governor, RTAB-Map maps from the registered camera, and
every container exits when stopped."""

import importlib.util
import json
import math
import shutil
from pathlib import Path

import pytest

launch = pytest.importorskip("launch")
launch_ros = pytest.importorskip("launch_ros")

HERE = Path(__file__).resolve().parent
LAUNCH = HERE.parent / "launch"
PROFILE = HERE / "data" / "test_bot.yaml"


def share(tmp_path):
    """The package's share folder with the made-up robot in it."""
    root = tmp_path / "share"
    if not root.exists():
        shutil.copytree(HERE.parent / "config", root / "config")
        (root / "config" / "robots" / "test_bot").mkdir(parents=True)
        shutil.copy(PROFILE, root / "config" / "robots" / "test_bot" / "profile.yaml")
    return root


def described(tmp_path, monkeypatch, file="motion.launch.py", **args):
    spec = importlib.util.spec_from_file_location(file.replace(".", "_"), LAUNCH / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "get_package_share_directory", lambda name: str(share(tmp_path)))
    context = launch.LaunchContext()
    values = {"robot": "test_bot", "enabled": "false", "speed_scale": "0.5",
              "data_dir": str(tmp_path / "data"), "drive": "differential", **args}
    for name, value in values.items():
        context.launch_configurations[name] = value
    return module, module.nodes(context)


def text(value):
    """A value launch keeps as substitutions, as text (other values as they are)."""
    if isinstance(value, (tuple, list)) and value and all(hasattr(s, "perform") for s in value):
        return "".join(s.perform(launch.LaunchContext()) for s in value)
    return value


def by_name(actions):
    """Processes by node name (by executable when unnamed), and every component as ``container/component``."""
    out = {}
    for a in actions:
        if hasattr(a, "_ComposableNodeContainer__composable_node_descriptions"):
            container = text(getattr(a, "_Node__node_name"))
            out[container] = a
            for c in getattr(a, "_ComposableNodeContainer__composable_node_descriptions"):
                out[f"{container}/{text(c.node_name)}"] = c
        elif hasattr(a, "node_executable"):
            out[text(getattr(a, "_Node__node_name", None)) or a.node_executable] = a
    return out


def remaps(node):
    pairs = node.remappings if hasattr(node, "node_plugin") else getattr(node, "_Node__remappings")
    return {text(a): text(b) for a, b in pairs or []}


def params(node):
    """The first parameter dictionary of a node, keys and values as plain values (launch keeps strings as YAML)."""
    import yaml
    value = lambda v: yaml.safe_load(v) if isinstance(v, str) else v       # noqa: E731
    first = (node.parameters if hasattr(node, "node_plugin") else getattr(node, "_Node__parameters"))[0]
    if hasattr(first, "param_file"):
        return {"file": text(first.param_file)}
    return {text(k): value(text(v)) for k, v in first.items()}


def test_the_base_hears_only_the_governor_and_the_governor_is_off_by_default(tmp_path, monkeypatch):
    _, actions = described(tmp_path, monkeypatch)
    nodes = by_name(actions)
    assert remaps(nodes["test_base"])["/base_cmd"] == "/cognitus/base/cmd_vel"
    assert not remaps(nodes["test_lidar"])
    assert params(nodes["motion_governor"])["enabled"] is False
    assert params(nodes["motion_governor"])["robot"] == params(nodes["motion_support"])["robot"] == "test_bot"
    _, actions = described(tmp_path, monkeypatch, enabled="true", speed_scale="0.2")
    governor = params(by_name(actions)["motion_governor"])
    assert governor["enabled"] is True and governor["speed_scale"] == 0.2
    with pytest.raises(RuntimeError, match="name the robot"):
        described(tmp_path, monkeypatch, robot="")


def test_sensing_filters_the_body_from_the_lidar_turns_the_depth_into_a_cloud_and_thins_the_imu(tmp_path, monkeypatch):
    _, actions = described(tmp_path, monkeypatch)
    nodes = by_name(actions)
    box = params(nodes["lidar_body_filter"])
    assert box["filter1.type"] == "laser_filters/LaserScanBoxFilter" and box["filter1.params.max_x"] == 0.19
    assert remaps(nodes["lidar_body_filter"]) == {"scan": "/scan", "scan_filtered": "/scan_filtered"}
    assert text(nodes["motion_container/depth_decimate"].node_plugin) == "image_proc::CropDecimateNode"
    assert text(nodes["motion_container/depth_points"].node_plugin) == "depth_image_proc::PointCloudXyzNode"
    assert remaps(nodes["motion_container/depth_decimate"])["in/image_raw"] == "/test_camera/depth/image_raw"
    assert remaps(nodes["motion_container/depth_points"])["points"] == "/cognitus/depth/points"
    assert params(nodes["motion_support"])["depth_topic"] == "/cognitus/depth/small/image_raw"
    throttle = params(nodes["motion_container/imu_throttle"])           # the place manager hears the IMU thinned
    assert throttle["input_topic"] == "/imu" and throttle["msgs_per_sec"] == 20.0
    assert params(nodes["motion_support"])["imu_topic"] == throttle["output_topic"] == "/cognitus/imu/throttled"


def test_the_collision_monitor_sits_between_every_request_and_the_governor(tmp_path, monkeypatch):
    _, actions = described(tmp_path, monkeypatch)
    safety = Path(params(by_name(actions)["motion_container/collision_monitor"])["file"])
    import yaml
    cm = yaml.safe_load(safety.read_text())["collision_monitor"]["ros__parameters"]
    assert cm["cmd_vel_in_topic"] == "/cognitus/motion/cmd" and cm["cmd_vel_out_topic"] == "/cognitus/motion/request"
    assert cm["Stop"]["points"] and set(cm["observation_sources"]) == {"scan", "depth", "drops"}
    _, nav = described(tmp_path, monkeypatch, file="navigation.launch.py")
    nav = by_name(nav)
    assert remaps(nav["nav2_container/velocity_smoother"])["cmd_vel_smoothed"] == "/cognitus/motion/cmd"
    assert remaps(nav["nav2_container/behavior_server"])["cmd_vel"] == "/cognitus/motion/cmd"
    assert remaps(nav["nav2_container/controller_server"])["cmd_vel"] == "cmd_vel_nav"
    written = Path(params(nav["nav2_container/bt_navigator"])["file"])
    assert written.name == "nav2_differential.yaml" and written.is_file()
    # the costmaps are nodes the servers create inside the container: they read the file from the process's arguments
    assert params(nav["nav2_container"])["file"] == str(written)


def test_every_motion_process_is_started_again_when_it_ends_and_a_driver_s_topics_are_remapped(tmp_path, monkeypatch):
    def respawns(action):
        value = getattr(action, "_ExecuteLocal__respawn", getattr(action, "_ExecuteProcess__respawn", None))
        return text(value) in (True, "true", "True")

    _, actions = described(tmp_path, monkeypatch)
    processes = [a for a in actions if hasattr(a, "node_executable")
                 and not hasattr(a, "_ComposableNodeContainer__composable_node_descriptions")]
    assert processes and all(respawns(a) for a in processes)
    assert remaps(by_name(actions)["test_base"]) == {"/wheel/odometry": "/odom", "/base_cmd": "/cognitus/base/cmd_vel"}


def test_every_container_is_the_multi_threaded_one_which_exits_when_stopped(tmp_path, monkeypatch):
    _, motion = described(tmp_path, monkeypatch)
    _, nav = described(tmp_path, monkeypatch, file="navigation.launch.py")
    containers = {name: a for name, a in {**by_name(motion), **by_name(nav)}.items()
                  if hasattr(a, "_ComposableNodeContainer__composable_node_descriptions")}
    assert set(containers) == {"motion_container", "mapping_container", "nav2_container"}
    assert {text(a.node_executable) for a in containers.values()} == {"component_container_mt"}


def test_the_description_joins_the_sensors_and_fixed_frames_with_the_measured_camera_tilt(tmp_path, monkeypatch):
    import xml.etree.ElementTree as ET
    import numpy as np
    from cognitus_spatial.gravity import mount_up

    def joints():
        _, actions = described(tmp_path, monkeypatch)
        robot = ET.fromstring(params(by_name(actions)["motion_container/robot_state_publisher"])["robot_description"])
        return {j.find("child").get("link"): [float(v) for v in j.find("origin").get("xyz").split()] +
                [float(v) for v in j.find("origin").get("rpy").split()] for j in robot.iter("joint")}

    first = joints()
    assert set(first) == {"test_laser", "test_camera_link", "test_imu"}
    assert first["test_laser"][:3] == [0.18, 0.0, 0.1] and first["test_camera_link"][4] == 0.0
    (tmp_path / "data" / "cognitus").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "cognitus" / "camera_mount.json").write_text(json.dumps(
        {"pitch_deg": 20.0, "roll_deg": 5.0, "height_m": 0.2}))
    r, p = joints()["test_camera_link"][3:5]
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    up_link = (Ry @ Rx).T @ np.array([0.0, 0.0, 1.0])               # the world's up in the camera link
    up_optical = np.array([-up_link[1], -up_link[2], up_link[0]])   # ROS optical: x right, y down, z forward
    assert np.allclose(up_optical, mount_up(20.0, 5.0), atol=1e-5)  # the same tilt perception measured


def test_rtabmap_maps_in_its_own_container_from_the_registered_camera_and_the_filtered_scan(tmp_path, monkeypatch):
    import yaml
    _, actions = described(tmp_path, monkeypatch)
    nodes = by_name(actions)
    assert "slam_toolbox" not in nodes                                   # RTAB-Map is the map layer
    container = nodes["mapping_container"]
    assert text(getattr(container, "_Node__node_namespace")) == "rtabmap"
    rtabmap, sync = nodes["mapping_container/rtabmap"], nodes["mapping_container/rgbd_sync"]
    assert text(rtabmap.node_plugin) == "rtabmap_slam::CoreWrapper"
    assert text(sync.node_plugin) == "rtabmap_sync::RGBDSync"
    assert remaps(rtabmap) == {"scan": "/scan_filtered", "map": "/map"}
    camera = remaps(sync)                                                # (launch keeps them as a generator)
    assert camera["rgb/image"] == "/camera/color/image_raw" and camera["depth/image"] == "/camera/depth/image_raw"
    written = yaml.safe_load(Path(params(rtabmap)["file"]).read_text())["rtabmap"]
    assert written["rtabmap"]["ros__parameters"]["database_path"] == str(tmp_path / "data" / "cognitus" / "rtabmap.db")
    assert "motion_container/collision_monitor" in nodes                 # the safety layer in another process


def test_a_motion_container_that_ends_stops_motion_for_its_unit_to_start_again(tmp_path, monkeypatch):
    from launch import LaunchContext
    _, actions = described(tmp_path, monkeypatch)
    containers = [a for a in actions if hasattr(a, "_ComposableNodeContainer__composable_node_descriptions")]
    stopping = set()
    for a in actions:
        handler = getattr(a, "event_handler", None)
        if type(handler).__name__ != "OnProcessExit":
            continue
        running, stopped = LaunchContext(), LaunchContext()
        stopped._set_is_shutdown(True)
        if any(type(x).__name__ == "Shutdown" for x in handler.handle(object(), running) or []):
            stopping.add(id(getattr(handler, "_OnActionEventBase__action_matcher")))
        assert not handler.handle(object(), stopped)          # ended by the launch's own stop: nothing more
    assert len(containers) == 2 and {id(c) for c in containers} == stopping     # each ends the launch ...
    assert not any(text(getattr(c, "_ExecuteLocal__respawn")) in (True, "true", "True") for c in containers)
    unit = (HERE.parents[2] / "deploy" / "systemd" / "cognitus-motion.service").read_text()
    assert "Restart=always" in unit and "KillMode=mixed" in unit                 # ... and its unit starts it again
