"""Discovery on a recorded LIMO Pro (fixtures/limo_pro.json, recorded on the robot on JetPack 6.2.1 with
``--record --ros 4`` while the ORBBEC driver ran and motion did not) with its robot profile, and on variations of
it."""

import copy
import json
import os

import pytest

from cognitus_platform.discovery import (FixtureHost, build_report, changed, l4t_release, load_body, load_override,
                                         main, profile_for, touchscreens)

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "limo_pro.json")
PROFILE = os.path.join(os.path.dirname(__file__), "..", "..", "cognitus_motion", "config", "robots", "limo_pro",
                       "profile.yaml")


@pytest.fixture(scope="module")
def recorded():
    with open(FIXTURE) as handle:
        return json.load(handle)


def report_of(recorded, ros="recorded", override=None, edit=None, body="limo_pro"):
    host = copy.deepcopy(recorded["host"])
    if edit:
        edit(host)
    return build_report(FixtureHost(host), recorded["ros"] if ros == "recorded" else ros, override,
                        clock=lambda: 0.0, body=load_body(PROFILE) if body == "limo_pro" else body)


def test_compute_module(recorded):
    compute = report_of(recorded)["compute"]
    assert compute["jetson"] == {"module": "NVIDIA Jetson Orin Nano 8GB", "l4t": "36.4.4", "jetpack": "6.2.1",
                                 "power_mode": "15W"}
    assert compute["cpu"] == "Arm Cortex-A78AE" and compute["cpu_cores"] == 6 and compute["memory_gib"] == 7.4
    gpu, = compute["accelerators"]                         # the Orin Nano has no DLA; nvidia-smi's nvgpu is this one
    assert gpu["integrated"] and gpu["cuda_cores"] == 1024 and gpu["max_clock_mhz"] == 625
    assert compute["software"]["cuda"].startswith("12.6") and compute["software"]["tensorrt"].startswith("10.3")


def test_robot_identity_is_the_declared_body_checked_on_the_host(recorded):
    robot = report_of(recorded)["robot"]
    assert robot["model"] == "AgileX LIMO Pro" and robot["profile"] == "limo_pro"
    assert any("drive base on /dev/ttyTHS1: present" in e for e in robot["evidence"])
    assert report_of(recorded, body=None)["robot"] == {"model": None, "profile": None, "evidence": []}


def test_dabai_colour_and_depth_with_intrinsics(recorded):
    colour, depth = report_of(recorded)["cameras"]
    assert (colour["role"], colour["usb_id"], colour["name"]) == ("colour", "2bc5:0557", "Dabai DC1")
    assert (depth["role"], depth["usb_id"], depth["model"]) == ("depth", "2bc5:0657", "ORBBEC Dabai DC1")
    assert depth["registration"].startswith("software") and colour["unit"] == depth["unit"] == "ORBBEC Dabai DC1"
    assert colour["intrinsics"]["topic"] == "/camera/color/camera_info"
    assert (colour["intrinsics"]["width"], colour["intrinsics"]["height"]) == (640, 480)
    assert (depth["intrinsics"]["width"], depth["intrinsics"]["height"]) == (640, 400)
    assert colour["held_by_user_space_driver"]  # the ORBBEC driver held the UVC device while recording


def test_profile_discovered_from_the_depth_camera(recorded):
    profile = report_of(recorded)["profile"]
    assert profile["name"] == "limo_dabai" and profile["source"] == "discovered"
    assert profile["depth_range_m"] == [0.3, 3.0] and profile["camera_height_min_m"] == 0.15


def test_stored_override_always_wins(recorded):
    profile = report_of(recorded, override={"profile": "nyu_kinect"})["profile"]
    assert (profile["name"], profile["source"], profile["depth_range_m"]) == ("nyu_kinect", "override", [0.5, 5.0])
    with pytest.raises(ValueError):
        profile_for(report_of(recorded), {"profile": "no_such_sensor"})


def test_override_file(tmp_path):
    path = tmp_path / "platform_override.yaml"
    assert load_override(str(path)) is None
    path.write_text("profile: limo_dabai  # forced\n")
    assert load_override(str(path)) == {"profile": "limo_dabai"}


def test_audio_screen_lidar_base(recorded):
    report = report_of(recorded)
    mic, speaker = report["audio"]["microphones"][0], report["audio"]["speakers"][0]
    assert mic["name"] == "USB PnP Audio Device" and mic["alsa"] == "plughw:CARD=Device,DEV=0"
    assert mic["rates_hz"] == [48000] and mic["channels"] == 2
    assert speaker["name"] == "HDMI audio (MPI7002)"           # the LIMO is heard through its screen (its profile)
    assert report_of(recorded, body=None)["audio"]["speakers"][0]["name"] == "USB PnP Audio Device"   # none declared
    assert all("APE" not in s["name"] for s in report["audio"]["speakers"])
    display = report["displays"][0]
    assert display["resolution"] == [1024, 600] and display["source"] == "framebuffer"   # the kiosk: no X
    assert display["touch"] == "QDtech MPI7003"
    lidar, = report["lidar"]
    assert lidar["name"] == "YDLidar Tmini Plus" and lidar["port"].startswith("/dev/serial/by-id/usb-Silicon_Labs")
    assert lidar["port_present"] and lidar["range_m"] == [0.01, 12.0] and lidar["scan_hz"] == 10.0
    base = report["drive_base"]
    assert base["name"] == "AgileX LIMO Pro drive base" and base["port"] == "/dev/ttyTHS1" and base["port_present"]
    assert not base["driver_running"] and not report["imu"]["driver_running"]       # motion was not running
    assert report["battery"]["name"] == "LIMO Pro battery" and report["battery"]["level"] is None


def test_base_reported_running_only_from_published_topics(recorded):
    ros = copy.deepcopy(recorded["ros"])
    ros["topics"].update({"/odom": "nav_msgs/msg/Odometry", "/imu": "sensor_msgs/msg/Imu",
                          "/scan": "sensor_msgs/msg/LaserScan"})
    report = report_of(recorded, ros=ros)
    assert report["drive_base"]["driver_running"] and report["imu"]["topics"] == ["/imu"]
    assert report["lidar"][0]["driver_running"]


def test_a_declared_part_missing_from_the_host_is_said(recorded):
    def unplug_lidar(host):
        host["readlink"] = {k: v for k, v in host["readlink"].items() if "by-id" not in k}
        host["listdir"]["/dev/serial/by-id"] = []
    report = report_of(recorded, edit=unplug_lidar)
    assert report["lidar"][0]["port_present"] is False
    assert any("lidar is not on this host" in note for note in report["notes"])
    assert "NOT FOUND" in report["capabilities"][4]["label"]


def test_capabilities_name_what_was_found(recorded):
    report = report_of(recorded)
    assert [line["id"] for line in report["capabilities"]] == ["compute", "eyes", "voice", "screen", "lidar",
                                                               "wheels"]
    assert report["capabilities"][1]["label"].startswith("Depth camera: ")
    json.dumps(report)  # the report travels as JSON


def test_without_ros_there_are_no_intrinsics(recorded):
    report = report_of(recorded, ros=None)
    assert all(c["intrinsics"] is None for c in report["cameras"]) and not report["ros"]["checked"]
    assert not any("camera_info" in note for note in report["notes"])


def test_recorded_scene_topics_are_not_hardware(recorded):
    ros = {"topics": {}, "camera_info": {"/cognitus/dataset/color/camera_info": recorded["ros"]["camera_info"][
        "/camera/color/camera_info"]}}
    assert all(c["intrinsics"] is None for c in report_of(recorded, ros=ros)["cameras"])


def test_without_a_depth_camera_no_live_profile(recorded):
    def unplug_depth(host):
        host["listdir"]["/sys/bus/usb/devices"] = [d for d in host["listdir"]["/sys/bus/usb/devices"]
                                                   if not d.startswith("1-3.4")]
    report = report_of(recorded, ros=None, edit=unplug_depth)
    assert report["profile"]["name"] is None
    assert [c["role"] for c in report["cameras"]] == ["colour"]
    assert report["capabilities"][1]["label"].startswith("Colour camera: ")


def test_v4l2_formats_when_no_driver_holds_the_camera(recorded):
    """The colour camera as uvcvideo exposes it when the ORBBEC driver is not running."""
    def release_camera(host):
        usb = "/sys/bus/usb/devices/1-3.2:1.{}/driver"
        host["readlink"][usb.format(0)] = host["readlink"][usb.format(1)] = "../../../../bus/usb/drivers/uvcvideo"
        host["listdir"]["/sys/class/video4linux"] = ["video0", "video1"]
        for node in ("video0", "video1"):
            host["readlink"]["/sys/class/video4linux/{}/device".format(node)] = "../../../1-3.2:1.0"
        host["v4l2"] = {"/dev/video0": {"driver": "uvcvideo", "card": "Dabai DC1: Dabai DC1", "bus": "usb-3610000",
                                        "capture": True, "formats": [{"fourcc": "MJPG", "description": "Motion-JPEG",
                                                                      "sizes": [{"size": [640, 480], "fps": [30.0]}]}]},
                        "/dev/video1": {"driver": "uvcvideo", "card": "Dabai DC1: Dabai DC1", "bus": "usb-3610000",
                                        "capture": False, "formats": []}}
    colour = report_of(recorded, ros=None, edit=release_camera)["cameras"][0]
    assert colour["devices"] == ["/dev/video0"] and colour["formats"][0]["sizes"][0]["size"] == [640, 480]
    assert not colour["held_by_user_space_driver"]


def test_changed_ignores_the_time_stamp(recorded):
    first = report_of(recorded)
    later = dict(first, time="2030-01-01T00:00:00+0000")
    assert changed(None, first) and not changed(first, later)
    assert changed(first, dict(later, host="other"))


def test_small_parsers():
    assert l4t_release("# R35 (release), REVISION: 4.1, GCID: 33958178, BOARD: t186ref") == "35.4.1"
    assert l4t_release("# R36 (release), REVISION: 4.3, GCID: 1") == "36.4.3"
    assert l4t_release(None) is None
    touch_pad = ('I: Bus=0003 Vendor=06cb Product=0001 Version=0100\nN: Name="Touchpad"\nB: PROP=5\n'
                 'B: KEY=6420 30000 0 0 0 0\nB: ABS=260800000000003\n')
    screen = ('I: Bus=0003 Vendor=0484 Product=5750 Version=0101\nN: Name="QDtech MPI7003"\nB: PROP=2\n'
              'B: KEY=400 0 0 0 0 0\nB: ABS=273800000000003\n')
    host = FixtureHost({"read": {"/proc/bus/input/devices": touch_pad + "\n" + screen}})
    assert touchscreens(host) == [{"name": "QDtech MPI7003", "usb_id": "0484:5750"}]


def test_cli_replays_a_fixture(capsys):
    assert main(["--fixture", FIXTURE, "--json", "--override", "/nonexistent.yaml", "--robot-profile", PROFILE]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["robot"]["model"] == "AgileX LIMO Pro" and report["profile"]["name"] == "limo_dabai"
