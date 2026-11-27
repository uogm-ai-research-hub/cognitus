"""Run-time input selection of the perception node, without ROS."""

import json

from cognitus_perception.inputs import (CAMERA_FALLBACK, INPUTS, Input, camera_profile, keep_input, kept_input,
                                        select_input)

INPUTS_BY_NAME = {
    "camera": Input("camera", "/camera/color/image_raw", "/camera/depth/image_raw", "/camera/color/camera_info",
                    "limo_dabai"),
    "dataset": Input("dataset", "/cognitus/dataset/color/image_raw", "/cognitus/dataset/depth/image_raw",
                     "/cognitus/dataset/color/camera_info", "nyu_kinect", "/cognitus/dataset/preview"),
}


def test_the_two_inputs_are_named():
    assert set(INPUTS) == set(INPUTS_BY_NAME)


def test_switching_to_the_other_input_is_a_change():
    selection = select_input(INPUTS_BY_NAME, "camera", "dataset")
    assert selection.ok and selection.change and selection.message == ""


def test_asking_for_the_input_in_use_changes_nothing():
    selection = select_input(INPUTS_BY_NAME, "dataset", "dataset")
    assert selection.ok and not selection.change


def test_the_first_input_is_always_a_change():
    assert select_input(INPUTS_BY_NAME, None, "camera").change


def test_an_unknown_input_is_refused_with_the_known_names():
    selection = select_input(INPUTS_BY_NAME, "camera", "lidar")
    assert not selection.ok and not selection.change
    assert "lidar" in selection.message and "camera or dataset" in selection.message


def test_the_announcement_names_the_topics_the_trusted_depth_and_the_turn_rate_frames_are_measured_below():
    announced = INPUTS_BY_NAME["dataset"].announcement((0.5, 5.0), 0.3)
    assert announced == {"input": "dataset", "color_topic": "/cognitus/dataset/color/image_raw",
                         "depth_topic": "/cognitus/dataset/depth/image_raw",
                         "camera_info_topic": "/cognitus/dataset/color/camera_info", "spatial_profile": "nyu_kinect",
                         "preview_topic": "/cognitus/dataset/preview", "depth_range_m": [0.5, 5.0],
                         "max_turn_rate": 0.3}
    json.dumps(announced)


KNOWN = ("limo_dabai", "nyu_kinect")


def test_a_configured_camera_profile_wins_over_discovery():
    report = {"profile": {"name": "nyu_kinect"}}
    assert camera_profile("limo_dabai", report, KNOWN) == ("limo_dabai", "parameter")


def test_the_discovered_profile_is_used_when_none_is_configured():
    assert camera_profile("", {"profile": {"name": "nyu_kinect"}}, KNOWN) == ("nyu_kinect", "hardware discovery")


def test_without_a_usable_discovery_the_fallback_is_used():
    for report in (None, {}, {"profile": {"name": None}}, {"profile": {"name": "unknown_sensor"}}):
        assert camera_profile("", report, KNOWN)[0] == CAMERA_FALLBACK


def test_the_input_chosen_at_run_time_is_kept_for_the_same_launch_only(tmp_path):
    path = str(tmp_path / "cognitus" / "perception_input.json")
    assert kept_input(path, "launch-1") is None                      # nothing kept: the launch's own input
    keep_input(path, "launch-1", "camera")
    assert kept_input(path, "launch-1") == "camera"                  # a perception of this launch, started again
    assert kept_input(path, "launch-2") is None                      # a boot or a restart of the stack
    keep_input(path, "launch-1", "dataset")
    assert kept_input(path, "launch-1") == "dataset"
    assert not (tmp_path / "cognitus" / "perception_input.json.partial").exists()


def test_an_unreadable_or_strange_kept_input_is_not_used(tmp_path):
    path = tmp_path / "perception_input.json"
    path.write_text("{half")
    assert kept_input(str(path), "launch-1") is None
    path.write_text(json.dumps({"launch": "launch-1", "input": "lidar"}))
    assert kept_input(str(path), "launch-1") is None
