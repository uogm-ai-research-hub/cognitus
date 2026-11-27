"""The recorder's session rules on the robot (one session per scene, one per live activation), without ROS."""

import json

from cognitus_sim.runs import (CLOSE, DISCARD, END, FINISH, OPEN_DATASET, OPEN_LIVE, STOPPED, RunTracker,
                               session_name)
from cognitus_sim.session import SessionWriter, replace_session


def status(scene="kitchen_0010", run=1, state="playing", t=1.0, duration=60.0):
    return {"scene": scene, "run": run, "state": state, "t": t, "duration_s": duration, "title": "Home kitchen",
            "sequence": "/data/sequences/" + scene}


def kinds(actions):
    return [a.kind for a in actions]


def test_a_dataset_run_opens_a_session_and_is_kept_when_it_ends():
    tracker = RunTracker()
    assert kinds(tracker.on_input("dataset")) == []
    opened = tracker.on_status(status())
    assert kinds(opened) == [OPEN_DATASET] and opened[0].status["scene"] == "kitchen_0010"
    assert tracker.on_status(status(t=20.0)) == []                        # same run: nothing new
    assert kinds(tracker.on_status(status(state="paused", t=21.0))) == []
    tracker.on_status(status(t=59.5))                                      # it reached its end
    assert kinds(tracker.on_status(status(state="stopped", t=0.0))) == [FINISH]


def test_a_run_stopped_before_its_end_is_kept_only_where_the_scene_has_no_session():
    tracker = RunTracker()
    tracker.on_status(status())
    assert kinds(tracker.on_status(status(state="stopped", t=0.0))) == [STOPPED]   # the recorder decides by disk


def test_a_run_joined_midway_never_counts_as_complete():
    tracker = RunTracker()
    tracker.on_input("dataset")
    assert kinds(tracker.on_status(status(t=30.0))) == [OPEN_DATASET]    # a recorder started again mid-run
    tracker.on_status(status(t=59.5))                                      # it reaches its end ...
    assert kinds(tracker.on_status(status(state="stopped", t=0.0))) == [STOPPED]   # ... but lacks its first half


def test_a_recording_that_stopped_by_itself_is_not_reopened_by_the_latched_toggle():
    tracker = RunTracker()
    tracker.on_input("camera")
    tracker.on_record(True)
    tracker.recording_stopped()                                            # the 30-minute limit, say
    assert tracker.on_input("dataset") == [] and tracker.on_input("camera") == []


def test_a_run_cut_short_by_another_scene_is_discarded():
    tracker = RunTracker()
    tracker.on_status(status())
    assert kinds(tracker.on_status(status(scene="office_0003", run=2))) == [DISCARD, OPEN_DATASET]


def test_a_loop_keeps_the_completed_run_and_starts_the_next():
    tracker = RunTracker()
    tracker.on_status(status())
    tracker.on_status(status(t=59.5))
    assert kinds(tracker.on_status(status(run=2, t=0.2))) == [END, OPEN_DATASET]


def test_switching_to_the_camera_drops_an_unfinished_run_and_starts_a_live_session_once_activated():
    tracker = RunTracker()
    tracker.on_input("dataset")
    tracker.on_status(status())
    assert kinds(tracker.on_input("camera")) == [DISCARD]                # not activated yet: no live session
    tracker.on_activate()
    assert tracker.current == ("live", None)
    assert kinds(tracker.on_input("dataset")) == [CLOSE]
    assert kinds(tracker.on_input("camera")) == [OPEN_LIVE]


def test_every_activate_on_the_camera_is_a_new_live_session():
    tracker = RunTracker()
    tracker.on_input("camera")
    assert kinds(tracker.on_activate()) == [OPEN_LIVE]
    assert kinds(tracker.on_activate()) == [CLOSE, OPEN_LIVE]


def test_activate_on_the_dataset_records_nothing_until_a_scene_plays():
    tracker = RunTracker()
    tracker.on_input("dataset")
    assert tracker.on_activate() == []
    assert kinds(tracker.on_status(status(state="stopped"))) == []


def test_a_scene_played_while_perception_reads_the_camera_is_not_recorded_as_a_dataset_run():
    tracker = RunTracker()
    tracker.on_input("camera")
    assert tracker.on_status(status()) == []


def test_shutdown_drops_a_run_in_progress():
    tracker = RunTracker()
    tracker.on_status(status())
    assert kinds(tracker.on_shutdown()) == [DISCARD]
    assert tracker.on_shutdown() == []


def test_session_names_are_safe_folder_names():
    assert session_name("kitchen_0010") == "kitchen_0010"
    assert session_name("../x y") == "x_y"


def test_a_new_session_replaces_the_previous_one_of_the_scene(tmp_path):
    final = tmp_path / "kitchen_0010"
    for run in (1, 2):
        partial = tmp_path / ".kitchen_0010.partial"
        writer = SessionWriter(partial, {"scene": "kitchen_0010", "run": run})
        writer.write("speech", {"t": 0.0, "text": f"run {run}"})
        writer.close()
        replace_session(partial, final)
        assert not partial.exists()
    assert json.loads((final / "meta.json").read_text())["run"] == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == ["kitchen_0010"]
