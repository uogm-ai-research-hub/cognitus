"""The camera runs only while it is perception's input (camera supervisor's rule, without ROS)."""

import os
import signal
import subprocess
import sys
import time

from cognitus_perception.camera_control import (CameraControl, depth_camera_found, forget_group, reap_orphan,
                                               record_group, signal_group)

DABAI = {"cameras": [{"role": "colour"}, {"role": "depth", "usb_id": "2bc5:0657"}]}


def ready(**kwargs) -> CameraControl:
    control = CameraControl("/share/camera_dabai.launch.py", **kwargs)
    control.device(depth_camera_found(DABAI))
    control.input_announced("dataset")
    return control


def test_a_depth_camera_in_the_hardware_report_makes_the_camera_available():
    assert depth_camera_found(DABAI)
    assert not depth_camera_found({"cameras": [{"role": "colour"}]}) and not depth_camera_found({})


def test_without_a_launch_file_or_a_depth_camera_the_camera_is_unavailable():
    assert CameraControl("").state() == {"state": "unavailable", "reason": "no camera driver on this robot"}
    control = CameraControl("/share/camera_dabai.launch.py")
    control.input_announced("camera")
    assert control.state()["reason"] == "waiting for the hardware report" and control.plan(0.0) == []
    control.device(False)
    assert control.state() == {"state": "unavailable", "reason": "no depth camera found"}
    assert control.plan(1.0) == []


def test_recorded_scenes_leave_the_camera_off():
    control = ready()
    assert control.plan(0.0) == [] and control.state()["state"] == "off"


def test_the_camera_starts_with_the_camera_input_and_is_on_with_its_first_frame():
    control = ready()
    control.input_announced("camera")
    assert control.plan(0.0) == ["start"] and control.state()["state"] == "starting"
    assert control.plan(0.5) == []                                        # started once
    control.frame()
    assert control.state() == {"state": "on", "reason": None}


def test_another_input_stops_the_camera_with_escalating_signals():
    control = ready(stop_grace_s=10.0, kill_grace_s=5.0)
    control.input_announced("camera")
    control.plan(0.0)
    control.frame()
    control.input_announced("dataset")
    assert control.plan(1.0) == ["interrupt"] and control.state() == {"state": "off", "reason": "stopping"}
    assert control.plan(10.0) == []
    assert control.plan(11.5) == ["terminate"]
    assert control.plan(17.0) == ["kill"] and control.plan(30.0) == []
    control.exited(-9)
    assert control.state()["state"] == "off" and not control.running


def test_switching_back_while_stopping_starts_again_only_after_the_exit():
    control = ready()
    control.input_announced("camera")
    control.plan(0.0)
    control.input_announced("dataset")
    control.plan(1.0)
    control.input_announced("camera")
    assert control.plan(2.0) == []
    control.exited(0)
    assert control.plan(3.0) == ["start"]


def test_a_launch_that_ends_by_itself_is_tried_again_later_and_less_often_while_it_keeps_failing():
    control = ready()
    control.input_announced("camera")
    control.plan(0.0)
    control.exited(1)
    assert control.state() == {"state": "failed", "reason": "the camera launch exited (code 1); trying again in 30 s"}
    assert control.plan(1.0) == [] and control.plan(30.0) == []          # no restart loop ...
    assert control.plan(31.5) == ["start"]                                # ... but again after 30 s
    control.exited(1)
    control.plan(32.0)
    assert control.plan(91.0) == [] and control.plan(92.5) == ["start"]  # then after 60 s
    control.frame()                                                       # it delivers: the count starts again
    control.exited(1)
    assert control.state()["reason"].endswith("trying again in 30 s")


def test_a_failed_camera_found_again_or_chosen_again_is_tried_at_once():
    control = ready()
    control.input_announced("camera")
    control.plan(0.0)
    control.exited(1)
    control.plan(1.0)
    control.device(False)                                                 # unplugged ...
    control.device(True)                                                  # ... and plugged back
    assert control.plan(2.0) == ["start"]
    control.exited(1)
    control.input_announced("dataset")
    control.input_announced("camera")                                     # chosen again
    assert control.plan(3.0) == ["start"]


def test_no_frames_within_the_start_timeout_fails_and_stops_the_launch():
    control = ready(start_timeout_s=30.0)
    control.input_announced("camera")
    control.plan(0.0)
    assert control.plan(20.0) == []
    assert control.plan(31.0) == ["interrupt"]
    assert control.state() == {"state": "failed", "reason": "no camera frames within 30 s; trying again in 30 s"}
    control.exited(0)
    assert control.state()["state"] == "failed" and control.plan(32.0) == []


def _sleeper(*marker):
    """A process in its own group, standing in for a camera launch a killed supervisor left behind."""
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", *marker], start_new_session=True)
    for _ in range(100):                                    # until it runs its own command (after exec)
        with open(f"/proc/{process.pid}/cmdline", "rb") as f:
            if b"time.sleep" in f.read():
                break
        time.sleep(0.02)
    return process


def test_a_camera_group_left_behind_is_stopped_by_the_next_supervisor(tmp_path):
    orphan = _sleeper("launch")
    path = str(tmp_path / "camera.pgid")
    record_group(path, orphan.pid)
    assert reap_orphan(path, grace=(0.3, 0.3)) == orphan.pid
    assert orphan.wait(timeout=5) is not None and not os.path.exists(path)
    assert reap_orphan(path) is None                                       # nothing recorded: nothing to do


def test_a_recycled_process_id_is_left_alone(tmp_path):
    other = _sleeper("not-the-camera")
    path = str(tmp_path / "camera.pgid")
    record_group(path, other.pid)
    try:
        assert reap_orphan(path, grace=(0.3, 0.3)) is None
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


def test_forget_group_removes_the_record(tmp_path):
    path = str(tmp_path / "sub" / "camera.pgid")
    record_group(path, 12345)
    forget_group(path)
    forget_group(path)                                                     # twice is harmless
    assert not os.path.exists(path)


def test_the_camera_launch_gives_the_registration_node_its_rate_as_a_float():
    """The supervisor writes perception's rate as the shortest text ("2"); the node declares a float and refuses an
    integer, so the launch types it (the live camera did not start on 2026-10-08 without this)."""
    import importlib.util
    from pathlib import Path

    import pytest
    launch_ros = pytest.importorskip("launch_ros")
    path = Path(__file__).resolve().parents[2] / "cognitus_integration" / "launch" / "camera_dabai.launch.py"
    spec = importlib.util.spec_from_file_location("camera_dabai_launch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    nodes = [a for a in module.generate_launch_description().entities if isinstance(a, launch_ros.actions.Node)]
    registration = next(n for n in nodes if n.node_executable == "registration_node")
    name = lambda k: "".join(getattr(x, "text", str(x)) for x in k) if isinstance(k, tuple) else k   # noqa: E731
    rate = {name(k): v for k, v in getattr(registration, "_Node__parameters")[0].items()}["max_rate_hz"]
    assert getattr(rate, "value_type", None) is float


NODE = ("import signal, sys, time\n"
        "count = 0\n"
        "def interrupted(*_):\n"
        "    global count\n"
        "    count += 1\n"
        "    open(sys.argv[1], 'w').write(str(count))\n"
        "signal.signal(signal.SIGINT, interrupted)\n"
        "open(sys.argv[2], 'w').close()\n"                       # listening: the test may signal now
        "while not count:\n"
        "    time.sleep(0.01)\n"
        "time.sleep(0.5)\n")
LAUNCH = ("import signal, subprocess, sys, time\n"
          "node = []\n"
          "signal.signal(signal.SIGINT, lambda *_: node and node[0].send_signal(signal.SIGINT))\n"
          "node.append(subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2], sys.argv[3]]))\n"
          "while node[0].poll() is None:\n"
          "    time.sleep(0.01)\n")


def started(tmp_path):
    """A launch with its node, once both listen for SIGINT (not after a guessed delay): the leader and the file the
    node counts its SIGINTs in."""
    counted, ready = tmp_path / "sigints", tmp_path / "ready"
    leader = subprocess.Popen([sys.executable, "-c", LAUNCH, NODE, str(counted), str(ready)], start_new_session=True)
    end = time.monotonic() + 10.0
    while not ready.exists() and time.monotonic() < end:
        time.sleep(0.01)
    assert ready.exists()
    return leader, counted


def test_the_camera_s_stop_reaches_each_of_its_nodes_once_through_the_launch(tmp_path):
    leader, counted = started(tmp_path)                      # the node (the camera driver, say) is up
    signal_group(leader.pid, signal.SIGINT)
    assert leader.wait(timeout=5) == 0 and counted.read_text() == "1"   # passed on once, not also sent to the group

