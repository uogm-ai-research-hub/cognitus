"""The navigation supervisor's choices without ROS: which drive Nav2 runs for, when Nav2 has lost the map's transform,
and stopping a process group (waited for, or moved on step by step without waiting)."""

import os
import subprocess
import sys
import time

from cognitus_motion.nav_supervisor import GroupStop, _stop_group, lost_the_map, wanted_drive

DRIVES = {"differential": None, "ackermann": None}


# a launch as far as a stop goes: its node counts the SIGINTs it gets and takes a while to shut down; the launch
# passes a SIGINT on to it once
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


def test_nav2_runs_for_a_drive_of_the_profile_once_it_has_settled():
    assert wanted_drive("ackermann", since=10.0, now=10.5, drives=DRIVES, settle_s=1.0) is None     # settling
    assert wanted_drive("ackermann", since=10.0, now=11.5, drives=DRIVES, settle_s=1.0) == "ackermann"
    assert wanted_drive("omni", since=0.0, now=11.5, drives=DRIVES, settle_s=1.0) is None           # not driven
    assert wanted_drive(None, since=0.0, now=11.5, drives=DRIVES, settle_s=1.0) is None


def test_a_process_group_is_stopped_with_everything_in_it():
    child = subprocess.Popen(["sh", "-c", "sleep 30 & sleep 30"], start_new_session=True)
    time.sleep(0.2)
    _stop_group(child.pid, child, waits=(0.5, 0.5, 0.5))           # the background sleep ignores SIGINT
    child.wait(timeout=5)
    time.sleep(0.2)
    try:
        os.killpg(child.pid, 0)
        alive = True
    except ProcessLookupError:
        alive = False
    assert not alive                                       # the grandchild went too


def test_a_stop_moves_on_to_the_next_signal_without_anyone_waiting():
    child = subprocess.Popen(["sh", "-c", "sleep 30 & sleep 30"], start_new_session=True)
    time.sleep(0.2)
    stop = GroupStop(child.pid, child, waits=(0.3, 0.3, 0.3))
    assert not stop.done()                                 # SIGINT sent, the call returned at once
    started = time.monotonic()
    while not stop.done():
        time.sleep(0.05)
    assert stop.stage >= 1 and time.monotonic() - started < 3.0     # the background sleep needed more than SIGINT
    assert not stop.given_up()


def test_nav2_has_lost_the_map_only_when_the_transform_is_fresh_elsewhere():
    # the transform is fresh here, Nav2 placed the robot twice in a row with one 10 s old: it no longer receives it
    assert lost_the_map(own=99.9, lags=[9.0, 10.0], ready_at=50.0, now=100.0, stale_s=3.0)
    assert not lost_the_map(own=99.9, lags=[0.1, 0.2], ready_at=50.0, now=100.0, stale_s=3.0)
    # placed with none since it became ready
    assert lost_the_map(own=99.9, lags=[], ready_at=90.0, now=100.0, stale_s=3.0)
    assert not lost_the_map(own=99.9, lags=[], ready_at=98.0, now=100.0, stale_s=3.0)
    # stale here too: the map's localisation is missing, and a restart of Nav2 would not mend it
    assert not lost_the_map(own=90.0, lags=[9.0, 10.0], ready_at=50.0, now=100.0, stale_s=3.0)
    assert not lost_the_map(own=None, lags=[9.0, 10.0], ready_at=50.0, now=100.0, stale_s=3.0)


def test_a_costmap_kept_waiting_has_not_lost_the_map():
    # a planner held the costmap 4.1 s: one outline came with the transform read before the wait, the next fresh
    assert not lost_the_map(own=99.9, lags=[4.1], ready_at=50.0, now=100.0, stale_s=3.0)
    assert not lost_the_map(own=99.9, lags=[4.1, 0.05], ready_at=50.0, now=100.0, stale_s=3.0)


def test_a_stop_reaches_every_node_of_a_launch_once(tmp_path):
    leader, counted = started(tmp_path)
    _stop_group(leader.pid, leader, waits=(5.0, 1.0, 1.0))
    assert counted.read_text() == "1"                      # the launch passed it on; the group was not signalled too

