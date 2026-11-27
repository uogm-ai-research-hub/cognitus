"""ROS 2 node that runs Nav2 for the drive the base is in (``launch/navigation.launch.py``).

The base adapter reports the drive (``/cognitus/base/state``); once it has been the same drive of the robot's
profile for ``settle_s`` and the map's transform flows (RTAB-Map publishes it once it has its first data: a Nav2
started before it kept a transform 1.7 s old and never another, 2026-10-09, and its keepout filters failed every
cycle until it came), Nav2 is started for it, and started again for a new drive (a person switched the base by hand);
a drive the profile cannot drive stops it, and before any base state it is not started (a base that falls silent
later is the governor's to stop: its watchdog).  Nav2 runs as a child launch in its own process
group, stopped with SIGINT, then SIGTERM and SIGKILL if it lingers (:class:`GroupStop`, moved on by the node's
timer: no callback waits for it, so the other nodes of the process run on meanwhile); a launch that ended by itself
is stopped the same way, so nothing it started is left; nothing new starts before the stop is done.  Its process
group is written to ``<data_dir>/cognitus/nav2.pid``, so a Nav2 left behind by a supervisor that died is stopped
before a new one starts (two of Nav2's servers with the same names never come up).  Whether it is up is asked of its
lifecycle manager (``/lifecycle_manager_navigation/is_active``), again and again until it answers: a question
unanswered for ``ask_timeout_s`` (its server went away) is asked anew, and a start slower than ``start_timeout_s`` is
reported failed but still becomes ready when Nav2 comes up.

While it is up, Nav2 must see the robot in the map as freshly as the map's transforms say it is there: its global
costmap publishes the robot's outline with the time of the transform it placed it with
(``/global_costmap/published_footprint``), and when two outlines in a row came with a transform older than three of
that costmap's update periods while the newest ``map -> base_link`` this process holds is fresh, or none came since
Nav2 became ready (:func:`lost_the_map`), Nav2 no longer receives the map's transform and is restarted (at most once
a minute).  A costmap kept waiting is not that: a Smac planner locks the costmap while it plans, and its outline
then comes late once, with the transform it read before the wait, and fresh after (on the robot, 2026-10-26:
outlines stopped for up to 2 s while the planner refused goals, the first after a gap 0.9 s old, the next fresh).
Reproduced on the robot (2026-10-26, twice in two trials): Nav2 up on a recorded scene's input (no map yet) with
plans waiting for the costmap, then the camera selected: within 7 s the global costmap placed the robot with a stale
map transform at every update while every other process received it fresh; caught, Nav2 back in 29 s.  With no plan
waiting, two trials, no stall.  Observed on the robot (2026-10-09): a Nav2 started before the map's
transform was flowing kept a transform 1.7 s old and never another, while every other process received it at 20 Hz;
Nav2 Humble's controller then takes a goal it cannot transform for one at the odometry's origin and reports it
reached at once.  That is watched where it shows whichever of Nav2's servers stopped receiving the transform: the
mission manager reports on ``/cognitus/navigation/fault`` when Nav2 has reported reaching two goals in a row the
robot is not at, and Nav2 is restarted for it too (2026-10-09 23:47: the controller's transform from the map stayed
13 s old for over a minute while the global costmap's, which the footprint shows, stayed fresh).  The state is
latched on ``/cognitus/navigation/state`` (JSON: ``drive``, ``state``: starting | ready | stopping | stopped |
failed, ``detail``): the mission manager sends goals only while it is ready.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from typing import List, Optional, Sequence

from geometry_msgs.msg import PolygonStamped
from std_msgs.msg import String
from std_srvs.srv import Trigger

from .navigation import nav2_params
from .robot import BaseState, load_profile
from .ros import LATCHED, LeanNode

RESTART_GAP_S = 60.0           # Nav2 is restarted for a lost map (or a fault) at most this often


def lost_the_map(own: Optional[float], lags: Sequence[float], ready_at: float, now: float, stale_s: float) -> bool:
    """Whether Nav2 no longer receives the map's transform: the transform is fresh here (``own``: the stamp of the
    newest ``map -> base_link`` this process holds) while Nav2 placed the robot with one older than ``stale_s`` in
    each of its last two outlines (``lags``: how old each one's transform was when it came), or with none since it
    became ready at ``ready_at``.  One late outline is a costmap kept waiting.  When the transform is stale here too,
    the map's localisation is missing, which a restart of Nav2 does not mend."""
    if own is None or now - own > stale_s:
        return False
    if not lags:
        return now - ready_at > stale_s
    return len(lags) >= 2 and min(lags[-2:]) > stale_s


def wanted_drive(reported: Optional[str], since: float, now: float, drives, settle_s: float) -> Optional[str]:
    """The drive Nav2 should run for: the one reported for ``settle_s``, when the profile drives in it."""
    if reported is None or reported not in drives or now - since < settle_s:
        return None
    return reported


class GroupStop:
    """A process group being stopped, moved on by :meth:`done` instead of waited for: SIGINT, then SIGTERM and
    SIGKILL while any process of it lingers past each of ``waits`` (s); the leader leaving first is not enough,
    since what it started may ignore SIGINT.  The SIGINT goes to the leader alone while it runs (the launch passes it
    on once to everything it started: sent to the whole group as well, every node had it twice, and the second cut
    their own shutdown short), or to the whole group when the leader has gone; SIGTERM and SIGKILL to the group."""

    SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGKILL)

    def __init__(self, group: int, process: Optional[subprocess.Popen] = None, waits=(10.0, 5.0, 2.0)):
        self.group, self.process, self.waits = group, process, waits
        self.stage, self.deadline = -1, 0.0
        self._signal()

    def done(self) -> bool:
        """Whether no process of the group is left; the next signal goes when the current one's wait ran out."""
        if self.process is not None:
            self.process.poll()                                 # reap the leader: a zombie still counts
        try:
            os.killpg(self.group, 0)
        except ProcessLookupError:
            return True
        if time.monotonic() >= self.deadline and self.stage + 1 < len(self.SIGNALS):
            self._signal()
        return False

    def given_up(self) -> bool:
        """The last signal's wait ran out with a process of the group still there (one that cannot be reaped)."""
        return self.stage + 1 == len(self.SIGNALS) and time.monotonic() >= self.deadline

    def _signal(self) -> None:
        self.stage += 1
        sig = self.SIGNALS[self.stage]
        try:
            if sig == signal.SIGINT and _running(self.group):
                os.kill(self.group, sig)
            else:
                os.killpg(self.group, sig)
        except ProcessLookupError:
            pass
        self.deadline = time.monotonic() + self.waits[self.stage]


def _running(pid: int) -> bool:
    """Whether process ``pid`` runs (exited and not yet reaped counts as gone)."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def _stop_group(group: int, process: Optional[subprocess.Popen] = None, waits=(10.0, 5.0, 2.0)) -> None:
    """A process group stopped, waiting for it (at the supervisor's end, and for an orphan before anything starts)."""
    stop = GroupStop(group, process, waits)
    while not stop.done() and not stop.given_up():
        time.sleep(0.1)


class NavSupervisor(LeanNode):
    def __init__(self, tf_buffer=None):
        super().__init__("nav_supervisor")
        p = self.declare_parameter
        p("robot", "")
        p("speed_scale", 0.5)
        p("data_dir", "~/projects/cognitus/data")
        p("settle_s", 1.0)
        p("start_timeout_s", 60.0)
        p("ask_timeout_s", 2.0)            # an answer from the lifecycle manager is due within this
        g = lambda name: self.get_parameter(name).value  # noqa: E731
        self.robot = load_profile(g("robot"))
        self.speed_scale = float(g("speed_scale"))
        self.data_dir = str(g("data_dir"))
        self.pidfile = os.path.join(os.path.expanduser(self.data_dir), "cognitus", "nav2.pid")
        self._stop_orphan()
        self.settle_s = float(g("settle_s"))
        self.start_timeout_s = float(g("start_timeout_s"))
        self.ask_timeout_s = float(g("ask_timeout_s"))
        self.reported: Optional[str] = None
        self.reported_since = 0.0
        self.running: Optional[str] = None                 # the drive Nav2 was started for
        self.process: Optional[subprocess.Popen] = None
        self.stopping: Optional[GroupStop] = None           # a stop under way
        self.started_at = 0.0
        self.state = ""
        self.pub = self.create_publisher(String, "/cognitus/navigation/state", LATCHED)
        self._published = ""
        self.active_client = self.create_client(Trigger, "/lifecycle_manager_navigation/is_active")
        self._asked_at: Optional[float] = None              # a question to the lifecycle manager awaits its answer
        self._asks = 0                                      # questions asked (a late answer to an old one is ignored)
        if tf_buffer is None:
            from tf2_ros import Buffer, TransformListener
            tf_buffer = Buffer()
            self._tf_listener = TransformListener(tf_buffer, self)
        self.tf = tf_buffer
        self.stale_s = 3.0                                  # three of the global costmap's update periods (_start)
        self.ready_at = 0.0                                 # ROS time Nav2 last became ready
        self.nav_lags: List[float] = []                     # how old the transform of Nav2's last two outlines was
        self._lost_ticks, self._restarted_at = 0, -RESTART_GAP_S
        self._fault: Optional[str] = None                   # a fault reported while a restart was not due yet
        self.create_subscription(PolygonStamped, "/global_costmap/published_footprint", self._on_footprint, 5)
        self.create_subscription(String, "/cognitus/navigation/fault", self._on_fault, 10)
        self.create_subscription(String, "/cognitus/base/state", self._on_base, 10)
        self.create_timer(1.0, self._tick)
        self._publish("stopped", "waiting for the base")

    def now(self) -> float:
        return time.monotonic()

    def _on_base(self, msg: String) -> None:
        try:
            drive = BaseState.from_dict(json.loads(msg.data)).drive
        except (ValueError, TypeError, AttributeError):
            return
        if drive != self.reported:
            self.reported, self.reported_since = drive, self.now()

    def _tick(self) -> None:
        if self.stopping is not None:                       # nothing starts before the stop is done
            if not self.stopping.done() and not self.stopping.given_up():
                return
            self._stopped()
        wanted = wanted_drive(self.reported, self.reported_since, self.now(), self.robot.drives, self.settle_s)
        if self.process is not None and self.process.poll() is not None:
            self._stop("failed", f"navigation exited ({self.process.returncode})")    # what it started goes too
            return
        if wanted != self.running and (wanted is not None or self.running is not None):
            if self.process is not None:
                self._stop("stopping", f"the base is now in the {self.reported} drive")   # started anew once stopped
            elif wanted is not None and self._own_placed() is None:
                self._publish("stopped", "waiting for the map")
            elif wanted is not None:
                self._start(wanted)
            else:
                self._publish("stopped", f"the base is in a drive I can't use ({self.reported})")
            return
        if self.running is not None and self.state != "ready":
            self._check_ready()
        elif self.state == "ready":
            self._check_localised()
            if self._fault is not None:                     # reported within the gap: acted on once it has passed
                self._restart(f"navigation fault reported: {self._fault}")

    def _on_footprint(self, msg: PolygonStamped) -> None:
        if self.state == "ready":                           # outlines of a starting Nav2 may come before the map
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            self.nav_lags = self.nav_lags[-1:] + [self._ros_now() - stamp]

    def _ros_now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _own_placed(self) -> Optional[float]:
        """The stamp of the newest ``map -> base_link`` this process holds, or None."""
        from rclpy.time import Time
        try:
            stamp = self.tf.lookup_transform("map", "base_link", Time()).header.stamp
        except Exception:
            return None
        return stamp.sec + stamp.nanosec * 1e-9

    def _check_localised(self) -> None:
        """Nav2 restarted when it has lost the map's transform (twice in a row, at most once a minute)."""
        now = self._ros_now()
        if not lost_the_map(self._own_placed(), self.nav_lags, self.ready_at, now, self.stale_s):
            self._lost_ticks = 0
            return
        self._lost_ticks += 1
        placed = f"placed the robot in the map twice with a transform {min(self.nav_lags):.1f} s old" if \
            self.nav_lags else f"has not placed the robot in the map in the {now - self.ready_at:.1f} s it has been up"
        if self._lost_ticks >= 2 and self._restart(f"navigation {placed} while the map's transform is fresh: it no "
                                                   f"longer receives it"):
            self._lost_ticks = 0

    def _on_fault(self, msg: String) -> None:
        """The mission manager's evidence that Nav2 no longer works (goals reported reached where the robot is not)."""
        try:
            reason = str(json.loads(msg.data).get("reason") or "")
        except (ValueError, AttributeError):
            reason = ""
        if self.state == "ready" and not self._restart(f"navigation fault reported: {reason or 'unknown'}"):
            self._fault = reason or "unknown"              # not yet: kept until a restart is due

    def _restart(self, why: str) -> bool:
        """Nav2 restarted for ``why`` (logged), at most once in ``RESTART_GAP_S``; whether it was."""
        if self.now() - self._restarted_at < RESTART_GAP_S:
            return False
        self._restarted_at, self._fault = self.now(), None
        self.get_logger().error(why)
        self._stop("stopping", "navigation lost the robot's place in the map; restarting it")
        return True

    def _stop_orphan(self) -> None:
        """A Nav2 child launch a dead supervisor left running is stopped."""
        try:
            group = int(open(self.pidfile).read())
            cmdline = open(f"/proc/{group}/cmdline", "rb").read()
        except (OSError, ValueError):
            return
        if b"navigation.launch.py" in cmdline:
            self.get_logger().warning(f"stopping a navigation left running (process group {group})")
            _stop_group(group)
        os.remove(self.pidfile)

    def _start(self, drive: str) -> None:
        cmd = ["ros2", "launch", "cognitus_motion", "navigation.launch.py", f"robot:={self.robot.name}",
               f"drive:={drive}", f"speed_scale:={self.speed_scale}", f"data_dir:={self.data_dir}"]
        self.process = subprocess.Popen(cmd, start_new_session=True)
        os.makedirs(os.path.dirname(self.pidfile), exist_ok=True)
        with open(self.pidfile, "w") as f:
            f.write(str(self.process.pid))
        self.running, self.started_at = drive, self.now()
        self._asked_at, self.nav_lags, self._lost_ticks = None, [], 0
        params = nav2_params(self.robot, drive, self.speed_scale)
        costmap = params["global_costmap"]["global_costmap"]["ros__parameters"]
        self.stale_s = 3.0 / float(costmap["update_frequency"])
        self.get_logger().info(f"navigation starting for the {drive} drive (pid {self.process.pid})")
        self._publish("starting", "")

    def _stop(self, state: str, detail: str) -> None:
        """Nav2's process group on its way out (moved on by the timer); ``state`` and ``detail`` say why."""
        self.stopping = GroupStop(self.process.pid, self.process)
        self.get_logger().info(f"navigation for the {self.running} drive stopping: {detail}")
        self._publish(state, detail)

    def _stopped(self) -> None:
        if not self.stopping.done():
            self.get_logger().error(f"navigation's process group {self.stopping.group} outlived SIGKILL")
        try:
            os.remove(self.pidfile)
        except OSError:
            pass
        self.get_logger().info(f"navigation for the {self.running} drive stopped")
        if self.state == "stopping":
            self._publish("stopped", "")
        self.process, self.running, self.stopping = None, None, None

    def _check_ready(self) -> None:
        now = self.now()
        if now - self.started_at > self.start_timeout_s and self.state != "failed":
            self._publish("failed", f"not up after {self.start_timeout_s:.0f} s")      # it may still come up
        if self._asked_at is not None and now - self._asked_at < self.ask_timeout_s:
            return                                          # the answer is still due
        if not self.active_client.service_is_ready():
            return
        self._asks += 1
        ask, self._asked_at = self._asks, now
        future = self.active_client.call_async(Trigger.Request())

        def done(f) -> None:
            if ask != self._asks:
                return                                      # a question given up on
            self._asked_at = None
            response = f.result()
            if response is not None and response.success and self.running is not None and self.state != "ready":
                self.get_logger().info(f"navigation ready for the {self.running} drive")
                self.ready_at = self._ros_now()
                self._publish("ready", "")
        future.add_done_callback(done)

    def _publish(self, state: str, detail: str) -> None:
        """The state, latched, when it changed (a wait goes on without repeating itself every tick)."""
        self.state = state
        data = json.dumps({"drive": self.running, "state": state, "detail": detail})
        if data != self._published:
            self._published = data
            self.pub.publish(String(data=data))

    def close(self) -> None:
        """Nav2 stopped, waiting for it (the process is ending)."""
        if self.process is not None and self.stopping is None:
            self.stopping = GroupStop(self.process.pid, self.process)
        if self.stopping is not None:
            while not self.stopping.done() and not self.stopping.given_up():
                time.sleep(0.1)
            self._stopped()
