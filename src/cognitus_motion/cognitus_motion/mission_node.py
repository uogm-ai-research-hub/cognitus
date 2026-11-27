"""ROS 2 node of the mission manager: what the robot does, carried out through Nav2.

Inputs:

* ``/cognitus/motion/plan`` (``std_msgs/String``, JSON of :func:`commands.plan_to_json`): a person's command as the
  brain validated it, validated again here, with when the person asked: plans asked at one moment are one request,
  run in their order; a plan of a newer request replaces the one carried out (the step running gives way); a plan
  asked after the latest stop lifts it, one asked before it is refused (a stop pressed on the Console while the brain
  decided holds over what it decided);
* ``/cognitus/motion/stop`` (``std_msgs/Bool``): ``true`` (from anyone: "stop", the Console, the stop model, a lift)
  cancels everything and pauses exploring, latched until a request asked after it;
* ``/cognitus/robot/active`` (latched): nothing runs while the robot is asleep; Sleep cancels everything; waking
  (the screen's Activate or "Hey Kogi") starts afresh (a stop latched before it is lifted); the first sample is the
  state the process starts into, not a wake: started into an activation under way (a respawn, or motion started
  after Activate), the manager decides nothing on its own and holds still until a person asks for motion;
* ``/cognitus/console/activate`` (``std_msgs/Empty``, the screen's Activate button): only this decides exploring of
  the robot's own (a voice wake is not the screen's Activate);
* ``/cognitus/place`` (``cognitus_msgs/Place``, latched, the place manager): missions run only while the robot knows
  which place it is in (a known one, or a new one being mapped; not while it finds out, nor while it is carried);
  after the screen's Activate, a new place, or a known one not explored to its end, is explored; when the robot
  recognises its place the map's frame moves to that place's, so a person's command, running or waiting, is given up
  (its goal and target were in the frame before) and exploring starts afresh, or ends in a place explored before;
* ``/cognitus/input/active`` (latched, perception): missions run only while the live camera is perception's input
  (the brain selects it when the robot is activated with its wheels on);
* ``/cognitus/navigation/state`` (latched, the navigation supervisor): goals are sent only while Nav2 is ready for
  the base's drive; ``/cognitus/base/state``: the drive the base is in;
* ``/map`` (RTAB-Map's occupancy grid: frontiers, views and what the camera has seen), Nav2's global costmap
  (``/global_costmap/costmap``: its lethal cells, what the depth camera sees and a drop's keepout, are not views nor
  passed), the robot's pose in the map (TF ``map -> base_link``) and in the odometry frame (TF ``odom ->
  base_link``: a crawl's and a turn's progress), the camera's pose in the map (TF ``map ->`` the profile's camera
  frame), ``/cognitus/drop/checking`` (latched, the drop detector: exploring starts only while the drop check runs)
  and ``/cognitus/camera/mount`` (latched, perception: exploring waits while the camera's mount is measured again,
  which stops the drop check for the measurement's frames, and gives up only when the check stays off after it);
* ``/cognitus/scene_graph`` (perception, read raw: only its stamp): a frame perception measured; a look waits for
  one taken where the robot stands still, and the seen map takes each in from the camera's pose at its time.

Missions become actions (:func:`missions.actions_for`): Nav2's ``navigate_to_pose`` (for a base steered like a car
also a turn: the same place with a new heading) and ``backup``, given the time its distance needs at the run's speed;
a turn on the spot is the node's own request on ``/cognitus/motion/cmd`` (through the collision monitor and the
governor), started only where the circle the outline sweeps holds nothing the map or the costmap has as an obstacle
(the lidar does not see behind the body, the camera only ahead), its requests sent only once Nav2 is quiet (no goal of
it running, its velocity smoother's zeros over: they share the topic), closed on the odometry's heading, slowing for
its end, and failed when the collision monitor holds the robot or the odometry's heading is lost or jumps; a goal Nav2
reports reached counts only when the robot's own pose in the map is within Nav2's tolerances of it
(:func:`navigation.arrival_tolerance` and ``ARRIVAL_SLACK``: Nav2 Humble's controller takes a goal it cannot transform
for one at the odometry's origin and reports it reached); the crawl at the end of an approach is the node's own
request on ``/cognitus/motion/cmd`` for the distance measured, which the collision monitor ends sooner when the
lidar sees the object closer (the crawl ends when the robot no longer advances); a return home goes to where the robot was
activated, kept in the odometry's frame, which a recognised place's change of the map's frame leaves as it is (lost
when the robot is carried; at most ``max_go`` away).  A command that cannot start within
``COMMAND_WAIT_S`` (no place in the map, navigation not up, the base in a drive the robot cannot use, a recorded scene
as the input) is given up with the reason.

Exploring is judged by what the camera has seen: every frame
perception measured is cast into a seen map from the camera's pose at its time (:class:`coverage.SeenMap`, kept while
the map's frame stays), and the next view is the one with the most unseen per second (:class:`coverage.Planner`:
unseen surfaces and unknown space within the depth perception trusts, cast from where the camera sits, against driving
there and turning; never on the costmap's lethal cells).  The robot drives to it (or, where it stands, turns on the
spot to it), looks (until perception has measured a frame taken after the base stood still, the drive's ``reaction_s``
after it stopped, at most ``LOOK_WAIT_S``: perception may be off or the room dark), and sweeps on the spot only where
the camera's view does not hold what the view would show, at ``LOOK_SHARE`` of perception's ``max_turn_rate``
(announced with its input), so every frame of the sweep is measured, with a look at its end.  It is done when the
camera has seen ``COVERED`` of the place and the lidar map has no frontier, or when no view is worth it; a view it
cannot reach is set aside, and after ``MAX_FAILURES`` in a row exploring ends, as it does after ``EXPLORE_BOUND_S``
spent exploring (not counting the time a command or a stop held it); then it goes back to where the map began and
reports the place explored (the place manager marks it; RTAB-Map keeps the map as it goes).  A robot without a depth
camera explores by the lidar's frontiers alone (:mod:`frontiers`), going to each frontier's view.

Nav2 reporting reached, twice in a row, goals the robot is not at is reported on ``/cognitus/navigation/fault`` (the
navigation supervisor restarts Nav2 for it).  State on ``/cognitus/motion/state`` (latched JSON: ``state`` idle |
running | exploring | explored | done | failed, ``command``, ``target``, ``reason``, ``said``); ``reason`` and
``said`` are sentences the brain says as they are.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, replace
from typing import List, Optional

import numpy as np

from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import Bool, Empty, String

from .commands import MotionLimits, Step, plan_from_json
from .frontiers import FREE_MAX, Explorer, Grid
from .governor import GovernorConfig
from .kinematics import kinematics
from .coverage import Camera, Planner, SeenMap
from .missions import Action, Arbiter, actions_for, crawl_from_here, wrap
from .navigation import NAV_SHARE, arrival_tolerance, goal_tolerance, slowdown_ratio, smoother_timeout
from .robot import BaseState, load_profile
from .ros import LATCHED, LeanNode, header_stamp

SUCCEEDED = 4                         # action_msgs/GoalStatus.STATUS_SUCCEEDED
CRAWL_SPEED = 0.03                    # m/s: the last part of an approach
CRAWL_STILL_S = 1.0                   # s without advancing: the collision monitor has stopped the crawl
COMMAND_WAIT_S = 10.0                 # s a command may wait to start before it is given up
DROP_WAIT_S = 10.0                    # s exploring waits for the drop check before it is given up
MAX_FAILURES = 5                      # views (or frontiers) in a row that could not be reached: exploring ends
LOOKED_M = 0.5                        # exploring that drove less than this, turned less than this and saw less than
LOOKED_RAD = 1.5 * math.pi            # COVERED from where it stood has not looked around: the place is not explored
STOPPED = "stopped"                   # the reason of a command a stop ended (nothing to say: the person asked)
ARRIVAL_SLACK = (0.05, 0.1)           # m, rad beyond Nav2's tolerances: the map's correction between Nav2's check and
                                      # this node's
LOOK_WAIT_S = 3.0                     # s a look waits for perception (four of its frames at its usual 1.5 Hz)
# perception measures no frame taken while the base turns faster than its max_turn_rate (colour and depth of a pair
# then no longer show one moment; it announces the rate with its input); a look turns a fifth slower, room for the
# ripple of the base's rate about the one asked, so every frame of it is measured
LOOK_SHARE = 0.8
COVERED = 0.95                        # a place is explored when its camera has seen this share and no frontier is left
EXPLORE_BOUND_S = 15 * 60.0           # s spent exploring one place at most
LETHAL = 100                          # a costmap cell Nav2 publishes as lethal (nav2_costmap_2d's cost translation)
TICK_S = 0.1                          # s: the node's timer
TURN_ACCEL = GovernorConfig.max_turn_accel   # rad/s^2 the governor lets a turn speed up by
FRAMES_KEPT = 10                      # perception's frame period is the median of this many of its last intervals


@dataclass
class Run:
    what: str                         # command | explore
    step: Step
    actions: List[Action]
    index: int = 0
    generation: int = 0
    handle: object = None             # the Nav2 goal handle of the running action
    crawl_from: Optional[tuple] = None
    crawl_length: float = 0.0         # an approach's crawl from where navigation stopped (missions.crawl_from_here)
    crawl_faced: bool = False         # it turned to face the object first
    crawl_best: float = 0.0
    crawl_since: float = 0.0
    frontier: Optional[tuple] = None  # set aside once done: the frontier looked at (no depth camera) ...
    view: Optional[tuple] = None      # ... or the view looked from
    finishing: bool = False           # exploring's last leg home
    look_from: float = 0.0            # a look: frames taken from this time on show the robot standing still
    move_from: float = 0.0            # a crawl or a turn on the spot: since when it waits for Nav2 to be quiet ...
    moving: bool = False              # ... and whether it sends its requests yet
    rotate_last: Optional[float] = None   # a turn on the spot: the odometry's last heading, and its stamp ...
    rotate_at: float = 0.0
    rotate_turned: float = 0.0        # ... the angle turned so far (signed, towards the action's angle positive) ...
    rotate_best: float = 0.0          # ... the most of it, and since when (no progress: the turn is held)
    rotate_since: float = 0.0


class MissionNode(LeanNode):
    def __init__(self):
        super().__init__("mission_manager")
        p = self.declare_parameter
        p("robot", "")
        p("speed_scale", 0.5)
        g = lambda name: self.get_parameter(name).value  # noqa: E731
        self.robot = load_profile(g("robot"))
        self.speed_scale = max(0.0, min(1.0, float(g("speed_scale"))))
        self.switch_help = self.robot.switch_help.get(self.robot.preferred, "")     # to a drive the robot uses
        self.spin_help = next((self.robot.switch_help[k] for k, d in self.robot.drives.items()
                               if kinematics(d).turns_in_place and k in self.robot.switch_help), "")
        self.arbiter = Arbiter()
        self.seen_at = 0.0                    # the stamp of perception's newest measured frame
        self.drive = None                     # the profile's limits of the drive the base is in (None: not usable)
        self.base_drive = ""                  # the drive the base reports
        self.grid: Optional[Grid] = None
        self.run: Optional[Run] = None
        self.generation = 0
        self.failures = 0                     # views (or frontiers) in a row not reached
        self.drop_check = False               # the drop check runs (the drop detector says)
        self.mount_measuring = False          # perception measures the camera's mount (the drop check waits for it)
        self._waiting_since: Optional[float] = None
        self._explore_wait: Optional[float] = None
        self.place_id = ""                    # the place the robot is in ("" while it finds out or is carried)
        self.place_state, self.place_explored = 0, False
        self._decide_exploring = False        # activated: explore once the place is known, if it needs it
        self._starting = True                 # the next activation sample is the state this process starts into
        self._start_odom: Optional[tuple] = None   # where the robot was activated, in the odometry frame (a change of
                                                   # the map's frame leaves it; being carried loses it)
        self._last_pose: Optional[tuple] = None   # exploring: the pose last counted, metres driven and radians
        self._driven, self._turned = 0.0, 0.0      # turned since it started
        self.camera = Camera.from_profile(self.robot)    # None: no depth camera, the lidar's frontiers alone
        self.look_rate = 0.0                  # rad/s a look turns at (LOOK_SHARE of perception's max_turn_rate)
        self.depth_range: Optional[tuple] = None   # m: the depth perception trusts (its announcement)
        self.frame_s = LOOK_WAIT_S / 4        # s between perception's frames (measured: _on_scene)
        self._intervals: List[float] = []
        self.costmap: Optional[Grid] = None   # Nav2's global costmap
        self._no_costmap_said = False
        self.seen = SeenMap()                 # what the camera has seen, in the map's frame
        self._unplaced_frames = 0             # frames whose camera pose at their time was not known
        self._ticked = self.now()
        self._nav_ended = -1e9                # when the last Nav2 action ended (its velocity smoother's zeros) ...
        self._nav_pending = 0                 # ... and Nav2 goals sent whose result has not come (cancelled ones too)
        self._nav_config: dict = {}           # drive -> Nav2's goal and arrival tolerances and smoother timeout
        self._slowdown = slowdown_ratio()     # the share of a request the collision monitor's slowdown zone lets go
        self._false_arrivals = 0              # goals in a row Nav2 reported reached where the robot is not
        from concurrent.futures import ThreadPoolExecutor
        self._planning = ThreadPoolExecutor(max_workers=1, thread_name_prefix="next_view")   # off the executor
        self._choice: Optional[tuple] = None  # the next view being chosen: (future, epoch, pose it was chosen at)
        self._epoch = 0                       # a choice from before exploring started afresh, or the frame moved, is
        self._reset_exploring()               # void
        from tf2_ros import Buffer, TransformListener
        self.tf = Buffer()                    # the support process's transform buffer (the drop detector reads it)
        self._tf_listener = TransformListener(self.tf, self)
        from nav2_msgs.action import BackUp, NavigateToPose
        from rclpy.action import ActionClient
        self.nav_actions = {"navigate": ActionClient(self, NavigateToPose, "navigate_to_pose"),
                            "backup": ActionClient(self, BackUp, "backup")}
        self.state_pub = self.create_publisher(String, "/cognitus/motion/state", LATCHED)
        self.fault_pub = self.create_publisher(String, "/cognitus/navigation/fault", 10)
        self.cmd_pub = self.create_publisher(Twist, "/cognitus/motion/cmd", 10)
        self.create_subscription(String, "/cognitus/motion/plan", self._on_plan, 10)
        self.create_subscription(Bool, "/cognitus/motion/stop", self._on_stop, 10)
        self.create_subscription(Bool, "/cognitus/robot/active", self._on_active, LATCHED)
        self.create_subscription(Empty, "/cognitus/console/activate", self._on_screen_activate, 10)
        self.create_subscription(String, "/cognitus/motion/governor", self._on_governor, LATCHED)
        self.create_subscription(String, "/cognitus/input/active", self._on_input, LATCHED)
        from cognitus_msgs.msg import Place
        self._Place = Place
        self.create_subscription(Place, "/cognitus/place", self._on_place, LATCHED)
        self.create_subscription(String, "/cognitus/navigation/state", self._on_navigation, LATCHED)
        self.create_subscription(String, "/cognitus/base/state", self._on_base, 10)
        self.create_subscription(OccupancyGrid, "/map", self._on_map, LATCHED)
        self.create_subscription(OccupancyGrid, "/global_costmap/costmap", self._on_costmap, LATCHED)
        self.create_subscription(Bool, "/cognitus/drop/checking", self._on_drop_check, LATCHED)
        self.create_subscription(String, "/cognitus/camera/mount", self._on_mount, LATCHED)
        from cognitus_msgs.msg import SceneGraph
        self.create_subscription(SceneGraph, "/cognitus/scene_graph", self._on_scene, 5, raw=True)
        self.create_timer(TICK_S, self._tick)
        self._publish({"state": "idle"})

    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    # ------------------------------------------------------------ inputs
    def _on_plan(self, msg: String) -> None:
        try:
            plan = plan_from_json(msg.data)
        except ValueError as e:
            self.get_logger().error(f"refused a plan: {e}")
            self._publish({"state": "failed", "reason": "I can't do that safely as it was planned.",
                           "command": "", "target": ""})               # the person hears that it was not done
            return
        if not self.arbiter.active:
            self.get_logger().error(f"refused a plan: the robot is not activated ({plan.command.kind})")
            return
        step = plan.steps[0]                                     # one step a plan (commands.validate)
        if step.kind == "stop":
            self.arbiter.stop(self.now())
            self._cancel(STOPPED)
            return
        if step.kind != "explore" and not self.arbiter.seeing:   # planned on what is not this room: refused
            self._publish({"state": "failed", "reason": "I need my own camera to move, and it isn't my input right "
                           "now.", "command": step.kind, "target": step.target})
            return
        if not self.arbiter.resume(plan.asked_at):
            self.get_logger().warning(f"refused a plan asked at {plan.asked_at:.2f} ({plan.command.kind}): a stop at "
                                      f"{self.arbiter.latched_at:.2f}, after it, holds")
            return
        if self.arbiter.give(step, plan.asked_at) and self.run is not None and self.run.what == "command":
            self._cancel(None)                                   # a newer request: the step running gives way
        if step.kind == "explore":
            self._start_exploring("")
        self.get_logger().info(f"plan: {plan.command.kind} {plan.command.target}".strip())

    def _on_stop(self, msg: Bool) -> None:
        """A stop from anywhere ("stop", the Console's STOP, a lift): everything ends and exploring pauses; only a
        request asked after it moves the robot again (its plan lifts the stop: :meth:`Arbiter.resume`)."""
        if msg.data:
            self.arbiter.stop(self.now())
            self._cancel(STOPPED)
            self._publish({"state": "idle"})                     # held until a person asks again

    def _on_active(self, msg: Bool) -> None:
        starting, self._starting = self._starting, False
        if msg.data and not self.arbiter.active:
            self.arbiter.activate()
            odom = self._odom_pose()            # "where I started" for a return home; not a restart's own place
            self._start_odom = None if odom is None or starting else odom[:3]
            if starting:                                         # joined, not pressed
                self.arbiter.stop(self.now())
                self.get_logger().info("started while activated: holding still until a person asks for motion")
                return
            self._consider_exploring()                           # when the screen's Activate came first
        elif not msg.data and self.arbiter.active:
            self.arbiter.sleep()
            self._decide_exploring = False
            self._cancel(None)                                   # put to sleep: nothing to say
            self._publish({"state": "idle"})

    def _on_screen_activate(self, _msg) -> None:
        """A person pressed Activate on the screen: the robot explores a place it needs to, once the place is known
        (the activation itself may come after this, on its own topic)."""
        self._decide_exploring = True
        self._consider_exploring()

    def _on_place(self, msg) -> None:
        located = msg.state in (self._Place.KNOWN, self._Place.NEW)
        # a place recognised (from finding out, from a place taken for new, or another known one): RTAB-Map moved the
        # map's frame to that place's; a new place keeps the frame its map began in
        moved_frame = msg.state == self._Place.KNOWN and (self.place_state != self._Place.KNOWN or
                                                           msg.id != self.place_id)
        new_map = msg.state == self._Place.NEW and (self.place_state != self._Place.NEW or msg.id != self.place_id)
        if moved_frame or new_map:
            self.seen = SeenMap()                                # what was seen is in a frame that is gone
            self._epoch += 1
        if new_map and self.arbiter.exploring:
            self._reset_exploring()                              # nothing set aside nor counted in the old one
        self.arbiter.located = located
        self.place_state, self.place_explored = msg.state, msg.explored
        self.place_id = msg.id if located else ""
        if msg.state == self._Place.MOVED:
            self._start_odom = None                              # carried: the odometry did not see where to
        if moved_frame:
            self._frame_moved(msg.explored)
        self._consider_exploring()

    def _frame_moved(self, explored: bool) -> None:
        """What was planned in the frame before is void: a person's command, running or waiting (its goal and
        target were there), is given up and asked again; exploring starts afresh in the new frame or, in a place
        seen to its end before, ends."""
        step = self.arbiter.command
        if self.run is not None:
            self._cancel(None)
        if step is not None:
            self.arbiter.abandon()
            self._publish({"state": "failed", "reason": "Please ask me again what you'd like me to do.",
                           "command": step.kind, "target": step.target})
        if not self.arbiter.exploring:
            return
        if explored:
            self.arbiter.finished("explore")
            self._publish({"state": "explored", "command": "explore",
                           "said": "I've seen all of it before, so I'll stay where I am."})
        else:
            self._reset_exploring()

    def _on_governor(self, msg: String) -> None:
        """Whether the governor lets the wheels turn: with them off nothing is started (nor announced)."""
        try:
            enabled = bool(json.loads(msg.data).get("enabled"))
        except (ValueError, AttributeError):
            return
        if enabled != self.arbiter.wheels:
            self.arbiter.wheels = enabled
            if enabled:
                self._consider_exploring()

    def _consider_exploring(self) -> None:
        """After an Activate, once the place is known and the wheels can turn: a new place, or one not explored to
        its end, is explored."""
        if not (self._decide_exploring and self.arbiter.active and self.arbiter.located and self.arbiter.wheels):
            return
        self._decide_exploring = False
        if self.place_state == self._Place.NEW:
            self._start_exploring("I don't know this place yet, so I'll have a look around.")
        elif not self.place_explored:
            self._start_exploring("I haven't seen all of this place yet, so I'll carry on looking around.")

    def _on_input(self, msg: String) -> None:
        try:
            announced = json.loads(msg.data)
            seeing = announced.get("input") == "camera"
            self.look_rate = LOOK_SHARE * float(announced.get("max_turn_rate") or 0.0)
            near, far = announced.get("depth_range_m") or (0.0, 0.0)
            self.depth_range = (float(near), float(far)) if 0.0 <= near < far else None
        except (ValueError, AttributeError, TypeError):
            seeing = False
        if self.arbiter.seeing and not seeing and self.arbiter.command is not None:
            step = self.arbiter.command            # its targets were measured in the camera's world, now gone
            self._cancel(None)
            self.arbiter.abandon()
            self._publish({"state": "failed", "reason": "I've stopped looking through my camera. Please ask me "
                           "again.", "command": step.kind, "target": step.target})
        self.arbiter.seeing = seeing

    def _on_navigation(self, msg: String) -> None:
        try:
            self.arbiter.ready = json.loads(msg.data).get("state") == "ready"
        except (ValueError, AttributeError):
            self.arbiter.ready = False
        if not self.arbiter.ready:                               # Nav2 going or gone: no result of it will come
            self._nav_pending, self._nav_ended = 0, self.now()

    def _on_base(self, msg: String) -> None:
        try:
            self.base_drive = BaseState.from_dict(json.loads(msg.data)).drive
        except (ValueError, TypeError, AttributeError):
            return
        self.drive = self.robot.drive(self.base_drive)

    @property
    def turns_in_place(self) -> bool:
        return self.drive is None or kinematics(self.drive).turns_in_place

    def _on_map(self, msg: OccupancyGrid) -> None:
        o = msg.info.origin.position
        self.grid = Grid.from_msg(msg.info.width, msg.info.height, msg.info.resolution, (o.x, o.y), msg.data)

    def _on_costmap(self, msg: OccupancyGrid) -> None:
        o = msg.info.origin.position
        self.costmap = Grid.from_msg(msg.info.width, msg.info.height, msg.info.resolution, (o.x, o.y), msg.data)

    def _blocked(self) -> Optional[np.ndarray]:
        """The costmap's lethal cells on the map's grid (what only the depth camera sees, a drop's keepout), or
        None without both."""
        grid, cost = self.grid, self.costmap
        if grid is None or cost is None:
            if grid is not None and not self._no_costmap_said:
                self._no_costmap_said = True
                self.get_logger().warning("no global costmap yet: views and turns are judged on the map alone")
            return None
        rows, cols = grid.data.shape
        r = np.floor((grid.origin[1] + (np.arange(rows) + 0.5) * grid.resolution - cost.origin[1]) /
                     cost.resolution).astype(np.int64)
        c = np.floor((grid.origin[0] + (np.arange(cols) + 0.5) * grid.resolution - cost.origin[0]) /
                     cost.resolution).astype(np.int64)
        in_r, in_c = (r >= 0) & (r < cost.data.shape[0]), (c >= 0) & (c < cost.data.shape[1])
        out = np.zeros((rows, cols), dtype=bool)
        out[np.ix_(in_r, in_c)] = cost.data[np.ix_(r[in_r], c[in_c])] >= LETHAL
        return out

    def _on_drop_check(self, msg: Bool) -> None:
        self.drop_check = bool(msg.data)

    def _on_mount(self, msg: String) -> None:
        try:
            self.mount_measuring = json.loads(msg.data).get("state") == "measuring"
        except (ValueError, AttributeError):
            self.mount_measuring = False

    def _on_scene(self, raw: bytes) -> None:
        """A frame perception measured: a look waits for one, and the seen map takes it in from the camera's pose at
        the frame's time (a frame whose pose then is not known is left out, and said once in the log)."""
        stamp = header_stamp(raw)
        if 0.0 < stamp - self.seen_at < LOOK_WAIT_S:             # perception's pace (a pause is not its pace)
            self._intervals = (self._intervals + [stamp - self.seen_at])[-FRAMES_KEPT:]
            self.frame_s = float(np.median(self._intervals))
        self.seen_at = max(self.seen_at, stamp)
        camera = self._seen_camera()
        if camera is None or self.grid is None or not (self.arbiter.seeing and self.arbiter.located):
            return
        pose = self._camera_pose(stamp)
        if pose is None:
            self._unplaced_frames += 1
            if self._unplaced_frames == 1:
                self.get_logger().warning("a measured frame's camera pose at its time is not known: frames like it "
                                          "are left out of what the camera has seen")
            return
        self.seen.look(self.grid, pose, camera)

    def _seen_camera(self) -> Optional[Camera]:
        """The profile's camera within the depth range perception trusts too (what it measures with), or None."""
        if self.camera is None or self.depth_range is None:
            return self.camera
        near = max(self.camera.min_range, self.depth_range[0])
        far = min(self.camera.max_range, self.depth_range[1])
        return replace(self.camera, min_range=near, max_range=far) if near < far else self.camera

    def _drive(self):
        """The profile's limits of the drive the base is in, or of the drive the robot prefers while it is unknown."""
        return self.drive or self.robot.drive(self.robot.preferred)

    def _reset_exploring(self) -> None:
        """Exploring starts afresh: a fresh explorer and planner for the drive, nothing set aside, its time and its
        motion counted from zero (what the camera has seen stays: it is kept while the map's frame stays)."""
        self.explorer, self.failures, self._explore_wait = self._explorer(), 0, None
        self.planner = None if self.camera is None else self._planner()
        self._epoch += 1
        self._explore_spent = 0.0
        self._explore_end = ""
        self._last_pose, self._driven, self._turned = None, 0.0, 0.0

    def _planner(self, planner: Optional[Planner] = None) -> Planner:
        """Next-best views (:mod:`coverage`) for the drive the base is in, as fast as the run lets it drive and turn
        and perception lets it look; the views set aside stay (``planner``: the one so far).  A view must show at
        least the floor the robot's outline sweeps turning on the spot: no trip to see less than it stands on."""
        drive = self._drive()
        camera = self._seen_camera()
        return Planner(self.explorer, camera,
                       speed=max(1e-3, drive.max_forward * NAV_SHARE * self.speed_scale),
                       turn_rate=max(1e-3, drive.max_turn * NAV_SHARE * self.speed_scale),
                       look_rate=max(1e-3, self.look_rate),
                       settle_s=drive.reaction_s + self.frame_s,
                       tolerance=self._nav()[0],
                       min_gain=math.pi * self.robot.footprint.radius ** 2,
                       turns_in_place=kinematics(drive).turns_in_place,
                       aside=[] if planner is None else planner.aside)

    def _camera_pose(self, stamp: float) -> Optional[tuple]:
        """The camera in the map at ``stamp`` (x, y, its optical axis' heading), or None when that moment is not
        kept."""
        from rclpy.time import Time
        try:
            tf = self.tf.lookup_transform("map", self.robot.camera.frame, Time(nanoseconds=int(stamp * 1e9)))
        except Exception:
            return None
        t, q = tf.transform.translation, tf.transform.rotation
        return (t.x, t.y, math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)))

    def _explorer(self) -> Explorer:
        """A fresh explorer for the drive the base is in (its views leave room to turn on the spot where it can)."""
        drive = self._drive()
        return Explorer.for_robot(self.robot, kinematics(drive).turns_in_place, self._nav()[0][0])

    def _nav(self) -> tuple:
        """Nav2's configuration for the drive the base is in, as the run writes it, read once a drive: its goal
        tolerance and the tolerance it may report a goal reached within (m, rad), and its velocity smoother's
        timeout (s)."""
        kind = self._drive().kind
        if kind not in self._nav_config:
            self._nav_config[kind] = (goal_tolerance(self.robot, kind, self.speed_scale),
                                      arrival_tolerance(self.robot, kind, self.speed_scale),
                                      smoother_timeout(self.robot, kind, self.speed_scale))
        return self._nav_config[kind]

    def pose(self) -> Optional[tuple]:
        """The robot's pose in the map, or None while there is none."""
        from rclpy.time import Time
        try:
            tf = self.tf.lookup_transform("map", "base_link", Time())
        except Exception:
            return None
        t, q = tf.transform.translation, tf.transform.rotation
        return (t.x, t.y, math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)))

    def start_pose(self) -> Optional[tuple]:
        """Where the robot was activated, in the map now: its odometry pose then through the map's transform now (a
        recognised place moves the map's frame, not the odometry's), or None when it is not known."""
        here, odom = self.pose(), self._odom_pose()
        if self._start_odom is None or here is None or odom is None:
            return None
        turn = here[2] - odom[2]                                 # the map's frame against the odometry's
        c, s = math.cos(turn), math.sin(turn)
        ox, oy = here[0] - (c * odom[0] - s * odom[1]), here[1] - (s * odom[0] + c * odom[1])
        x, y, yaw = self._start_odom
        return ox + c * x - s * y, oy + s * x + c * y, wrap(yaw + turn)

    def odom_position(self) -> Optional[tuple]:
        """Where the base is in the odometry frame (smooth, unlike the map's: the crawl's progress), or None."""
        pose = self._odom_pose()
        return None if pose is None else pose[:2]

    def _odom_pose(self) -> Optional[tuple]:
        """The base in the odometry frame: x, y, heading and the stamp of the transform (a turn's progress is timed
        by the odometry's own clock, not by when this node got to read it), or None."""
        from rclpy.time import Time
        try:
            tf = self.tf.lookup_transform("odom", "base_link", Time())
        except Exception:
            return None
        t, q, stamp = tf.transform.translation, tf.transform.rotation, tf.header.stamp
        return (t.x, t.y, math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)),
                stamp.sec + stamp.nanosec * 1e-9)

    # ------------------------------------------------------------ running
    def _tick(self) -> None:
        wanted = self.arbiter.wanted()
        now = self.now()
        if wanted == "explore" and self.arbiter.exploring:      # the time exploring had (not while it was held)
            self._explore_spent += now - self._ticked
        self._ticked = now
        if self.run is not None and (wanted is None or wanted != self.run.what):
            run = self.run
            self._cancel(None)          # preempted (a command over exploring) or held (navigation restarting): the
                                        # arbiter keeps the command, which starts again; a stop or Sleep reports
            if run.what == "command" and self.arbiter.command is run.step and self.arbiter.active and \
                    not self.arbiter.latched and any(a.kind in ("rotate", "crawl") for a in run.actions):
                # a turn, a back-up or an approach's last stretch is measured from where it began: started again
                # from where the hold left the robot it would be done in full once more
                self.arbiter.abandon()
                self._publish({"state": "failed", "reason": "I had to stop part of the way. Please ask me again.",
                               "command": run.step.kind, "target": run.step.target})
        if self.run is not None:
            kind = self.run.actions[self.run.index].kind if self.run.actions else ""
            if kind == "crawl":
                self._crawl()
            elif kind == "rotate":
                self._rotate()
            elif kind == "look":
                self._look()
            return
        if wanted == "command":
            self._start(Run("command", self.arbiter.command, []))
        elif wanted == "explore":
            if self._shown != "exploring":                       # exploring again after a command, or a hold
                self._publish({"state": "exploring", "command": "explore"})
            self._explore()
        self._give_up_waiting()

    def _give_up_waiting(self) -> None:
        """A command that has not started within ``COMMAND_WAIT_S`` ends, with the reason the robot says."""
        waiting = self.run is None and self.arbiter.command is not None and self.arbiter.active and \
            not self.arbiter.latched
        if not waiting:
            self._waiting_since = None
            return
        now = self.now()
        if self._waiting_since is None:
            self._waiting_since = now
        elif now - self._waiting_since > COMMAND_WAIT_S:
            step = self.arbiter.command
            self.arbiter.abandon()
            self._waiting_since = None
            self._publish({"state": "failed", "reason": self._why_not_started(), "command": step.kind,
                           "target": step.target})

    def _why_not_started(self) -> str:
        if not self.arbiter.wheels:
            return "My wheels are switched off right now."
        if not self.arbiter.seeing:
            return "I need my own camera to move, and it isn't my input right now."
        if self.drive is None and self.base_drive not in ("", "unknown"):
            return ("I can't drive in the mode my base is in." + (f" {self.switch_help}" if self.switch_help else ""))
        if not self.arbiter.ready:
            return "My navigation isn't ready yet."
        if not self.arbiter.located:
            return "I'm still finding out where I am."
        if self.pose() is None:
            return "I don't know where I am yet."
        return "I couldn't start that."

    def _start(self, run: Run) -> None:
        pose = self.pose()
        if pose is None:
            return                                               # no place in the map yet: try on the next tick
        home = (0.0, 0.0, 0.0)
        if run.step.kind == "go_home" and not run.actions:       # a person's "go back to where you started"
            home = self.start_pose()
            if home is None:
                self._finish(run, "I don't know where I started any more: I was carried, or my motion started "
                                  "again since.")
                return
            far, bound = math.dist(home[:2], pose[:2]), MotionLimits().max_go
            if far > bound:
                self._finish(run, f"Where I started is {far:.1f} metres away; I only go up to {bound:.0f} metres "
                                  "on my own.")
                return
        actions = run.actions or actions_for(run.step, pose, self.turns_in_place, home=home,
                                             switch_help=self.spin_help, look_rate=self.look_rate,
                                             min_turn=self._rotate_tolerance(Action("rotate", 1.0)))
        if isinstance(actions, str):
            self._finish(run, actions)
            return
        self.generation += 1
        run.actions, run.generation = actions, self.generation
        self.run = run
        if run.what == "command":
            self._publish({"state": "running", "command": run.step.kind, "target": run.step.target})
        self._next(0)

    def _start_exploring(self, said: str) -> None:
        self.arbiter.exploring = True
        self._reset_exploring()
        self._publish({"state": "exploring", "command": "explore", "said": said})

    def _explore(self) -> None:
        pose = self.pose()
        if pose is None or self.grid is None:
            return
        self._count_motion(pose)
        now = self.now()
        if not self.drop_check:                                  # the drop check must run before anything else
            if self._explore_wait is None or self.mount_measuring:   # the wait starts once a measurement ends
                self._explore_wait = now
            elif now - self._explore_wait > DROP_WAIT_S:
                self._end_exploring("I can't check the floor ahead for steps, so I won't explore on my own.")
            return
        self._explore_wait = None
        if self._explore_spent > EXPLORE_BOUND_S:
            self._explore_end = "time"
            self._finish_exploring(pose)
            return
        blocked = self._blocked()
        if self.planner is not None:
            self._explore_by_views(pose, blocked)
            return
        frontier = self.explorer.best(self.grid, pose[:2], blocked)        # no depth camera: the lidar's frontiers
        if not self.explorer.placed:
            return                                               # not on its map's free space yet: next map
        if frontier is None or self.failures >= MAX_FAILURES:
            self._finish_exploring(pose)
            return
        goal = (frontier.view[0], frontier.view[1], frontier.heading)          # facing the frontier
        self._start(Run("explore", Step("navigate", goal=goal), [Action("navigate", pose=goal)],
                        frontier=frontier.goal))

    def _count_motion(self, pose: tuple) -> None:
        """How far exploring has driven and turned (between runs: a sweep's turn is counted by the sweep itself)."""
        if self._last_pose is not None:
            self._driven += math.dist(pose[:2], self._last_pose[:2])
            self._turned += abs(wrap(pose[2] - self._last_pose[2]))
        self._last_pose = pose

    def _explore_by_views(self, pose: tuple, blocked: Optional[np.ndarray]) -> None:
        """The next view by unseen per second (:class:`coverage.Planner`), chosen on a thread of its own (on what the
        camera had seen when the choice began): driven to (or turned to where it stands), looked from, and swept on
        the spot where the camera's view does not hold what it would show, with a look at the sweep's end; done when
        the camera has seen ``COVERED`` of the place and no frontier is left, or when no view is worth it."""
        if self.failures >= MAX_FAILURES:
            self._finish_exploring(pose)
            return
        if self._choice is not None:
            future, epoch, chosen_at = self._choice
            if not future.done():
                return
            self._choice = None
            xy, yaw = self._nav()[0]
            if epoch == self._epoch and math.dist(pose[:2], chosen_at[:2]) <= xy and \
                    abs(wrap(pose[2] - chosen_at[2])) <= yaw:
                self._take_view(future, pose)
                return
            # chosen for what no longer is (a frame that moved, a pose it has left): chosen again
        self.planner = self._planner(self.planner)               # perception's pace and range as they are now
        future = self._planning.submit(self._choose, self.grid, self.seen.copy(), pose, blocked, self.explorer,
                                       self.planner)
        self._choice = (future, self._epoch, pose)
        if future.done():                                        # chosen at once (in the tests' inline pool)
            self._choice = None
            self._take_view(future, pose)

    def _take_view(self, future, pose: tuple) -> None:
        """The choice made for ``pose``: the view's run started, or exploring finished or ended."""
        try:
            outcome, view = future.result()
        except Exception as e:                                   # a fault in the choice: said, not hidden
            self.get_logger().error(f"choosing the next view failed: {e!r}")
            self._end_exploring("I couldn't work out where to look next, so I've stopped exploring.")
            return
        if outcome == "unplaced":
            return                                               # not on its map's free space yet: next map
        if view is None:
            self._finish_exploring(pose)
            return
        goal = (view.position[0], view.position[1], view.heading)
        if view.here:                                            # where it stands: a turn on the spot, no Nav2 goal
            goal = (pose[0], pose[1], view.heading)
            turn = wrap(view.heading - pose[2])
            actions = ([Action("rotate", turn)] if abs(turn) > self._rotate_tolerance(Action("rotate", turn)) else [])
            actions.append(Action("look"))
        else:
            actions = [Action("navigate", pose=goal), Action("look")]
        if view.sweep > 0.0 and self.turns_in_place and self.look_rate > 0.0:     # what the camera's view does not
            actions += [Action("rotate", view.sweep, rate=self.look_rate), Action("look")]   # hold: one sweep
        self._start(Run("explore", Step("navigate", goal=goal), actions, view=view.position))

    @staticmethod
    def _choose(grid: Grid, seen: SeenMap, pose: tuple, blocked: Optional[np.ndarray], explorer: Explorer,
                planner: Planner) -> tuple:
        """(outcome, view): "unplaced" (the robot is not on the map's free space), "covered" (seen ``COVERED`` of
        the place and no frontier left: no view), or "view" with the best view (None: none worth it)."""
        reach = explorer.reach(grid, pose[:2], blocked)
        if reach is None:
            return "unplaced", None
        frontiers = explorer.frontiers(grid, pose[:2], reach)
        if seen.coverage(grid) >= COVERED and not frontiers:
            return "covered", None
        return "view", planner.best(grid, seen, pose, reach, frontiers)

    def _finish_exploring(self, pose: tuple) -> None:
        """Done: back to where the map began, then the place is reported explored."""
        if math.dist(pose[:2], (0.0, 0.0)) > 0.3:
            self._start(Run("explore", Step("go_home"), [Action("navigate", pose=(0.0, 0.0, 0.0))], finishing=True))
        else:
            self._explored()

    def _next(self, index: int) -> None:
        run = self.run
        if index >= len(run.actions):
            self._finish(run, None)
            return
        run.index = index
        action = run.actions[index]
        if action.kind in ("crawl", "rotate"):                  # its requests wait for Nav2 to be quiet (_quiet)
            run.move_from, run.moving = self.now(), False
        if action.kind == "crawl":
            run.crawl_from, run.crawl_best = None, 0.0
            return
        if action.kind == "rotate":
            refused = self._turn_refused()
            if refused:
                self._finish(run, refused)
                return
            if run.what == "explore":
                self._count_motion(self.pose() or self._last_pose)   # the drive here, before the turn is counted
            run.rotate_last, run.rotate_turned, run.rotate_best = None, 0.0, 0.0
            return
        if action.kind == "look":
            run.look_from = self.now() + self._drive().reaction_s       # the base stands still by then
            return
        client = self.nav_actions[action.kind]
        if not client.server_is_ready():
            self._finish(run, "My navigation isn't running.")
            return
        goal = self._goal(action)
        generation = run.generation
        self._nav_pending += 1
        client.send_goal_async(goal).add_done_callback(lambda f: self._accepted(f, generation))

    def _reverse_speed(self) -> float:
        """The reverse speed (m/s) Nav2's behaviours drive at in this run."""
        return max(1e-3, self._drive().max_reverse * NAV_SHARE * self.speed_scale)

    def _goal(self, action: Action):
        from builtin_interfaces.msg import Duration
        from nav2_msgs.action import BackUp, NavigateToPose
        if action.kind == "navigate":
            goal = NavigateToPose.Goal()
            goal.pose.header.frame_id = "map"
            goal.pose.header.stamp = self.get_clock().now().to_msg()
            x, y, yaw = action.pose
            goal.pose.pose.position.x, goal.pose.pose.position.y = float(x), float(y)
            goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            return goal
        goal = BackUp.Goal()
        goal.target.x = float(action.value)
        goal.speed = min(0.05, self._reverse_speed())
        goal.time_allowance = Duration(sec=int(1.5 * abs(action.value) / goal.speed) + 10)
        return goal

    def _accepted(self, future, generation: int) -> None:
        handle = future.result()
        if not handle.accepted:
            self._nav_done()
        if self.run is None or generation != self.run.generation:
            if handle.accepted:                                  # cancelled or replaced while it was accepted: it
                handle.cancel_goal_async()                       # runs until Nav2 has handled the cancel
                handle.get_result_async().add_done_callback(lambda f: self._nav_done())
            return
        if not handle.accepted:
            self._finish(self.run, "My navigation refused that goal.")
            return
        self.run.handle = handle
        handle.get_result_async().add_done_callback(lambda f: self._result(f, generation))

    def _nav_done(self) -> None:
        """A Nav2 goal has ended (its velocity smoother sends its zeros from now on)."""
        self._nav_pending = max(0, self._nav_pending - 1)
        self._nav_ended = self.now()

    def _quiet(self, run: Run) -> bool:
        """Whether a crawl or a turn may send its requests: no Nav2 goal still running (a cancelled one runs until
        Nav2 has handled the cancel) and Nav2's velocity smoother done sending its zeros on the topic the requests
        share; a wait longer than ``COMMAND_WAIT_S`` ends the run."""
        now = self.now()
        if self._nav_pending == 0 and now >= self._nav_ended + self._nav()[2]:
            if not run.moving:
                run.moving, run.crawl_since, run.rotate_since = True, now, now
            return True
        if now - run.move_from > COMMAND_WAIT_S:
            self._finish(run, "My navigation didn't let go of the wheels, so I couldn't do that.")
        return False

    def _result(self, future, generation: int) -> None:
        self._nav_done()
        if self.run is None or generation != self.run.generation:
            return
        self.run.handle = None
        action = self.run.actions[self.run.index]
        succeeded = future.result().status == SUCCEEDED
        if succeeded and action.kind == "navigate" and not self._arrived(action.pose):
            self._false_arrivals += 1
            if self._false_arrivals >= 2:                        # a pattern, not one map correction: Nav2 is broken
                self.fault_pub.publish(String(data=json.dumps(
                    {"reason": "goals reported reached twice in a row where the robot is not"})))
            succeeded = False
        elif succeeded and action.kind == "navigate":
            self._false_arrivals = 0
        if succeeded:
            self._next(self.run.index + 1)
        else:
            self._finish(self.run, "I couldn't get there." if self.run.actions[self.run.index].kind == "navigate"
                         else "Something was in my way.")

    def _arrived(self, goal: tuple) -> bool:
        """Whether the robot is where Nav2 reported it arrived (its own pose in the map, within Nav2's tolerances)."""
        xy, yaw = self._nav()[1]
        pose = self.pose()
        if pose is not None and math.dist(pose[:2], goal[:2]) <= xy + ARRIVAL_SLACK[0] and \
                abs(math.remainder(pose[2] - goal[2], math.tau)) <= yaw + ARRIVAL_SLACK[1]:
            return True
        where = "nowhere in the map" if pose is None else \
            f"at ({pose[0]:.2f}, {pose[1]:.2f}, {math.degrees(pose[2]):.0f} deg)"
        self.get_logger().error(f"navigation reported reaching ({goal[0]:.2f}, {goal[1]:.2f}, "
                                f"{math.degrees(goal[2]):.0f} deg) but the robot is {where}")
        return False

    def _look(self) -> None:
        """Standing still until perception has measured a frame taken there (at most ``LOOK_WAIT_S``)."""
        run = self.run
        if self.seen_at >= run.look_from or self.now() - run.look_from > LOOK_WAIT_S:
            self._next(run.index + 1)

    def _crawl(self) -> None:
        """Straight ahead slowly for the distance measured, or until the collision monitor has stopped the robot.  An
        approach's crawl starts from where navigation stopped (within its tolerance of the goal): its length takes in
        how far short of the goal or beyond it the robot stands, and a base that turns in place first turns to face
        the object when navigation left it off the line."""
        run = self.run
        action = run.actions[run.index]
        if not self._quiet(run):
            return
        here = self.odom_position()
        if here is None or run.crawl_from is None:
            if here is not None and not self._crawl_planned(run, action):
                return                                   # a turn to face the object goes first
            run.crawl_from = here
            return
        moved = math.dist(here, run.crawl_from)
        if moved > run.crawl_best + 0.005:
            run.crawl_best, run.crawl_since = moved, self.now()
        if moved >= run.crawl_length or self.now() - run.crawl_since > CRAWL_STILL_S:
            self.cmd_pub.publish(Twist())
            self._next(run.index + 1)
            return
        t = Twist()
        t.linear.x = CRAWL_SPEED
        self.cmd_pub.publish(t)

    def _crawl_planned(self, run: Run, action: Action) -> bool:
        """The crawl's length from the pose reached; False when a turn to face the object was put before it."""
        run.crawl_length = action.value
        pose = self.pose()
        if run.step.kind != "approach" or pose is None or run.step.goal is None or run.step.aim is None:
            return True
        length, facing = crawl_from_here(run.step, pose, self._nav()[1][0] + ARRIVAL_SLACK[0])
        turn = Action("rotate", facing)
        if self.turns_in_place and not run.crawl_faced and abs(facing) >= self._rotate_tolerance(turn) \
                and self._turn_refused() is None:      # too close to something to turn: it crawls as it stands
            run.crawl_faced = True
            run.actions.insert(run.index, turn)
            self._next(run.index)
            return False
        run.crawl_length = length
        return True

    def _rotate_rates(self, action: Action) -> tuple:
        """A turn's rate (its own, a look's, no faster than the drive's turn rate at the run's share) and the rate it
        ends at (a look's, slow enough to stop where it should: the base turns on for its reaction time after a
        stop)."""
        cruise = self._drive().max_turn * NAV_SHARE * self.speed_scale
        rate = min(action.rate or cruise, cruise)
        return rate, (min(rate, self.look_rate) if self.look_rate > 0.0 else rate)

    def _rotate_tolerance(self, action: Action) -> float:
        """How short of its angle a turn stops asking (rad): what the base turns on by at the end rate after a stop."""
        return self._rotate_rates(action)[1] * self._drive().reaction_s

    def _held_s(self, end_rate: float) -> float:
        """How long a turn may show no progress of half its tolerance before it counts as held: its start (a tick,
        the base's reaction, the governor's ramp up to the slowest rate it may legitimately turn at) and twice the
        time half the tolerance takes at that rate: the end rate slowed by the collision monitor's slowdown zone and
        followed by the base at the least share measured (``turn_follow``)."""
        drive = self._drive()
        slowest = end_rate * self._slowdown * drive.turn_follow
        return TICK_S + drive.reaction_s + slowest / TURN_ACCEL + 2.0 * (end_rate * drive.reaction_s / 2) / slowest

    def _rotate(self) -> None:
        """On the spot by the action's angle, closed on the odometry's heading, at its rate, slowing to its end rate
        for the last of it.  It ends when the angle is turned less what the base turns on by after the stop; it fails
        when the robot does not turn on (no progress of half that for :meth:`_held_s`: the collision monitor holds
        it) or the odometry's heading is lost or jumps (faster than the base can turn between two of its stamps: an
        odometry reset)."""
        run = self.run
        action = run.actions[run.index]
        if not self._quiet(run):
            return
        now, drive = self.now(), self._drive()
        rate, end_rate = self._rotate_rates(action)
        tolerance = end_rate * drive.reaction_s
        held_s = self._held_s(end_rate)
        odom = self._odom_pose()
        if odom is None:                                         # no heading: ask for nothing, and fail in time
            self.cmd_pub.publish(Twist())
            if now - run.rotate_since > held_s:
                self._rotated(run)
                self._finish(run, "I lost track of which way I'm facing.")
            return
        heading, stamp = odom[2], odom[3]
        if run.rotate_last is not None and stamp > run.rotate_at:
            step = wrap(heading - run.rotate_last)
            if abs(step) > drive.max_turn * (stamp - run.rotate_at) + tolerance:
                self.cmd_pub.publish(Twist())
                self._rotated(run)
                self._finish(run, "I lost track of which way I'm facing.")
                return
            run.rotate_turned += math.copysign(1.0, action.value) * step
        if run.rotate_last is None or stamp > run.rotate_at:
            run.rotate_last, run.rotate_at = heading, stamp
        if run.rotate_turned > run.rotate_best + tolerance / 2:
            run.rotate_best, run.rotate_since = run.rotate_turned, now
        left = abs(action.value) - run.rotate_turned
        if left <= tolerance:
            self.cmd_pub.publish(Twist())
            self._rotated(run)
            self._next(run.index + 1)
            return
        if now - run.rotate_since > held_s:
            self.cmd_pub.publish(Twist())
            self._rotated(run)
            self._finish(run, "Something was in my way.")
            return
        t = Twist()
        t.angular.z = math.copysign(min(rate, max(end_rate, left / max(drive.reaction_s, 1e-3))), action.value)
        self.cmd_pub.publish(t)

    def _rotated(self, run: Run) -> None:
        """A turn of exploring's is counted as turned (its heading's change between runs would miss whole turns)."""
        if run.what == "explore":
            self._turned += abs(run.rotate_turned)
            self._last_pose = self.pose() or self._last_pose

    def _turn_refused(self) -> Optional[str]:
        """Why no turn on the spot starts here, or None: the circle the outline sweeps turning holds something the
        map, or Nav2's costmap, has as an obstacle (cells it does not know count as free: behind the body the lidar
        never saw), or the robot's place in the map is not known to check it."""
        pose, grid = self.pose(), self.grid
        if pose is None or grid is None:
            return "I don't know where I am right now, so I won't turn."
        obstacle = grid.data > FREE_MAX
        blocked = self._blocked()
        if blocked is not None:
            obstacle = obstacle | blocked
        rows, cols = obstacle.shape
        res, radius = grid.resolution, self.robot.footprint.radius
        c = int(math.floor((pose[0] - grid.origin[0]) / res))
        r = int(math.floor((pose[1] - grid.origin[1]) / res))
        k = int(math.ceil(radius / res)) + 1
        r0, r1, c0, c1 = max(0, r - k), min(rows, r + k + 1), max(0, c - k), min(cols, c + k + 1)
        if r0 >= r1 or c0 >= c1:
            return None
        # each cell's nearest point to the robot's centre
        dy = np.maximum(np.abs(grid.origin[1] + (np.arange(r0, r1) + 0.5) * res - pose[1]) - 0.5 * res, 0.0)
        dx = np.maximum(np.abs(grid.origin[0] + (np.arange(c0, c1) + 0.5) * res - pose[0]) - 0.5 * res, 0.0)
        inside = np.hypot(dy[:, None], dx[None, :]) < radius
        if (obstacle[r0:r1, c0:c1] & inside).any():
            return "There's something too close to me to turn here."
        return None

    def _finish(self, run: Run, why: Optional[str]) -> None:
        self.run = None
        if run.what == "command":
            if why:
                self.arbiter.abandon()                           # a step failed: the request's others are void
            else:
                self.arbiter.finished("command")                 # its next step, if any, runs next
            state = {"state": "failed", "reason": why} if why else {"state": "done"}
            self._publish(dict(state, command=run.step.kind, target=run.step.target))
            return
        if run.finishing:
            self._explored()
            return
        if run.frontier is not None:                             # reached and looked from, or not reached: the
            self.explorer.set_aside(run.frontier)                # next tick picks another
        if run.view is not None and self.planner is not None:
            self.planner.set_aside(run.view)
        if why and run.actions[run.index].kind == "navigate":
            self.failures += 1
        elif not why:
            self.failures = 0

    def _end_exploring(self, said: str) -> None:
        self.arbiter.finished("explore")
        self._publish({"state": "failed", "command": "explore", "reason": said})

    def _explored(self) -> None:
        covered = self.camera is not None and self.grid is not None and self.seen.coverage(self.grid) >= COVERED
        if not covered and self._driven < LOOKED_M and self._turned < LOOKED_RAD:   # never moved: nothing looked at
            self._end_exploring("I couldn't move from here, so I haven't looked around this place yet.")
            return
        self.arbiter.finished("explore")
        # explored to its end only by its own decision (seen enough, or no view worth it); a run its time bound or
        # unreachable views ended leaves the place to be explored again after the next Activate
        complete = self._explore_end != "time" and self.failures < MAX_FAILURES
        if self._explore_end == "time":
            said = "I've looked around for as long as I give a place, so a few corners I haven't seen yet."
        elif self.failures >= MAX_FAILURES:
            said = "I've looked around everywhere I could reach."
        else:
            said = "I've had a good look around this place."
        self._publish({"state": "explored", "command": "explore", "said": said, "complete": complete})

    def _cancel(self, why: Optional[str]) -> None:
        """End what runs: its Nav2 goal cancelled, a crawl stopped; a command ended by a stop reports it."""
        run, self.run = self.run, None
        self.generation += 1
        if run is None:
            return
        if run.handle is not None:
            run.handle.cancel_goal_async()
        self.cmd_pub.publish(Twist())
        if run.what == "command" and why:
            self._publish({"state": "failed", "reason": why, "command": run.step.kind, "target": run.step.target})

    def close(self) -> None:
        """The process ends: no request left behind, no view being chosen, nothing said to be under way."""
        self.cmd_pub.publish(Twist())
        self._publish({"state": "idle"})
        self._planning.shutdown(wait=False, cancel_futures=True)

    def _publish(self, state: dict) -> None:
        """A state (running, exploring, idle) or an outcome (done, failed, explored, with what is said), stamped
        with the wall clock: a reader that starts later takes the latched state, not its old sentence."""
        self._shown = state["state"]
        self.state_pub.publish(String(data=json.dumps(dict(state, t=round(time.time(), 3)))))
