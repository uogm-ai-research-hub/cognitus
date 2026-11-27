"""The motion governor: the last gate before the wheels.

Every velocity on its way to the base (Nav2's controller, its behaviours, a mission's own request) has passed the
collision monitor, which slows or stops it for obstacles on the live sensors, before it reaches the governor as a
*request*.  The governor turns the newest request into the velocity sent to the base, at a fixed rate, and sends
zero whenever anything is in doubt:

* the master switch (``enabled``) is off, or the robot has not been activated (``active``: a person pressed
  Activate on the robot's screen; Sleep ends it);
* the stop latch is set ("Kogi, stop", the Console's STOP button, a fault): it holds until :meth:`resume` (a new
  command, or the next Activate: an activation starts afresh);
* the request, the base state, the odometry (the wheels' and the fused one every controller steers by) or the
  obstacle sensors are older than their timeouts, the sensors judged by the stamps of their data, not by when it
  came (data that arrives late is as good as none: the collision monitor of Nav2 Humble skips a source older than
  its ``source_timeout`` and lets the request through, so the watch on them is here, with shorter timeouts): an old
  lidar scan (the filtered one) stops every motion; forward motion also needs the depth cloud and the drop check,
  which the drop detector publishes, stamped with its depth image, once it knows where the floor is;
* the base reports a fault, does not take commands, or is in a drive the robot's profile does not drive in;
* the request does not suit the drive the base is in (:mod:`cognitus_motion.kinematics` shapes it: a base steered
  like a car cannot turn in place, and its turn rate is capped to its minimum turning radius at the speed driven).

Speeds are capped to the drive's limits times ``speed_scale`` (slow runs), and a speed may grow by at most the
acceleration limits per step (it may always fall at once); the drive's shape is applied again after that, so a car-like
base never turns tighter than its radius while its speed is still rising.  The governor holds no ROS objects:
``governor_node.py`` feeds it and publishes what it returns.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

from .kinematics import Kinematics, kinematics
from .robot import BaseState, Drive, RobotProfile


@dataclass(frozen=True)
class GovernorConfig:
    robot: RobotProfile
    speed_scale: float = 1.0           # share of the drive's speed limits allowed (a slow run: less than 1)
    max_accel: float = 0.5             # m/s^2, speeding up
    max_turn_accel: float = 1.5        # rad/s^2, speeding up
    request_timeout: float = 0.4       # s
    scan_timeout: float = 0.35         # s: the filtered lidar scan
    depth_timeout: float = 0.6         # s: the depth cloud and the drop check (forward motion only)
    odom_timeout: float = 0.3          # s: the wheel odometry
    fused_timeout: float = 0.2         # s: the fused odometry (the governor node sets the collision monitor's own)
    status_timeout: float = 1.5        # s: the base state (three periods of the base's status message)

    def limits(self, drive: Drive) -> Tuple[float, float, float]:
        """Forward, reverse (m/s) and turn (rad/s) limits in ``drive``, scaled for the run."""
        k = max(0.0, min(1.0, self.speed_scale))
        return drive.max_forward * k, drive.max_reverse * k, drive.max_turn * k


@dataclass
class Stamped:
    value: object
    stamp: float


class Governor:
    def __init__(self, config: GovernorConfig):
        self.config = config
        self.enabled = False
        self.active = False                         # activated by a person (Activate .. Sleep)
        self.latched: Optional[str] = None          # why the robot was stopped (None: not latched)
        self.request: Optional[Stamped] = None      # (linear, angular)
        self.base: Optional[Stamped] = None         # BaseState
        self.seen = {"odometry": -math.inf, "fused": -math.inf, "lidar": -math.inf, "depth": -math.inf,
                     "drops": -math.inf}
        self._motion: Optional[Kinematics] = None   # the motion model of the base's drive
        self.out: Tuple[float, float] = (0.0, 0.0)
        self.reason = "disabled"

    # ------------------------------------------------------------ inputs
    def stop(self, why: str) -> None:
        """Latch a stop (it holds until :meth:`resume`)."""
        self.latched = why
        self.out = (0.0, 0.0)

    def resume(self) -> None:
        self.latched = None

    def set_request(self, linear: float, angular: float, stamp: float) -> None:
        if not (math.isfinite(linear) and math.isfinite(angular)):
            self.stop("a request that is not a number")
            return
        self.request = Stamped((float(linear), float(angular)), stamp)

    def heard(self, source: str, stamp: float) -> None:
        """A message of a watched source (``odometry``, ``fused``, ``lidar``, ``depth``, ``drops``) with data of
        ``stamp`` (its header's); a later stamp never goes back to an earlier one."""
        self.seen[source] = max(self.seen[source], stamp)

    def set_base(self, state: BaseState, stamp: float) -> None:
        self.base = Stamped(state, stamp)

    @property
    def drive(self) -> Optional[Drive]:
        """The drive the base is in, when the profile drives in it."""
        return self.config.robot.drive(self.base.value.drive) if self.base is not None else None

    @property
    def motion(self) -> Optional[Kinematics]:
        """The motion model of the drive the base is in."""
        drive = self.drive
        if drive is None:
            return None
        if self._motion is None or self._motion.drive != drive:
            self._motion = kinematics(drive)
        return self._motion

    # ------------------------------------------------------------ decision
    def step(self, now: float, dt: float) -> Tuple[float, float]:
        """The velocity to send now (``dt``: seconds since the previous step); :attr:`reason` says why."""
        linear, angular, self.reason = self._decide(now)
        linear, angular = self._accelerate(linear, angular, dt)
        if self.motion is not None:                     # a speed still rising keeps the drive's shape
            linear, angular, _ = self.motion.shape(linear, angular)
        self.out = (linear, angular)
        return self.out

    def _decide(self, now: float) -> Tuple[float, float, str]:
        cfg = self.config
        if not self.enabled:
            return 0.0, 0.0, "disabled"
        if not self.active:
            return 0.0, 0.0, "not activated"
        if self.latched is not None:
            return 0.0, 0.0, f"stopped: {self.latched}"
        if self.base is None or now - self.base.stamp > cfg.status_timeout:
            return 0.0, 0.0, "no base status"
        base, drive = self.base.value, self.drive
        if base.fault:
            return 0.0, 0.0, base.fault
        if not base.commanded:
            return 0.0, 0.0, "base not in commanded mode"
        if drive is None:
            return 0.0, 0.0, f"base in a drive I can't use ({base.drive})"
        if now - self.seen["odometry"] > cfg.odom_timeout:
            return 0.0, 0.0, "no odometry"
        if now - self.seen["fused"] > cfg.fused_timeout:
            return 0.0, 0.0, "no fused odometry"
        if now - self.seen["lidar"] > cfg.scan_timeout:
            return 0.0, 0.0, "no lidar scan"
        if self.request is None or now - self.request.stamp > cfg.request_timeout:
            return 0.0, 0.0, "idle"
        linear, angular = self.request.value
        max_forward, max_reverse, max_turn = cfg.limits(drive)
        linear = min(max_forward, max(-max_reverse, linear))
        angular = min(max_turn, max(-max_turn, angular))
        linear, angular, why_not = self.motion.shape(linear, angular)
        if why_not:
            return 0.0, 0.0, why_not
        if linear > 1e-3 and now - self.seen["depth"] > cfg.depth_timeout:
            return 0.0, 0.0, "no depth camera"
        if linear > 1e-3 and now - self.seen["drops"] > cfg.depth_timeout:
            return 0.0, 0.0, "no drop check"
        return linear, angular, "moving" if abs(linear) > 1e-3 or abs(angular) > 1e-3 else "idle"

    def _accelerate(self, linear: float, angular: float, dt: float) -> Tuple[float, float]:
        """Speeds may grow by the acceleration limits per step and fall at once (a stop is never delayed)."""
        cfg = self.config
        last_v, last_w = self.out

        def ramp(target: float, last: float, limit: float) -> float:
            if abs(target) <= abs(last) and target * last >= 0:
                return target                                  # slowing down (or stopped): at once
            start = last if target * last > 0 else 0.0         # a change of direction passes through zero
            step = limit * max(0.0, dt)
            return start + max(-step, min(step, target - start))

        return ramp(linear, last_v, cfg.max_accel), ramp(angular, last_w, cfg.max_turn_accel)
