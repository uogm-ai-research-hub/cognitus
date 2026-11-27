"""What the robot does, and why: missions turned into navigation actions, and who goes first.

A mission (a :class:`~cognitus_motion.commands.Step`: a person's command, or a view exploring chose) becomes a short
list of :class:`Action` (:func:`actions_for`), shaped by the drive the base is in.  A base that turns in place turns
on the spot (``rotate``: by an angle, closed on the odometry's heading, through the collision monitor, the way it was
asked): a turn was once a Nav2 goal at the same place with the new heading, and its controller also corrected the
place by a few centimetres at every heading, driving the robot back and forth on the spot (live trial, 2026-10-09).
One steered like a car is given the manoeuvre Hybrid-A* plans.  A look around is one full turn on the spot, slow
enough that perception measures the frames taken while it turns (its ``max_turn_rate``: colour and depth then still
show one moment), between a look where it stands and a look at its end (the last frames of the turn measured).  Nav2's
Spin is not used: it counts every cell no sensor has seen as an obstacle, and the robot's own body hides the space
just behind it from the lidar, so in a new place it would refuse the first turn.  Backing up stays Nav2's BackUp,
which refuses space no sensor has seen.  An approach is a planned path to where the camera still guides, then a crawl
of the distance measured, which the collision monitor ends sooner when it sees the object closer.

:class:`Arbiter` decides what runs: nothing while the robot is not activated, navigation is not up, the live camera
is not perception's input (a robot that moves looks where it goes), the robot does not know which place it is in, or
a stop is latched; otherwise a person's
command, then exploring.  A command preempts exploring, which goes on when the command ends; "stop" (and Sleep)
cancel everything and leave exploring paused until a person asks again; an Activate starts afresh.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple, Union

from .commands import Pose, Step


def wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


@dataclass(frozen=True)
class Action:
    """One navigation action: ``navigate`` (pose in the map: a place, or, steered like a car, the same place with a
    new heading), ``rotate`` (value: radians on the spot, left positive; ``rate``: rad/s, 0 for the drive's turn
    rate), ``backup`` (value: metres), ``crawl`` (value: metres at most, straight ahead until the collision monitor
    stops it), ``look`` (stand still until perception has measured a frame taken there)."""

    kind: str
    value: float = 0.0
    pose: Optional[Pose] = None
    rate: float = 0.0


def actions_for(step: Step, pose: Pose, turns_in_place: bool, home: Pose = (0.0, 0.0, 0.0), switch_help: str = "",
                look_rate: float = 0.0, min_turn: float = 0.0) -> Union[List[Action], str]:
    """The actions of ``step`` from ``pose`` (the robot in the map), or why it cannot be done here, as the robot
    says it (``switch_help``: how a person puts the base into a drive that turns in place, when it can be;
    ``look_rate``: rad/s a look around turns at, slow enough for perception to measure what it sees meanwhile, 0
    while perception has not said how fast that is; ``min_turn``: rad, a turn smaller than this is not made, the base
    turning on by about that much after a stop)."""
    on_the_spot = "I can't turn all the way round on the spot while I'm steered like a car." + \
        (f" {switch_help}" if switch_help else "")

    def heading(angle: float) -> Action:
        return Action("navigate", pose=(pose[0], pose[1], wrap(pose[2] + angle)))

    def turn(angle: float) -> Union[List[Action], str]:
        if abs(angle) < min_turn:
            return []
        if not turns_in_place:                               # the planner finds the manoeuvre, whichever way round
            return on_the_spot if abs(wrap(angle)) < min_turn else [heading(angle)]
        return [Action("rotate", angle)]

    if step.kind == "turn":
        return turn(math.radians(step.value))
    if step.kind == "face":
        return turn(wrap(math.atan2(step.aim[1] - pose[1], step.aim[0] - pose[0]) - pose[2]))
    if step.kind == "look_around":
        if not turns_in_place:
            return on_the_spot
        if look_rate <= 0.0:
            return "I can't look around right now: my camera hasn't said how fast it can look while I turn."
        return [Action("look"), Action("rotate", 2 * math.pi, rate=look_rate), Action("look")]  # here, all round
    if step.kind == "back_up":
        return [Action("backup", step.value)]
    if step.kind in ("navigate", "go_home"):
        return [Action("navigate", pose=step.goal if step.kind == "navigate" else home)]
    if step.kind == "approach":
        out = []
        if math.dist(step.goal[:2], pose[:2]) > 0.05:
            out.append(Action("navigate", pose=step.goal))
        else:
            facing = turn(wrap(math.atan2(step.aim[1] - pose[1], step.aim[0] - pose[0]) - pose[2]))
            if isinstance(facing, str):
                return facing
            out += facing
        if step.limit > 0.0:
            out.append(Action("crawl", step.limit))
        return out
    return f"I can't run a {step.kind} mission myself"


def crawl_from_here(step: Step, pose: Pose, bound: float) -> Tuple[float, float]:
    """The crawl that ends an approach, from where navigation stopped (``pose``, within its tolerance of the goal):
    ``(the length to drive, the turn that faces the object first, rad)``.  The planned crawl (``step.limit``) is
    measured from the goal; where the robot stopped short of the goal or beyond it along the line to the object, at
    most ``bound`` (navigation's tolerance), is added or taken off."""
    gx, gy, _ = step.goal
    ux, uy = step.aim[0] - gx, step.aim[1] - gy
    along = math.hypot(ux, uy) or 1.0
    short = ((gx - pose[0]) * ux + (gy - pose[1]) * uy) / along
    length = max(0.0, step.limit + max(-bound, min(bound, short)))
    return length, wrap(math.atan2(step.aim[1] - pose[1], step.aim[0] - pose[0]) - pose[2])


@dataclass
class Arbiter:
    """Who goes first.  Inputs are the robot's state; :meth:`wanted` names what should run now."""

    active: bool = False                 # a person activated the robot
    ready: bool = False                  # navigation is up for the base's drive
    seeing: bool = False                 # the live camera is perception's input
    located: bool = False                # the robot knows which place it is in (its map's frame holds)
    wheels: bool = False                 # the governor runs enabled: the wheels can turn
    latched: bool = False                # a stop holds ...
    latched_at: float = 0.0              # ... since then (s): only a request asked after it lifts it
    exploring: bool = False              # exploring is wanted (paused by a stop, Sleep, or a person)
    commands: Deque[Step] = field(default_factory=deque)   # a person's request: its steps waiting or running ...
    asked_at: float = 0.0                # ... and when it was asked

    @property
    def command(self) -> Optional[Step]:
        """A person's step to run now (the first of the request's), or None."""
        return self.commands[0] if self.commands else None

    def wanted(self) -> Optional[str]:
        """``command``, ``explore`` or None."""
        if not (self.active and self.ready and self.seeing and self.located and self.wheels) or self.latched:
            return None
        if self.command is not None:
            return "command"
        return "explore" if self.exploring else None

    def give(self, step: Step, asked_at: float) -> bool:
        """A person's step, of the request asked at ``asked_at``: ``explore`` turns exploring on, ``stop`` stops;
        a step of the request being carried out goes after its steps (one request: "turn round and come to the
        chair"), one of a newer request replaces it (the person changed their mind).  True when the step replaced a
        request (the step running is to be cut short)."""
        if step.kind == "explore":
            self.exploring = True
            self.commands.clear()
            return False
        if step.kind == "stop":
            self.stop(asked_at)
            return False
        if self.commands and asked_at == self.asked_at:
            self.commands.append(step)
            return False
        replaced = bool(self.commands)
        self.commands, self.asked_at = deque([step]), asked_at
        return replaced

    def stop(self, at: float) -> None:
        """A stop at ``at`` (s): nothing runs, and it holds over every request asked before it."""
        self.latched, self.exploring = True, False
        self.latched_at = max(self.latched_at, at)
        self.commands.clear()

    def resume(self, asked_at: float) -> bool:
        """A person asked for motion at ``asked_at``: the stop latch is lifted when that was after the stop (a
        request decided before it never lifts it, wherever the stop came from).  Whether it is lifted now."""
        if self.latched and asked_at <= self.latched_at:
            return False
        self.latched = False
        return True

    def activate(self) -> None:
        """A person pressed Activate: a fresh start (a stop latched before it is lifted)."""
        self.active, self.latched = True, False

    def sleep(self) -> None:
        self.active, self.exploring = False, False
        self.commands.clear()

    def finished(self, what: str) -> None:
        """The command step or the exploring that ran has ended (the request's next step, if any, runs next); a
        command that failed ends its request (``abandon``)."""
        if what == "command" and self.commands:
            self.commands.popleft()
        elif what == "explore":
            self.exploring = False

    def abandon(self) -> None:
        """The request's steps are given up (one failed, or its frame is gone)."""
        self.commands.clear()
