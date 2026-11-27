"""The fixed set of motion commands, and their validation in code before anything moves.

A spoken request becomes one :class:`Command` (the language model fills :data:`SCHEMA`; "stop" never waits for it).
:func:`validate` checks it against what the robot has measured and where it is, and returns either a :class:`Plan`
(the missions the mission manager runs, :mod:`cognitus_motion.missions`) or a refusal the robot can say:

* ``stop``: always accepted;
* ``turn``: by an angle, 15-360 degrees, left (+) or right (-); "turn around" is 180;
* ``turn_toward`` X: X must have a place in the map; the robot turns until it faces X;
* ``approach`` X: X must be in view or seen moments ago with a measured range; the robot goes until its front is
  ``standoff`` from X (or the distance asked, down to ``min_gap``; never nearer than ``standoff`` to a person or an
  animal, by the object vocabulary's categories), at most ``max_drive`` away (farther: "go to"); nearer than the
  camera measures (``camera_gap``) the rest is a crawl of the distance measured, which the collision monitor ends
  sooner when the lidar sees X closer (a low X under the lidar's plane ends it by the distance only);
* ``go_to`` X: X must have a place in the map; navigation takes the robot to where its front is ``standoff`` from
  X's place (the robot's outline gives the front: :meth:`MotionLimits.for_robot`), so a person or an animal is never
  come nearer to than an approach would;
* ``back_off``: straight back, 0.1-0.5 m (0.3 m when no distance is said), never into space no sensor has seen;
* ``look_around``: a full turn on the spot (a base that cannot turn in place says so);
* ``explore``: explore the place on its own (a person's commands still come first);
* ``return_home``: back to where the robot was activated (the mission manager keeps it through a recognised
  place's change of the map's frame, and loses it when the robot is carried), at most ``max_go`` away.

The language model never chooses speeds or paths, and nothing it writes reaches the wheels without passing here,
navigation, the collision monitor and the governor.  A distance it writes counts only when the person's words name
one (:func:`names_a_distance`): "go back" was once given a metre the person never said, and refused.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple, Union

KINDS = ("stop", "turn", "turn_toward", "approach", "go_to", "back_off", "look_around", "explore", "return_home")
STEP_KINDS = ("stop", "turn", "face", "approach", "navigate", "back_up", "look_around", "explore", "go_home")

# The reply form the language model fills for a motion request (enforced by the server while it generates).
SCHEMA = {"type": "object",
          "properties": {"command": {"type": "string", "enum": list(KINDS)},
                         "target": {"type": "string"},
                         "angle_deg": {"type": "number"},
                         "distance_m": {"type": "number"}},
          "required": ["command"]}

Pose = Tuple[float, float, float]           # x, y, yaw in the map


@dataclass(frozen=True)
class MotionLimits:
    standoff: float = 0.5            # m between the robot's front and the object it approaches, unless asked
    min_gap: float = 0.02            # m: the closest it is asked to come ...
    max_gap: float = 1.0             # m: ... and the farthest it is asked to stay (twice the standoff: "go to" beyond)
    camera_gap: float = 0.45         # m: nearer than this the camera cannot guide; the rest is a crawl
    keep_away: Tuple[str, ...] = ("person.n.01", "animal.n.01")   # categories never come nearer to than ``standoff``
    max_drive: float = 2.0           # m an "approach" may drive; farther needs "go to"
    max_go: float = 8.0              # m a "go to" may plan for
    back_min: float = 0.1
    back_max: float = 0.5
    back_default: float = 0.3
    turn_min_deg: float = 15.0
    turn_max_deg: float = 360.0
    recent_s: float = 5.0            # an object seen this recently still counts as in view for "approach"
    front: float = 0.0               # m from the robot's centre to its front (its outline; 0 for no known robot)
    camera_lead: float = 0.0         # m the front is ahead of the camera, whose range an approach plans with

    @classmethod
    def for_robot(cls, robot) -> "MotionLimits":
        """The limits for ``robot`` (a :class:`cognitus_motion.robot.RobotProfile`): its outline's front, and how far
        that is ahead of its camera."""
        camera = robot.camera
        return cls(front=robot.footprint.front, camera_lead=robot.footprint.front - camera.x if camera else 0.0)


@dataclass(frozen=True)
class Command:
    kind: str
    target: str = ""
    angle_deg: Optional[float] = None
    distance_m: Optional[float] = None


@dataclass(frozen=True)
class Target:
    """What the scene memory knows of an object, at the time of the request."""

    name: str                        # the memory's name ("table#3")
    called: str                      # what to call it in speech ("table")
    visible: bool
    seen_s_ago: float
    range_m: float                   # horizontal range from the robot when last measured (NaN: not measured)
    bearing_deg: float               # + right of straight ahead, when last measured (NaN: not measured)
    world: Optional[Tuple[float, float]] = None   # x, y in the map, when the robot knows where it is
    kinds: Tuple[str, ...] = ()      # the object's categories (WordNet senses, cognitus_spatial.vocabulary)
    measured_from: Optional[Pose] = None   # the robot's pose when range and bearing were measured (None: as now)


@dataclass(frozen=True)
class Step:
    """One mission: ``turn`` (value: degrees, + left), ``face`` (aim: the point to face), ``approach`` (value: the
    gap to keep, goal: the pose the camera still guides to, aim: the object, limit: the crawl after it),
    ``navigate`` (goal), ``back_up`` (value: metres), ``look_around``, ``explore``, ``go_home``, ``stop``."""

    kind: str
    value: float = 0.0
    goal: Optional[Pose] = None
    aim: Optional[Tuple[float, float]] = None
    target: str = ""
    limit: float = 0.0


@dataclass(frozen=True)
class Plan:
    command: Command
    steps: Tuple[Step, ...]
    said: str                        # what the robot says as it starts
    asked_at: float = 0.0            # s (ROS time): when the person asked for it; a stop latched later holds over it,
                                     # and plans asked at one moment are one request, run in their order


@dataclass(frozen=True)
class Refusal:
    command: Command
    said: str                        # why not, as the robot says it


NUMBER_WORDS = frozenset("one two three four five six seven eight nine ten eleven twelve fifteen twenty thirty forty "
                         "fifty sixty seventy eighty ninety hundred half quarter".split())
DISTANCE_UNITS = ("metre", "meter", "centimetre", "centimeter", "cm", "foot", "feet", "inch", "step")


def names_a_distance(said: str) -> bool:
    """Whether a sentence names a distance: a number, in digits or in words, or a unit ("a metre", "a step")."""
    words = re.findall(r"[a-z]+|\d", said.lower())
    return any(w.isdigit() or w in NUMBER_WORDS or w.startswith(DISTANCE_UNITS) for w in words)


def parse(reply: Dict[str, object], said: Optional[str] = None) -> Optional[Command]:
    """The language model's JSON (``SCHEMA``) as a command; None when it is not one of the set.  ``said``: the
    person's words, when known; a distance they do not name is left to the command's own default."""
    kind = str(reply.get("command", "")).strip()
    if kind not in KINDS:
        return None
    number = lambda key: float(reply[key]) if isinstance(reply.get(key), (int, float)) else None   # noqa: E731
    distance = number("distance_m") if said is None or names_a_distance(said) else None
    return Command(kind, str(reply.get("target") or "").strip().lower(), number("angle_deg"), distance)


def validate(command: Command, targets: Sequence[Target], limits: MotionLimits = MotionLimits(),
             pose: Optional[Pose] = None) -> Union[Plan, Refusal]:
    """A plan for ``command`` from what is measured (``targets``: the objects the request may name, best match
    first; ``pose``: the robot's x, y, yaw in the map when known), or the reason it cannot be done."""
    kind = command.kind
    if kind == "stop":
        return Plan(command, (Step("stop"),), "Stopping.")
    if kind == "explore":
        return Plan(command, (Step("explore"),), "I'll have a look around this place.")
    if kind == "look_around":
        return Plan(command, (Step("look_around"),), "Let me look around.")
    if kind == "return_home":
        return Plan(command, (Step("go_home"),), "Going back to where I started.")
    if kind == "back_off":
        d = limits.back_default if command.distance_m is None else command.distance_m
        if not limits.back_min <= d <= limits.back_max:
            return Refusal(command, f"I only back off between {limits.back_min * 100:.0f} and "
                                    f"{limits.back_max * 100:.0f} centimetres at a time.")
        return Plan(command, (Step("back_up", d),), "Backing off.")
    if kind == "turn":
        a = command.angle_deg
        if a is None or not limits.turn_min_deg <= abs(a) <= limits.turn_max_deg:
            return Refusal(command, f"Tell me how far to turn, between {limits.turn_min_deg:.0f} and "
                                    f"{limits.turn_max_deg:.0f} degrees, left or right.")
        return Plan(command, (Step("turn", a),), "Turning around." if abs(a) == 180 else
                    f"Turning {'left' if a > 0 else 'right'}.")
    if not command.target:
        return Refusal(command, "Which object should I move to?")
    if not targets:
        return Refusal(command, f"I haven't seen {_a(command.target)} so far.")
    t = targets[0]
    if pose is None:
        return Refusal(command, "I don't know where I am yet; give me a moment to find my place.")
    if kind == "turn_toward":
        if t.world is None:
            return Refusal(command, f"I don't know where the {t.called} is from here.")
        return Plan(command, (Step("face", aim=t.world, target=t.name),), f"Turning toward the {t.called}.")
    if kind == "approach":
        return _approach(command, t, limits, pose)
    # go_to
    if t.world is None:
        return Refusal(command, f"I don't know where the {t.called} is in this place.")
    dx, dy = t.world[0] - pose[0], t.world[1] - pose[1]
    dist = math.hypot(dx, dy)
    if dist > limits.max_go:
        return Refusal(command, f"The {t.called} is {dist:.1f} metres away; I only go up to "
                                f"{limits.max_go:.0f} metres on my own.")
    reach = limits.standoff + limits.front               # the centre's distance with the front at the standoff
    if dist <= reach + 0.05:
        return Refusal(command, f"I'm already at the {t.called}.")
    yaw = math.atan2(dy, dx)
    gx, gy = t.world[0] - reach * math.cos(yaw), t.world[1] - reach * math.sin(yaw)
    return Plan(command, (Step("navigate", goal=(gx, gy, yaw), aim=t.world, target=t.name),),
                f"Going to the {t.called}.")


def _approach(command: Command, t: Target, limits: MotionLimits, pose: Pose) -> Union[Plan, Refusal]:
    if not (t.visible or t.seen_s_ago <= limits.recent_s) or not math.isfinite(t.range_m) or \
            not math.isfinite(t.bearing_deg):
        return Refusal(command, f"I can't see the {t.called} right now, so I won't drive toward it.")
    gap = limits.standoff if command.distance_m is None else max(limits.min_gap, command.distance_m)
    if gap > limits.max_gap:
        return Refusal(command, f"I come closer and stop at most {limits.max_gap:g} metre away; to stay "
                                f"{gap:.1f} metres from the {t.called}, ask me to go to it.")
    if gap < limits.standoff and any(k in limits.keep_away for k in t.kinds):
        return Refusal(command, f"I keep at least {limits.standoff * 100:.0f} centimetres from people and animals.")
    # range and bearing were measured from where the robot stood then (bearing + to the right): the object's place
    # from that pose, then the line to it from the pose now, so a command given while the robot turns or moves goes
    # where the object is
    then = t.measured_from or pose
    seen = then[2] - math.radians(t.bearing_deg)
    ox, oy = then[0] + t.range_m * math.cos(seen), then[1] + t.range_m * math.sin(seen)
    reach = math.hypot(ox - pose[0], oy - pose[1])         # its range from the pose now (the camera's)
    end = gap + limits.camera_lead                          # the camera's range when the front is ``gap`` away
    if reach - end <= 0.03:
        return Refusal(command, f"I'm already close to the {t.called}.")
    guided = max(end, limits.camera_gap)                  # as far as the camera guides
    drive = max(0.0, reach - guided)
    if drive > limits.max_drive:
        return Refusal(command, f"The {t.called} is {reach:.1f} metres away; that is too far to drive "
                                "straight to. Ask me to go to it instead.")
    heading = math.atan2(oy - pose[1], ox - pose[0])
    goal = (pose[0] + drive * math.cos(heading), pose[1] + drive * math.sin(heading), heading)
    # the object's place in the map (where the camera saw it) when known; else where range and bearing put it
    aim = t.world or (ox, oy)
    crawl = max(0.0, min(reach, limits.camera_gap) - end) if end < limits.camera_gap else 0.0
    return Plan(command, (Step("approach", gap, goal=goal, aim=aim, target=t.name, limit=crawl),),
                f"Coming closer to the {t.called}.")


def _a(noun: str) -> str:
    return ("an " if noun[:1] in "aeiou" else "a ") + noun


def plan_to_json(plan: Plan) -> str:
    """A plan as the brain hands it to the mission manager (``/cognitus/motion/plan``)."""
    c = plan.command
    return json.dumps({"command": {"kind": c.kind, "target": c.target, "angle_deg": c.angle_deg,
                                   "distance_m": c.distance_m},
                       "steps": [{"kind": s.kind, "value": s.value, "goal": list(s.goal) if s.goal else None,
                                  "aim": list(s.aim) if s.aim else None, "target": s.target, "limit": s.limit}
                                 for s in plan.steps],
                       "said": plan.said, "asked_at": plan.asked_at})


def plan_from_json(text: str, limits: MotionLimits = MotionLimits()) -> Plan:
    """The inverse of :func:`plan_to_json`; raises ``ValueError`` for anything else, and for a step outside what
    :func:`validate` could have planned (the mission manager runs only such steps, whoever sent them)."""
    try:
        data = json.loads(text)
        c = data["command"]
        command = Command(str(c["kind"]), str(c.get("target") or ""), c.get("angle_deg"), c.get("distance_m"))
        steps = tuple(Step(str(s["kind"]), float(s.get("value") or 0.0),
                           tuple(float(v) for v in s["goal"]) if s.get("goal") else None,
                           tuple(float(v) for v in s["aim"]) if s.get("aim") else None,
                           str(s.get("target") or ""), float(s.get("limit") or 0.0))
                      for s in data["steps"])
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"not a motion plan: {e}") from e
    if command.kind not in KINDS or not steps or any(s.kind not in STEP_KINDS for s in steps):
        raise ValueError("not a motion plan of the fixed set")
    for s in steps:
        problem = _step_problem(s, limits)
        if problem:
            raise ValueError(f"a {s.kind} step {problem}")
    return Plan(command, steps, str(data.get("said") or ""), float(data.get("asked_at") or 0.0))


def _step_problem(s: Step, limits: MotionLimits) -> Optional[str]:
    """Why ``s`` is not a step :func:`validate` plans, or None."""
    numbers = [s.value, s.limit] + list(s.goal or ()) + list(s.aim or ())
    if not all(math.isfinite(v) for v in numbers):
        return "holds a number that is not finite"
    if s.kind == "turn" and not limits.turn_min_deg <= abs(s.value) <= limits.turn_max_deg:
        return f"turns {s.value:g} degrees"
    if s.kind == "back_up" and not limits.back_min <= s.value <= limits.back_max:
        return f"backs up {s.value:g} m"
    if s.kind in ("face", "approach") and (s.aim is None or not s.target):
        return "has no target"
    if s.kind in ("approach", "navigate") and (s.goal is None or len(s.goal) != 3):
        return "has no goal"
    if s.kind == "approach" and not (limits.min_gap <= s.value <= limits.max_gap
                                     and 0.0 <= s.limit <= limits.camera_gap):
        return f"keeps {s.value:g} m and crawls {s.limit:g} m"
    return None
