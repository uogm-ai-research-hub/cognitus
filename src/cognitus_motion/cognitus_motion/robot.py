"""What the motion layer knows of the robot it drives: a profile file per robot, and the base's state in one form.

The governor, the mission manager and navigation are written for *drives*, not for robot models:

* ``differential``: forward, back and turning in place (a differential or skid-steer base, tracks);
* ``ackermann``: steered like a car: no turning in place, a minimum turning radius;
* ``omni``: like ``differential`` for the motion layer (it never asks a mecanum base to move sideways).

A robot is described by data, ``config/robots/<name>/profile.yaml`` (:func:`load_profile`): its outline, the speed
limits of each drive it can be in, how a person switches it between drives when that is done by hand, the adapter
that reads its base status (:mod:`cognitus_motion.adapters`), the vendor drivers the motion launch starts, and where
its lidar and camera sit.  A :class:`BaseState` is what the adapter makes of the vendor's status message.  A new
robot is a profile folder and, for a new status message, an adapter module; no other code changes.

The motion layer reads the robot's sensors on the usual ROS names: wheel odometry on ``/odom``
(``nav_msgs/Odometry``), the IMU on ``/imu`` (``sensor_msgs/Imu``), the lidar on ``/scan``
(``sensor_msgs/LaserScan``), and the depth image the profile names.  A driver that publishes elsewhere is remapped
in its profile (``remappings``), as its velocity input is (``cmd_vel``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

DRIVES = ("differential", "ackermann", "omni")
ROBOTS = Path(__file__).resolve().parents[1] / "config" / "robots"      # the source tree's profiles


@dataclass(frozen=True)
class Footprint:
    """The robot's outline around ``base_link`` (x forward, y left), metres, with a small allowance."""

    front: float
    rear: float
    half_width: float

    @property
    def radius(self) -> float:
        """The circle the footprint sweeps when it turns in place."""
        return math.hypot(max(self.front, self.rear), self.half_width)


@dataclass(frozen=True)
class Drive:
    """The limits of one drive of a robot (the governor caps every request to them), and how it stops: the time from
    an obstacle entering the lidar's view until the wheels brake (``reaction_s``: the lidar's period, the collision
    monitor's cycle and the base's response to a zero command) and the deceleration it brakes with (``brake_decel``),
    both measured on the robot; the collision monitor's zones are sized from them; ``turn_follow``, the least share
    of a turn command on the spot the base was measured to follow (a turn is judged held against it)."""

    kind: str                          # one of DRIVES
    max_forward: float                 # m/s
    max_reverse: float                 # m/s
    max_turn: float                    # rad/s
    reaction_s: float                  # s
    brake_decel: float                 # m/s^2
    min_turn_radius: float = 0.0       # m (a car-like drive: its tightest turn; cognitus_motion.kinematics)
    turn_follow: float = 1.0           # share

    def stopping(self, speed: float, to: float = 0.0) -> float:
        """The distance (m) driven from ``speed`` down to ``to`` (m/s): on during the reaction, then braking."""
        return speed * self.reaction_s + max(0.0, speed * speed - to * to) / (2.0 * self.brake_decel)


@dataclass(frozen=True)
class Mount:
    """A sensor's frame and place on ``base_link``: x, y, z (m), yaw (rad); a depth camera also names the topics of
    its own depth image and intrinsics (every frame at the camera's rate)."""

    frame: str
    x: float
    y: float
    z: float
    yaw: float = 0.0
    depth_topic: str = ""
    depth_info_topic: str = ""
    min_range: float = 0.0             # m a depth camera measures from (nearer readings are its artefacts) ...
    max_range: float = 0.0             # ... and up to, with depth good enough to clear the way
    fov_deg: Tuple[float, float] = (0.0, 0.0)   # horizontal and vertical field of view of its depth, degrees
    depth_px: Tuple[int, int] = (0, 0)  # width and height of its depth image, pixels


@dataclass(frozen=True)
class DriverSpec:
    """A vendor driver the motion launch starts (``cmd_vel``: its velocity input, remapped to the governor;
    ``remappings``: its other topics onto the names the motion layer reads, ``/odom``, ``/imu``, ``/scan``)."""

    package: str
    executable: str
    name: str
    parameters: Dict[str, object] = field(default_factory=dict)
    parameters_file: str = ""          # relative to the profile's folder
    cmd_vel: str = ""
    remappings: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class RobotProfile:
    name: str
    footprint: Footprint
    height: float                      # m: the robot's tallest point (an overhang lower than this is in the way)
    drives: Dict[str, Drive]
    preferred: str                     # the drive the robot asks for when it cannot go on in another one
    adapter: str = ""                  # cognitus_motion.adapters.<adapter> reads the base status ...
    status_period_s: float = 0.5       # ... which the base driver publishes this often (the governor's watchdog)
    switch_help: Dict[str, str] = field(default_factory=dict)   # drive -> how a person switches the base to it
    drivers: Tuple[DriverSpec, ...] = ()
    lidar: Optional[Mount] = None
    camera: Optional[Mount] = None
    fixed_frames: Tuple[str, ...] = ()  # driver frames fixed on base_link at its origin
    folder: Optional[Path] = None      # where the profile was read (driver parameter files are relative to it)
    description: str = ""

    def drive(self, kind: Optional[str]) -> Optional[Drive]:
        return self.drives.get(kind or "")

    @classmethod
    def from_dict(cls, data: dict, folder: Optional[Path] = None) -> "RobotProfile":
        drives = {}
        for kind, d in (data.get("drives") or {}).items():
            if kind not in DRIVES:
                raise ValueError(f"unknown drive {kind!r}; known: {DRIVES}")
            drives[kind] = Drive(kind, float(d["max_forward"]), float(d["max_reverse"]), float(d["max_turn"]),
                                 float(d["reaction_s"]), float(d["brake_decel"]), float(d.get("min_turn_radius", 0.0)),
                                 float(d.get("turn_follow", 1.0)))
            if drives[kind].brake_decel <= 0.0 or drives[kind].reaction_s < 0.0:
                raise ValueError(f"drive {kind!r}: brake_decel must be positive and reaction_s not negative")
            if (kind == "ackermann") != (drives[kind].min_turn_radius > 0.0):     # a car turns on a circle, others
                raise ValueError(f"drive {kind!r}: min_turn_radius is for a steered (ackermann) drive, and it "
                                 "needs one")                                       # on the spot
        if not drives:
            raise ValueError("a robot profile needs at least one drive")
        preferred = str(data.get("preferred") or next(iter(drives)))
        if preferred not in drives:
            raise ValueError(f"preferred drive {preferred!r} is not one of the robot's drives")
        mount = lambda d: Mount(str(d["frame"]), float(d["x"]), float(d["y"]), float(d["z"]),   # noqa: E731
                                float(d.get("yaw", 0.0)), str(d.get("depth_topic") or ""),
                                str(d.get("depth_info_topic") or ""), float(d.get("min_range", 0.0)),
                                float(d.get("max_range", 0.0)),
                                tuple(float(a) for a in d.get("fov_deg", (0.0, 0.0))),
                                tuple(int(a) for a in d.get("depth_px", (0, 0)))) if d else None
        fp = data["footprint"]
        return cls(
            name=str(data["name"]),
            footprint=Footprint(float(fp["front"]), float(fp["rear"]), float(fp["half_width"])),
            height=float(data["height"]),
            drives=drives, preferred=preferred, adapter=str(data.get("adapter") or ""),
            status_period_s=float(data.get("status_period_s", 0.5)),
            switch_help={str(k): " ".join(str(v).split()) for k, v in (data.get("switch_help") or {}).items()},
            drivers=tuple(DriverSpec(str(d["package"]), str(d["executable"]), str(d.get("name") or d["executable"]),
                                     dict(d.get("parameters") or {}), str(d.get("parameters_file") or ""),
                                     str(d.get("cmd_vel") or ""),
                                     {str(k): str(v) for k, v in (d.get("remappings") or {}).items()})
                          for d in data.get("drivers") or ()),
            lidar=mount(data.get("lidar")), camera=mount(data.get("camera")),
            fixed_frames=tuple(str(f) for f in data.get("fixed_frames") or ()),
            folder=folder, description=str(data.get("description") or ""))


def load_profile(name_or_path: str, robots: Optional[Path] = None) -> RobotProfile:
    """The profile of robot ``name`` (``<robots>/<name>/profile.yaml``; ``robots``: the installed share folder, the
    source tree's by default) or of a profile file given by its path."""
    import yaml

    path = Path(name_or_path)
    if path.suffix not in (".yaml", ".yml"):
        path = (robots or installed_robots()) / name_or_path / "profile.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"no robot profile at {path}")
    return RobotProfile.from_dict(yaml.safe_load(path.read_text()), folder=path.parent)


def installed_robots() -> Path:
    """The robot profiles of the installed package, or the source tree's when it is not installed."""
    try:
        from ament_index_python.packages import get_package_share_directory
        share = Path(get_package_share_directory("cognitus_motion")) / "config" / "robots"
        if share.is_dir():
            return share
    except Exception:                                   # no ROS environment (unit tests): the source tree
        pass
    return ROBOTS


@dataclass(frozen=True)
class BaseState:
    """The base as its adapter reports it (vendor codes already turned into these words)."""

    drive: str                         # one of DRIVES, or "unknown"
    commanded: bool                    # the base takes velocity commands (not the remote control)
    fault: Optional[str] = None        # why the base cannot drive (an error code, an emergency stop), or None
    battery_v: Optional[float] = None

    def to_dict(self) -> dict:
        return {"drive": self.drive, "commanded": self.commanded, "fault": self.fault, "battery_v": self.battery_v}

    @classmethod
    def from_dict(cls, data: dict) -> "BaseState":
        battery = data.get("battery_v")
        return cls(str(data.get("drive") or "unknown"), bool(data.get("commanded")),
                   str(data["fault"]) if data.get("fault") else None,
                   float(battery) if isinstance(battery, (int, float)) else None)
