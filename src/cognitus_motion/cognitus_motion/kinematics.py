"""Motion capabilities: what each kind of drive can do with a velocity, one class per drive.

The governor and the mission manager never test which drive the base is in; they ask its :class:`Kinematics`:

* :meth:`Kinematics.shape`: a requested (linear, angular) made drivable (a car-like base cannot turn in place, and
  its turn rate is capped to its minimum turning radius at the speed driven), or the reason it cannot be;
* :attr:`Kinematics.turns_in_place`: whether a turn is a spin on the spot or a planned manoeuvre
  (:mod:`cognitus_motion.missions`).

A drive kind of :mod:`cognitus_motion.robot` maps to a class in :data:`KINDS`; a new kind of motion (sideways for a
mecanum base, a legged base) is a new class here, registered under its name.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Type

from .robot import Drive

EPS = 1e-3                    # m/s, rad/s: below this a speed counts as zero


class Kinematics:
    """A base that turns in place (differential, skid steer, tracks)."""

    turns_in_place = True

    def __init__(self, drive: Drive):
        self.drive = drive

    def shape(self, linear: float, angular: float) -> Tuple[float, float, Optional[str]]:
        """``(linear, angular, why_not)``: the request as this drive can follow it (``why_not``: it cannot at all)."""
        return linear, angular, None


class Differential(Kinematics):
    pass


class Omni(Kinematics):
    """A mecanum base, driven like a differential one (the motion layer never asks it to move sideways)."""


class Ackermann(Kinematics):
    """Steered like a car: no turning in place; the yaw rate is at most speed / minimum turning radius."""

    turns_in_place = False

    def shape(self, linear: float, angular: float) -> Tuple[float, float, Optional[str]]:
        if abs(linear) <= EPS:
            return 0.0, 0.0, ("can't turn in place" if abs(angular) > EPS else None)
        cap = abs(linear) / self.drive.min_turn_radius
        return linear, max(-cap, min(cap, angular)), None


KINDS: Dict[str, Type[Kinematics]] = {"differential": Differential, "omni": Omni, "ackermann": Ackermann}


def kinematics(drive: Drive) -> Kinematics:
    if drive.kind not in KINDS:
        raise KeyError(f"no motion model for the {drive.kind!r} drive; known: {sorted(KINDS)}")
    return KINDS[drive.kind](drive)
