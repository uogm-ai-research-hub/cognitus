"""What perception reads: the dataset player's recorded scenes or the robot's camera, chosen at run time.

Each input is a colour / depth / camera-info topic triple (and, for people to watch, the picture at the source's own
rate: ``preview_topic``: the camera's colour image, or a recorded scene's frame numbers, whose pictures are read from
disk) and the sensor profile its depth is measured with
(``cognitus_spatial.profiles``: the Kinect recordings are trusted over 0.5-5 m, the robot's camera over 0.3-3 m).
The camera's profile is the one hardware discovery chose (``/cognitus/platform``) unless a parameter names one.
The input chosen at run time is kept for a perception the launch starts again after it died (``keep_input``,
``kept_input``), never for another launch: a robot that boots or restarts its stack starts on its launch's input.
Pure Python (no ROS): the perception node and the Console use it, the tests check it.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Collection, Dict, Optional, Sequence, Tuple

INPUTS = ("dataset", "camera")
CAMERA_FALLBACK = "limo_dabai"     # the robot's camera profile when neither a parameter nor discovery names one


@dataclass(frozen=True)
class Input:
    name: str
    color_topic: str
    depth_topic: str
    camera_info_topic: str
    spatial_profile: str
    preview_topic: str = ""      # the picture at the source's rate, for the Console; empty: none

    def announcement(self, depth_range_m: Sequence[float], max_turn_rate: float) -> dict:
        """``/cognitus/input/active``: the input in use, its topics, the depth range perception trusts and the turn
        rate (rad/s) above which it measures no frame (the motion layer's looks turn slower)."""
        return {"input": self.name, "color_topic": self.color_topic, "depth_topic": self.depth_topic,
                "camera_info_topic": self.camera_info_topic, "spatial_profile": self.spatial_profile,
                "preview_topic": self.preview_topic, "depth_range_m": [float(v) for v in depth_range_m],
                "max_turn_rate": float(max_turn_rate)}


@dataclass(frozen=True)
class Selection:
    ok: bool
    change: bool = False         # the input changes (False: already in use, or refused)
    message: str = ""            # why a request was refused


def select_input(inputs: Dict[str, Input], active: Optional[str], requested: str) -> Selection:
    """The outcome of asking for ``requested`` while ``active`` is in use."""
    if requested not in inputs:
        return Selection(False, message=f"unknown input {requested!r} ({' or '.join(sorted(inputs))})")
    return Selection(True, change=requested != active)


def keep_input(path: str, launch: str, name: str) -> None:
    """Keeps ``name`` as the input of the launch ``launch`` in ``path``, written whole (a perception that dies while
    writing leaves the previous one)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    partial = f"{path}.partial"
    with open(partial, "w") as f:
        json.dump({"launch": launch, "input": name}, f)
    os.replace(partial, path)


def kept_input(path: str, launch: str) -> Optional[str]:
    """The input a perception of the launch ``launch`` last used, or None: nothing kept, another launch's (a boot or a
    restart of the stack), or not readable."""
    try:
        with open(path) as f:
            kept = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(kept, dict) or kept.get("launch") != launch or kept.get("input") not in INPUTS:
        return None
    return kept["input"]


def camera_profile(configured: str, report: Optional[Dict[str, Any]], known: Collection[str],
                   fallback: str = CAMERA_FALLBACK) -> Tuple[str, str]:
    """``(profile, why)`` for the camera input: a configured name always wins; otherwise the profile hardware
    discovery chose (``report["profile"]["name"]`` of ``cognitus.platform/1``) when it is a known one; otherwise
    ``fallback``."""
    if configured:
        return configured, "parameter"
    discovered = ((report or {}).get("profile") or {}).get("name")
    if discovered in known:
        return discovered, "hardware discovery"
    return fallback, "default (no profile discovered)"
