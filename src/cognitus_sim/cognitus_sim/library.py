"""The recorded scenes a robot can play: scenarios whose sequence data is on this machine.

A scenario (``scenarios/*.yaml``) names a converted NYU Depth V2 raw sequence (``sequence``, relative to the data
root), its playback rate and the questions a simulated person asks.  A scene is listed only when its sequence is
present: ``meta.json`` and the first and last colour and depth frames.  Pure Python (no ROS), shared by the dataset
player and its tests.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import yaml

_NUMBERED = re.compile(r"^(?P<room>.+?)_\d+[a-z]?$")


def load_scenario(path: Path) -> dict:
    scenario = yaml.safe_load(Path(path).read_text())
    scenario.setdefault("playback_rate", 0.25)
    scenario.setdefault("questions", [])
    return scenario


def room_type(scene_id: str) -> str:
    """The room type an NYU Depth V2 scene id names: ``office_kitchen_0002`` -> ``office kitchen``."""
    match = _NUMBERED.match(scene_id)
    return (match.group("room") if match else scene_id).replace("_", " ")


@dataclass(frozen=True)
class Scene:
    id: str
    title: str
    room: str
    scenario: Path              # the scenario file (questions of the simulated person)
    sequence: Path              # the converted sequence directory
    playback_rate: float
    duration_s: float           # playback seconds (recording length / playback rate)
    frames: int
    source: str                 # "NYU Depth V2 raw"
    sensor: str                 # "Microsoft Kinect v1"
    camera_matrix: tuple        # row-major 3x3

    @property
    def thumbnail(self) -> Path:
        """The picture that stands for the scene: its first colour frame."""
        return self.sequence / "rgb" / "000000.jpg"

    def times(self) -> List[float]:
        """When each frame is due, in playback seconds from the start of the scene."""
        meta = json.loads((self.sequence / "meta.json").read_text())
        return [t / self.playback_rate for t in meta["timestamps_s"]]

    def to_dict(self) -> dict:
        return {"id": self.id, "title": self.title, "room": self.room, "scenario": str(self.scenario),
                "sequence": str(self.sequence), "playback_rate": self.playback_rate,
                "duration_s": round(self.duration_s, 3), "frames": self.frames, "source": self.source,
                "sensor": self.sensor, "thumbnail": str(self.thumbnail)}


def sequence_present(sequence: Path, frames: int) -> bool:
    """The sequence's meta and its first and last colour / depth frames exist."""
    last = max(frames - 1, 0)
    return all((sequence / name).is_file() for name in (
        "meta.json", "rgb/000000.jpg", "depth/000000.png", f"rgb/{last:06d}.jpg", f"depth/{last:06d}.png"))


def load_scene(scenario_path: Path, data_root: Path) -> Optional[Scene]:
    """The scene of a scenario file, or None when its sequence is not on this machine."""
    scenario = load_scenario(scenario_path)
    sequence = Path(data_root) / scenario["sequence"]
    meta_path = sequence / "meta.json"
    if not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text())
    stamps = meta.get("timestamps_s") or []
    frames = int(meta.get("num_frames") or len(stamps))
    if not stamps or not sequence_present(sequence, frames):
        return None
    rate = float(scenario["playback_rate"])
    length = float(meta.get("duration_s") or stamps[-1])
    scene_id = str(scenario["scene"])
    return Scene(id=scene_id, title=str(scenario.get("title") or scene_id),
                 room=str(scenario.get("room") or room_type(scene_id)), scenario=Path(scenario_path).resolve(),
                 sequence=sequence.resolve(), playback_rate=rate, duration_s=length / rate, frames=frames,
                 source=str(meta.get("source") or "NYU Depth V2 raw"), sensor=str(meta.get("sensor") or ""),
                 camera_matrix=tuple(float(v) for row in meta["camera_matrix"] for v in row))


def scene_library(scenarios_dir: Path, data_root: Path) -> List[Scene]:
    """Every scenario of ``scenarios_dir`` whose sequence is present under ``data_root``, by scene id."""
    scenes = {}
    for path in sorted(Path(scenarios_dir).glob("*.yaml")):
        scene = load_scene(path, data_root)
        if scene is not None:
            scenes.setdefault(scene.id, scene)
    return [scenes[k] for k in sorted(scenes)]
