"""The robot's measured scene for the decision rule (:mod:`cognitus_cognition.answerability`), built from recorded
RGB-D frames the way the robot builds it live (``papers/04-measurement-grounded-abstention``).

Every frame goes through the product's own chain, unchanged and wired as the robot wires it: the detector and the
relation engine (``SpatialPipeline.process``), the tracker with the camera's image motion (as for a recorded
camera), the frame's finishing step (``SpatialPipeline.finish``: places in the map, colours, outlines), the scene
memory (relation evidence over time) and the object map (which detections are one object, by position and looks in
the map, given the camera's pose there), fed as ``cognitus_cognition.brain`` feeds it.  Each confirmed object's colour
names (:mod:`cognitus_spatial.colour_names`) are read over its instance mask in every lit frame and pooled over all
frames of the tracks the object map gave the object (``cognitus_cognition.measured_scene.ColourPool``), as the brain
pools them.  The harness also keeps which cells of the floor plan the frames measured, and how often
(:mod:`floorplan`, from depth and poses alone), and, given the robot's keyframe spacing (``keyframe_s``:
``search.every_s`` of its configuration), every keyframe the robot's named search reads
(``cognitus_spatial.grounding``: the perception node keeps one frame every 0.7 s, after tracking and finishing): each
detection as the search measures it (``ObjectFinder.measure``: its label and confidence, its place and size, the
relations it may be said to stand in with the confirmed objects of its view), with its colour names over its mask in
a lit view and the name said for its track.  The harness keeps every keyframe of the scene, where the robot keeps the
last 20 s: the question comes after the whole scene was seen.

:func:`scene_state` keeps what the object map holds at the end of the scene as plain data
(``cognitus_cognition.measured_scene.map_state``, one JSON file per scene, so questions are decided without running
perception again) with the frame count, the floor plan and the keyframes; :class:`MeasuredScene` is the robot's
:class:`cognitus_cognition.measured_scene.MeasuredScene` over it, its named search run over the recorded keyframes and
its place explored from the floor plan's coverage (:func:`scene_coverage`).
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Set, Tuple

import numpy as np

from cognitus_cognition import measured_scene
from cognitus_cognition.measured_scene import ColourPool, Triple, kept, map_state
from cognitus_spatial import ObjectTracker, SceneMemory
from cognitus_spatial.colour_names import ColourNames
from cognitus_spatial.ego_motion import ImageShift
from cognitus_spatial.grounding import Keyframe, KeyframeBuffer, ObjectFinder, newest_hits
from cognitus_spatial.object_map import ObjectMap, ObjectMapConfig
from cognitus_spatial.track_naming import word_of
from cognitus_spatial.tracking import TrackingConfig
from cognitus_spatial.vocabulary import vocabulary

from floorplan import FloorPlan, coverage


class SceneBuilder:
    """The product's perception chain over one recorded scene, frame by frame (:meth:`add`)."""

    def __init__(self, pipeline, tracking: TrackingConfig, names: ColourNames, place: str = "scene",
                 keyframe_s: Optional[float] = None):
        self.pipeline = pipeline
        self.tracker = ObjectTracker(tracking)
        self.memory = SceneMemory()
        self.map = ObjectMap(place, ObjectMapConfig(depth_noise=tracking.depth_noise))
        pipeline.colour_names = names                  # every lit frame's colour names, as perception reads them
        self.ego = ImageShift()
        self.colours = ColourPool()                 # track id -> colour names over its lit frames
        self.against: Set[Triple] = set()          # (track, label, track) the evidence held against, at any time
        self.floor_plan = FloorPlan(pipeline.trusted_range() or (0.0, math.inf))
        self.frames = 0
        self.finder = ObjectFinder(None, pipeline)     # a keyframe's detection measured as the named search does
        self.keyframes = KeyframeBuffer(keyframe_s, keyframe_s) if keyframe_s else None   # its spacing alone
        self.views: List[dict] = []                    # every keyframe as the search reads it (track ids)

    def add(self, frame_in) -> object:
        """One recorded frame (:class:`tools.scenes.rgbd.RGBDFrame`) through the chain; its scene frame."""
        self.pipeline.set_intrinsics(frame_in.camera_matrix)
        frame = self.pipeline.process(frame_in.bgr, frame_in.depth_m, stamp=frame_in.stamp)
        self.tracker.update(frame, self.ego.update(frame_in.bgr))
        pose = None if frame_in.pose is None else (frame_in.pose[:3], frame_in.pose[3:])
        keyframe = self.keyframes is not None and self.keyframes.wants(frame_in.stamp)
        self.pipeline.finish(frame, frame_in.bgr, frame_in.depth_m, pose, keyframe)
        self.floor_plan.add(frame_in.stamp, frame_in.depth_m, frame_in.camera_matrix, frame_in.pose,
                          frame.camera_height_m)
        self.memory.watch(self.map.open_relations())
        self.memory.update(frame)
        stable = [(a.track_id, label, b.track_id) for a, label, b, _ in self.memory.stable_relations()]
        refuted = self.memory.refuted_relations()
        self.map.observe(frame, frame_in.stamp, stable, self.memory.camera_height, True, refuted)
        self.against.update(t for t in (kept(*t) for t in refuted) if t is not None)
        for obj in frame.objects:
            if obj.confirmed and obj.track_id is not None and obj.colour_names:
                self.colours.add(obj.track_id, obj.colour_names)
        if keyframe:
            self.keyframes.offer(frame_in.stamp, frame)
            self.views.append(self._view(frame_in.stamp, frame))
        self.frames += 1
        return frame

    def _view(self, stamp: float, frame) -> dict:
        """A keyframe's detections as the named search measures them (colour names only in a lit view)."""
        view = Keyframe(stamp, frame)
        seen = []
        for k, (obj, det) in enumerate(zip(frame.objects, frame.detections)):
            found = self.finder.measure(k, "", view)
            seen.append({"label": det.label, "confidence": round(float(det.confidence), 4), "track": obj.track_id,
                         "name": word_of(found.name),
                         "position": None if obj.world is None else [round(float(v), 3) for v in obj.world],
                         "size": [_rounded(v) for v in obj.extent_m], "whole": bool(obj.extent_whole),
                         "colours": [round(float(v), 4) for v in found.colour_names] if found.colour_names else None,
                         "relations": [list(r) for r in found.relations]})
        return {"t": round(float(stamp), 3), "seen": seen}


def scene_state(built: SceneBuilder) -> dict:
    """What the scene left in the object map, as plain data (JSON, ``measured_scene.map_state``), with the number of
    frames and the floor plan's measured cells; with the keyframes recorded, the ``views``: each keyframe's
    detections, with the object of the map its track went into (``object``, None when none present did) and its
    relations to objects of the map."""
    m = built.map
    present = {o.id for o in m.present()}

    def placed(track: Optional[int]) -> Optional[int]:
        obj = None if track is None else m.linked(track)
        return obj.id if obj is not None and obj.id in present else None

    views = [{"t": v["t"], "seen": [{**{k: d[k] for k in d if k not in ("track", "relations")},
                                     "object": placed(d["track"]),
                                     "relations": [[label, placed(t)] for label, t in d["relations"]
                                                   if placed(t) is not None]} for d in v["seen"]]}
             for v in built.views]
    return {"frames": built.frames, **map_state(m, built.colours, built.against),
            "floor_plan": built.floor_plan.to_dict(), **({"views": views} if built.keyframes is not None else {})}


def scene_coverage(state: dict) -> float:
    """The share of the scene's measured floor-plan cells that frames measured as often and as long as an object must
    be seen to enter the map (``ObjectMapConfig``); NaN when the state keeps no floor plan or no cell was measured."""
    plan = state.get("floor_plan")
    if not plan:
        return math.nan
    cfg = ObjectMapConfig()
    return coverage(plan, cfg.confirm_sightings, cfg.confirm_s)


def spoken_names(objects) -> None:
    """Give every object of ``objects`` (dicts with a ``label``) without a ``name`` the object vocabulary's word for its
    label, in place: the name the robot said before it said calibrated names, which states and decisions written
    then (the runs of ``papers/04-measurement-grounded-abstention``) do not record."""
    spoken = vocabulary().spoken
    for o in objects:
        if "name" not in o:
            o["name"] = spoken(o["label"])


def with_names(state: dict) -> dict:
    """``state`` with :func:`spoken_names` given to its objects and to the detections of its keyframes."""
    spoken_names(state["objects"].values())
    for view in state.get("views", []):
        spoken_names(view["seen"])
    return state


def _rounded(value: float) -> Optional[float]:
    return round(float(value), 3) if np.isfinite(value) else None


class MeasuredScene(measured_scene.MeasuredScene):
    """The robot's decision view of a :func:`scene_state` (``cognitus_cognition.measured_scene.MeasuredScene``);
    ``labels``: the detector's labels; ``by_meaning``: the robot's ``NameMatcher.match_all``, the labels its named
    search looks for, which also match a word the vocabulary does not know (without it, no search); ``hold`` and
    ``fail``: the colour check's thresholds; ``explored_at``: the floor-plan coverage at which the place counts as
    explored.  The named search reads the state's keyframes; ``searched`` also gives the keyframe and the detection of
    a hit, which is keyed ``v<view>.<detection>`` when it is no object of the map."""

    def __init__(self, state: dict, labels: Sequence[str], hold: float, fail: float,
                 by_meaning: Optional[Callable[[str], Sequence[str]]] = None, explored_at: Optional[float] = None):
        super().__init__(state, labels, hold, fail, by_meaning, explored_at,
                         scene_coverage(state) if state.get("floor_plan") else None)
        self.views = state.get("views", [])
        self._seen = [[(d["label"].strip().lower(), d["confidence"]) for d in v["seen"]] for v in self.views]

    def _search(self, kind: str) -> Optional[Tuple[str, str]]:
        """The robot's named search for ``kind`` over the keyframes: (the hit's key, its label), or None."""
        if self.by_meaning is None or not self.views:
            return None
        hits, _ = newest_hits({kind: {label.strip().lower() for label in self.by_meaning(kind)}}, self._seen)
        if kind not in hits:
            self.searched[kind] = None
            return None
        n, k = hits[kind]
        key, label = self._take(kind, f"v{n}.{k}", {**self.views[n]["seen"][k], "t": self.views[n]["t"]})
        self.searched[kind].update(view=n, detection=k)
        return key, label


def name_matcher(config: Path, models: Path) -> Callable[[str], List[str]]:
    """The robot's matching by meaning (``NameMatcher.match_all``), built from its configuration file as its
    perception node builds it: the detector's labels, the text encoder and the cached embeddings of
    ``perception.ros__parameters`` (the container's ``/models`` read from ``models``)."""
    import yaml
    from cognitus_spatial.naming import build_index

    cfg = yaml.safe_load(config.read_text())["perception"]["ros__parameters"]

    def path(p: str) -> str:
        return str(p).replace("/models", str(models), 1)

    matcher = build_index(path(cfg["detector"]["model"]), path(cfg["search"]["text_encoder"]),
                          path(cfg["search"]["name_index"]))
    return lru_cache(maxsize=None)(matcher.match_all)
