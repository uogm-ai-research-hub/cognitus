"""Versioned spatial relationship modelling (SRM) engines.

The spatial perception module evolves in published steps.  Each step is a
named engine that can be selected at run time (``relation_engine`` parameter
of the perception node), so a robot, a replay or an evaluation states exactly
which method produced its scene graphs, and older engines stay available as
baselines.

* ``srm-v1``: real-time spatial relationship modelling on 2D boxes; seven
  relations (left/right/above/below, near, overlap, on) decided in the image
  plane.  This is the configuration with the depth stage switched off.
* ``srm-v2``: depth-aware spatial relationship modelling; a per-object depth
  descriptor with a reliability flag, a metric 3D position, and thirteen
  typed relations including in-front/behind, occlusion, 3D proximity and
  co-planarity.
* ``srm-v3``: physical spatial relationship modelling (:mod:`srm3`); the
  object's pixels from an instance mask, gravity, structure surfaces, a
  support forest with measured / inferred provenance and a boundary
  occlusion test give thirteen relations, each TRUE, FALSE or UNKNOWN.
  Frozen: its decisions equal the method's reference prototypes.
* ``srm-v4``: srm-v3 with these changes (:mod:`srm4`):
  slope-aware depth tests, an object's own depth layer as
  its points, one floor-refined gravity, support and occlusion tests that
  tell a contact or an occluder from a visibility cut.  The default since it
  measured better than srm-v3 on NYU's support labels (2026-10-08).

srm-v1 and srm-v2 run through one code path (:mod:`relations`), srm-v3 and
srm-v4 through their own; all four produce the same scene-graph types, which is
what makes results from different versions directly comparable.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional, Tuple

from .config import SpatialConfig
from .detection import Detector
from .physical_relations import LABELS as PHYSICAL_LABELS
from .pipeline import SpatialPipeline
from .profiles import physical, profile


@dataclass(frozen=True)
class RelationEngine:
    name: str
    title: str
    reference: str
    relations: Tuple[str, ...]
    uses_depth: bool
    physical: bool = False           # srm-v3: needs instance masks, reasons with :func:`srm3.analyse`

    def configure(self, sensor_profile: str, **overrides) -> SpatialConfig:
        """The engine's configuration for a sensor (thresholds + trusted depth range)."""
        config = profile(sensor_profile, **overrides)
        return config if self.uses_depth else replace(config, depth_disabled=True)

    def pipeline(self, sensor_profile: str, detector: Optional[Detector] = None, **overrides) -> SpatialPipeline:
        """The perception chain of this engine for a sensor."""
        if self.physical and detector is not None and not detector.has_masks:
            raise ValueError(f"{self.name} needs a detector with a segmentation head, not {detector.model_path}")
        return SpatialPipeline(self.configure(sensor_profile, **overrides), detector,
                               physical(sensor_profile) if self.physical else None, self.name)


_2D = ("left_of", "right_of", "above", "below", "near_refined", "overlap_refined", "on_refined")

ENGINES: Dict[str, RelationEngine] = {
    "srm-v1": RelationEngine(
        "srm-v1", "Real-time spatial relationship modelling (2D)",
        "N. Islam, E. Arslan, A. Nait Chabane, J. Khan, A Real-time Spatial Relationship Modelling "
        "Framework for Autonomous Systems on Edge Devices",
        _2D, uses_depth=False),
    "srm-v2": RelationEngine(
        "srm-v2", "Depth-aware spatial relationship modelling",
        "E. Arslan, N. Islam, Depth-Aware Spatial Relationship Modelling Framework for Real-time Perception "
        "and Decision",
        _2D + ("in_front_of", "behind", "occludes", "occluded_by", "near_three_d", "coplanar"),
        uses_depth=True),
    "srm-v3": RelationEngine(
        "srm-v3", "Physical spatial relationship modelling",
        "base configuration of srm-v4 (frozen baseline)",
        PHYSICAL_LABELS, uses_depth=True, physical=True),
    "srm-v4": RelationEngine(
        "srm-v4", "Physical spatial relationship modelling, slope-aware",
        "E. Arslan, N. Islam, Measured or Unknown: Selective Extraction of Spatial Relations between Objects "
        "from a Single RGB-D Image",
        PHYSICAL_LABELS, uses_depth=True, physical=True),
}

LATEST = "srm-v4"


def engine(name: str = LATEST) -> RelationEngine:
    if name not in ENGINES:
        raise KeyError(f"unknown relation engine {name!r}; available: {sorted(ENGINES)}")
    return ENGINES[name]
