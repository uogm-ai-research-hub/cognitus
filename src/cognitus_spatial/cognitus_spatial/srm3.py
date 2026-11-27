"""SRM v3, physical spatial relationship modelling: one RGB-D frame and the detector's masks in, the physical
scene graph out.

Stages, in order (each timed):

1. **gravity**: the sensor profile's mount direction, or estimate G1 from the depth;
2. **grid**: back-projection on the stride-2 grid and surface normals;
3. **structure**: horizontal levels and vertical planes as surfaces;
4. **objects**: the point summary of every detection;
5. **regions**: the region map (detections plus the surfaces no object owns) and depth-layer cores;
6. **forest**: one holder per region, measured or inferred (the ground plane refines gravity for it);
7. **occlusion**: boundary depth votes of every pair of masks that share a boundary;
8. **relations**: the thirteen labels, TRUE / FALSE / UNKNOWN.

Stages 1-3 read only the depth (:func:`frame_geometry`), so perception computes them while the detector runs and
hands them to :func:`analyse`.  The relations use the gravity of stage 1; the forest refines it to the ground
plane's normal when enough floor is visible, as in the frozen support run.  Without gravity, stages 3, 5 and 6 are
skipped and every gravity-dependent label is UNKNOWN.  Detections are reasoned about only with a mask: an empty
mask is dropped by the caller.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .gravity import estimate_up
from .occlusion import BoundaryVotes, DepthImage, boundary_votes, boxes_within, mask_box
from .physical_relations import Relations, compute_relations
from .scene_geometry import STRIDE as GRID_STRIDE
from .scene_geometry import (Grid, ObjectPoints, RegionIndex, RegionMap, Surface, back_project, egocentric_axes,
                             normals, object_points, region_map, structure)
from .support_forest import Forest, support_forest


@dataclass(frozen=True)
class PhysicalConfig:
    """What srm-v3 takes from the sensor profile.  Every reasoning constant is fixed in the modules."""

    camera_height_min: float = 0.85                     # H0: the floor lies at least this far below the camera (m)
    depth_range: Optional[Tuple[float, float]] = None   # trusted sensor range (m); None = all the depth there is
    mount_up: Optional[Tuple[float, float, float]] = None   # gravity in the camera frame from the robot mount
    noise: Tuple[float, float] = (0.0011, 0.0016)       # depth noise a + b z^2 (m); read by srm-v4 only


@dataclass
class PhysicalScene:
    up: Optional[np.ndarray]                     # gravity of the relations (None: no gravity)
    gravity_source: str                          # mount | depth | none
    objects: List[Optional[ObjectPoints]]
    surfaces: List[Surface]                      # structure nodes, in region order after the objects
    regions: Optional[RegionMap]
    forest: Optional[Forest]
    occlusion: Dict[Tuple[int, int], BoundaryVotes]
    relations: Relations
    timing_ms: Dict[str, float] = field(default_factory=dict)

    @property
    def n_objects(self) -> int:
        return len(self.objects)


def apply_range(depth_m: np.ndarray, depth_range: Optional[Tuple[float, float]]) -> np.ndarray:
    """Depth in metres as float64 with NaN outside the trusted range."""
    d = np.asarray(depth_m, np.float64)
    if depth_range is not None:
        d = d.copy()
        d[~((d >= depth_range[0]) & (d <= depth_range[1]))] = np.nan
    return d


@dataclass
class FrameGeometry:
    """Stages 1-3 of a frame, from its depth alone."""

    depth: np.ndarray                            # metres (float64), NaN outside the trusted range
    up: Optional[np.ndarray]
    gravity_source: str
    grid: Grid
    structure: Optional[Tuple[np.ndarray, List[Surface]]]    # segment grid and surfaces; None without gravity
    timing_ms: Dict[str, float] = field(default_factory=dict)


def _stopwatch(timing: Dict[str, float]):
    clock = [time.perf_counter()]

    def lap(name: str) -> None:
        now = time.perf_counter()
        timing[name] = (now - clock[0]) * 1e3
        clock[0] = now
    return lap


def frame_geometry(depth_m: np.ndarray, K: np.ndarray, config: Optional[PhysicalConfig] = None) -> FrameGeometry:
    """Gravity, the grid with its normals and the structure surfaces of one frame: no mask is read."""
    timing: Dict[str, float] = {}
    lap = _stopwatch(timing)
    config = config or PhysicalConfig()
    depth = apply_range(depth_m, config.depth_range)
    grid: Grid = back_project(depth, np.asarray(K, np.float64))
    if config.mount_up is not None:
        up, source = np.asarray(config.mount_up, float), "mount"
    else:
        up = estimate_up(grid.X, GRID_STRIDE)
        source = "depth" if up is not None else "none"
    if up is not None:
        up = up / np.linalg.norm(up)
    lap("gravity")
    grid.n = normals(grid.X, grid.ok)
    lap("grid")
    surfaces = None
    if up is not None:
        surfaces = structure(grid, up)
        lap("structure")
    return FrameGeometry(depth, up, source, grid, surfaces, timing)


def analyse(depth_m: np.ndarray, K: np.ndarray, masks: Sequence[np.ndarray], boxes: Sequence[Sequence[float]],
            config: Optional[PhysicalConfig] = None, geometry: Optional[FrameGeometry] = None) -> PhysicalScene:
    """The physical scene graph of one frame.  ``masks`` are full-resolution boolean masks (non-empty), ``boxes``
    the detector boxes (x0, y0, x1, y1) in the same order; ``geometry``: :func:`frame_geometry` of the same depth,
    intrinsics and config when it is computed already."""
    if geometry is None:
        geometry = frame_geometry(depth_m, K, config)
    config = config or PhysicalConfig()
    timing = dict(geometry.timing_ms)
    lap = _stopwatch(timing)
    grid, up, source = geometry.grid, geometry.up, geometry.gravity_source
    axes = egocentric_axes(up) if up is not None else None
    mboxes = [mask_box(m) for m in masks]
    objs = [object_points(grid, m, b, axes) for m, b in zip(masks, mboxes)]
    lap("objects")
    surfaces: List[Surface] = []
    regions: Optional[RegionMap] = None
    forest: Optional[Forest] = None
    edges: List = [None] * len(masks)
    if up is not None:
        seg, segs = geometry.structure
        regions = region_map(grid, [m[::2, ::2] for m in masks], boxes, seg, segs)
        index = RegionIndex(regions.labels, regions.core)
        surfaces = [segs[regions.surface_of[k]] for k in sorted(regions.surface_of)]
        lap("regions")
        forest = support_forest(grid, regions.labels, index, up, config.camera_height_min,
                                range(1, len(masks) + 1))
        edges = [forest.edges.get(i + 1) for i in range(len(masks))]
        lap("forest")
    img = DepthImage(geometry.depth)
    occlusion = {}
    for i in range(len(masks)):
        for j in range(len(masks)):
            if i != j and boxes_within(mboxes[i], mboxes[j]):
                occlusion[(i, j)] = boundary_votes(img, masks[i], masks[j], mboxes[i], mboxes[j])
    lap("occlusion")
    rel = compute_relations(objs, boxes, occlusion, edges, forest.ground if forest else set(), up is not None)
    lap("relations")
    return PhysicalScene(up, source, objs, surfaces, regions, forest, occlusion, rel, timing)
