"""SRM v4: srm-v3 (:mod:`srm3`) with the method changes chosen for srm-v4.  srm-v3 stays frozen as the baseline;
srm-v4 reuses its stages and diverges only where a change was decided:

==========================  =========================================================  ==============
change                      what srm-v4 does                                           where
==========================  =========================================================  ==============
slope_normals               normal gate on an inverse-depth second difference          geometry4
edge_band                   no normal within two grid steps of a depth edge            geometry4
slope_cores                 depth-layer continuity along the surface's slope           kernels4
slope_visibility            bottom edges and lower boundaries along the slope below    forest4, geometry4
points                      an object's points and region core are its own depth layer geometry4
floor_up                    objects and relations in the floor-refined up              here
ground_consensus            ground root by plane consensus, nothing upward below it    geometry4
robust_base                 base from a robust lowest height                           forest4
physical_tops               a top bears only as a physical edge facing up              forest4
centroid_contact            band-probe contact only under the centroid, over j         forest4
surround_depth              surround with a depth window, no ground holder             forest4
beneath_not_occluder        the base's occluder is not the inferred holder beneath     forest4
overlap_unknown             occludes UNKNOWN for overlapping or nested masks           relations4
bearing_extents             left_of from both ends of the bearing intervals            relations4
on_above                    a measured "on" implies "above" unless j rises above i     relations4
noise_eps                   EPS and the occlusion tolerance follow the noise law       relations4, kernels4
same_surface                coplanar needs the same base height (not on one wall)      relations4
==========================  =========================================================  ==============

Every change can be switched off (:class:`Options`), so the offline measurement attributes each decision that
flips to the change behind it; with all of them off srm-v4 decides as srm-v3.  The stages run in srm-v3's order
except that the object summaries are computed after the support forest, in its floor-refined up: the forest's
decisions, the object summaries and the relations use the refined up; the structure layer, the region map and the
forest's first ground pass use the up of stage 1.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import kernels4
from .forest4 import solver4
from .geometry4 import POINTS, ground_plane_regions4, mixed_cells, normals4, object_points4, region_map4
from .occlusion import GAP, K_SIGMA, NO_BOUNDARY, SNAP, WALK, BoundaryVotes, DepthImage, boxes_within, mask_box
from .relations4 import compute_relations4
from .scene_geometry import STRIDE as GRID_STRIDE
from .scene_geometry import RegionIndex, Surface, back_project, egocentric_axes, structure
from .srm3 import FrameGeometry, PhysicalConfig, PhysicalScene, _stopwatch, apply_range
from .gravity import estimate_up
from .support_forest import Forest, support_forest
from . import kernels


@dataclass(frozen=True)
class Options:
    """The changes srm-v4 makes to srm-v3 (see the module docstring); all on is srm-v4."""

    slope_normals: bool = True
    edge_band: bool = True
    slope_cores: bool = True
    slope_visibility: bool = True
    points: str = "core"
    floor_up: bool = True
    ground_consensus: bool = True
    robust_base: bool = True
    physical_tops: bool = True
    centroid_contact: bool = True
    surround_depth: bool = True
    beneath_not_occluder: bool = True
    overlap_unknown: bool = True
    bearing_extents: bool = True
    on_above: bool = True
    noise_eps: bool = True
    same_surface: bool = True

    def __post_init__(self):
        if self.points not in POINTS:
            raise ValueError(f"unknown object point set {self.points!r}; known: {POINTS}")

    @classmethod
    def srm_v3(cls) -> "Options":
        """Every change off: srm-v3's decisions."""
        return cls(**{f.name: False for f in fields(cls) if f.name != "points"}, points="mask")

    def only(self, change: str, value=True) -> "Options":
        """These options with one change set (``value``; for ``points`` the point set's name)."""
        return replace(self, **{change: value})


CHANGES = tuple(f.name for f in fields(Options))


def frame_geometry(depth_m: np.ndarray, K: np.ndarray, config: Optional[PhysicalConfig] = None,
                   options: Options = Options()) -> FrameGeometry:
    """Stages 1-3 (gravity, grid with srm-v4's normals, structure surfaces) from the depth alone."""
    timing: Dict[str, float] = {}
    lap = _stopwatch(timing)
    config = config or PhysicalConfig()
    depth = apply_range(depth_m, config.depth_range)
    grid = back_project(depth, np.asarray(K, np.float64))
    if config.mount_up is not None:
        up, source = np.asarray(config.mount_up, float), "mount"
    else:
        up = estimate_up(grid.X, GRID_STRIDE)
        source = "depth" if up is not None else "none"
    if up is not None:
        up = up / np.linalg.norm(up)
    lap("gravity")
    grid.n = normals4(grid.X, grid.ok, options.slope_normals, options.edge_band)
    lap("grid")
    surfaces = None
    if up is not None:
        surfaces = structure(grid, up)
        lap("structure")
    return FrameGeometry(depth, up, source, grid, surfaces, timing)


def boundary_votes(img: DepthImage, A: np.ndarray, B: np.ndarray, box_a, box_b, options: Options,
                   noise) -> BoundaryVotes:
    """srm-v3's boundary votes (:func:`occlusion.boundary_votes`) with srm-v4's comparison."""
    r = int(np.abs(kernels.OFFSETS_4).max())
    cut = (max(box_a[0], box_b[0] - r), max(box_a[1], box_b[1] - r),
           min(box_a[2], box_b[2] + r), min(box_a[3], box_b[3] + r))
    if cut[2] <= cut[0] or cut[3] <= cut[1]:
        return NO_BOUNDARY
    py, px, qy, qx = kernels.boundary_pixels(A, B, np.asarray(cut, np.int64), kernels.OFFSETS_4)
    if len(py) == 0:
        return NO_BOUNDARY
    n_valid, plus, minus = kernels4.boundary_counts4(
        py, px, qy, qx, A, B, img.z, img.valid, WALK, SNAP, GAP, K_SIGMA, options.noise_eps, float(noise[0]),
        float(noise[1]))
    return BoundaryVotes(len(py), int(n_valid), int(plus), int(minus))


def _share_pixels(A: np.ndarray, B: np.ndarray, box_a, box_b) -> bool:
    x0, y0 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    x1, y1 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    return x1 > x0 and y1 > y0 and bool((A[y0:y1, x0:x1] & B[y0:y1, x0:x1]).any())


def analyse(depth_m: np.ndarray, K: np.ndarray, masks: Sequence[np.ndarray], boxes: Sequence[Sequence[float]],
            config: Optional[PhysicalConfig] = None, geometry: Optional[FrameGeometry] = None,
            options: Options = Options()) -> PhysicalScene:
    """The physical scene graph of one frame by srm-v4 (arguments as :func:`srm3.analyse`; ``geometry`` must come
    from this module's :func:`frame_geometry` with the same options)."""
    if geometry is None:
        geometry = frame_geometry(depth_m, K, config, options)
    config = config or PhysicalConfig()
    timing = dict(geometry.timing_ms)
    lap = _stopwatch(timing)
    grid, up, source = geometry.grid, geometry.up, geometry.gravity_source
    noise = tuple(config.noise)
    mboxes = [mask_box(m) for m in masks]
    surfaces: List[Surface] = []
    regions = None
    forest: Optional[Forest] = None
    edges: List = [None] * len(masks)
    if up is not None:
        seg, segs = geometry.structure
        regions = region_map4(grid, [m[::2, ::2] for m in masks], boxes, seg, segs, options.slope_cores,
                              options.points == "core")
        index = RegionIndex(regions.labels, regions.core)
        surfaces = [segs[regions.surface_of[k]] for k in sorted(regions.surface_of)]
        walls = {rid for rid, s in regions.surface_of.items() if segs[s].kind == "V"}
        lap("regions")
        forest = support_forest(
            grid, regions.labels, index, up, config.camera_height_min, range(1, len(masks) + 1),
            ground_regions=lambda r, g, u, h: ground_plane_regions4(r, g, u, h, options.ground_consensus),
            solver=solver4(options, walls))
        edges = [forest.edges.get(i + 1) for i in range(len(masks))]
        lap("forest")
    rel_up = forest.up if forest is not None and options.floor_up else up
    axes = egocentric_axes(rel_up) if rel_up is not None else None
    mixed = mixed_cells(grid, noise) if options.points == "witness" else None
    objs = [object_points4(grid, m, b, axes, options.points, options.slope_cores, options.slope_visibility, noise,
                           mixed) for m, b in zip(masks, mboxes)]
    lap("objects")
    img = DepthImage(geometry.depth)
    occlusion, shared = {}, set()
    for i in range(len(masks)):
        for j in range(len(masks)):
            if i != j and boxes_within(mboxes[i], mboxes[j]):
                occlusion[(i, j)] = boundary_votes(img, masks[i], masks[j], mboxes[i], mboxes[j], options, noise)
                if options.overlap_unknown and _share_pixels(masks[i], masks[j], mboxes[i], mboxes[j]):
                    shared.add((i, j))
    lap("occlusion")
    rel = compute_relations4(objs, boxes, occlusion, edges, forest.ground if forest else set(), rel_up is not None,
                             options, shared, noise)
    lap("relations")
    return PhysicalScene(rel_up, source, objs, surfaces, regions, forest, occlusion, rel, timing)
