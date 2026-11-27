"""Where the floor ends, seen by the depth camera: a step down, a stair, the edge of a platform.

A 2D lidar scans a plane above the floor and cannot see a drop; costmaps and the collision monitor see only what
stands up.  The depth camera sees the floor: with its measured mount (the up direction in the optical frame and its
height above the floor, ``cognitus_spatial.mount``) a pixel whose point lies more than ``drop`` below the floor plane
looks past an edge.  The edge is where that pixel's ray would have met the floor, at the latest; it is given as
points on the floor, which the drop node publishes as obstacles so that planning and the collision monitor keep the
robot away from it.

Depth cameras read some pixels far beyond the surface they look at (reflections, "flying pixels"), and the floor is
noisy: a drop counts only

* within ``max_range`` of the camera (where its depth tells a drop from the floor's noise and the mount's tilt), from
  readings within the camera's trusted depth (``max_depth``: farther ones are noisier than a step is deep);
* where the floor is not seen going on beyond it in the same image column (a real edge ends the floor there): going
  on along the ground, its points spread ahead by more than the depth noise lets a vertical surface's spread
  (``noise``: the camera's measured law); a wall, a bannister or a box beyond the gap crosses the floor's height in
  a band of points at one distance, which is no floor;
* with ``min_support`` points in a ``cell`` (a speckle is one or two).

The camera sees an edge only from what lies below it: a deep drop whose lower floor is beyond the camera's range
(a stairwell seen from 0.18 m above the floor: its rays meet the lower floor 7-15 m away) returns nothing, and a
missing return is no evidence (on the LIMO Pro's wooden floor 21-24 % of the floor's pixels within 1.2 m and 56-61 %
between 1.2 and 2 m return nothing, measured 2026-10-10): such drops need dedicated floor sensors.

An edge leaves the camera's view as the robot comes near it (the camera sees the floor only from about half a metre
ahead), and the costmaps' voxels decay and are cleared by Nav2's recoveries, so the edges seen during a run are also
remembered (:class:`DropMemory`, in the odometry's frame, which does not jump when the robot recognises its place):
a cell seen as an edge in ``confirm`` depth images becomes a keepout cell, grown by the circle the robot's outline
sweeps so that no part of the robot can stand over it (:func:`keepout`), and the cells are given to both costmaps as a
Nav2 keepout filter mask in the map.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class DropConfig:
    drop: float = 0.06              # m below the floor plane: the floor has ended (a threshold is a few centimetres)
    min_range: float = 0.35         # m: the camera's own minimum range (nearer readings are its artefacts)
    max_depth: float = 3.0          # m: the farthest reading trusted (the robot profile's camera range)
    max_range: float = 2.0          # m ahead within which a drop is trusted
    min_support: int = 3            # points in a cell before they count
    cell: float = 0.05              # m
    noise: Tuple[float, float] = (0.0011, 0.0016)   # depth std a + b z^2 (m): the mount's measured law (this default
                                                    # is cognitus_spatial.mount's structured-light one)


def drop_edges(depth_m: np.ndarray, K: np.ndarray, up: np.ndarray, height: float,
               config: DropConfig = DropConfig()) -> np.ndarray:
    """The edges of drops as floor points ``(ahead, left)`` in metres from the camera, laid on the floor (``N x 2``).
    ``depth_m``: metres along the optical axis, 0 or NaN where not measured; ``K``: the camera matrix of this image;
    ``up``: the unit up vector in the optical frame; ``height``: the camera's height above the floor."""
    cfg = config
    d = np.asarray(depth_m, dtype=np.float32)
    h, w = d.shape
    v, u = np.mgrid[0:h, 0:w]
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((h, w))], axis=-1)
    up = np.asarray(up, dtype=float) / np.linalg.norm(up)
    forward = np.array([0.0, 0.0, 1.0]) - up[2] * up                  # the optical axis laid on the floor
    forward /= np.linalg.norm(forward)
    left = np.cross(up, forward)

    valid = np.isfinite(d) & (d >= cfg.min_range) & (d <= cfg.max_depth)
    above = height + (ray * np.where(valid, d, 0.0)[..., None]) @ up  # each point's height above the floor
    down = -(ray @ up)                                                 # > 0 for rays that point at the floor
    with np.errstate(divide="ignore", invalid="ignore"):              # rays above the horizon never meet it
        t = np.where(down > 1e-6, height / down, np.inf)
        floor_ahead = t * (ray @ forward)
        floor_side = t * (ray @ left)
    # the edge lies between this ray and the next nearer sampled one: the nearer is taken (coarse far ahead)
    edge = np.minimum(floor_ahead, np.concatenate([floor_ahead[1:], floor_ahead[-1:]]))
    drop = valid & (above < -cfg.drop) & (edge > 0) & (edge <= cfg.max_range)
    floor = valid & (np.abs(above) < cfg.drop / 2)
    # per column, the floor beyond each pixel (the rows above it): how far its points spread ahead along the ground;
    # beyond the range of a few dozen readings of one surface standing at its nearest point (6 sigma there) it is
    # floor going on, and no edge is there
    ahead = np.where(floor, (ray * np.where(valid, d, 0.0)[..., None]) @ forward, np.nan)
    none = np.full((1, w), np.nan)
    farthest = np.vstack([none, np.fmax.accumulate(ahead, axis=0)[:-1]])
    nearest = np.vstack([none, np.fmin.accumulate(ahead, axis=0)[:-1]])
    a, b = cfg.noise
    with np.errstate(invalid="ignore"):
        goes_on = farthest - nearest > 6.0 * (a + b * nearest ** 2)
    drop &= ~goes_on
    return supported(np.stack([edge[drop], floor_side[drop]], axis=1), cfg.min_support, cfg.cell)


def supported(points: np.ndarray, support: int, cell: float) -> np.ndarray:
    """The points with at least ``support`` points in their ``cell`` (an isolated speckle is no edge)."""
    if len(points) < support:
        return np.zeros((0, 2))
    _, index, counts = np.unique(np.floor(points / cell).astype(np.int64), axis=0, return_inverse=True,
                                 return_counts=True)
    return points[counts[index.reshape(-1)] >= support]


@dataclass
class DropMemory:
    """The edges of drops seen during a run, in cells (``resolution`` m) of the frame they are kept in; a cell counts
    once it was an edge in ``confirm`` depth images (a flicker of the drop test is not remembered)."""

    resolution: float = 0.05
    confirm: int = 3
    hits: Dict[Tuple[int, int], int] = field(default_factory=dict)

    def add(self, points: np.ndarray) -> bool:
        """Edge points ``(x, y)`` from one depth image; True when a cell became a remembered edge."""
        if len(points) == 0:
            return False
        new = False
        for cell in {(int(c[0]), int(c[1])) for c in np.floor(np.asarray(points)[:, :2] / self.resolution)}:
            count = self.hits.get(cell, 0) + 1
            self.hits[cell] = count
            new |= count == self.confirm
        return new

    @property
    def edges(self) -> np.ndarray:
        """The remembered edge cells as ``(x, y)`` of their centres in the frame they are kept in."""
        cells = [c for c, n in self.hits.items() if n >= self.confirm]
        return (np.array(cells, dtype=float).reshape(-1, 2) + 0.5) * self.resolution


def keepout(points: np.ndarray, resolution: float, grow: float) -> Optional[Tuple[np.ndarray, Tuple[float, float]]]:
    """The keepout mask of edge ``points`` (``(x, y)`` in the mask's frame): ``(grid, origin)``, ``grid`` rows x cols
    of ``resolution`` with 100 within ``grow`` metres of an edge and -1 elsewhere (a Nav2 filter mask: unknown cells
    are left alone), ``origin`` the coordinates of cell (0, 0)'s corner; None without an edge."""
    if len(points) == 0:
        return None
    edges = np.floor(np.asarray(points, dtype=float)[:, :2] / resolution).astype(np.int64)
    r = int(np.ceil(grow / resolution))
    low = edges.min(axis=0) - r
    size = edges.max(axis=0) - low + r + 1
    grid = np.full((int(size[1]), int(size[0])), -1, dtype=np.int8)
    dx, dy = np.mgrid[-r:r + 1, -r:r + 1]
    disc = np.stack([dx[dx ** 2 + dy ** 2 <= r * r], dy[dx ** 2 + dy ** 2 <= r * r]], axis=1)
    cells = (edges[:, None, :] - low + disc[None, :, :]).reshape(-1, 2)
    grid[cells[:, 1], cells[:, 0]] = 100
    return grid, (float(low[0] * resolution), float(low[1] * resolution))
