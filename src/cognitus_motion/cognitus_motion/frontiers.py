"""Frontier exploration (Yamauchi, 1997): where the known free space of the map meets the unknown, the robot goes
to see more.

On the occupancy grid of the map (``/map``, ``-1`` unknown, ``0..100`` occupancy), a frontier cell is a free cell
with an unknown 4-neighbour.  Frontier cells that touch (8-neighbourhood) form one frontier; a frontier smaller than
``min_cells`` is noise at the edge of a scan.  A frontier is looked at from a *view*: a known free cell the robot can
reach and turn on the spot in, as near the frontier as that allows (standoff viewpoints, as in FUEL, Zhou et al.
2021):

* the robot's centre passes where the nearest obstacle is at least ``passage`` away (its outline's inscribed
  radius), and the frontier's view is reached along such cells (the distance driven is measured along them, a
  shortest path on the grid, not as the crow flies; a frontier no view of which can be reached is left out);
* at the view, nothing occupied or unknown is nearer than ``clearance`` (the circle its outline sweeps turning on the
  spot, and the goal tolerance it stops within), so the look around there turns in space the map has seen free;
* the view sees the frontier: within ``view_range`` (the depth camera's range) and no occupied cell between them.

Frontiers are ranked by their size against the distance to their view (``size_weight`` cells are worth a metre).  A
frontier the robot has looked from, or could not reach, is set aside (``Explorer.aside``), so it does not try the
same unreachable gap, or look again from where it already looked, again and again; exploring is done when no
frontier is left.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

FREE_MAX = 25                   # occupancy at or below this is free (the mapper writes 0 for free)


@dataclass(frozen=True)
class Grid:
    data: np.ndarray            # rows x cols occupancy, -1 unknown
    resolution: float           # m per cell
    origin: Tuple[float, float] # map coordinates of cell (0, 0)'s corner

    def to_map(self, row: int, col: int) -> Tuple[float, float]:
        return (self.origin[0] + (col + 0.5) * self.resolution, self.origin[1] + (row + 0.5) * self.resolution)

    @classmethod
    def from_msg(cls, width: int, height: int, resolution: float, origin: Tuple[float, float],
                 data: Sequence[int]) -> "Grid":
        return cls(np.asarray(data, dtype=np.int16).reshape(height, width), float(resolution), origin)


@dataclass(frozen=True)
class Reach:
    """Where the robot can go on a grid: ``occupied`` cells, ``views`` (cells it reaches and has room to turn in,
    what a look is taken from), ``driven`` (m to every cell along the cells its centre can pass; infinite where it
    cannot reach) and the cell it starts from."""
    occupied: np.ndarray
    views: np.ndarray
    driven: np.ndarray
    start: Tuple[int, int]


@dataclass(frozen=True)
class Frontier:
    goal: Tuple[float, float]   # map coordinates of the frontier cell nearest its centre: what the robot looks at
    view: Tuple[float, float]   # map coordinates of the cell the robot looks from
    size: int                   # cells
    distance: float             # m the robot drives to the view, along the cells it can pass
    score: float

    @property
    def heading(self) -> float:
        """The heading at the view that faces the frontier."""
        return math.atan2(self.goal[1] - self.view[1], self.goal[0] - self.view[0])


def frontier_cells(grid: Grid) -> np.ndarray:
    """A boolean mask of the free cells with an unknown 4-neighbour."""
    d = grid.data
    free = (d >= 0) & (d <= FREE_MAX)
    unknown = d < 0
    near = np.zeros_like(unknown)
    near[1:, :] |= unknown[:-1, :]
    near[:-1, :] |= unknown[1:, :]
    near[:, 1:] |= unknown[:, :-1]
    near[:, :-1] |= unknown[:, 1:]
    return free & near


def _components(mask: np.ndarray) -> List[np.ndarray]:
    """The 8-connected groups of ``mask`` as arrays of (row, col)."""
    seen = np.zeros_like(mask)
    rows, cols = mask.shape
    groups = []
    for r0, c0 in zip(*np.nonzero(mask)):
        if seen[r0, c0]:
            continue
        stack, cells = [(r0, c0)], []
        seen[r0, c0] = True
        while stack:
            r, c = stack.pop()
            cells.append((r, c))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < rows and 0 <= cc < cols and mask[rr, cc] and not seen[rr, cc]:
                        seen[rr, cc] = True
                        stack.append((rr, cc))
        groups.append(np.array(cells))
    return groups


def _line_clear(blocked: np.ndarray, a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    """Whether no ``blocked`` cell lies on the grid line from cell ``a`` to cell ``b`` (both ends excluded)."""
    n = max(abs(b[0] - a[0]), abs(b[1] - a[1]))
    for k in range(1, n):
        r = a[0] + round((b[0] - a[0]) * k / n)
        c = a[1] + round((b[1] - a[1]) * k / n)
        if blocked[r, c]:
            return False
    return True


def _driven(passable: np.ndarray, start: Tuple[int, int], resolution: float) -> np.ndarray:
    """The distance (m) from ``start`` to every cell along ``passable`` cells (8-neighbours, diagonals sqrt 2 long);
    infinite where it cannot be reached."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    rows, cols = passable.shape
    index = np.arange(rows * cols).reshape(rows, cols)
    a, b, w = [], [], []
    for dr, dc, length in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, math.sqrt(2.0)), (1, -1, math.sqrt(2.0))):
        r0, r1 = 0, rows - dr
        c0, c1 = max(0, -dc), cols - max(0, dc)
        both = passable[r0:r1, c0:c1] & passable[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
        a.append(index[r0:r1, c0:c1][both])
        b.append(index[r0 + dr:r1 + dr, c0 + dc:c1 + dc][both])
        w.append(np.full(int(both.sum()), length * resolution))
    graph = coo_matrix((np.concatenate(w), (np.concatenate(a), np.concatenate(b))), shape=(rows * cols,) * 2)
    return dijkstra(graph.tocsr(), directed=False, indices=start[0] * cols + start[1]).reshape(rows, cols)


@dataclass
class Explorer:
    passage: float = 0.1                # m: the robot's centre passes cells at least this far from an obstacle
    clearance: float = 0.25             # m from a view to anything occupied or unknown: room to turn there
    view_range: float = 3.0             # m: a frontier is looked at from no farther than this
    min_cells: int = 6                  # a frontier smaller than this (30 cm at 5 cm cells) is scan noise
    size_weight: float = 20.0           # cells worth one metre of distance
    aside_radius: float = 0.4           # m around a frontier set aside no frontier is chosen again
    aside: List[Tuple[float, float]] = field(default_factory=list)
    placed: bool = True                 # the last search found the robot on free space of the grid

    @classmethod
    def for_robot(cls, robot, turns_in_place: bool, goal_tolerance: float) -> "Explorer":
        """An explorer for ``robot``'s outline (a base that turns in place needs the circle its outline sweeps at a
        view, one steered like a car its inscribed radius), the goal tolerance Nav2 stops within, and its depth
        camera's range."""
        fp = robot.footprint
        inscribed = min(fp.front, fp.rear, fp.half_width)
        room = fp.radius if turns_in_place else inscribed
        view = robot.camera.max_range if robot.camera is not None and robot.camera.max_range > 0 else 3.0
        return cls(passage=inscribed, clearance=room + goal_tolerance, view_range=view)

    def reach(self, grid: Grid, robot: Tuple[float, float], blocked: Optional[np.ndarray] = None) -> Optional[Reach]:
        """Where the robot at ``robot`` can go on ``grid`` and look from (None, and ``placed`` false, when it is not
        on the grid's free space); ``blocked``: cells of the grid's shape the robot must not enter although the map
        has them free (what only the depth camera sees, a drop's keepout), which do not hide what is behind them."""
        from scipy.ndimage import distance_transform_edt
        d, res = grid.data, grid.resolution
        free = (d >= 0) & (d <= FREE_MAX)
        occupied = d > FREE_MAX
        obstacle = occupied if blocked is None else occupied | blocked
        # distances (m) between cell centres; an obstacle cell reaches half a cell towards its neighbour
        to_occupied = distance_transform_edt(~obstacle) * res - 0.5 * res
        to_anything = distance_transform_edt(free & ~obstacle) * res - 0.5 * res       # an obstacle or unknown
        passable = free & (to_occupied >= self.passage)
        start = self._start(grid, passable, robot)
        self.placed = start is not None
        if start is None:
            return None
        driven = _driven(passable, start, res)
        views = passable & (to_anything >= self.clearance) & np.isfinite(driven)
        return Reach(occupied, views, driven, start)

    def frontiers(self, grid: Grid, robot: Tuple[float, float], reach: Optional[Reach] = None,
                  blocked: Optional[np.ndarray] = None) -> List[Frontier]:
        """The frontiers of ``grid`` worth going to, best first, each with the view it is looked at from (``reach``:
        where the robot can go, when it is known already; else found with ``blocked``, as :meth:`reach`)."""
        reach = reach or self.reach(grid, robot, blocked)
        if reach is None:
            return []
        occupied, driven, res = reach.occupied, reach.driven, grid.resolution
        view_cells = np.argwhere(reach.views)
        out = []
        for cells in _components(frontier_cells(grid)):
            if len(cells) < self.min_cells:
                continue
            centre = cells.mean(axis=0)
            target = cells[np.argmin(((cells - centre) ** 2).sum(axis=1))]
            goal = grid.to_map(int(target[0]), int(target[1]))
            if any(math.dist(goal, f) < self.aside_radius for f in self.aside) or not len(view_cells):
                continue
            span = np.hypot(*(view_cells - target).T) * res
            for k in np.argsort(span):                  # the nearest view that sees it
                if span[k] > self.view_range:
                    break
                cell = (int(view_cells[k][0]), int(view_cells[k][1]))
                if _line_clear(occupied, cell, (int(target[0]), int(target[1]))):
                    distance = float(driven[cell])
                    out.append(Frontier(goal, grid.to_map(*cell), len(cells), distance,
                                        len(cells) / self.size_weight - distance))
                    break
        return sorted(out, key=lambda f: -f.score)

    def _start(self, grid: Grid, passable: np.ndarray, robot: Tuple[float, float]) -> Optional[Tuple[int, int]]:
        """The cell the robot is in, or the nearest one its centre can pass within its clearance (it may stand
        closer to something than it would choose to pass)."""
        rows, cols = passable.shape
        c = int(math.floor((robot[0] - grid.origin[0]) / grid.resolution))
        r = int(math.floor((robot[1] - grid.origin[1]) / grid.resolution))
        reach = int(math.ceil(self.clearance / grid.resolution))
        best = None
        for rr in range(max(0, r - reach), min(rows, r + reach + 1)):
            for cc in range(max(0, c - reach), min(cols, c + reach + 1)):
                if passable[rr, cc] and (best is None or (rr - r) ** 2 + (cc - c) ** 2 < best[0]):
                    best = ((rr - r) ** 2 + (cc - c) ** 2, (rr, cc))
        return None if best is None else best[1]

    def best(self, grid: Grid, robot: Tuple[float, float], blocked: Optional[np.ndarray] = None
             ) -> Optional[Frontier]:
        found = self.frontiers(grid, robot, blocked=blocked)
        return found[0] if found else None

    def set_aside(self, goal: Tuple[float, float]) -> None:
        """A frontier the robot has looked from or could not reach: not chosen again."""
        self.aside.append(goal)
