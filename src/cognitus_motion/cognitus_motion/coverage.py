"""What the camera has seen of a place, and where to look from next.

:class:`SeenMap` is a grid aligned with the map's occupancy grid that marks each cell the camera has seen: every
frame perception measured is cast into it from the camera's pose at that frame's time, with rays across the camera's
horizontal field of view from its minimum to its maximum depth range, each ending at the first occupied cell (which
it marks seen: the surface; :func:`cast`).  Only a cell the map knows can be seen: a ray crossing cells the map does
not know yet marks them *looked at* (the camera faced them, but what is there is not known: no view is chosen for
them while the map still does not know them), never seen.  The cells that count are the *observable* ones
(:func:`observable`): the floor (the map's known free cells) and the :func:`surfaces` (occupied cells facing it:
walls and furniture, where what is in a place stands); the place is covered as far as the lower of the two shares
seen (:meth:`SeenMap.coverage`).

:class:`Planner` chooses the next view (next-best view): among the cells the robot can reach and turn in
(:meth:`frontiers.Explorer.reach`), sampled on a lattice, the one that would show the most unseen per second spent
getting there and turning: the area of unseen floor and of unknown space within the camera's range, and of unseen
surfaces the face the camera's view holds of them, cast from where the camera sits on the base.  The turn a view
needs is the smallest arc holding the bearings of what it would show (:func:`arc`): none when the camera's view holds
it, else one sweep on the spot.  Exploring is done when nothing reachable would show ``min_gain`` any more.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .frontiers import FREE_MAX, Explorer, Grid


@dataclass(frozen=True)
class Camera:
    """The depth camera as exploring needs it: horizontal and vertical field of view (rad), depth range (m), and
    where it sits on the base (``x`` forward, ``y`` left of the base's centre, ``z`` above the floor, m; ``yaw`` of
    its optical axis, rad)."""

    hfov: float
    min_range: float
    max_range: float
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    z: float = 0.0
    vfov: float = 0.0

    @classmethod
    def from_profile(cls, robot) -> Optional["Camera"]:
        """The robot profile's depth camera (``camera: fov_deg, min_range, max_range``, its mount), or None."""
        cam = robot.camera
        if cam is None or cam.max_range <= 0.0 or cam.fov_deg[0] <= 0.0:
            return None
        return cls(math.radians(cam.fov_deg[0]), cam.min_range, cam.max_range, cam.x, cam.y, cam.yaw, cam.z,
                   math.radians(cam.fov_deg[1]))

    def on(self, x: float, y: float, heading) -> Tuple:
        """The camera's place and optical axis for the base at ``(x, y)`` facing ``heading`` (scalar or array)."""
        c, s = np.cos(heading), np.sin(heading)
        return x + c * self.x - s * self.y, y + s * self.x + c * self.y, heading + self.yaw

    def face(self, distance):
        """How much of an upright surface (m, floor up) the camera's view holds at ``distance`` (m): its vertical
        view, level, from its height down to the floor and up as far."""
        reach = np.asarray(distance) * math.tan(self.vfov / 2)
        return np.minimum(self.z, reach) + reach


def observable(grid: Grid) -> np.ndarray:
    """The cells the camera has to see: known free cells (the floor) and :func:`surfaces`."""
    d = grid.data
    return ((d >= 0) & (d <= FREE_MAX)) | surfaces(grid)


def surfaces(grid: Grid) -> np.ndarray:
    """Occupied cells with a free 4-neighbour: walls and furniture facing the floor, where things stand and hang."""
    d = grid.data
    free = (d >= 0) & (d <= FREE_MAX)
    facing = np.zeros_like(free)
    facing[1:, :] |= free[:-1, :]
    facing[:-1, :] |= free[1:, :]
    facing[:, 1:] |= free[:, :-1]
    facing[:, :-1] |= free[:, 1:]
    return (d > FREE_MAX) & facing


def cast(grid: Grid, x, y, angles: np.ndarray, near: float, far: float) -> Tuple[np.ndarray, np.ndarray]:
    """The cells rays from map point ``(x, y)`` (or one point a ray: arrays like ``angles``) along ``angles`` see from
    ``near`` to ``far`` metres: (flat cell indices, the angle of the ray each came from; a cell may come more than
    once).  A ray is followed from its start (:func:`_ends`), so a wall nearer than ``near`` blocks it too."""
    d, res = grid.data, grid.resolution
    rows, cols = d.shape
    steps = np.arange(0.0, far + 1e-9, STEP * res)
    if not len(steps) or not len(angles):
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    x = np.broadcast_to(np.asarray(x, dtype=float), angles.shape)[:, None]
    y = np.broadcast_to(np.asarray(y, dtype=float), angles.shape)[:, None]
    c = np.floor((x + np.outer(np.cos(angles), steps) - grid.origin[0]) / res).astype(np.int64)
    r = np.floor((y + np.outer(np.sin(angles), steps) - grid.origin[1]) / res).astype(np.int64)
    inside = (r >= 0) & (r < rows) & (c >= 0) & (c < cols)

    def occupied_at(rr, cc):
        ok = (rr >= 0) & (rr < rows) & (cc >= 0) & (cc < cols)
        out = np.zeros(rr.shape, dtype=bool)
        out[ok] = d[rr[ok], cc[ok]] > FREE_MAX
        return out

    corner = np.zeros(r.shape, dtype=bool)
    diagonal = (r[:, 1:] != r[:, :-1]) & (c[:, 1:] != c[:, :-1])
    corner[:, 1:] = diagonal & (occupied_at(r[:, :-1], c[:, 1:]) | occupied_at(r[:, 1:], c[:, :-1]))
    occupied = occupied_at(r, c)
    keep = _ends(occupied, ~inside, corner & ~occupied) & (steps >= near)[None, :]
    return (r * cols + c)[keep], np.repeat(angles, keep.sum(axis=1))


# rays are followed half a cell at a time: a step then moves at most one row and one column, and a step that moves both
# (past a cell's corner) passes through one of the two cells beside it
STEP = 0.5


def _ends(occupied: np.ndarray, outside: np.ndarray, corner: np.ndarray) -> np.ndarray:
    """What each ray sees along its samples (the last axis): every sample up to and with its first occupied one (the
    surface, also when the ray steps onto it past a corner), none from a step past the corner of an occupied cell
    onto a free one on (the ray passed through that cell, or squeezed between two that touch at a corner: a wall one
    cell thick on the diagonal), none from the first outside the grid on (``corner``: such steps onto free cells)."""
    n = occupied.shape[-1]
    first = lambda a: np.where(a.any(axis=-1), a.argmax(axis=-1), n)  # noqa: E731
    upto = np.minimum(np.minimum(first(occupied) + 1, first(corner)), first(outside))
    return np.arange(n) < upto[..., None]


class SeenMap:
    """The cells of the map the camera has seen, kept aligned with a map that grows and moves."""

    def __init__(self):
        self.seen: Optional[np.ndarray] = None          # known cells the camera has seen
        self.looked: Optional[np.ndarray] = None        # unknown cells it has faced
        self.resolution = 0.0
        self.origin = (0.0, 0.0)

    def copy(self) -> "SeenMap":
        """A copy that frames taken meanwhile do not change (what a view is chosen on)."""
        out = SeenMap()
        out.seen = None if self.seen is None else self.seen.copy()
        out.looked = None if self.looked is None else self.looked.copy()
        out.resolution, out.origin = self.resolution, self.origin
        return out

    def fit(self, grid: Grid) -> None:
        """Align with ``grid`` (its size and origin change as the map grows): what was seen stays where it was."""
        if self.seen is not None and self.seen.shape == grid.data.shape and self.origin == grid.origin \
                and self.resolution == grid.resolution:
            return
        self.seen, self.looked = (self._moved(old, grid) for old in (self.seen, self.looked))
        self.origin, self.resolution = grid.origin, grid.resolution

    def _moved(self, old: Optional[np.ndarray], grid: Grid) -> np.ndarray:
        new = np.zeros(grid.data.shape, dtype=bool)
        if old is not None and self.resolution == grid.resolution:
            dr = int(round((self.origin[1] - grid.origin[1]) / grid.resolution))
            dc = int(round((self.origin[0] - grid.origin[0]) / grid.resolution))
            rows, cols = old.shape
            r0, c0 = max(0, dr), max(0, dc)
            r1, c1 = min(new.shape[0], dr + rows), min(new.shape[1], dc + cols)
            if r1 > r0 and c1 > c0:
                new[r0:r1, c0:c1] = old[r0 - dr:r1 - dr, c0 - dc:c1 - dc]
        return new

    def look(self, grid: Grid, pose: Tuple[float, float, float], camera: Camera) -> None:
        """A frame perception measured, the camera at map ``pose`` (x, y, heading of its optical axis)."""
        self.fit(grid)
        step = grid.resolution / camera.max_range               # a cell apart at the far end: no gaps between rays
        angles = pose[2] + np.arange(-camera.hfov / 2, camera.hfov / 2 + 1e-9, step)
        cells, _ = cast(grid, pose[0], pose[1], angles, camera.min_range, camera.max_range)
        known = grid.data.ravel()[cells] >= 0
        self.seen.ravel()[cells[known]] = True
        self.looked.ravel()[cells[~known]] = True

    def coverage(self, grid: Grid) -> float:
        """How much of the place the camera has seen: the lower of the shares of its floor and of its surfaces seen
        (the surfaces are a few cells against a floor of many, and what stands in a place stands by them; 1.0 for a
        part the grid has none of)."""
        self.fit(grid)
        d = grid.data
        shares = []
        for part in ((d >= 0) & (d <= FREE_MAX), surfaces(grid)):
            total = int(part.sum())
            shares.append(1.0 if total == 0 else float((part & self.seen).sum()) / total)
        return min(shares)


def arc(bearings: np.ndarray) -> Tuple[float, float]:
    """The smallest arc of the circle that holds every one of ``bearings`` (rad): (its start, its width), counter-
    clockwise from the start."""
    b = np.sort(np.mod(bearings, 2 * math.pi))
    if b.size == 0:
        return 0.0, 0.0
    gaps = np.diff(np.concatenate([b, [b[0] + 2 * math.pi]]))
    k = int(np.argmax(gaps))                                    # the largest gap is what the arc leaves out
    start = b[(k + 1) % b.size]
    return float(start), float(2 * math.pi - gaps[k])


@dataclass(frozen=True)
class View:
    """Where to look from next: the base's place and the heading to face there, the turn on the spot after arriving
    (rad, counter-clockwise; 0: stand and look), what it would show (m^2), the metres driven to it, and the seconds
    it costs; ``here``: it is where the robot stands (within Nav2's goal tolerance), reached by a turn on the spot."""

    position: Tuple[float, float]
    heading: float
    sweep: float
    gain: float
    travel: float
    seconds: float
    here: bool = False


def _wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


@dataclass
class Planner:
    """Next-best view.  The robot drives at ``speed`` (m/s), turns to a heading at ``turn_rate`` (rad/s) and sweeps
    at ``look_rate`` (rad/s, slow enough for perception); ``settle_s`` per view is its stop and one measured frame;
    Nav2 stops within ``tolerance`` (m, rad) of a goal.  ``min_gain`` (m^2) is what a view must show to be worth it.
    A base that does not turn in place (``turns_in_place`` false) looks only along the heading it arrives with.

    Candidates are the reachable views (:meth:`frontiers.Explorer.reach`) on a lattice of Nav2's goal tolerance
    circle (views nearer than that cannot be told apart: Nav2 stops anywhere within it), where the robot stands, and
    each frontier's view.  They are judged best first by a bound (every wanted cell within the camera's reach of the
    view, against the time to drive there): a candidate whose bound cannot beat the best judged so far is not cast."""

    explorer: Explorer
    camera: Camera
    speed: float
    turn_rate: float
    look_rate: float
    settle_s: float
    tolerance: Tuple[float, float]
    min_gain: float
    turns_in_place: bool = True
    aside: List[Tuple[float, float]] = field(default_factory=list)   # views set aside: looked from or not reached

    def best(self, grid: Grid, seen: SeenMap, robot: Tuple[float, float, float], reach, frontiers) -> Optional[View]:
        """The view with the most unseen per second (``reach`` and ``frontiers``: the explorer's, for ``robot``'s
        place on ``grid``), or None when nothing the robot can reach shows ``min_gain``."""
        if reach is None:
            return None
        seen.fit(grid)
        res = grid.resolution
        # unseen observable cells, and unknown ones not faced yet (seeing them reveals the place; one faced that the
        # map still does not know, glass or a gap the lidar misses, is not worth another view)
        wanted = (observable(grid) & ~seen.seen) | ((grid.data < 0) & ~seen.looked)
        step = max(1, int(round(2.0 * self.tolerance[0] / res)))
        cells = np.argwhere(reach.views)
        cells = cells[(cells[:, 0] % step == 0) & (cells[:, 1] % step == 0)]
        extra = [reach.start] if reach.views[reach.start] else []          # where it stands
        for frontier in frontiers:                                         # each frontier's view, placed exactly
            fx, fy = frontier.view
            extra.append((int((fy - grid.origin[1]) / res), int((fx - grid.origin[0]) / res)))
        if extra:
            cells = np.vstack([cells, np.array(extra, dtype=cells.dtype).reshape(-1, 2)])
        if not len(cells):
            return None
        fan = _Fan(self.camera, res, grid.data.shape)
        bound = self._bound(grid, wanted, cells, fan)
        travel = reach.driven[cells[:, 0], cells[:, 1]]
        quickest = travel / self.speed + self.settle_s
        order = np.argsort(-(bound / quickest))
        occupied, wanted = fan.padded(grid.data > FREE_MAX, wanted)
        best: Optional[View] = None
        for at in range(0, order.size, BATCH):
            batch = [k for k in order[at:at + BATCH] if bound[k] >= self.min_gain and not self._aside(grid, cells[k])]
            if best is not None and bound[order[at]] / quickest[order[at]] <= best.gain / best.seconds:
                break                                                     # in the bound's order: none later is better
            if not batch:
                continue
            seen_by_ray = fan.gains(occupied, wanted, cells[batch])
            for k, gains in zip(batch, seen_by_ray):
                view = self._view(grid, robot, cells[k], float(travel[k]), gains, fan.rays)
                if view is not None and (best is None or view.gain / view.seconds > best.gain / best.seconds):
                    best = view
        return best

    @staticmethod
    def _bound(grid: Grid, wanted: np.ndarray, cells: np.ndarray, fan: "_Fan") -> np.ndarray:
        """At least what each view at ``cells`` could show (m^2): every wanted cell in the square its fan reaches,
        a floor or unknown one by the most a cell of the floor adds, a surface by the most a surface cell adds."""
        rows, cols = wanted.shape
        span = fan.pad
        r0, r1 = np.clip(cells[:, 0] - span, 0, rows), np.clip(cells[:, 0] + span + 1, 0, rows)
        c0, c1 = np.clip(cells[:, 1] - span, 0, cols), np.clip(cells[:, 1] + span + 1, 0, cols)
        upright = wanted & (grid.data > FREE_MAX)
        bound = np.zeros(len(cells))
        for part, each in ((wanted & ~upright, fan.most_floor), (upright, fan.most_face)):
            total = np.pad(part.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
            bound += (total[r1, c1] - total[r0, c1] - total[r1, c0] + total[r0, c0]) * each
        return bound

    def _aside(self, grid: Grid, cell) -> bool:
        """Within the camera's minimum range of a view set aside: from there the camera sees what it saw from that
        one (it sees nothing nearer, and what is beyond moves by less than that)."""
        x, y = grid.to_map(int(cell[0]), int(cell[1]))
        return any(math.dist((x, y), a) < self.camera.min_range for a in self.aside)

    def _view(self, grid: Grid, robot, cell, travel: float, gains: np.ndarray, rays: np.ndarray) -> Optional[View]:
        """The view at ``cell`` from what each ray of its fan would show (``gains``, m^2): the heading and sweep it
        needs, and what it costs."""
        total = float(gains.sum())
        if total < self.min_gain:
            return None
        view = self.camera.hfov - 2.0 * self.tolerance[1]                  # held for sure: Nav2 stops within its yaw
        start, width = arc(rays[gains > 0.0])                              # the camera's headings that show it
        if width <= view:                                                 # the camera's view holds it all
            gain, facing, sweep = total, start + width / 2, 0.0
        elif not self.turns_in_place:                                     # only what one heading shows
            gain, facing = _best_window(rays, gains, view)
            sweep = 0.0
        else:                                                             # one sweep: its first frame at the start
            gain, facing, sweep = total, start + view / 2, width - view
        if gain < self.min_gain:
            return None
        x, y = grid.to_map(int(cell[0]), int(cell[1]))
        heading = float(_wrap(facing - self.camera.yaw))
        here = travel <= self.tolerance[0] and math.dist((x, y), robot[:2]) <= self.tolerance[0] and \
            self.turns_in_place
        if here:                                                          # a turn on the spot to face it
            turn = abs(float(_wrap(heading - robot[2])))
        else:                                                             # Nav2 turns onto its path, then to the
            along = math.atan2(y - robot[1], x - robot[0])                # heading at the end of it
            turn = abs(float(_wrap(along - robot[2]))) + abs(float(_wrap(heading - along)))
        seconds = travel / self.speed + turn / self.turn_rate + sweep / self.look_rate + self.settle_s
        return View((x, y), heading, sweep, gain, travel, seconds, here)

    def set_aside(self, position: Tuple[float, float]) -> None:
        """A view looked from or not reached: not chosen again."""
        self.aside.append(position)


def _best_window(rays: np.ndarray, gains: np.ndarray, width: float) -> Tuple[float, float]:
    """The most of ``gains`` (one per ray, the rays evenly round the circle from 0) a window ``width`` wide holds,
    and the window's centre."""
    n = int(round(width / (rays[1] - rays[0]))) if rays.size > 1 else 1
    summed = np.concatenate([[0.0], np.cumsum(np.concatenate([gains, gains[:n]]))])
    windows = summed[n:n + gains.size] - summed[:gains.size]
    k = int(np.argmax(windows))
    return float(windows[k]), float(rays[k] + width / 2)


BATCH = 16                      # views judged at once (a batch's samples: about 6 MB of indices)


class _Fan:
    """The camera's rays all round a view at a cell's centre, as cell offsets every such view shares (the camera's
    place on the base turns with its heading): what :func:`cast` follows for one view, for a batch of views at once.
    Each sample of the floor (or of unknown space) stands for the area of the ring sector around it, and the surface
    a ray ends at for the face of it the ray's width holds as high as the camera sees there, so what a ray sees adds
    up to an area (m^2)."""

    def __init__(self, camera: Camera, res: float, shape: Tuple[int, int]):
        self.rays = np.arange(0.0, 2 * math.pi, res / camera.max_range)   # a cell apart at the far end
        steps = np.arange(0.0, camera.max_range + 1e-9, STEP * res)
        mx, my, _ = camera.on(0.0, 0.0, self.rays - camera.yaw)
        dr = np.floor((0.5 * res + my[:, None] + np.outer(np.sin(self.rays), steps)) / res).astype(np.int64)
        dc = np.floor((0.5 * res + mx[:, None] + np.outer(np.cos(self.rays), steps)) / res).astype(np.int64)
        self.pad = int(max(np.abs(dr).max(), np.abs(dc).max())) + 1
        self.width = shape[1] + 2 * self.pad
        self.offsets = dr * self.width + dc
        diagonal = np.zeros(dr.shape, dtype=bool)
        diagonal[:, 1:] = (dr[:, 1:] != dr[:, :-1]) & (dc[:, 1:] != dc[:, :-1])
        self.diagonal = np.flatnonzero(diagonal)
        before_r, before_c = np.roll(dr, 1, axis=1), np.roll(dc, 1, axis=1)
        self.beside = ((before_r * self.width + dc).ravel()[self.diagonal],
                       (dr * self.width + before_c).ravel()[self.diagonal])
        width = steps * (self.rays[1] - self.rays[0]) * (steps >= camera.min_range)
        self.area = width * STEP * res
        self.face = width * camera.face(steps)
        # the most one cell can add to a view's gain, for the bound: every sample of the floor in it, and of a
        # surface the face of the largest sample in it of every ray (a ray ends at one surface sample)
        cell = (self.offsets + self.pad * (self.width + 1)).ravel()              # >= 0, one index a cell
        self.most_floor = float(np.bincount(cell, weights=np.broadcast_to(self.area, dr.shape).ravel()).max())
        ray = np.repeat(np.arange(len(self.rays)), len(steps))
        face = np.broadcast_to(self.face, dr.shape).ravel()
        order = np.lexsort((face, ray, cell))                                     # by cell, ray, then face
        last = np.ones(order.size, dtype=bool)
        last[:-1] = (cell[order][1:] != cell[order][:-1]) | (ray[order][1:] != ray[order][:-1])
        self.most_face = float(np.bincount(cell[order][last], weights=face[order][last]).max())

    def padded(self, occupied: np.ndarray, wanted: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The grid's occupied (1) and outside (2) cells, and its wanted ones, with a border no ray leaves."""
        p = self.pad
        state = np.full((occupied.shape[0] + 2 * p, self.width), 2, dtype=np.uint8)
        state[p:-p, p:-p] = occupied
        want = np.zeros(state.shape, dtype=bool)
        want[p:-p, p:-p] = wanted
        return state.ravel(), want.ravel()

    def gains(self, state: np.ndarray, wanted: np.ndarray, cells: np.ndarray) -> np.ndarray:
        """(views, rays): the wanted area each ray sees from each view at ``cells`` (rows, columns of the grid)."""
        base = ((cells[:, 0] + self.pad) * self.width + cells[:, 1] + self.pad)[:, None]
        at = base[:, :, None] + self.offsets[None]
        here = state[at]
        corner = np.zeros(at.shape, dtype=bool).reshape(len(cells), -1)
        corner[:, self.diagonal] = (state[base + self.beside[0]] == 1) | (state[base + self.beside[1]] == 1)
        hit = here == 1
        seen = _ends(hit, here == 2, corner.reshape(at.shape) & ~hit)
        return ((wanted[at] & seen) * np.where(hit, self.face, self.area)).sum(axis=-1)
