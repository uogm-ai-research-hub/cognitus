"""What the camera has seen and where to look from next: rays stop at the first wall (also one nearer than the
camera's minimum range, or one cell thick on the diagonal), the seen map follows a map that grows and moves, the
smallest arc holding bearings, and next-best views: they look into what is unseen, stand still where the camera's view
holds it, turn on the spot where the robot stands, prefer the nearer of equal views, keep off cells the robot must not
enter, and end when nothing reachable can show more."""

import math

import numpy as np
import pytest

from cognitus_motion.coverage import Camera, Planner, SeenMap, arc, cast, observable
from cognitus_motion.frontiers import Explorer, Grid

CAMERA = Camera(math.radians(68), 0.35, 3.0, z=0.18, vfov=math.radians(45))   # the LIMO Pro's depth camera
TOLERANCE = (0.08, 0.15)                     # Nav2's goal tolerance (m, rad)


def planner(turns_in_place=True, camera=CAMERA):
    return Planner(Explorer(passage=0.1, clearance=0.25), camera, speed=0.2, turn_rate=0.5, look_rate=0.24,
                   settle_s=1.3, tolerance=TOLERANCE, min_gain=0.15, turns_in_place=turns_in_place)


def best(chooser, grid, seen, robot, blocked=None):
    """The planner's view with the explorer's reach and frontiers, as the mission manager asks."""
    reach = chooser.explorer.reach(grid, robot[:2], blocked)
    return chooser.best(grid, seen, robot, reach, chooser.explorer.frontiers(grid, robot[:2], reach))


def room(rows=60, cols=60, box=None):
    """5 cm cells: a closed room of free floor with walls on its edge; ``box``: (r0, r1, c0, c1) occupied inside."""
    d = np.zeros((rows, cols), dtype=np.int16)
    d[0, :] = d[-1, :] = d[:, 0] = d[:, -1] = 100
    if box is not None:
        r0, r1, c0, c1 = box
        d[r0:r1, c0:c1] = 100
    return Grid(d, 0.05, (0.0, 0.0))


def test_a_ray_ends_at_the_first_wall_and_sees_it():
    grid = room()
    flat, angles = cast(grid, 1.5, 1.5, np.array([0.0]), 0.0, 3.0)        # east, the wall at column 59 (2.95 m)
    cols = np.unique(flat % 60)
    assert cols.max() == 59 and cols.min() == 30 and (angles == 0.0).all()   # up to the wall, with it, not past it
    flat, _ = cast(grid, 1.5, 1.5, np.array([0.0]), 1.0, 1.4)                # a depth range: only that band
    cols = np.unique(flat % 60)
    assert cols.min() == 50 and cols.max() in (57, 58) and len(cols) == cols.max() - 49


def test_the_seen_map_marks_the_cameras_view_and_keeps_it_when_the_map_grows():
    grid = room()
    seen = SeenMap()
    assert seen.coverage(grid) == 0.0
    seen.look(grid, (1.5, 1.5, 0.0), CAMERA)                                 # facing east from the middle
    assert seen.seen[30, 50] and not seen.seen[30, 10] and not seen.seen[30, 31]   # ahead; not behind, not too near
    once = seen.coverage(grid)
    assert 0.05 < once < 0.4
    bigger = Grid(np.pad(grid.data, ((10, 0), (20, 0)), constant_values=-1), 0.05, (-1.0, -0.5))
    seen.fit(bigger)                                                         # the map grew west and south
    assert seen.seen[40, 70] and not seen.seen[40, 30]
    for heading in np.arange(0, 2 * math.pi, 0.5):
        seen.look(grid, (1.5, 1.5, heading), CAMERA)
    assert seen.coverage(grid) > 0.9                                         # a full turn from the middle sees most


def test_cells_the_map_does_not_know_are_looked_at_never_seen():
    grid = room()
    grid.data[20:40, 45:59] = -1                                             # the east end not mapped yet
    seen = SeenMap()
    seen.look(grid, (1.5, 1.5, 0.0), CAMERA)
    assert seen.seen[30, 40] and not seen.seen[30, 50] and seen.looked[30, 50]
    assert seen.coverage(grid) < 0.3


def test_the_smallest_arc_holds_every_bearing_across_zero():
    start, width = arc(np.radians([350.0, 10.0, 0.0]))
    assert math.degrees(start) == pytest.approx(350.0) and math.degrees(width) == pytest.approx(20.0)
    assert math.degrees(arc(np.radians([0.0, 90.0, 180.0]))[1]) == pytest.approx(180.0)


def test_the_next_view_looks_behind_the_box_and_nothing_is_left_once_all_is_seen():
    grid = room(box=(20, 40, 35, 40))                                        # a box hiding the room's east end
    chooser = planner()
    seen = SeenMap()
    for heading in np.arange(0, 2 * math.pi, 0.4):                           # a full look from the west end
        seen.look(grid, (0.6, 1.5, heading), CAMERA)
    view = best(chooser, grid, seen, (0.6, 1.5, 0.0))
    assert view is not None and view.position[0] > 1.6                       # past the box: what it hid
    for _ in range(40):                                                      # look from each view chosen ...
        view = best(chooser, grid, seen, (0.6, 1.5, 0.0))
        if view is None:
            break
        for k in np.arange(0.0, view.sweep + 0.01, 0.2):
            seen.look(grid, (view.position[0], view.position[1], view.heading + k), CAMERA)   # the sweep
        chooser.set_aside(view.position)
    assert view is None and seen.coverage(grid) > 0.95                       # ... until nothing is left to show


def test_a_view_whose_unseen_is_within_the_cameras_view_needs_no_turn():
    grid = room()
    seen = SeenMap()
    seen.fit(grid)
    seen.seen[:] = observable(grid)
    seen.seen[20:40, 50:59] = False                                          # a patch by the east wall unseen
    view = best(planner(), grid, seen, (0.5, 1.5, 0.0))
    assert view is not None and view.sweep == 0.0 and abs(view.heading) < 0.3   # face it and stand still


def test_a_wall_nearer_than_the_cameras_minimum_range_blocks_its_rays():
    grid = room()
    grid.data[:, 33] = 100                                                   # a wall 0.15 m east of the camera
    grid.data[:, 34:59] = -1                                                 # and the unknown behind it
    flat, _ = cast(grid, 1.5, 1.5, np.radians(np.arange(-30.0, 31.0)), 0.35, 3.0)
    assert not (flat % 60 >= 33).any()                                       # nothing at or past the wall
    seen = SeenMap()
    seen.look(grid, (1.5, 1.5, 0.0), CAMERA)
    assert not seen.looked.any() and not seen.seen[:, 33:].any()


def test_a_wall_one_cell_thick_on_the_diagonal_lets_no_ray_through():
    d = np.zeros((60, 60), dtype=np.int16)
    for k in range(60):
        d[k, 59 - k] = 100                                                   # cells touching only at their corners
    grid = Grid(d, 0.05, (0.0, 0.0))
    flat, _ = cast(grid, 1.0, 1.0, np.linspace(0.0, math.pi / 2, 2000), 0.0, 3.0)
    rows, cols = np.divmod(flat, 60)
    assert flat.size and (rows + cols <= 59).all()                           # the near side and the wall, no further


def test_the_seen_map_follows_the_maps_origin_moving_east_and_north():
    grid = room()
    seen = SeenMap()
    seen.look(grid, (1.5, 1.5, 0.0), CAMERA)
    assert seen.seen[30, 50]
    moved = Grid(grid.data[10:, 20:], 0.05, (1.0, 0.5))                      # the map's corner 1 m east, 0.5 m north
    seen.fit(moved)
    assert seen.seen.shape == (50, 40) and seen.seen[20, 30] and not seen.seen[20, 5]


def test_of_two_views_that_show_as_much_the_nearer_is_chosen():
    grid = room(rows=40, cols=120)                                           # a corridor-like room 6 m long
    seen = SeenMap()
    seen.fit(grid)
    seen.seen[:] = observable(grid)
    seen.seen[5:35, 2:12] = False                                            # the same patch unseen at each end
    seen.seen[5:35, 108:118] = False
    view = best(planner(), grid, seen, (2.0, 1.0, 0.0))                      # the robot nearer the west end
    assert view is not None and view.position[0] < 3.0


def test_nothing_is_chosen_when_what_is_unseen_cannot_be_seen_from_where_the_robot_can_stand():
    grid = room()
    grid.data[20:40, 20:40] = 100
    grid.data[22:38, 22:38] = 0                                              # a closed room inside: known, unseen
    seen = SeenMap()
    seen.fit(grid)
    seen.seen[:] = observable(grid)
    seen.seen[22:38, 22:38] = False
    assert best(planner(), grid, seen, (0.5, 0.5, 0.0)) is None


def test_where_the_robot_stands_is_a_view_reached_by_a_turn_on_the_spot():
    grid = room()
    seen = SeenMap()
    seen.fit(grid)
    seen.seen[:] = observable(grid)
    seen.seen[20:40, 1:6] = False                                            # unseen behind it, by the west wall
    view = best(planner(), grid, seen, (1.025, 1.525, 0.0))                  # a cell's centre, facing east
    assert view is not None and view.here and view.travel == 0.0 and view.sweep < 0.5
    assert abs(abs(view.heading) - math.pi) < 0.3                            # it turns round to face it


def test_a_base_that_does_not_turn_in_place_faces_the_most_it_can_see_at_once():
    grid = room()
    seen = SeenMap()
    seen.fit(grid)
    seen.seen[:] = observable(grid)
    seen.seen[1:59, 55:59] = False                                           # a long strip by the east wall ...
    seen.seen[1:8, 1:5] = False                                              # ... and a small patch by the west one
    view = best(planner(turns_in_place=False), grid, seen, (1.5, 1.5, 0.0))
    assert view is not None and view.sweep == 0.0 and abs(view.heading) < math.pi / 2   # towards the strip


def test_cells_the_robot_must_not_enter_are_no_views():
    grid = room()
    blocked = np.zeros(grid.data.shape, dtype=bool)
    blocked[:, 30:] = True                                                   # a drop's keepout: the east half
    seen = SeenMap()
    seen.fit(grid)
    seen.seen[:] = observable(grid)
    seen.seen[20:40, 50:59] = False
    view = best(planner(), grid, seen, (0.5, 1.5, 0.0), blocked)
    assert view is not None and view.position[0] < 1.5 - 0.25                # it looks from this side of it


def test_the_camera_sits_where_the_profile_mounts_it():
    camera = Camera(math.radians(68), 0.35, 3.0, x=0.2, y=0.05)
    x, y, heading = camera.on(1.0, 1.0, math.pi / 2)
    assert (x, y, heading) == pytest.approx((0.95, 1.2, math.pi / 2))


def test_the_place_is_covered_only_as_far_as_its_floor_and_its_surfaces_both_are():
    grid = room()
    seen = SeenMap()
    seen.fit(grid)
    seen.seen[1:-1, 1:-1] = True                                             # all the floor, none of the walls
    assert seen.coverage(grid) == 0.0
    seen.seen[:] = observable(grid)
    assert seen.coverage(grid) == 1.0


def test_an_unseen_surface_is_worth_the_face_the_camera_sees_of_it_not_its_cells_floor():
    grid = room()
    seen = SeenMap()
    seen.fit(grid)
    seen.seen[:] = observable(grid)
    seen.seen[20:40, 59] = False                                             # 1 m of the east wall: 20 cells
    view = best(planner(), grid, seen, (1.5, 1.5, 0.0))
    assert view is not None and view.gain > 20 * 0.05 * 0.05 * 4             # far more than its cells' floor area
    face = CAMERA.face(np.array([0.35, 1.0, 3.0]))
    assert face == pytest.approx([0.18 * 0 + 0.145 + 0.145, 0.18 + 0.414, 0.18 + 1.243], abs=0.01)


def test_the_pruned_choice_is_the_one_judging_every_view_would_make(monkeypatch):
    rng = np.random.default_rng(7)
    for trial in range(6):
        grid = room(box=(int(rng.integers(10, 30)), int(rng.integers(32, 50)), int(rng.integers(20, 30)),
                         int(rng.integers(32, 45))))
        seen = SeenMap()
        seen.fit(grid)
        seen.seen[:] = observable(grid)
        for _ in range(3):                                                   # a few patches left unseen
            r, c = int(rng.integers(1, 55)), int(rng.integers(1, 55))
            seen.seen[r:r + 5, c:c + 5] = False
        robot = (0.6, 0.6, float(rng.uniform(-math.pi, math.pi)))
        pruned = best(planner(), grid, seen, robot)
        monkeypatch.setattr(Planner, "_bound", staticmethod(lambda grid, wanted, cells, fan: np.full(len(cells),
                                                                                                     np.inf)))
        every = best(planner(), grid, seen, robot)
        monkeypatch.undo()
        assert (pruned is None) == (every is None)
        if pruned is not None:
            assert pruned.gain / pruned.seconds == pytest.approx(every.gain / every.seconds)


def test_the_fan_every_view_shares_sees_what_casting_from_the_view_sees():
    from cognitus_motion.coverage import _Fan
    grid = room(box=(20, 40, 35, 40))
    camera = Camera(math.radians(68), 0.35, 3.0, x=0.18, z=0.18, vfov=math.radians(45))
    fan = _Fan(camera, 0.05, grid.data.shape)
    rng = np.random.default_rng(3)
    views = np.array([(int(rng.integers(5, 55)), int(rng.integers(5, 33))) for _ in range(6)])
    for target in [(30, 50), (5, 5), (55, 20), (30, 39), (25, 58)]:
        wanted = np.zeros(grid.data.shape, dtype=bool)
        wanted[target] = True
        state, want = fan.padded(grid.data > 25, wanted)
        by_fan = fan.gains(state, want, views).sum(axis=1) > 0
        for k, (r, c) in enumerate(views):
            x, y = grid.to_map(int(r), int(c))
            mx, my, _ = camera.on(0.0, 0.0, fan.rays - camera.yaw)
            cells, _ = cast(grid, x + mx, y + my, fan.rays, camera.min_range, camera.max_range)
            assert by_fan[k] == (target[0] * 60 + target[1] in set(cells.tolist())), (target, (r, c))

