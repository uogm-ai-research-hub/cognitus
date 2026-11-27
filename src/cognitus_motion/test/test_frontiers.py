"""Frontier exploration on small grids: a free room opening onto the unknown has a frontier at the opening, looked at
from a view the robot reaches along free space and can turn in; scan noise is no frontier, a frontier set aside is not
chosen again, a closed room has none, one only reachable through a wall is left out."""

import math
from pathlib import Path

import numpy as np
import pytest

from cognitus_motion.frontiers import Explorer, Grid, frontier_cells
from cognitus_motion.robot import load_profile


def room(east=True, south=False):
    """5 cm cells, unknown all round a free room (cells 5..24 both ways, walls on its edge); ``east``: a doorway
    40 cm wide in the east wall, ``south``: an opening 50 cm wide in the south wall."""
    d = np.full((30, 30), -1, dtype=np.int16)
    d[5:25, 5:25] = 0
    d[5, 5:25] = d[24, 5:25] = d[5:25, 5] = d[5:25, 24] = 100
    if east:
        d[11:19, 24] = 0
    if south:
        d[5, 10:20] = 0
    return Grid(d, 0.05, (0.0, 0.0))


def test_the_doorway_onto_the_unknown_is_the_frontier_looked_at_from_where_the_robot_can_turn():
    explorer = Explorer(passage=0.1, clearance=0.25)
    grid = room()
    best = explorer.best(grid, (0.75, 0.75))
    assert best is not None and best.size == 8
    assert 1.2 < best.goal[0] < 1.25 and 0.55 < best.goal[1] < 0.95          # in the doorway (column 24)
    r, c = int(best.view[1] / 0.05), int(best.view[0] / 0.05)
    assert grid.data[r, c] == 0                                              # a known free cell ...
    assert best.view[0] == pytest.approx(0.975)                              # ... as near the doorway as room allows:
    assert 1.25 - best.view[0] >= 0.25 and abs(best.heading) < 0.2           # the unknown 0.275 m away; facing it
    assert best.distance == pytest.approx(math.dist((0.775, 0.775), best.view), abs=0.06)   # driven, not flown


def test_a_frontier_no_way_leads_to_is_left_out_and_one_round_a_wall_is_measured_along_the_way():
    d = np.full((30, 50), -1, dtype=np.int16)
    d[5:25, 5:25] = 0                                                        # the closed room ...
    d[5, 5:25] = d[24, 5:25] = d[5:25, 5] = d[5:25, 24] = 100
    d[5:25, 28:45] = 0                                                       # ... and a free area seen through a
    grid = Grid(d, 0.05, (0.0, 0.0))                                         # window, the unknown all round it
    assert frontier_cells(grid).any() and Explorer(passage=0.1, clearance=0.25).best(grid, (0.75, 0.75)) is None
    grid = room(east=False, south=True)                                      # an opening in the south wall
    best = Explorer(passage=0.1, clearance=0.25).best(grid, (0.75, 1.0))
    assert best is not None and best.goal[1] < 0.3 and best.distance > 0.0


def test_the_robot_off_the_free_space_of_its_map_is_not_placed_and_an_explorer_follows_the_profile():
    explorer = Explorer()
    assert explorer.best(room(), (5.0, 5.0)) is None and not explorer.placed  # outside the grid: not on its map
    assert explorer.best(room(), (0.75, 0.75)) is not None and explorer.placed
    robot = load_profile(str(Path(__file__).parent / "data" / "test_bot.yaml"))
    spins = Explorer.for_robot(robot, turns_in_place=True, goal_tolerance=0.08)
    assert spins.passage == pytest.approx(0.125) and spins.clearance == pytest.approx(robot.footprint.radius + 0.08)
    assert spins.view_range == pytest.approx(4.0)                            # its depth camera's range
    car = Explorer.for_robot(robot, turns_in_place=False, goal_tolerance=0.08)
    assert car.clearance == pytest.approx(0.125 + 0.08)                      # it never turns on the spot


def test_a_closed_room_has_no_frontier_and_scan_noise_is_none():
    assert Explorer().best(room(east=False), (0.75, 0.75)) is None
    grid = room(east=False)
    grid.data[12, 12] = -1                                                   # one unknown cell inside: noise
    assert frontier_cells(grid).sum() == 4 and Explorer().best(grid, (0.75, 0.75)) is None
    assert Explorer().placed


def test_a_failed_goal_is_set_aside_and_a_nearer_bigger_frontier_wins():
    explorer = Explorer()
    goal = explorer.best(room(), (0.75, 0.75)).goal
    explorer.set_aside(goal)
    assert explorer.best(room(), (0.75, 0.75)) is None                       # the only frontier set aside
    both = Explorer().frontiers(room(south=True), (0.75, 0.4))
    assert len(both) == 2 and both[0].size == 10 and both[0].goal[1] < 0.3   # nearer and bigger: first
