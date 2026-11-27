"""The drop detector on rendered depth: a flat floor has no edge, a step down has one where the floor ends (never
beyond it), a threshold is floor, stray readings and speckles are not edges; the edges seen are remembered in the map
once confirmed, as a keepout mask grown so that no part of the robot stands over them."""

import math

import numpy as np

from cognitus_motion.drops import DropConfig, DropMemory, drop_edges, keepout

K = np.array([[300.0, 0, 160.0], [0, 300.0, 120.0], [0, 0, 1.0]])
H, W = 240, 320
HEIGHT = 0.2                                        # camera above the floor
PITCH = math.radians(15)                            # looking down
UP = np.array([0.0, -math.cos(PITCH), -math.sin(PITCH)])


def render(drop_at=None, drop_by=0.3, wall_at=None, max_depth=None):
    """Depth (metres along the optical axis) of a floor seen by the camera above; ``drop_at``: the floor ends that
    far ahead and goes on ``drop_by`` lower; ``wall_at``: a wall across the view that far ahead; ``max_depth``: no
    return from farther (the sensor's range)."""
    v, u = np.mgrid[0:H, 0:W]
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((H, W))], axis=-1)
    fwd = np.array([0.0, 0.0, 1.0]) - UP[2] * UP
    fwd /= np.linalg.norm(fwd)
    ru, rf = ray @ UP, ray @ fwd
    t = np.where(ru < -1e-6, HEIGHT / -np.minimum(ru, -1e-6), np.inf)
    if drop_at is not None:
        lower = np.where(ru < -1e-6, (HEIGHT + drop_by) / -np.minimum(ru, -1e-6), np.inf)
        t = np.where(t * rf <= drop_at, t, lower)
    if wall_at is not None:
        t = np.minimum(t, np.where(rf > 1e-6, wall_at / np.maximum(rf, 1e-6), np.inf))
    if max_depth is not None:
        t[t * np.linalg.norm(ray, axis=-1) > max_depth] = np.inf
    t[~np.isfinite(t)] = 0.0
    return t                                         # depth along the optical axis: rays have z = 1


def edges(depth, **kw):
    return drop_edges(depth, K, UP, HEIGHT, DropConfig(**{"max_depth": 10.0, **kw}))


def test_a_flat_floor_has_no_edge_and_a_step_down_ends_where_the_floor_ends():
    assert len(edges(render())) == 0
    found = edges(render(drop_at=1.2))
    assert len(found) > 20 and 1.1 < found[:, 0].min() <= 1.2      # never beyond the edge
    assert np.ptp(found[:, 1]) > 0.5                                # along the edge, across the view


def test_a_threshold_is_floor_and_a_drop_beyond_the_trusted_range_is_left_out():
    assert len(edges(render(drop_at=1.2, drop_by=0.03))) == 0
    assert len(edges(render(drop_at=1.2), max_range=1.0)) == 0


def test_stray_readings_with_the_floor_going_on_beyond_them_and_speckles_are_no_edge():
    depth = render()
    depth[-12:-4, 150:170] = 1.7                    # a reflection at the bottom of the image, floor beyond it
    assert len(edges(depth)) == 0
    depth = render()
    depth[60, 100] = 3.0                            # one speckle above the floor's horizon line
    assert len(edges(depth)) == 0


def test_a_wall_or_anything_standing_beyond_a_drop_does_not_hide_its_edge():
    for wall, deep, sensor in ((1.8, 0.15, None), (2.5, 0.15, None), (3.5, 0.15, None),   # a step, a room's wall
                               (1.8, 2.6, 3.0), (2.5, 2.6, 3.0), (3.5, 2.6, 4.0)):        # a stairwell's far side
        found = edges(render(drop_at=1.2, drop_by=deep, wall_at=wall, max_depth=sensor))     # within the range
        assert len(found) > 20 and 1.1 < found[:, 0].min() <= 1.2, (wall, deep, sensor)
    noisy = edges(render(drop_at=1.2, drop_by=0.15, wall_at=2.5) + np.random.default_rng(1).normal(0.0, 0.01, (H, W)),
                  noise=(0.0008, 0.0067))           # the LIMO Pro's measured law: the wall's spread is noise
    assert len(noisy) > 20


def test_readings_beyond_the_camera_s_trusted_depth_are_no_evidence():
    depth = render(drop_at=1.2, drop_by=0.3)                         # the lower floor read 2.6-4 m away
    assert len(edges(depth)) > 20 and len(edges(depth, max_depth=1.5)) == 0


def test_a_deep_drop_whose_lower_floor_is_beyond_the_sensor_shows_no_edge_a_known_limit():
    assert len(edges(render(drop_at=1.2, drop_by=2.6, max_depth=3.0))) == 0      # no return: floor sensors needed
    assert len(edges(render(drop_at=1.2, drop_by=2.6, wall_at=3.5, max_depth=3.0))) == 0   # its wall out of range


def test_an_edge_seen_in_a_few_images_is_remembered_and_kept_out_grown_by_the_robot():
    memory = DropMemory(resolution=0.05, confirm=3)
    edge = np.array([[1.02, (k + 0.5) * 0.05] for k in range(-4, 5)])          # nine cells along x = 1.0 .. 1.05
    assert not memory.add(edge) and not memory.add(edge) and keepout(memory.edges, 0.05, 0.2) is None   # a flicker
    assert memory.add(edge) and not memory.add(edge)                           # confirmed once, then known
    grid, origin = keepout(memory.edges, 0.05, 0.22)
    def value(x, y):
        return grid[int((y - origin[1]) / 0.05), int((x - origin[0]) / 0.05)]
    assert value(1.02, 0.025) == 100 and value(1.02 + 0.2, 0.025) == 100 and value(1.02 - 0.2, 0.025) == 100
    assert grid.min() == -1 and value(origin[0] + 0.01, origin[1] + 0.01) == -1    # a corner: left alone
    assert memory.add(np.array([[3.0, 3.0]])) is False and len(memory.edges) == 9  # one more sighting: not yet
