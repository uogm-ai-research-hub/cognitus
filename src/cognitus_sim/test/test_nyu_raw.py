"""NYU raw conversion: the colour/depth time offset is kept, no-reading pixels are the Kinect's code, and the nearest
surface of every pixel wins the depth re-projection by construction."""

import numpy as np

from cognitus_sim import nyu_raw


def test_pairs_keep_the_colour_time_and_the_offset_is_written():
    names = ["d-100.000-1.pgm", "r-100.012-1.ppm", "d-100.066-2.pgm", "r-100.050-2.ppm", "a-100.01-1.dump"]
    pairs = nyu_raw.synchronise(names)
    assert [(p.timestamp, p.rgb_timestamp) for p in pairs] == [(100.0, 100.012), (100.066, 100.05)]


def test_no_reading_is_the_kinect_code_not_the_frames_largest_value():
    raw = np.full((nyu_raw.H, nyu_raw.W), 800.0)                      # a wall, no 2047 anywhere
    raw[200:240, 300:340] = 900.0                                      # the frame's largest value: a reading
    depth = nyu_raw.register_depth(raw)
    assert (depth[180:260, 280:360] > 0).mean() > 0.9                  # still there after re-projection


def test_the_nearest_surface_wins_where_points_land_on_one_pixel():
    raw = np.full((nyu_raw.H, nyu_raw.W), 950.0)                      # a wall 2.5 m away (Kinect disparity code)
    raw[:, 300:320] = 600.0                                            # a post 0.7 m away in front of it
    row = nyu_raw.register_depth(raw)[240]
    near = nyu_raw.DEPTH_PARAM_1 / (nyu_raw.DEPTH_PARAM_2 - 600.0)
    post = np.nonzero(np.isclose(row, near))[0]
    assert post.size >= 15                                             # the post, re-projected into the colour view
    span = row[post.min():post.max() + 1]
    assert np.all((span == 0) | np.isclose(span, near))               # no wall point shows through the post
