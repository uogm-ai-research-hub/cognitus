"""The coarse depth view: the median of each block (holes and a few stray pixels do not move it), 0 where too little
was measured, any image size covered, the depth at a pixel read back; a session log keeps it with the camera's pose
and intrinsics."""

import math

import numpy as np
import pytest

from cognitus_spatial import SceneFrame
from cognitus_spatial.depth_view import DepthView, coarse_depth
from cognitus_spatial.pipeline import frame_from_dict


def test_each_block_holds_the_median_of_what_was_measured():
    depth = np.full((480, 640), 2.0, dtype=np.float32)
    depth[:240, :320] = 1.0                                     # something near in the top left quarter
    depth[300:310, 500:510] = 0.3                               # a few stray pixels: the median ignores them
    depth[400:, :80] = np.nan                                   # a hole: nothing measured
    view = coarse_depth(depth)
    assert view.shape == (24, 32) and view.dtype == np.uint16
    assert view[0, 0] == 1000 and view[5, 20] == 2000 and view[15, 25] == 2000
    assert view[23, 0] == 0                                     # not measured
    assert view[12, 16] == 2000


def test_any_image_size_is_covered_and_a_pixel_reads_its_block():
    depth = np.linspace(0.5, 4.0, 481 * 641, dtype=np.float32).reshape(481, 641)
    view = DepthView(coarse_depth(depth), 641, 481)
    assert view.at(640.9, 480.9) == pytest.approx(depth[470, 630], abs=0.001)     # the middle of its block's samples
    assert view.at(0, 0) == pytest.approx(depth[10, 10], abs=0.001)
    assert math.isnan(view.at(-1, 10)) and math.isnan(view.at(10, 481))         # outside the image
    assert np.all(np.isfinite(view.at(np.array([1.0, 300.0]), np.array([1.0, 200.0]))))
    assert DepthView.of(None, 640, 480) is None and DepthView.of(view.blocks, 0, 0) is None


def test_a_session_log_keeps_the_pose_the_intrinsics_and_the_view():
    view = coarse_depth(np.full((480, 640), 1.5, dtype=np.float32))
    frame = SceneFrame(5.0, 640, 480, intrinsics=(520.0, 520.0, 320.0, 240.0),
                       camera_pose=(1.0, -2.0, 0.2, 0.0, 0.0, 0.0, 1.0), depth_view=view)
    again = frame_from_dict(frame.to_dict())
    assert again.intrinsics == frame.intrinsics and again.camera_pose == frame.camera_pose
    assert np.array_equal(again.depth_view, view)
    plain = frame_from_dict(SceneFrame(5.0, 640, 480).to_dict())
    assert plain.intrinsics is None and plain.camera_pose is None and plain.depth_view is None
