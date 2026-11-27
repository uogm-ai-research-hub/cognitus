"""What an object looks like: one colour under brighter or dimmer light stays alike and two colours do not, the dark,
grey and light pixels have their own bins, the mask's edge (the background it takes in) barely counts, too few
pixels give no colour; the width is the long side of the plan, and a size cut by the image's edge, hidden, or with
depth over only part of the mask is a lower bound."""

import math

import cv2
import numpy as np
import pytest

from cognitus_spatial.appearance import BINS, HUE_BINS, colour_distance, colour_histogram, extent, histogram, plan_width


def patch(bgr, size=(80, 80)):
    """An image of one colour, with a mask over its middle and the mask's box."""
    img = np.zeros((240, 320, 3), np.uint8)
    img[:] = bgr
    mask = np.zeros((240, 320), bool)
    mask[60:60 + size[0], 100:100 + size[1]] = True
    return img, mask, (100, 60, 100 + size[1] - 1, 60 + size[0] - 1)


def colour_of(bgr):
    img, mask, box = patch(bgr)
    return colour_histogram(img, mask, box)


def test_a_colour_stays_alike_under_other_light_and_two_colours_do_not():
    red, dim_red = colour_of((30, 30, 200)), colour_of((18, 18, 120))
    blue, green = colour_of((200, 40, 30)), colour_of((40, 180, 40))
    assert red.shape == (BINS,) and red.sum() == pytest.approx(1.0)
    assert colour_distance(red, dim_red) < 0.1                       # hue stays when the light dims
    assert colour_distance(red, blue) > 0.9 and colour_distance(blue, green) > 0.9
    assert colour_distance(red, red) == pytest.approx(0.0, abs=1e-6)


def test_dark_grey_and_light_pixels_have_their_own_bins_and_are_told_apart():
    black, grey, white = colour_of((10, 10, 10)), colour_of((128, 128, 128)), colour_of((245, 245, 245))
    for c in (black, grey, white):
        assert c[:HUE_BINS].sum() < 1e-6                              # no hue
    assert np.argmax(black) == HUE_BINS and np.argmax(grey) == HUE_BINS + 1 and np.argmax(white) == HUE_BINS + 2
    assert colour_distance(black, white) > 0.9


def test_a_hue_between_two_bins_is_shared_between_them():
    h = np.full(100, 1.0 / HUE_BINS)                                   # 30 degrees: between the 15 and 45 centres
    c = histogram(h, np.ones(100), np.ones(100))
    assert c[0] == pytest.approx(0.5) and c[1] == pytest.approx(0.5)


def test_the_mask_s_edge_barely_counts_and_too_few_pixels_give_no_colour():
    img, mask, box = patch((30, 30, 200))
    rim = mask & ~cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    img[rim] = (200, 40, 30)                                           # a blue rim of background in the mask
    bled = colour_histogram(img, mask, box)
    assert colour_distance(bled, colour_of((30, 30, 200))) < 0.15
    tiny = np.zeros((240, 320), bool)
    tiny[10:20, 10:20] = True
    assert colour_histogram(img, tiny, (10, 10, 19, 19)).size == 0
    assert math.isnan(colour_distance(np.zeros(0), colour_of((30, 30, 200))))


def test_the_width_is_the_plan_s_long_side_and_a_cut_or_hidden_size_is_a_lower_bound():
    hull = np.array([[0.0, 1.0], [0.3, 1.0], [0.3, 1.1], [0.0, 1.1]])
    assert plan_width(hull) == pytest.approx(0.3, abs=1e-6)
    assert math.isnan(plan_width(None))

    class Points:
        pass
    op = Points()
    op.hull = hull
    box = (100, 100, 200, 200)
    (w, h), whole = extent(op, -0.2, 0.1, box, 640, 480, hidden=False, depth_share=0.8)
    assert w == pytest.approx(0.3, abs=1e-6) and h == pytest.approx(0.3) and whole
    assert not extent(op, -0.2, 0.1, (0, 100, 200, 200), 640, 480, False, 0.8)[1]     # cut by the left edge
    assert not extent(op, -0.2, 0.1, box, 640, 480, hidden=True, depth_share=0.8)[1]
    assert not extent(op, -0.2, 0.1, box, 640, 480, hidden=False, depth_share=0.4)[1]   # depth over part of it
    (w, h), _ = extent(None, math.nan, math.nan, box, 640, 480, hidden=False, depth_share=0.8)
    assert math.isnan(w) and math.isnan(h)


def test_the_pipeline_reads_the_colour_of_confirmed_objects_only():
    from cognitus_spatial import Detection, SceneFrame, SceneObject
    from cognitus_spatial.depth_features import DepthFeatures, QualityFlag
    from cognitus_spatial.engines import engine
    img, mask, box = patch((30, 30, 200))
    features = DepthFeatures(d_p10=1.0, d_p50=1.0, d_p90=1.0, sigma=0.01, rho=0.9, p_3d=np.zeros(3),
                             q=QualityFlag.KNOWN, n_valid=100)
    seen = SceneObject("cup", 0.9, box, features, 1, "cup#1", True)
    new = SceneObject("cup", 0.9, box, features, 2, None, False)
    frame = SceneFrame(1.0, 320, 240, [seen, new], detections=[Detection("cup", 0.9, box, mask)] * 2)
    pipeline = engine("srm-v4").pipeline("limo_dabai")
    pipeline.appearance(frame, img)
    assert len(seen.colour) == BINS and new.colour == ()
    assert pipeline.trusted_range() == (0.3, 3.0)                   # the depth the engine reads on the LIMO
