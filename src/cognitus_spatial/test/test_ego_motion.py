"""The camera's image motion between frames, from phase correlation."""

import cv2
import numpy as np

from cognitus_spatial.ego_motion import ImageShift


def textured(seed=0):
    rng = np.random.default_rng(seed)
    small = rng.uniform(0, 255, (60, 80)).astype(np.uint8)
    return cv2.cvtColor(cv2.resize(small, (640, 480), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)


def moved(image, dx, dy):
    """The view after the camera turned: everything ``dx`` px right and ``dy`` px down."""
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(image, m, (image.shape[1], image.shape[0]), borderMode=cv2.BORDER_REFLECT)


def test_a_turn_of_the_camera_is_measured_in_pixels_of_the_full_image():
    shift = ImageShift()
    image = textured()
    assert shift.update(image) == (0.0, 0.0)               # no previous frame
    dx, dy = shift.update(moved(image, 24, -12))
    assert abs(dx - 24) < 3 and abs(dy + 12) < 3


def test_a_view_without_texture_gives_no_shift():
    shift = ImageShift()
    rng = np.random.default_rng(1)
    wall = [np.clip(128 + rng.normal(0, 1.5, (480, 640, 3)), 0, 255).astype(np.uint8) for _ in range(2)]
    shift.update(wall[0])
    assert shift.update(wall[1]) == (0.0, 0.0)          # sensor noise on a blank wall is not a turn


def test_reset_forgets_the_previous_frame():
    shift = ImageShift()
    image = textured()
    shift.update(image)
    shift.reset()
    assert shift.update(moved(image, 30, 0)) == (0.0, 0.0)


def test_the_odometry_gives_the_image_shift_of_a_turn_and_its_rate():
    import math
    from cognitus_spatial.ego_motion import OdometryTurn
    turn = OdometryTurn()
    for k in range(21):                                   # 0.5 rad/s to the left for two seconds, at 10 Hz
        turn.add(k * 0.1, 0.05 * k, 0.5)
    dx, dy = turn.shift(0.0, 1.0, fx=500.0)
    assert math.isclose(dx, 500.0 * math.tan(0.5)) and dy == 0.0     # a left turn moves the image to the right
    assert turn.rate(1.03) == 0.5 and turn.rate(5.0) is None and turn.shift(0.0, 9.0, 500.0) is None


def test_a_view_the_image_cannot_judge_is_not_known():
    flat = np.full((120, 160, 3), 128, np.uint8)
    shift = ImageShift()
    shift.update(flat)
    assert shift.update(flat) == (0.0, 0.0) and not shift.known      # no texture: "cannot tell", not "still"
