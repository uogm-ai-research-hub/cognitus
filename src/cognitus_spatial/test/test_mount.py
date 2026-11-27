"""The camera mount measured from the floor: signs, the floor fit, the measurement, drift, the base's tilt, the noise
law, storage."""

import math

import numpy as np

from cognitus_spatial.gravity import mount_up
from cognitus_spatial.mount import (DEFAULT_NOISE, DRIFT_FRAMES, CHECK_EVERY, MEASURE_FRAMES, MountCalibration,
                                    TILT_STEP_DEG, fit_floor, load_mount, pitch_roll, profile_mount, save_mount,
                                    tilted_up)

K = np.array([[452.0, 0.0, 320.0], [0.0, 452.0, 240.0], [0.0, 0.0, 1.0]])
RANGE = (0.3, 3.0)


def render(pitch, roll, height, noise=None, rng=None, platform=None, wall=2.6):
    """Depth (m) of a level floor and a wall ``wall`` m ahead seen by a camera at ``height`` with that mount;
    ``platform``: (height above the floor, columns) of a low horizontal step in front of part of the view."""
    up = mount_up(pitch, roll)
    v, u = np.mgrid[0:480, 0:640]
    r = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)], axis=-1)
    with np.errstate(divide="ignore"):
        w_floor = r @ (-up / height)
        z = np.where(w_floor > 0, 1.0 / w_floor, np.inf)
        forward = np.array([0.0, 0.0, 1.0]) - up[2] * up
        forward /= np.linalg.norm(forward)
        w_wall = (r @ forward) / wall
        z = np.minimum(z, np.where(w_wall > 0, 1.0 / w_wall, np.inf))
        if platform is not None:
            lift, cols = platform
            w_step = r @ (-up / (height - lift))
            step = np.where(w_step > 0, 1.0 / w_step, np.inf)
            z[:, cols] = np.minimum(z[:, cols], step[:, cols])
    if noise is not None:
        a, b = noise
        z = z + rng.normal(0.0, 1.0, z.shape) * (a + b * z ** 2)
    z[~((z >= RANGE[0]) & (z <= RANGE[1]))] = np.nan
    return z


def test_the_signs_of_pitch_and_roll():
    # a camera looking down by p sees up tilted towards its back; raising its right side tilts up to its right
    p, phi = math.radians(10.0), math.radians(5.0)
    assert np.allclose(mount_up(10.0, 0.0), [0.0, -math.cos(p), -math.sin(p)])
    assert np.allclose(mount_up(0.0, 5.0), [math.sin(phi), -math.cos(phi), 0.0])
    for pitch in (-20.0, 0.0, 15.0, 40.0):
        for roll in (-10.0, 0.0, 7.0):
            assert np.allclose(pitch_roll(mount_up(pitch, roll)), (pitch, roll))


def test_the_floor_gives_pitch_roll_and_height_and_a_step_is_not_the_floor():
    rng = np.random.default_rng(1)
    depth = render(6.0, -2.0, 0.21, DEFAULT_NOISE, rng, platform=(0.08, slice(0, 330)))
    fit = fit_floor(depth, K, mount_up(0.0, 0.0), RANGE)
    pitch, roll = fit.pitch_roll
    assert abs(pitch - 6.0) < 0.15 and abs(roll + 2.0) < 0.15 and abs(fit.height - 0.21) < 0.003
    assert fit_floor(render(6.0, -2.0, 0.21)[:, :] * np.nan, K, mount_up(0.0, 0.0), RANGE) is None


def feed(cal, frames, still=True, start=0.0, base_up=None, at=None):
    """``at``: the camera's place in the map (x, y), facing the same way, or None without a position."""
    pose = None if at is None else (np.eye(3), np.array([at[0], at[1], 0.0]))
    events = []
    for k, depth in enumerate(frames):
        event = cal.observe(depth, K, still, start + k, base_up, pose)
        if event:
            events.append(event)
    return events


def test_a_robot_measures_its_mount_while_still_and_notices_a_knock():
    rng = np.random.default_rng(2)
    cal = MountCalibration(profile_mount(mount_up(0.0, 0.0), 0.15), None, RANGE)
    assert cal.measuring and cal.status()["state"] == "measuring"
    assert feed(cal, [render(4.0, 1.0, 0.2, DEFAULT_NOISE, rng)] * 5, still=False) == []     # moving: nothing
    frames = [render(4.0, 1.0, 0.2, DEFAULT_NOISE, rng) for _ in range(MEASURE_FRAMES)]
    assert feed(cal, frames) == ["measured"]
    m = cal.mount
    assert m.source == "floor" and abs(m.pitch_deg - 4.0) < 0.1 and abs(m.roll_deg - 1.0) < 0.1
    assert abs(m.height_m - 0.2) < 0.003 and abs(m.camera_height_min - 0.15) < 0.003
    knocked = [render(6.5, 1.0, 0.2, DEFAULT_NOISE, rng) for _ in range(CHECK_EVERY * DRIFT_FRAMES)]
    assert feed(cal, knocked) == ["drift"] and cal.measuring and "leans" in cal.warning


def test_a_camera_knocked_or_re_mounted_far_from_its_mount_is_noticed_and_measured_again():
    for knock in (16.0, 25.0):                     # beyond the 10 degrees the check once looked within
        rng = np.random.default_rng(4)
        cal = MountCalibration(profile_mount(mount_up(0.0, 0.0), 0.15), None, RANGE)
        assert feed(cal, [render(4.0, 1.0, 0.2, DEFAULT_NOISE, rng) for _ in range(MEASURE_FRAMES)]) == ["measured"]
        knocked = [render(4.0 + knock, 1.0, 0.2, DEFAULT_NOISE, rng) for _ in range(CHECK_EVERY * DRIFT_FRAMES)]
        assert feed(cal, knocked) == ["drift"] and cal.measuring, knock
        assert feed(cal, knocked[:MEASURE_FRAMES]) == ["measured"]
        assert abs(cal.mount.pitch_deg - (4.0 + knock)) < 0.2 and cal.status()["state"] == "set"


def test_a_mount_the_floor_contradicts_stays_contradicted_until_measured_or_agreed_with_again():
    rng = np.random.default_rng(5)
    cal = MountCalibration(profile_mount(mount_up(0.0, 0.0), 0.15), None, RANGE)
    level = [render(4.0, 1.0, 0.2, DEFAULT_NOISE, rng) for _ in range(CHECK_EVERY * DRIFT_FRAMES)]
    assert feed(cal, level[:MEASURE_FRAMES]) == ["measured"]
    knocked = [render(18.0, 1.0, 0.2, DEFAULT_NOISE, rng) for _ in range(CHECK_EVERY * DRIFT_FRAMES)]
    assert feed(cal, knocked) == ["drift"] and cal.status()["contradicted"]   # measuring again: not trusted
    empty = np.full((480, 640), np.nan)                       # then nothing to measure: no floor in view
    assert feed(cal, [empty] * MEASURE_FRAMES) == ["failed"]
    assert cal.status()["state"] == "contradicted" and "contradicts" in cal.warning
    assert abs(cal.mount.pitch_deg - 4.0) < 0.2               # the mount in use was not changed ...
    assert feed(cal, level) == ["agrees"]                     # ... and the floor agrees with it again
    assert cal.status()["state"] == "set" and cal.warning == ""


def test_a_measurement_is_of_one_standing_period_and_starts_again_after_a_move():
    rng = np.random.default_rng(6)
    cal = MountCalibration(profile_mount(mount_up(0.0, 0.0), 0.15), None, RANGE)
    assert feed(cal, [render(4.0, 1.0, 0.2, DEFAULT_NOISE, rng) for _ in range(MEASURE_FRAMES - 5)]) == []
    assert feed(cal, [render(4.0, 1.0, 0.2)], still=False) == [] and cal.status()["progress"] == [0, MEASURE_FRAMES]
    assert feed(cal, [render(4.0, 1.0, 0.2, DEFAULT_NOISE, rng) for _ in range(MEASURE_FRAMES - 1)]) == []
    assert feed(cal, [render(4.0, 1.0, 0.2, DEFAULT_NOISE, rng)]) == ["measured"]


def measured(rng):
    cal = MountCalibration(profile_mount(mount_up(0.0, 0.0), 0.15), None, RANGE)
    assert feed(cal, [render(4.0, 1.0, 0.2, DEFAULT_NOISE, rng) for _ in range(MEASURE_FRAMES)], at=(0, 0)) == \
        ["measured"]
    return cal


def test_a_floor_leaning_at_one_place_is_warned_about_and_the_mount_stays_in_use():
    rng = np.random.default_rng(8)
    cal = measured(rng)
    rug = [render(6.5, 1.0, 0.2, DEFAULT_NOISE, rng) for _ in range(CHECK_EVERY * DRIFT_FRAMES)]
    assert feed(cal, rug, at=(0, 0)) == ["local"] and not cal.measuring        # once, however long it stands there
    assert cal.status()["state"] == "set" and "one place" in cal.warning and abs(cal.mount.pitch_deg - 4.0) < 0.1
    level = [render(4.0, 1.0, 0.2, DEFAULT_NOISE, rng) for _ in range(CHECK_EVERY * DRIFT_FRAMES)]
    assert feed(cal, level, at=(3, 0)) == ["agrees"] and cal.warning == ""      # elsewhere the floor agrees


def test_a_moved_mount_leans_the_floor_the_same_way_at_two_places():
    rng = np.random.default_rng(9)
    cal = measured(rng)
    knocked = [render(6.5, 1.0, 0.2, DEFAULT_NOISE, rng) for _ in range(CHECK_EVERY * DRIFT_FRAMES // 2)]
    assert feed(cal, knocked, at=(0, 0)) == []
    assert feed(cal, knocked, at=(3, 0)) == ["drift"] and cal.measuring and cal.status()["contradicted"]


def test_floors_leaning_different_ways_at_two_places_are_not_a_moved_mount():
    rng = np.random.default_rng(10)
    cal = measured(rng)
    here = [render(6.5, 1.0, 0.2, DEFAULT_NOISE, rng) for _ in range(CHECK_EVERY * DRIFT_FRAMES // 2)]
    there = [render(4.0, 3.5, 0.2, DEFAULT_NOISE, rng) for _ in range(CHECK_EVERY * DRIFT_FRAMES // 2)]
    assert feed(cal, here, at=(0, 0)) + feed(cal, there, at=(3, 0)) == ["local"] and not cal.measuring


def test_a_mount_typed_in_by_hand_is_kept_and_only_warned_about():
    cal = MountCalibration(profile_mount(mount_up(0.0, 0.0), 0.15), None, RANGE)
    assert cal.set_manual({"pitch_deg": 95.0, "roll_deg": 0.0, "height_m": 0.2}, 0.0).startswith("pitch_deg")
    assert cal.set_manual({"pitch_deg": 0.0, "roll_deg": 0.0, "height_m": 0.2}, 0.0) is None
    frames = [render(3.0, 0.0, 0.2)] * (CHECK_EVERY * DRIFT_FRAMES)
    assert feed(cal, frames) == ["drift"] and not cal.measuring and cal.mount.source == "manual"


def test_no_floor_leaves_the_mount_as_it_was():
    cal = MountCalibration(profile_mount(mount_up(0.0, 0.0), 0.15), None, RANGE)
    empty = np.full((480, 640), np.nan)
    assert feed(cal, [empty] * MEASURE_FRAMES) == ["failed"] and cal.mount.source == "profile"


def test_the_noise_law_is_measured_from_the_spread_of_still_frames():
    rng = np.random.default_rng(3)
    truth = (0.002, 0.004)
    cal = MountCalibration(profile_mount(mount_up(0.0, 0.0), 0.15), None, RANGE)
    feed(cal, [render(5.0, 0.0, 0.2, truth, rng, wall=2.9) for _ in range(MEASURE_FRAMES)])
    a, b = cal.mount.noise
    for z in (0.5, 1.5, 2.5):
        assert abs((a + b * z * z) / (truth[0] + truth[1] * z * z) - 1.0) < 0.35


def base(nose_down_deg=0.0, left_up_deg=0.0):
    """The base IMU's up (x ahead, y left, z up) of a base pitched nose down and rolled left side up."""
    p, r = math.radians(nose_down_deg), math.radians(left_up_deg)
    return np.array([-math.sin(p) * math.cos(r), math.sin(r), math.cos(p) * math.cos(r)])


def test_a_base_leaning_nose_down_or_left_side_up_moves_the_camera_up_as_the_floor_sees_it():
    up = mount_up(4.0, 1.0)
    pitch, roll = pitch_roll(tilted_up(up, base(), base(nose_down_deg=2.5)))
    assert abs(pitch - 6.5) < 0.05 and abs(roll - 1.0) < 0.05          # the camera looks further down
    pitch, roll = pitch_roll(tilted_up(up, base(), base(left_up_deg=2.0)))
    assert abs(pitch - 4.0) < 0.05 and abs(roll + 1.0) < 0.05          # its right side goes down
    assert np.allclose(tilted_up(up, base(1.0, 1.0), base(1.0, 1.0)), up)


def test_a_rug_under_two_wheels_tilts_the_mount_in_use_and_a_knock_is_still_a_drift():
    rng = np.random.default_rng(7)
    cal = MountCalibration(profile_mount(mount_up(0.0, 0.0), 0.15), None, RANGE)
    level = [render(4.0, 1.0, 0.2, DEFAULT_NOISE, rng) for _ in range(MEASURE_FRAMES)]
    assert feed(cal, level, base_up=base()) == ["measured"]
    assert np.allclose(cal.mount.base_up, base(), atol=1e-6)
    on_rug = [render(6.0, -0.5, 0.2, DEFAULT_NOISE, rng) for _ in range(CHECK_EVERY * DRIFT_FRAMES)]
    rug = base(nose_down_deg=2.0, left_up_deg=1.5)
    assert feed(cal, on_rug, base_up=rug) == ["tilted"]                # followed, not a drift
    status = cal.status()
    assert abs(status["pitch_deg"] - 6.0) < 0.05 and abs(status["roll_deg"] + 0.5) < 0.05
    assert status["measured"] == {"pitch_deg": round(cal.mount.pitch_deg, 3), "roll_deg": round(cal.mount.roll_deg, 3)}
    assert abs(status["base_tilt_deg"] - 2.5) < 0.05 and not status["contradicted"]
    assert feed(cal, level[:2], base_up=base()) == ["tilted"]          # back on the level floor
    assert TILT_STEP_DEG > 0.1
    assert feed(cal, [render(4.0, 1.0, 0.2)], base_up=base(0.1)) == []  # a tilt within the step is not followed
    knocked = [render(6.0, -0.5, 0.2, DEFAULT_NOISE, rng) for _ in range(CHECK_EVERY * DRIFT_FRAMES)]
    assert feed(cal, knocked, base_up=base()) == ["drift"]             # the same lean with a level base: the mount


def test_a_mount_measured_on_a_tilted_base_is_right_on_the_level_floor():
    rng = np.random.default_rng(8)
    cal = MountCalibration(profile_mount(mount_up(0.0, 0.0), 0.15), None, RANGE)
    tilted = [render(6.0, -0.5, 0.2, DEFAULT_NOISE, rng) for _ in range(MEASURE_FRAMES)]
    assert feed(cal, tilted, base_up=base(nose_down_deg=2.0, left_up_deg=1.5)) == ["measured"]
    level = [render(4.0, 1.0, 0.2, DEFAULT_NOISE, rng) for _ in range(CHECK_EVERY * DRIFT_FRAMES)]
    assert feed(cal, level, base_up=base()) == ["tilted"]
    assert np.degrees(np.arccos(np.clip(cal.up @ mount_up(4.0, 1.0), -1, 1))) < 0.1


def test_without_an_imu_the_mount_is_used_as_measured():
    rng = np.random.default_rng(9)
    cal = MountCalibration(profile_mount(mount_up(0.0, 0.0), 0.15), None, RANGE)
    assert feed(cal, [render(4.0, 1.0, 0.2, DEFAULT_NOISE, rng) for _ in range(MEASURE_FRAMES)]) == ["measured"]
    assert cal.mount.base_up is None and cal.status()["base_tilt_deg"] is None
    assert feed(cal, [render(4.0, 1.0, 0.2)], base_up=base(nose_down_deg=3.0)) == []   # nothing to compare with
    assert np.allclose(cal.up, cal.mount.up)


def test_the_mount_is_stored_and_a_bad_file_is_not_used(tmp_path):
    cal = MountCalibration(profile_mount(mount_up(0.0, 0.0), 0.15), None, RANGE)
    cal.set_manual({"pitch_deg": 2.5, "roll_deg": -1.0, "height_m": 0.19}, 1700000000.0)
    path = tmp_path / "cognitus" / "camera_mount.json"
    save_mount(str(path), cal.mount)
    stored, why = load_mount(str(path))
    assert why == "" and (stored.pitch_deg, stored.roll_deg, stored.height_m, stored.source) == (2.5, -1.0, 0.19,
                                                                                                "manual")
    assert stored.base_up is None
    cal.mount.base_up = tuple(base(nose_down_deg=1.0))
    save_mount(str(path), cal.mount)
    assert np.allclose(load_mount(str(path))[0].base_up, base(nose_down_deg=1.0), atol=1e-6)
    path.write_text('{"pitch_deg": 2.5, "roll_deg": -1.0, "height_m": 9.0}')
    assert load_mount(str(path))[0] is None and "height_m" in load_mount(str(path))[1]
    assert load_mount(str(tmp_path / "none.json")) == (None, "no stored mount")
