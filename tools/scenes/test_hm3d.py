"""OpenEQA's HM3D episodes as RGB-D frames (``hm3d.py``), on a tiny episode written with the record functions of
``hm3d_poses.py``, the tool that writes the real ones."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hm3d  # noqa: E402
import hm3d_poses as hp  # noqa: E402

EPISODE = "000-hm3d-TESTSCENE01"
WIDTH, HEIGHT = 8, 6


def write_episode(root: Path, accepted=(True, False, True), complete: bool = True) -> Path:
    """Three frames of a camera 1.5 m above habitat's floor at (1, -2), turned 90 degrees to the left, its depth 1.5 m
    except one pixel with none; the second frame's pose not accepted."""
    colour, out = root / "colour" / EPISODE, root / "out" / EPISODE
    colour.mkdir(parents=True), out.mkdir(parents=True)
    with open(out / "poses.jsonl", "w") as f:
        for k, ok in enumerate(accepted):
            cv2.imwrite(str(colour / f"{k:05d}-rgb.png"), np.full((HEIGHT, WIDTH, 3), 10 * k, np.uint8))
            depth = np.full((HEIGHT, WIDTH), 1500, np.uint16)
            depth[0, 0] = 0
            cv2.imwrite(str(out / f"{k:05d}-depth.png"), depth)
            f.write(json.dumps(dict(hp.pose_record(k, [1.0, 1.5, -2.0, 90.0, 0.0, 0.0], 1.0), accepted=ok)) + "\n")
    if complete:
        (out / "episode.json").write_text(json.dumps({"intrinsics": hp.intrinsics(WIDTH, HEIGHT).tolist(),
                                                      "depth_png_units_per_m": hp.DEPTH_SCALE}))
    return out


def test_frames_carry_metres_the_camera_matrix_and_a_map_pose_with_z_up(tmp_path):
    out = write_episode(tmp_path)
    got = list(hm3d.frames(out, tmp_path / "colour", every_s=0.3))
    assert [(f.index, f.stamp) for f in got] == [(0, 0.0), (2, pytest.approx(0.6))]   # frame 1's pose not accepted
    first = got[0]
    assert first.bgr.shape == (HEIGHT, WIDTH, 3) and np.isnan(first.depth_m[0, 0])
    assert first.depth_m[1, 1] == pytest.approx(1.5)
    assert first.camera_matrix == pytest.approx(tuple(hp.intrinsics(WIDTH, HEIGHT).ravel()))
    assert first.pose[:3] == pytest.approx((1.0, 2.0, 1.5))                # map (x, -z, y) of habitat's (x, y, z)
    rotation = Rotation.from_quat(first.pose[3:]).as_matrix()
    assert rotation[:, 2] == pytest.approx([-1.0, 0.0, 0.0], abs=1e-6)     # looking along habitat's -x, the map's -x
    assert rotation[:, 1] == pytest.approx([0.0, 0.0, -1.0], abs=1e-6)     # the image's down is the map's down


def test_frames_are_kept_every_every_s_of_their_placed_time(tmp_path):
    out = write_episode(tmp_path, accepted=(True, True, True))
    assert [f.index for f in hm3d.frames(out, tmp_path / "colour", every_s=0.6)] == [0, 2]
    assert [f.index for f in hm3d.frames(out, tmp_path / "colour")] == [0, 1, 2]
    out = write_episode(tmp_path / "late", accepted=(True, True, False))
    assert [f.index for f in hm3d.frames(out, tmp_path / "late" / "colour", every_s=0.6)] == [0]


def test_an_episode_still_being_written_is_refused(tmp_path):
    out = write_episode(tmp_path, complete=False)
    with pytest.raises(FileNotFoundError):
        next(hm3d.frames(out, tmp_path / "colour"))
