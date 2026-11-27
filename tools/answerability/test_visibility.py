"""Which annotated objects an episode showed (``visibility.py``): pixels matched to the annotated mesh, the entry rule
of the object map, and the objects the map holds."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import visibility  # noqa: E402
from scannet_sens import RGBDFrame  # noqa: E402

CAMERA = (2.0, 0.0, 1.5, 0.0, 2.0, 1.5, 0.0, 0.0, 1.0)       # 4 x 4 pixels, the optical axis through their middle
LEVEL = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)                  # the optical frame is the map's


def test_a_frame_shows_the_objects_whose_mesh_its_depth_meets_and_nothing_nearer_or_unposed(tmp_path, monkeypatch):
    grid = np.arange(-2.0, 2.0001, 0.01)
    x, y = np.meshgrid(grid, grid)
    vertices = np.stack([x.ravel(), y.ravel(), np.full(x.size, 2.0)], axis=1)       # a wall 2 m ahead
    owner = np.where(vertices[:, 0] < 0, 7, 9)                                      # left half 7, right half 9
    depths = [np.full((4, 4), 2.0), np.full((4, 4), 1.0), np.full((4, 4), 2.0)]     # the wall, then something nearer
    poses = [LEVEL, LEVEL, None]

    def frames(path, every_s):
        for i, (depth, pose) in enumerate(zip(depths, poses)):
            yield RGBDFrame(stamp=i * 9 / 30, index=i * 9, bgr=np.zeros((4, 4, 3), np.uint8), depth_m=depth,
                            camera_matrix=CAMERA, pose=pose)

    import scannet_sens
    monkeypatch.setattr(scannet_sens, "frames", frames)
    monkeypatch.setattr(scannet_sens, "vertex_objects", lambda scene_dir: (vertices, owner))
    record = visibility.scan_visibility(tmp_path / "scene0000_00", 600, 0.3, (0.3, 3.5))
    assert record["objects"] == {"7": [[0, 8]], "9": [[0, 8]]}
    assert [(f["index"], f["posed"], f["matched"]) for f in record["frames"]] == [(0, True, 1.0), (9, True, 0.0),
                                                                                (18, False, 0.0)]


def test_an_object_is_seen_after_enough_large_views_spread_over_enough_time():
    record = {"frames": [{"index": i, "stamp": i / 30} for i in range(0, 60, 9)],
              "objects": {"1": [[0, 50], [9, 50], [18, 50], [36, 50]],      # four views over 1.2 s
                          "2": [[0, 50], [9, 50], [18, 50], [27, 50]],      # four views over 0.9 s
                          "3": [[0, 50], [9, 50], [18, 50], [36, 10]]}}     # the fourth view too small
    assert visibility.seen(record, min_pixels=20, sightings=4, seconds=1.0) == {1}
    assert visibility.view_needed(record["objects"]["3"], 4) == 10 and visibility.view_needed([[0, 5]], 4) == 0


def test_the_map_holds_an_annotated_object_when_a_measured_object_of_its_class_lies_in_its_box():
    state = {"objects": {"1": {"label": "chair", "alternatives": [], "position": [1.0, 0.0, 0.4]},
                         "2": {"label": "chair", "alternatives": [], "position": [3.0, 0.0, 0.4]},
                         "3": {"label": "table", "alternatives": [], "position": [5.0, 0.0, 0.4]}},
             "colours": {}, "held": [], "ended": [], "against": []}
    box = {"size": [0.6, 0.6, 0.9], "rotation": np.eye(3).tolist()}
    rows = [dict(box, object_id=4, benchmark="chair", centre=[1.0, 0.0, 0.45]),
            dict(box, object_id=5, benchmark="chair", centre=[5.0, 0.0, 0.45]),     # a table stands there
            dict(box, object_id=6, benchmark="picture", centre=[3.0, 0.0, 0.45])]   # a class no word names
    held = visibility.held(state, ["chair", "table"], rows, {"chair": "chair", "table": "table"})
    assert held == {4: ["1"]}
