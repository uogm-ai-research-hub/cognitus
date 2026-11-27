"""ScanNet's annotated instances (``scannet_sens.py``) on a tiny synthetic scan written as ScanNet distributes one:
the label file, the binary PLY mesh, its segments, the aggregation and the axis alignment; the boxes come out in the
map of the recording's poses."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scannet_sens  # noqa: E402

TURN = Rotation.from_euler("z", 30, degrees=True).as_matrix()       # the mesh turned about the vertical
SHIFT = np.array([-2.0, 1.0, -0.1])
HEADER = ("id", "raw_category", "category", "count", "nyu40id", "eigen13id", "nyuClass", "nyu40class", "eigen13class")
# the chair's and the kitchen cabinet's corners in the aligned frame, then a vertex of the floor (no object)
CHAIR = np.array([[0.0, 0.0, 0.0], [0.5, 0.4, 0.9]])
CABINET = np.array([[1.0, 2.0, 0.0], [1.6, 2.5, 0.8]])


def write_scan(root: Path, name: str = "scene0000_00") -> Path:
    folder = root / name
    folder.mkdir()
    aligned = np.vstack([CHAIR, CABINET, [[3.0, 3.0, 0.0]]])
    vertices = (aligned - SHIFT) @ TURN                    # into the map: the alignment's inverse
    record = np.zeros(len(vertices), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"),
                                            ("green", "u1"), ("blue", "u1"), ("alpha", "u1")])
    record["x"], record["y"], record["z"] = vertices.T
    header = ("ply\nformat binary_little_endian 1.0\ncomment VCGLIB generated\n"
              f"element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\n"
              "element face 1\nproperty list uchar int vertex_indices\nend_header\n")
    face = np.array([3], dtype="u1").tobytes() + np.array([0, 1, 2], dtype="<i4").tobytes()
    (folder / f"{name}_vh_clean_2.ply").write_bytes(header.encode() + record.tobytes() + face)
    (folder / f"{name}_vh_clean_2.0.010000.segs.json").write_text(json.dumps(
        {"params": {}, "sceneId": name, "segIndices": [7, 7, 9, 9, 4]}))
    groups = [{"id": 0, "objectId": 0, "segments": [7], "label": "chair"},
              {"id": 1, "objectId": 1, "segments": [9], "label": "kitchen cabinets"},
              {"id": 2, "objectId": 2, "segments": [11], "label": "lamp"}]                 # no vertex: left out
    (folder / f"{name}.aggregation.json").write_text(json.dumps({"sceneId": f"scannet.{name}", "segGroups": groups}))
    align = np.eye(4)
    align[:3, :3], align[:3, 3] = TURN, SHIFT
    (folder / f"{name}.txt").write_text("axisAlignment = " + " ".join(f"{v:.6f}" for v in align.ravel()) +
                                        " \ncolorHeight = 968\ncolorWidth = 1296\n")
    return folder


def label_file(root: Path) -> Path:
    rows = [("2", "chair", "chair", "4410", "5"), ("7", "kitchen cabinets", "cabinet", "310", "3"),
            ("60", "object", "object", "5", "")]
    lines = ["\t".join(HEADER)] + ["\t".join(r + ("",) * (len(HEADER) - len(r))) for r in rows]
    path = root / "scannetv2-labels.combined.tsv"
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode())
    return path


def test_the_label_file_maps_raw_categories_to_nyu40_ids(tmp_path):
    assert scannet_sens.nyu40_ids(label_file(tmp_path)) == {"chair": 5, "kitchen cabinets": 3, "object": 0}


def test_the_mesh_vertices_are_read_before_the_faces(tmp_path):
    folder = write_scan(tmp_path)
    vertices = scannet_sens.mesh_vertices(folder / "scene0000_00_vh_clean_2.ply")
    assert vertices.shape == (5, 3)
    np.testing.assert_allclose(vertices @ TURN.T + SHIFT, np.vstack([CHAIR, CABINET, [[3, 3, 0]]]), atol=1e-5)


def test_a_mesh_in_another_format_is_refused(tmp_path):
    path = tmp_path / "mesh.ply"
    path.write_bytes(b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nend_header\n0\n")
    with pytest.raises(ValueError):
        scannet_sens.mesh_vertices(path)


def test_instances_are_boxed_in_the_aligned_frame_and_placed_in_the_map(tmp_path):
    folder = write_scan(tmp_path)
    found = scannet_sens.instances(folder, scannet_sens.nyu40_ids(label_file(tmp_path)))
    assert [(i.object_id, i.raw_category, i.nyu40, i.benchmark) for i in found] == \
        [(0, "chair", 5, "chair"), (1, "kitchen cabinets", 3, "cabinet")]
    for instance, corners in zip(found, (CHAIR, CABINET)):
        box = instance.box
        np.testing.assert_allclose(box.size, corners[1] - corners[0], atol=1e-5)
        np.testing.assert_allclose(box.rotation, TURN.T, atol=1e-5)     # six decimals in the file
        expected = (np.array([[x, y, z] for x in corners[:, 0] for y in corners[:, 1] for z in corners[:, 2]])
                    - SHIFT) @ TURN
        got = box.corners()
        assert np.abs(got[:, None, :] - expected[None, :, :]).max(axis=2).min(axis=1).max() < 1e-5
        assert box.rotation[:, 2] @ [0, 0, 1] == pytest.approx(1.0)        # the alignment keeps z up


def test_the_benchmark_has_twenty_classes_and_nothing_outside_it_is_named():
    assert len(scannet_sens.BENCHMARK) == 20
    instance = scannet_sens.Instance(0, "lamp", 35, None)
    assert instance.benchmark == ""


def test_the_export_keeps_every_instance_with_its_class_and_box(tmp_path):
    folder = write_scan(tmp_path)
    scannet_sens.main([str(folder), "--labels", str(label_file(tmp_path)), "--out", str(tmp_path / "out")])
    record = json.loads((tmp_path / "out" / "scene0000_00.json").read_text())
    assert [(r["raw_category"], r["nyu40"], r["benchmark"]) for r in record["instances"]] == \
        [("chair", 5, "chair"), ("kitchen cabinets", 3, "cabinet")]
    np.testing.assert_allclose(record["instances"][1]["size"], CABINET[1] - CABINET[0], atol=1e-4)
    np.testing.assert_allclose(record["instances"][1]["rotation"], TURN.T, atol=1e-5)


def test_every_vertex_knows_the_annotated_object_it_belongs_to(tmp_path):
    vertices, owner = scannet_sens.vertex_objects(write_scan(tmp_path))
    assert vertices.shape == (5, 3) and owner.tolist() == [0, 0, 1, 1, -1]        # the floor vertex: no object
