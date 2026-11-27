"""ScanNet v2 as distributed (``scannet``): the label file, a scene's files, truths, detection masks, matching."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scannet import Scene, decode_mask, match_instances, read_labels, rle_counts, stamp, truth  # noqa: E402
from toy_tree import TOY  # noqa: E402

HEADER = ("id", "raw_category", "category", "count", "nyu40id", "eigen13id", "nyuClass", "nyu40class", "eigen13class",
          "ModelNet40", "ModelNet10", "ShapeNetCore55", "synsetoffset", "wnsynsetid", "wnsynsetkey", "mpcat40",
          "mpcat40index")
ROWS = (("2", "chair", "chair", "4410", "5", "n03001627", "chair.n.01"),
        ("40", "cup", "cup", "157", "40", "n03797390", "mug.n.04"),
        ("3", "big armchair", "armchair", "20", "5", "n02738535", "armchair.n.01"),
        ("50", "stool", "stool", "221", "40", "n04326896", "stool.n.01"),
        ("51", "mug", "mug", "30", "40", "n03797390", "mug.n.04"),
        ("60", "thing", "object", "5", "", "", ""))


INSTANCES = np.zeros((6, 8), dtype=np.uint8)
INSTANCES[1:3, 1:4] = 1                                        # the chair (objectId 0)
INSTANCES[3:6, 4:8] = 2                                        # the table (objectId 1)


def label_file(folder: Path, rows=ROWS) -> Path:
    """The label file as distributed: every column, lines ending in CR LF."""
    lines = ["\t".join(HEADER)]
    for i, raw, category, count, nyu40, synset, key in rows:
        values = dict(id=i, raw_category=raw, category=category, count=count, nyu40id=nyu40, wnsynsetid=synset,
                      wnsynsetkey=key)
        lines.append("\t".join(values.get(h, "") for h in HEADER))
    path = folder / "scannetv2-labels.combined.tsv"
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode())
    return path


def test_the_label_file_is_read_by_raw_category_with_its_wordnet_key(tmp_path):
    labels = read_labels(label_file(tmp_path))
    assert labels["chair"].id == 2 and labels["chair"].nyu40id == 5 and labels["chair"].sense == "chair.n.01"
    assert labels["big armchair"].category == "armchair"
    assert labels["thing"].nyu40id == 0 and labels["thing"].sense == ""


def test_the_truth_is_the_annotators_trusted_word_else_scannets_key(tmp_path):
    labels = read_labels(label_file(tmp_path))
    assert truth("chair", labels["chair"], TOY) == ("chair.n.01", "word")
    assert truth("cup", labels["cup"], TOY) == ("cup.n.01", "word")
    assert truth("cup", labels["cup"], TOY, scannet_senses=True) == ("mug.n.04", "scannet")
    assert truth("big armchair", labels["big armchair"], TOY) == ("armchair.n.01", "word")
    assert truth("stool", labels["stool"], TOY) == ("stool.n.01", "scannet")
    assert truth("mug", labels["mug"], TOY) == ("mug.n.04", "scannet")      # an unreviewed word is no truth
    assert truth("thing", labels["thing"], TOY) == ("", "none")
    assert truth("unlisted", None, TOY) == ("", "none")


def scene_folder(root: Path, name: str = "scene0000_00", objects=("chair", "table"), instances=INSTANCES,
                 frames=(0, 2, 10)) -> Path:
    """A scene as :class:`scannet.Scene` reads it: the aggregation and the unpacked instance projection."""
    folder = root / name
    (folder / "instance-filt").mkdir(parents=True)
    groups = [{"id": i, "objectId": i, "segments": [i], "label": label} for i, label in enumerate(objects)]
    (folder / f"{name}.aggregation.json").write_text(json.dumps({"sceneId": name, "segGroups": groups}))
    for frame in frames:
        cv2.imwrite(str(folder / "instance-filt" / f"{frame}.png"), instances)
    cv2.imwrite(str(folder / "instance-filt" / "thumbnail.png"), instances)
    return folder


def test_a_scene_reads_its_objects_frames_and_projections(tmp_path):
    scene = Scene(scene_folder(tmp_path))
    assert scene.name == "scene0000_00"
    assert scene.objects() == {0: "chair", 1: "table"}
    assert scene.frames() == [0, 2, 10]
    instances = scene.instances(2)
    assert instances.dtype == np.uint8 and instances[1, 1] == 1 and instances[5, 7] == 2
    assert stamp(30) == 1.0


def test_compressed_run_lengths_decode_as_pycocotools_writes_them():
    assert rle_counts("151M") == [1, 5, 1, 2]                 # the fourth count stored as 2 - 5
    assert rle_counts("X1") == [40]                            # 40 needs a second character
    assert rle_counts("3T32^N") == [3, 100, 2, 50]             # 50 - 100 over two characters


def test_a_run_length_mask_runs_down_the_columns():
    expected = np.array([[0, 1, 0], [1, 1, 1], [1, 1, 1]], dtype=bool)
    assert np.array_equal(decode_mask({"size": [3, 3], "counts": [1, 5, 1, 2]}, (3, 3)), expected)
    assert np.array_equal(decode_mask({"size": [3, 3], "counts": "151M"}, (3, 3)), expected)
    with pytest.raises(ValueError):
        decode_mask({"size": [3, 4], "counts": [1, 5, 1, 2]}, (3, 3))
    with pytest.raises(ValueError):
        decode_mask({"size": [3, 3], "counts": [1, 5]}, (3, 3))


def test_a_polygon_mask_is_filled_with_its_border():
    flat = decode_mask({"polygon": [1, 1, 4, 1, 4, 4, 1, 4]}, (6, 6))
    assert flat.sum() == 16 and flat[1:5, 1:5].all()
    nested = decode_mask({"polygon": [[0, 0, 1, 0, 1, 1, 0, 1], [3, 3, 4, 3, 4, 4, 3, 4]]}, (6, 6))
    assert nested.sum() == 8


def test_a_mask_goes_to_the_instance_it_overlaps_best_above_the_iou():
    table = INSTANCES == 2
    corner = np.zeros_like(table)
    corner[5, 7] = True
    background = np.zeros_like(table)
    background[0:3, 4:8] = True
    both = INSTANCES > 0                                       # 12 of its 18 pixels are the table's
    assert match_instances([table, corner, background, both], INSTANCES) == [(1, 12), (-1, 0), (-1, 0), (1, 12)]
    assert match_instances([corner], INSTANCES, min_iou=0.05) == [(1, 1)]
