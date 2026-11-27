"""The NYU pilot (``nyu_pilot``) on hand-made data: the labelled set's file layout, finding a labelled frame in a
recording, placing class names, the product's tracker over a small scene, and the summary."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cognitus_spatial.detection import Detection  # noqa: E402
from cognitus_spatial.pipeline import SceneFrame  # noqa: E402
from cognitus_spatial.tracking import TrackingConfig  # noqa: E402
from cognitus_spatial.vocabulary import Entry, ObjectVocabulary  # noqa: E402

from evidence import scene_object  # noqa: E402
from loss import Judge  # noqa: E402
from nyu_pilot import (Labelled, LabelledSet, demo_scenes, find_frames, labelled_objects, place,  # noqa: E402
                       run_scene, summarise)
from rgbd import RGBDFrame, nyu_frames  # noqa: E402
from toy_tree import LABELS  # noqa: E402
from cognitus_spatial.track_naming import Tree  # noqa: E402

VOCAB = ObjectVocabulary({label: Entry(sense, trusted, label, chain)
                          for label, (sense, chain, trusted) in LABELS.items()},
                         {"seat": ("seat.n.03",), "mug": ("mug.n.04",), "vessel": ("cup.n.01", "mug.n.04"),
                          "seating": ("chair.n.01", "seat.n.03")}, {})
TREE = Tree.from_vocabulary(VOCAB)


def smooth(seed: int, h: int = 480, w: int = 640) -> np.ndarray:
    small = np.random.default_rng(seed).integers(0, 256, (6, 8, 3)).astype(np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def sequence(folder: Path, count: int = 6) -> Path:
    """A recording as ``data/sequences_full`` keeps it, one frame every 0.1 s."""
    (folder / "rgb").mkdir(parents=True)
    (folder / "depth").mkdir()
    for k in range(count):
        cv2.imwrite(str(folder / "rgb" / f"{k:06d}.jpg"), smooth(k), [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(folder / "depth" / f"{k:06d}.png"), np.full((480, 640), 1500, dtype=np.uint16))
    meta = {"timestamps_s": [0.1 * k for k in range(count)], "camera_matrix": [[500, 0, 320], [0, 500, 240], [0, 0, 1]]}
    (folder / "meta.json").write_text(json.dumps(meta))
    return folder


def test_each_labelled_class_and_instance_is_one_object():
    labels = np.array([[0, 3, 3], [5, 5, 3], [5, 0, 3]])
    instances = np.array([[1, 1, 2], [1, 1, 2], [2, 0, 2]])
    objects, classes = labelled_objects(labels, instances)
    assert classes == [3, 3, 5, 5]
    assert objects.tolist() == [[0, 1, 2], [3, 3, 2], [4, 0, 2]]


def test_the_labelled_set_is_read_with_its_transposed_arrays_and_string_references(tmp_path):
    h5py = pytest.importorskip("h5py")
    rgb = smooth(1, 4, 5)[:, :, ::-1]
    labels = np.zeros((4, 5), dtype=np.uint16)
    labels[1:3, 1:3] = 2
    with h5py.File(tmp_path / "labelled.mat", "w") as f:
        refs = f.create_group("#refs#")
        for key, texts in (("names", ("wall", "chair")), ("rawRgbFilenames", ("kitchen_0001/r-1.5-2.ppm",
                                                                              "office_0002/r-3.5-4.ppm"))):
            column = f.create_dataset(key, (1, len(texts)), dtype=h5py.ref_dtype)
            for i, text in enumerate(texts):
                column[0, i] = refs.create_dataset(f"{key}{i}", data=np.array([[ord(c)] for c in text],
                                                                              dtype=np.uint16)).ref
        f["images"] = np.stack([rgb.transpose(2, 1, 0)] * 2)
        f["labels"] = np.stack([labels.T] * 2)
        f["instances"] = np.stack([(labels > 0).astype(np.uint8).T] * 2)
    data = LabelledSet(tmp_path / "labelled.mat")
    assert data.names == ("wall", "chair") and data.frames("office_0002") == [1]
    frame = data.frame(1)
    assert frame.rgb == "office_0002/r-3.5-4.ppm" and frame.names == ("chair",)
    assert np.array_equal(frame.image, rgb[:, :, ::-1]) and frame.objects[1, 1] == 1 and frame.objects.sum() == 4


def test_a_labelled_image_is_found_in_the_recording_and_a_foreign_one_is_not(tmp_path):
    seq = sequence(tmp_path / "scene")
    found = find_frames([smooth(4), smooth(99)], seq)
    assert found[0][0] == 4 and found[0][1] < 3
    assert found[1][0] == -1


def test_the_reader_keeps_the_labelled_frames_and_spaces_the_others_from_them(tmp_path):
    seq = sequence(tmp_path / "scene")
    assert [f.index for f in nyu_frames(seq, 0.25)] == [0, 3]
    assert [f.index for f in nyu_frames(seq, 0.25, keep={2})] == [0, 2, 5]


def test_class_names_are_placed_by_the_vocabulary_and_the_rest_reported_apart():
    assert place("chair", TREE, VOCAB) == ("chair.n.01", "label")
    assert place("chairs", TREE, VOCAB) == ("chair.n.01", "label")
    assert place("mug", TREE, VOCAB) == ("mug.n.04", "word")        # an unreviewed label: the word's one sense
    assert place("vessel", TREE, VOCAB) == ("", "ambiguous")
    assert place("seating", TREE, VOCAB) == ("", "ambiguous")      # a label sense and a category sense
    assert place("seat", TREE, VOCAB) == ("", "unplaced")           # its one sense is a category, no label's
    assert place("wall", TREE, VOCAB) == ("", "unknown")


class Pipeline:
    """The detector and relation engine replaced by fixed detections per frame."""

    def __init__(self, detections):
        self.detections = detections

    def set_intrinsics(self, camera_matrix):
        pass

    def process(self, bgr, depth_m, stamp=0.0):
        dets = self.detections[int(round(stamp))]
        objects = [scene_object(d.label, d.confidence, d.bbox, "KNOWN") for d in dets]
        return SceneFrame(stamp, 64, 48, objects, detections=list(dets))


def box(label, confidence, y0, y1, x0, x1):
    mask = np.zeros((48, 64), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return Detection(label, confidence, (x0, y0, x1, y1), mask)


def test_a_labelled_object_gets_the_frame_name_the_committed_name_and_the_rules_name():
    chair = [box("chair", 0.9, 10, 30, 10, 30)] * 3 + [box("table", 0.5, 10, 30, 10, 30)]
    cup = [box("cup", 0.8, 10, 20, 40, 50)]
    detections = [[chair[0]], [chair[1]], [chair[2]] + cup, [chair[3]] + cup]
    objects = np.zeros((48, 64), dtype=np.int32)
    objects[10:30, 10:30], objects[10:20, 40:50], objects[30:40, 40:60], objects[0:5, :] = 1, 2, 3, 4
    lab = Labelled(7, "scene/r-1.0-1.ppm", np.zeros((48, 64, 3), np.uint8), objects, ("chair", "cup", "sofa", "wall"))
    frames = [RGBDFrame(float(k), k, np.zeros((48, 64, 3), np.uint8), np.ones((48, 64), np.float32), (0,) * 9)
              for k in range(4)]
    rows = run_scene(Pipeline(detections), TrackingConfig(), frames, {3: lab}, Judge(TREE),
                     lambda name: place(name, TREE, VOCAB), "scene", 0.51)
    chair_row, cup_row, sofa_row, wall_row = rows
    assert chair_row["frame_label"] == "table" and chair_row["frame_confidence"] == 0.5
    assert chair_row["committed"] == "chair" and chair_row["confirmed"] and chair_row["sightings"] == 4
    # sightings counted and faded at 3 s: chair 2^-3/4 + 2^-1/2 + 2^-1/4 = 2.143, table 1; shares over E + 1.5
    assert chair_row["committed_share"] == pytest.approx(2.143 / 4.643, abs=1e-3)
    assert chair_row["frame_share"] == pytest.approx(1 / 4.643, abs=1e-3)
    # the tracker confirms the chair's track at its third frame (2 s), where chair holds 2.548 / 4.048 = 0.63 and is
    # said; it is kept at 3 s, though chair holds 0.46 and furniture 0.68 then
    assert chair_row["category"] == "chair.n.01" and chair_row["category_share"] == pytest.approx(0.462, abs=1e-3)
    assert (chair_row["frame_name"], chair_row["frame_up"]) == ("wrong", "right")       # table, one level up furniture
    assert (chair_row["committed_name"], chair_row["category_name"]) == ("right", "right")
    assert cup_row["committed"] is None and cup_row["committed_name"] == "silent" and cup_row["frame_name"] == "right"
    # cup holds 1.841 / 3.341 = 0.55, above the threshold, but its track is not confirmed (two frames): silent
    assert cup_row["frame_share"] == pytest.approx(0.551, abs=1e-3) and not cup_row["confirmed"]
    assert cup_row["category"] is None and cup_row["category_name"] == "silent"
    assert not sofa_row["matched"] and sofa_row["truth"] == "sofa.n.01"
    assert not wall_row["matched"] and (wall_row["truth"], wall_row["source"]) == ("", "unknown")


def test_the_demo_scenes_are_the_sequences_the_scenarios_replay(tmp_path):
    (tmp_path / "a.yaml").write_text("scene: kitchen\nsequence: data/sequences_full/kitchen_0010\n")
    (tmp_path / "b.yaml").write_text("scene: cafe\nsequence: data/sequences_full/cafe_0001c\n")
    assert demo_scenes(tmp_path) == {"kitchen_0010", "cafe_0001c"}


def row(scene, frame, confidence, share, committed, committed_share, frame_up, committed_up, category):
    return {"scene": scene, "nyu": "x", "truth": "x.n.01", "source": "label", "matched": True, "confirmed": True,
            "frame_name": frame, "frame_confidence": confidence, "frame_share": share, "committed_name": committed,
            "committed_share": committed_share, "frame_up": frame_up, "committed_up": committed_up,
            "category_name": category}


def test_the_summary_counts_the_names_backing_off_and_how_well_each_score_separates():
    s1 = [row("s1", "right", 0.9, 0.8, "right", 0.8, None, None, "right"),
          row("s1", "wrong", 0.9, 0.2, "right", 0.7, "right", None, "right"),
          row("s1", "finer", 0.5, 0.3, "finer", 0.3, "right", "right", "right")]
    s2 = [row("s2", "right", 0.5, 0.6, "silent", None, None, None, "silent"),
          row("s2", "wrong", 0.7, 0.1, "wrong", 0.1, "silent", "wrong", "silent"),
          row("s2", "right", 0.6, 0.9, "right", 0.9, None, None, "right"),
          {"scene": "s2", "nyu": "wall", "truth": "", "source": "unknown", "matched": False},
          {"scene": "s2", "nyu": "sofa", "truth": "sofa.n.01", "source": "label", "matched": False}]
    scenes = [{"scene": "s1", "labelled": [{"frame": 3}, {"frame": -1}], "objects": s1},
              {"scene": "s2", "labelled": [{"frame": 9}], "objects": s2}]
    whole = summarise(scenes, draws=50, demo={"s1"})
    assert set(whole) == {"all", "demo", "other", "per_scene"} and whole["per_scene"]["s1"]["demo"]
    assert (whole["demo"]["counts"]["matched"], whole["other"]["counts"]["matched"]) == (3, 3)
    assert (whole["demo"]["names"]["frame"]["wrong"]["k"], whole["other"]["names"]["frame"]["wrong"]["k"]) == (2, 1)
    assert whole["other"]["names"]["committed"]["wrong"]["n"] == 2
    assert whole["other"]["separation"]["same_names"]["n"] == 3
    assert set(summarise(scenes, draws=5)) == {"all", "per_scene"}
    report = whole["all"]
    c = report["counts"]
    assert (c["labelled_frames"], c["found"], c["objects"], c["placed"], c["matched"]) == (3, 2, 8, 7, 6)
    assert report["not_placed"] == {"unknown": {"wall": 1}}
    names = report["names"]
    assert (names["frame"]["wrong"]["k"], names["frame"]["wrong"]["n"], names["frame"]["finer"]) == (3, 6, 1)
    committed = names["committed"]
    assert (committed["wrong"]["k"], committed["wrong"]["n"], committed["silent"]) == (2, 5, 1)
    assert (names["category"]["wrong"]["k"], names["category"]["wrong"]["n"]) == (0, 4)
    frame = report["back_off"]["frame"]
    up = frame["right_one_level_up"]
    assert (up["k"], up["n"], frame["silent_one_level_up"]) == (2, 3, 1)
    assert frame["right_one_level_up_of_strictly_wrong"]["k"] == 1 and frame["category_right"]["k"] == 2
    same = report["separation"]["same_names"]
    assert same["auc"] == [pytest.approx(4 / 9, abs=1e-4), 1.0] and same["over_scenes"]["clusters"] == 2
    assert same["over_objects"]["clusters"] == 6 and len(same["over_objects"]["difference"]) == 2
    own = report["separation"]["own_names"]
    assert own["n"] == 5 and own["auc"] == [pytest.approx(3.5 / 6, abs=1e-4), 1.0]
