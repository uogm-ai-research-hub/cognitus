"""Detector selection: which model takes names, and when its TensorRT engine serves the frames (no model loaded)."""

import pytest

from cognitus_spatial import Detector


def test_prompt_free_model_has_fixed_names_and_uses_its_engine(tmp_path):
    weights = tmp_path / "yoloe-11s-seg-pf.pt"
    weights.write_bytes(b"")
    assert Detector(str(weights)).backend == "pytorch"           # no engine built yet
    (tmp_path / "yoloe-11s-seg-pf_fp16.engine").write_bytes(b"")
    d = Detector(str(weights))
    assert d.backend == "tensorrt" and d.has_masks and not d.is_open_vocabulary
    with pytest.raises(ValueError):
        d.extend_vocabulary(["kettle"])


def test_the_labels_are_read_from_the_model_once(tmp_path):
    # before its first prediction an exported model loads itself again for every read of its names
    class Model:
        reads = 0

        @property
        def names(self):
            Model.reads += 1
            return {1: "table", 0: "chair"}

    d = Detector(str(tmp_path / "yoloe-11s-seg-pf.pt"))
    d._model = Model()
    assert d.labels == ["chair", "table"] and Model.reads == 1


def test_text_prompt_model_takes_names_and_never_uses_an_engine(tmp_path):
    weights = tmp_path / "yoloe-11s-seg.pt"
    weights.write_bytes(b"")
    (tmp_path / "yoloe-11s-seg_fp16.engine").write_bytes(b"")    # an engine would freeze its vocabulary
    d = Detector(str(weights), vocabulary=["cup"])
    assert d.backend == "pytorch" and d.is_open_vocabulary and d.has_masks
    assert d.extend_vocabulary(["cup", "kettle"]) == ["kettle"] and d.vocabulary == ["cup", "kettle"]
    assert not Detector("yolov8s-worldv2.pt").has_masks


def _det(label, box, conf=0.8, shape=(60, 80)):
    import numpy as np
    from cognitus_spatial.detection import Detection
    mask = np.zeros(shape, dtype=bool)
    mask[box[1]:box[3], box[0]:box[2]] = True
    return Detection(label, conf, tuple(float(v) for v in box), mask)


def test_one_object_found_twice_is_kept_once():
    from cognitus_spatial.detection import one_per_object
    table = _det("kitchen table", (10, 30, 70, 55), conf=0.6)
    top = _det("table top", (12, 30, 68, 40), conf=0.9)              # its top: a part on the same pixels
    twin = _det("cocktail table", (10, 30, 66, 52), conf=0.7)        # the same table, named otherwise
    chair = _det("chair", (40, 20, 60, 50))                          # another kind on the same pixels: kept
    lamp = _det("lamp", (0, 0, 8, 20))
    kept = one_per_object([lamp, top, table, twin, chair])
    assert [d.label for d in kept] == ["lamp", "kitchen table", "chair"]       # the order is kept
    assert kept[1].confidence == 0.9 and kept[1].bbox == table.bbox            # the larger mask, best confidence


def test_two_objects_of_one_kind_side_by_side_stay_two():
    from cognitus_spatial.detection import one_per_object
    left, right = _det("chair", (0, 10, 30, 50)), _det("chair", (25, 10, 55, 50))   # a sliver of overlap
    assert len(one_per_object([left, right])) == 2
    boxed = _det("chair", (0, 0, 10, 10))
    boxed = type(boxed)("chair", 0.5, boxed.bbox, None)                       # no mask: kept as it is
    assert len(one_per_object([boxed, _det("chair", (0, 0, 10, 10))])) == 2


def test_the_relation_engines_get_objects_only_each_once():
    from cognitus_spatial.detection import relation_objects
    table = _det("kitchen table", (10, 30, 70, 55), conf=0.6)
    twin = _det("cocktail table", (10, 30, 66, 52), conf=0.7)
    room = _det("kitchen", (0, 0, 80, 60))                           # a place, not an object of the scene graph
    kept = relation_objects([room, table, twin])
    assert [d.label for d in kept] == ["kitchen table"] and kept[0].confidence == 0.7
