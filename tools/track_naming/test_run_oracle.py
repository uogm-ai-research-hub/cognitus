"""E1 and E2 end to end (``run_oracle``) on three small synthetic scenes with the product's own vocabulary."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import methods  # noqa: E402
from decision import HALF_LIFE, PRIOR  # noqa: E402
from metrics import BOUND  # noqa: E402
from run_oracle import Truths, calibrated, main, read_detections, scene_sightings, tracker_tracks  # noqa: E402
from scannet import Scene, read_labels  # noqa: E402
from test_scannet_reader import label_file, scene_folder  # noqa: E402
from toy_tree import TOY, sighting  # noqa: E402
from cognitus_spatial.track_naming import Tree  # noqa: E402

SCENES = ("scene0000_00", "scene0001_00", "scene0002_00")
OBJECTS = ("chair", "table", "doorframe", "sofa")       # the sofa is never detected; no label has a doorframe sense
ROWS = (("2", "chair", "chair", "4410", "5", "n03001627", "chair.n.01"),
        ("7", "table", "table", "1170", "7", "n04379243", "table.n.02"),
        ("161", "doorframe", "doorframe", "768", "8", "n03222722", "doorframe.n.01"),
        ("6", "sofa", "sofa", "1222", "6", "n04256520", "sofa.n.01"))
REGIONS = ((5, 14, 5, 19), (25, 39, 5, 29), (5, 39, 40, 54), (42, 46, 40, 59))     # rows and columns, inclusive
FRAMES = tuple(range(6))
# E2's tracker, per frame: the chair's track (1) is lost after frame 2 and a new one (5) follows the chair, each
# confirmed from its second frame; at frame 5 the old chair track takes the table (a merged track); the door's track is
# never confirmed
TRACKED = {"chair": [(1, None), (1, "chair"), (1, "chair"), (5, None), (5, "chair"), (5, "chair")],
           "table": [(2, "table")] * 5 + [(1, "chair")], "door": [(3, None)] * 6, "wall": [(4, None)] * 6}


def detection(frame, label, confidence, region, q="KNOWN", **extra):
    y0, y1, x0, x1 = region
    return dict(frame=frame, label=label, confidence=confidence, bbox=[x0, y0, x1 + 1, y1 + 1], q=q,
                mask={"polygon": [x0, y0, x1, y0, x1, y1, x0, y1]}, **extra)


def detections(tracked: bool = False):
    out = []
    for f in FRAMES:
        chair, table, door, _ = REGIONS
        tr = {kind: dict(zip(("track", "track_label"), rows[f])) if tracked else {} for kind, rows in TRACKED.items()}
        out.append(detection(f, "armchair", 0.6, chair, scores=[["armchair", 0.6], ["chair", 0.3]], **tr["chair"])
                   if f == 3 else detection(f, "chair", 0.9, chair, **tr["chair"]))
        out.append(detection(f, "kitchen table", 0.5, table, **tr["table"]) if f == 2
                   else detection(f, "table", 0.85, table, **tr["table"]))
        out.append(detection(f, "door", 0.7, door, q="NOISY", **tr["door"]))
        out.append(detection(f, "wall", 0.95, (0, 3, 0, 63), **tr["wall"]))          # routed out: not an object
    return "\n".join(json.dumps(d) for d in out) + "\n"


def fixture(root: Path, tracked: bool = False, scenes=SCENES):
    instances = np.zeros((48, 64), dtype=np.uint8)
    for value, (y0, y1, x0, x1) in enumerate(REGIONS, start=1):
        instances[y0:y1 + 1, x0:x1 + 1] = value
    (root / "detections").mkdir(parents=True)
    for name in scenes:
        scene_folder(root / "scenes", name, OBJECTS, instances, FRAMES)
        (root / "detections" / f"{name}.jsonl").write_text(detections(tracked))
    return ["--scenes", str(root / "scenes"), "--labels", str(label_file(root, ROWS)),
            "--detections", str(root / "detections"), "--splits", "5", "--draws", "50"]


def names(out: Path):
    return [json.loads(line) for line in out.with_suffix(".names.jsonl").read_text().splitlines()]


def test_every_method_is_calibrated_and_measured_on_the_oracle_tracks(tmp_path):
    out = tmp_path / "e1.json"
    report = main(fixture(tmp_path) + ["--out", str(out), "--alpha", "0.5", "--delta", "0.5"])
    assert json.loads(out.read_text())["counts"] == report["counts"]
    assert report["counts"] == {"instances": 12, "never_sighted": 3, "uncheckable_truth": 3, "truth_word": 6,
                                "tracks": 6}
    assert list(report["methods"]) == [m.name for m in methods(TOY)]
    ours = report["methods"]["ours"]
    assert ours["calibrated"]["value"] == 0.51 and ours["test"]["risk"] == ours["test"]["home_risk"] == 0.0
    assert report["calibration_scenes"] + report["test_scenes"] == 3 and "validity" in ours
    assert "ours_minus_this" not in ours and "ours_minus_this" in report["methods"]["frame_argmax"]
    lines = names(out)
    assert len(lines) == len(report["methods"]) * 2                   # one test scene of two tracks
    chair = next(x for x in lines if x["method"] == "ours" and x["track"].endswith("/0"))
    assert chair["frames"] == list(FRAMES) and chair["truth"] == "chair.n.01"
    assert chair["names"][0] is None and chair["names"][-1] == "chair.n.01"       # one sighting is too little
    assert report["settings"]["bound"] == BOUND
    betting = main(fixture(tmp_path / "w") + ["--out", str(tmp_path / "w.json"), "--alpha", "0.5", "--delta", "0.5",
                                              "--bound", "wsr"])
    assert betting["settings"]["bound"] == "wsr" and betting["methods"]["ours"]["calibrated"]["value"] == 0.51


def test_kept_ids_select_the_instances_and_an_uncertified_rule_stays_silent(tmp_path):
    out = tmp_path / "e1.json"
    (tmp_path / "keep.txt").write_text("2\n7\n")
    report = main(fixture(tmp_path) + ["--out", str(out), "--keep-ids", str(tmp_path / "keep.txt")])
    assert report["counts"] == {"instances": 6, "truth_word": 6, "tracks": 6}
    assert report["methods"]["ours"]["calibrated"]["index"] == -1                 # a home or two certify nothing
    assert all(x["names"] == [None] * len(FRAMES) for x in names(out) if x["method"] == "ours")


def test_the_robots_tracks_are_named_once_confirmed_and_carry_their_identity_switches(tmp_path):
    args = fixture(tmp_path, tracked=True)
    report = main(args + ["--out", str(tmp_path / "e2.json"), "--tracks", "tracker", "--alpha", "0.5",
                          "--delta", "0.5"])
    assert report["counts"] == {"tracker_tracks": 12, "never_confirmed": 3, "truth_word": 9, "instances": 12,
                                "instances_sighted": 9, "instance_tracks": 15, "identity_switches": 6, "tracks": 9,
                                "merged_tracks": 3}
    assert all(m["identity"]["merged"] == 1 for m in report["methods"].values())      # one test scene
    name = SCENES[0]
    scene = Scene(tmp_path / "scenes" / name)
    seen, found = scene_sightings(scene, read_detections(tmp_path / "detections" / f"{name}.jsonl"), 1, 0.5)
    truths = Truths(scene.objects(), read_labels(Path(args[args.index("--labels") + 1])), Tree.from_vocabulary(),
                    None, False)
    tracks, merged = tracker_tracks(name, seen, found, truths, Counter())
    assert [(t.key, t.truth, t.quiet, len(t.sightings)) for t in tracks] == \
        [(f"{name}/t1", "chair.n.01", 1, 4), (f"{name}/t2", "table.n.02", 0, 5), (f"{name}/t5", "chair.n.01", 1, 3)]
    assert merged == {f"{name}/t1"}


def test_an_identity_switch_is_counted_on_the_best_match_of_each_frame():
    class AllKept:
        kept = staticmethod(lambda oid: True)
        sense = staticmethod(lambda oid, counts: "chair.n.01")

    def line(track):
        return {"track": track, "track_label": "chair"}
    found = [(0, sighting(0, "chair", pixels=90), line(1)), (0, sighting(0, "chair", pixels=20), line(2)),
             (0, sighting(1, "chair", pixels=80), line(1)), (0, sighting(1, "chair", pixels=95), line(2)),
             (0, sighting(2, "chair", pixels=10), line(1)), (0, sighting(2, "chair", pixels=70), line(2))]
    counts = Counter()
    tracks, merged = tracker_tracks("s", {0: 0.0}, found, AllKept(), counts)
    assert counts["identity_switches"] == 1 and counts["instance_tracks"] == 2     # track 1, then 2 from frame 1 on
    assert [t.key for t in tracks] == ["s/t1", "s/t2"] and not merged


def test_a_development_set_calibrates_and_every_scene_of_the_test_set_is_tested(tmp_path):
    test = fixture(tmp_path / "val")
    development = fixture(tmp_path / "dev", scenes=("scene0100_00", "scene0101_00"))
    out = tmp_path / "final.json"
    calibration = ["--calibration-scenes", development[1], "--calibration-detections", development[5]]
    report = main(test + calibration + ["--out", str(out), "--alpha", "0.5", "--delta", "0.5"])
    assert (report["calibration_scenes"], report["test_scenes"]) == (2, 3)
    assert report["counts"]["tracks"] == 6 and report["calibration_counts"]["tracks"] == 4
    assert all("validity" not in m for m in report["methods"].values())
    assert report["methods"]["ours"]["calibrated"]["value"] == 0.51
    assert len(names(out)) == len(report["methods"]) * 6                  # every test track, none of the others
    with pytest.raises(ValueError):                                         # a scene on both sides
        main(test + ["--calibration-scenes", test[1], "--calibration-detections", test[5], "--out", str(out)])
    with pytest.raises(SystemExit):
        main(test + ["--calibration-scenes", development[1], "--out", str(out)])


def test_the_threshold_is_read_from_the_final_calibration_of_the_rule_with_the_robots_tracker(tmp_path):
    settings = {"tracks": "tracker", "calibration_scenes": "dev/scenes", "prior": PRIOR, "half_life": HALF_LIFE,
                "bound": "wsr", "alpha": 0.1, "delta": 0.1}

    def run(value=0.83, **changed):
        path = tmp_path / "e2.json"
        path.write_text(json.dumps({"settings": dict(settings, **changed), "calibration_scenes": 200,
                                    "methods": {"ours": {"calibrated": {"value": value}}}}))
        return calibrated(path)

    assert run() == {"value": 0.83, "run": "e2.json", "bound": "wsr", "alpha": 0.1, "delta": 0.1,
                     "calibration_homes": 200}
    for bad in ({"tracks": "oracle"}, {"calibration_scenes": None}, {"prior": 3.0}, {"half_life": "inf"},
                {"value": None}):
        with pytest.raises(SystemExit):
            run(**bad)
