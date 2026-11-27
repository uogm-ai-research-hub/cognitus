"""The naming paper's figures (``track_naming_figures.py``) on a hand-made track over the toy tree of
``tools/track_naming``: the frames as the rule sees them, the selection measures, the crops chosen and their windows,
the WordNet fragment of figure 2, the colours and the LaTeX both figures are written as."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "track_naming")]
import track_naming_figures as T  # noqa: E402
from test_pointcloud import DICHROMACY, lab, srgb_linear  # noqa: E402
from toy_tree import TOY  # noqa: E402

# an armchair the detector also calls a swivel chair and a chair; the replay records each view's depth and partial-view
# flags and weights (one noisy view, one overlapped, one cut), which the rule drawn does not use
LABELS = ("armchair", "swivel chair", "armchair", "swivel chair", "chair", "armchair", "swivel chair", "armchair",
          "armchair", "swivel chair", "armchair", "armchair")
TRUST = {"measured": 1.0, "noisy": 0.7, "missing": 0.5}


def sighting(k: int, label: str, quality: str = "measured", partial: bool = False, cut: bool = False) -> dict:
    c = 0.8 + 0.01 * k
    measured = c * TRUST[quality] * (0.5 if cut else 1.0)
    return {"frame": 100 + 9 * k, "stamp": 20.0 + 0.5 * k, "track": 7, "label": label, "confidence": c,
            "quality": quality, "cut": cut, "partial": partial or cut, "measured": measured,
            "weight": c * TRUST[quality] * (0.5 if partial or cut else 1.0), "bbox": [600.0, 40.0, 630.0, 100.0],
            "pixels": 1500, "size": [640, 480], "outline": [[[600, 40], [630, 40], [630, 100], [600, 100]]]}


def life(labels=LABELS, truth: str = "armchair.n.01") -> dict:
    sightings = [sighting(k, x, quality="noisy" if k == 2 else "measured", partial=k == 4, cut=k == 6)
                 for k, x in enumerate(labels)]
    matched = [{"labelled": 5, "frame": sightings[3]["frame"], "object": 1, "nyu": "chair", "truth": truth,
                "source": "label"}]
    return {"life": 3, "track": 7, "matched": matched, "sightings": sightings, "quiet": 0}


RECORD = {"scene": "room_0001", "profile": "nyu_kinect", "engine": "srm-v4", "detector": "yoloe.engine",
          "every_s": 0.5, "lives": [life()]}
LAM = 0.72
THRESHOLD = {"value": LAM, "run": "final_e2.json", "bound": "hb", "alpha": 0.1, "delta": 0.1, "calibration_homes": 200}


@pytest.fixture(scope="module")
def rec():
    return T.figure_record(RECORD, RECORD["lives"][0], TOY, THRESHOLD)


def test_the_rule_starts_silent_then_backs_off_to_the_category_both_labels_share(rec):
    rows = rec["frames"]
    assert rows[0]["said"] is None and rows[0]["outcome"] == "silent"
    assert rows[-1]["said"] == "chair.n.01" and rows[-1]["outcome"] == "right"
    assert [r["t"] for r in rows] == pytest.approx([0.5 * k for k in range(len(LABELS))])
    assert rows[3]["labelled"]["truth"] == "armchair.n.01" and not rows[2]["labelled"]
    first = next(k for k, r in enumerate(rows) if r["said"])
    assert [r["said"] for r in rows[first:]] == ["chair.n.01"] * (len(rows) - first)     # the first name is kept
    for r in rows:                                        # a category holds every label sense below it
        assert r["shares"]["chair.n.01"] >= max(r["shares"].get(x, 0.0) for x in ("armchair.n.01", "swivel_chair.n.01"))


def test_the_rule_is_silent_until_the_tracker_confirms_the_track(rec):
    first = next(k for k, r in enumerate(rec["frames"]) if r["said"])
    rows = T.analyse("room_0001", dict(life(), quiet=first + 2), TOY, LAM)
    assert [r["said"] for r in rows[:first + 2]] == [None] * (first + 2)
    assert rows[first + 2]["said"] == "chair.n.01"


def test_the_rule_keeps_its_first_name_when_the_shares_later_give_another():
    rows = T.analyse("room_0001", life(("armchair",) * 6 + ("swivel chair",) * 20), TOY, LAM)
    first = next(k for k, r in enumerate(rows) if r["said"])
    assert [r["said"] for r in rows[first:]] == ["armchair.n.01"] * (len(rows) - first)
    assert rows[-1]["shares"]["swivel_chair.n.01"] >= LAM > rows[-1]["shares"]["armchair.n.01"]


def test_the_selection_measures():
    found = T.candidate("room_0001", life(), TOY)
    assert found["S2"] and found["S3"] and found["S4"]
    assert found["changes"] == sum(a != b for a, b in zip(LABELS, LABELS[1:])) and found["senses"] == 3
    assert not T.candidate("room_0001", life(("armchair",) * 9), TOY)["S3"]          # one sense: nothing changes
    assert not T.candidate("room_0001", life(LABELS[:5]), TOY)["S4"]
    split = life()
    split["matched"].append(dict(split["matched"][0], truth="sofa.n.01"))
    assert not T.candidate("room_0001", split, TOY)["S2"]                            # the matches disagree
    assert [c["life"] for c in T.candidates([RECORD], TOY, LAM)] == [3]


def test_the_rule_is_right_where_the_frame_alone_is_wrong_and_backs_off_after_silence(rec):
    rows = rec["frames"]
    assert [r["frame_alone"] for r in rows[:2]] == ["armchair.n.01", "swivel_chair.n.01"]
    assert [r["frame_alone_outcome"] for r in rows[:2]] == ["right", "wrong"]
    checks = T.rule_checks(rows, TOY)
    assert checks["S6"] and checks["S7"] and checks["backoff"] and checks["silent_before"]
    assert {x["name"] for x in checks["frame_alone_wrong"]} == {"swivel_chair.n.01"}
    assert checks["says"][0] == {"name": None, "t": 0.0} and checks["says"][-1]["name"] == "chair.n.01"
    sofa = T.rule_checks(T.analyse("room_0001", life(truth="sofa.n.01"), TOY, LAM), TOY)
    assert not sofa["S6"] and sofa["S7"]                   # chair is wrong for a sofa


def test_the_luma_inside_the_outline_ignores_the_pixels_around_it(tmp_path):
    import cv2

    (tmp_path / "rgb").mkdir()
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    image[40:101, 600:631] = (40, 120, 200)                # BGR: BT.601 luma 0.114 * 40 + 0.587 * 120 + 0.299 * 200
    cv2.imwrite(str(tmp_path / "rgb" / "000100.png"), image)
    (tmp_path / "rgb" / "000100.png").rename(tmp_path / "rgb" / "000100.jpg")    # lossless, read by content
    assert T.mask_luma(tmp_path, [(100, sighting(0, "armchair"))]) == pytest.approx(134.8, abs=0.5)


def test_the_crops_hold_the_first_labelled_and_last_frames_and_the_first_name_said(rec):
    picks = [c["index"] for c in rec["crops"]]
    first_said = next(k for k, r in enumerate(rec["frames"]) if r["said"])
    assert picks == sorted(set(picks)) and len(picks) == T.CROPS
    assert {0, 3, len(LABELS) - 1, first_said} <= set(picks)
    lefts = [c["left_cm"] for c in rec["crops"]]
    assert lefts[0] == 0 and lefts[-1] + T.TILE_CM[0] == pytest.approx(T.FIGURE_CM, abs=0.05)


def test_a_crop_window_keeps_the_tile_shape_holds_the_box_and_stays_inside_the_image():
    for bbox in ([600.0, 40.0, 630.0, 100.0], [0.0, 0.0, 300.0, 50.0], [10.0, 200.0, 20.0, 470.0]):
        x0, y0, x1, y1 = T.crop_window(bbox, (640, 480), 1.25)
        assert (x1 - x0) / (y1 - y0) == pytest.approx(1.25)
        assert 0 <= x0 <= bbox[0] and bbox[2] <= x1 <= 640 and 0 <= y0 <= bbox[1] and bbox[3] <= y1 <= 480


def test_the_fragment_lists_each_category_once_in_the_rules_order_and_says_the_first_that_passes(rec):
    frag = rec["pooling"]
    row = rec["frames"][frag["index"]]
    assert frag["index"] == next(k for k, r in enumerate(rec["frames"]) if r["said"])    # where the name is chosen
    assert frag["said"] == row["said"] == "chair.n.01"
    nodes = [r["node"] for r in frag["rows"]]
    assert len(nodes) == len(set(nodes))
    assert [(-r["bits"], -r["share"], r["rank"]) for r in frag["rows"]] == sorted(
        (-r["bits"], -r["share"], r["rank"]) for r in frag["rows"])
    passing = [r["node"] for r in frag["rows"] if r["bits"] >= 1 and r["share"] >= LAM]
    assert passing[0] == frag["said"] and {r["status"] for r in frag["rows"] if r["node"] == "chair.n.01"} == {"said"}
    for s in frag["senses"]:                              # a column's dots are its chain
        assert {r["node"] for r in frag["rows"] if s["sense"] in r["columns"]} == {
            TOY.nodes[i] for i in TOY.chains[s["sense"]]}
        assert s["evidence"] == pytest.approx(sum(row["evidence"][x] for x in s["labels"]))


def test_colours_are_okabe_ito_without_orange_and_the_senses_part_for_colour_blind_viewers():
    assert not {(230, 159, 0), (213, 94, 0)} & {tuple(c) for c in T.COLOURS.values()}
    assert not set(T.SENSE_COLOURS) & set(T.SAID_COLOURS)
    for matrix in DICHROMACY.values():
        seen = [lab(np.clip(np.array(matrix) @ srgb_linear(T.COLOURS[c]), 0, 1)) for c in T.SENSE_COLOURS]
        assert min(np.linalg.norm(a - b) for i, a in enumerate(seen) for b in seen[i + 1:]) >= 20


def test_both_figures_are_latex_within_120_columns_without_dashes_and_with_the_calibrated_threshold(rec):
    for text, label in ((T.track_tex(rec), r"\label{fig:track}"), (T.pooling_tex(rec), r"\label{fig:pooling}")):
        assert label in text and r"\lambda = 0.72" in text and r"\proj" not in text
        assert "\u2014" not in text and "\u2013" not in text
        assert max(len(line) for line in text.splitlines()) <= 120
        assert text.count("{") == text.count("}") and text.count(r"\begin{") == text.count(r"\end{")
    caption = " ".join(rec["captions"]["pooling"].split())
    assert "below the dotted line" in caption and r"\emph{chair}" in caption
