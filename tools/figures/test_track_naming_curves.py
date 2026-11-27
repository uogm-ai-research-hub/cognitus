"""The naming paper's risk curves (``track_naming_curves.py``) on a hand-made run: the points and the certified marks,
the rules that certified nothing, the declared rate, the LaTeX's line width, and the checks on the run."""

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import track_naming_curves as C  # noqa: E402

CURVE = {"risk": [0.0, 0.0, 0.05, 0.1], "coverage": [0.0, 0.0, 0.2, 0.4], "tracks_named": [0.0, 0.0, 0.3, 0.6]}


def run() -> dict:
    methods = {m: {"curve": CURVE, "calibrated": {"index": 2}, "test": {"risk": 0.05}, "area": 0.02} for m in C.STYLES}
    for m in ("frame_climb", "track_vote"):
        methods[m] = {"curve": CURVE, "calibrated": {"index": -1}, "test": {"risk": 0.0}, "area": 0.03}
    return {"settings": {"alpha": 0.1, "delta": 0.1}, "counts": {"tracks": 1864}, "test_scenes": 100,
            "calibration_scenes": 200, "area_up_to_coverage": 0.3, "methods": methods}


def test_points_drop_repeats_and_place_the_certified_point():
    pts, place = C.points(CURVE, "tracks_named", 100, 2)
    assert pts == [(0.0, 0.0), (30.0, 5.0), (60.0, 10.0)] and place == 2
    assert C.points(CURVE, "coverage", 1, -1)[1] is None


def test_figure():
    tex = C.figure(run(), "run.json")
    assert tex.count(r"\begin{axis}") == 2 and r"\label{fig:curves}" in tex
    assert tex.count("{(0,10) (100,10)}") == 1 and tex.count("{(0,10) (0.4,10)}") == 1      # the declared rate
    assert [line[len(r"\addlegendentry{"):-1] for line in tex.splitlines() if line.startswith(r"\addlegendentry")] \
        == [name for name, _ in C.STYLES.values()]
    flat = " ".join(tex.split())                                       # the source is broken into lines anywhere
    assert flat.count("mark indices={2}, mark options") == 2 * 6 and flat.count("mark=none") == 2 * 2
    assert "Frame climb and track vote certify no threshold." in flat
    assert tex.count("{") == tex.count("}") and max(len(line) for line in tex.splitlines()) <= 120


def test_a_run_that_does_not_fit_is_refused():
    r = run()
    r["methods"]["ours"]["test"]["risk"] = 0.07                        # not the curve's point at the certified index
    with pytest.raises(ValueError, match="ours"):
        C.figure(r, "run.json")
    r = copy.deepcopy(run())
    del r["methods"]["multiview_argmax"]
    with pytest.raises(ValueError, match="multiview_argmax"):
        C.figure(r, "run.json")
