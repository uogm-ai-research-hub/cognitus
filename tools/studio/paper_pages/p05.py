"""Paper 05, hierarchical object naming: the banner's numbers and two charts.

* ``track.png``: one chair tracked by the robot (the record of the paper's track figure): the detector calls it a
  chair, a throne, a couch, a swivel chair and an infant bed; the rule waits until the pooled evidence passes the
  calibrated threshold, then says "chair" once and keeps it.
* ``curves.png``: on 100 unseen ScanNet scenes (E1), the share of objects named wrongly against the share named, over
  each rule's whole grid, with the point its calibration certified and the declared rate.
"""

from __future__ import annotations

import sys
from pathlib import Path

from common import BASE, DIM, EMPH, LOSS, OURS, REPO, Page, Stat, colour, load, np, paper_dir, pct, save

sys.path.insert(0, str(REPO / "tools" / "figures"))
from track_naming_curves import STYLES  # noqa: E402  (the rules' names as the paper gives them)


def _root() -> Path:
    return paper_dir("05")


def page() -> Page:
    e1 = load(_root() / "results/runs/final_e1_wsr.json")
    ours, frame = e1["methods"]["ours"]["test"], e1["methods"]["frame_argmax"]["test"]
    robot = load(_root() / "results/robot_nyu/scenes/summary.json")["all"]["names"]
    alpha, conf = e1["settings"]["alpha"], 1 - e1["settings"]["delta"]
    detector_wrong, rule_wrong = robot["frame"]["wrong"]["k"], robot["category"]["wrong"]["k"]
    return Page(
        number="05",
        title="Risk-Controlled Hierarchical Object Naming for Trustworthy Open-Vocabulary Perception",
        authors="Erhan Arslan  ·  Naveed Islam  ·  William Puech  ·  Mansoor Ihsan",
        affiliation=("Historic Environment Scotland  ·  University of Greater Manchester  ·  "
                     "University of Montpellier"),
        chips=[("naming engine", "naming-v2 · default")],
        stats=[
            Stat(f"{100 * ours['tracks_named']:.0f} %",
                 f"of the objects named on 100 unseen ScanNet scenes; the detector's own labels name "
                 f"{100 * frame['tracks_named']:.0f} % at that rate",
                 "`results/runs/final_e1_wsr.json`: `methods.ours.test.tracks_named`, "
                 "`methods.frame_argmax.test.tracks_named`"),
            Stat(pct(ours["home_risk"]),
                 f"of a scene's objects named wrongly on average; declared: {100 * alpha:.0f} % "
                 f"at {100 * conf:.0f} % confidence",
                 "`results/runs/final_e1_wsr.json`: `methods.ours.test.home_risk`, `settings.alpha`, "
                 "`settings.delta`"),
            Stat(f"{detector_wrong / rule_wrong:.1f}x",
                 f"fewer wrong names than the detector on the robot: {rule_wrong} against {detector_wrong}",
                 "`results/robot_nyu/scenes/summary.json`: `all.names.category.wrong.k`, "
                 "`all.names.frame.wrong.k`"),
        ])


def _track(out: Path) -> None:
    import matplotlib.pyplot as plt
    rec = load(_root() / "figures/track_naming.json")
    frames, threshold = rec["frames"], rec["threshold"]["value"]
    t = np.array([f["t"] for f in frames])
    senses = list(rec["colours"])                                  # the three senses the paper draws
    tint = {senses[0]: OURS, senses[1]: EMPH, senses[2]: BASE}
    word = lambda s: s.split(".")[0].replace("_", " ")             # noqa: E731
    fig, (top, strip) = plt.subplots(2, 1, figsize=(12, 6.4), gridspec_kw={"height_ratios": [2.2, 1.25]},
                                     sharex=True)
    first = next(i for i, f in enumerate(frames) if f["said"])
    top.axvspan(t[0] - 0.2, t[first], color=DIM, alpha=0.35, lw=0)
    top.text((t[0] + t[first]) / 2 - 0.1, 0.94, "silent: not\nsure yet", ha="center", va="top", color=BASE,
             fontsize=11)
    for s in senses:
        share = [f["shares"].get(s, np.nan) for f in frames]
        top.plot(t, share, color=tint[s], lw=3.2 if s == rec["said"][0] else 1.8, label=f"share of '{word(s)}'")
    top.axhline(threshold, color=EMPH, ls="--", lw=1.4)
    top.text(t[-1] + 0.15, threshold, f"calibrated\nthreshold {threshold}", color=EMPH, va="center", fontsize=11)
    top.annotate(f"says \"{word(frames[first]['said'])}\"", xy=(t[first], frames[first]["shares"][rec["said"][0]]),
                 xytext=(t[first] + 1.0, 0.98), color=OURS, fontsize=13, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=OURS, lw=1.5))
    top.set_ylim(0, 1.02)
    top.set_ylabel("pooled evidence")
    top.legend(loc="lower right", bbox_to_anchor=(1.0, 0.3), ncol=3, fontsize=11)
    top.set_title("One chair, seen by the robot for 12 seconds: the detector changes its mind, the robot does not")

    tick = {"right": OURS, "finer": BASE, "wrong": LOSS}
    for f, x in zip(frames, t):
        label = f["sightings"][0]["label"] if f["sightings"] else ""
        strip.text(x, 1.55, label, rotation=90, ha="center", va="bottom", fontsize=9.5,
                   color=tick.get(f["frame_alone_outcome"], BASE))
        if f["said"]:
            strip.plot(x, 0.6, "o", ms=8, color=OURS)
        else:
            strip.plot(x, 0.6, "o", ms=6, mfc="none", mec=BASE)
    strip.text(t[0] - 0.35, 2.4, "detector,\nframe by frame", ha="right", va="center", color=BASE, fontsize=11)
    strip.text(t[0] - 0.35, 0.6, "robot", ha="right", va="center", color=OURS, fontsize=12, fontweight="bold")
    strip.text(t[first] + 0.15, 0.95, f"\"{word(frames[first]['said'])}\", kept", color=OURS, fontsize=11)
    strip.set_ylim(0, 4.2)
    strip.set_yticks([])
    strip.grid(False)
    strip.spines["left"].set_visible(False)
    strip.set_xlabel("seconds since the object was first detected")
    for name, c in (("right", OURS), ("more specific than the truth", BASE), ("wrong", LOSS)):
        strip.plot([], [], "s", color=c, label=name)
    strip.legend(loc="upper right", bbox_to_anchor=(1.0, -0.32), ncol=3, fontsize=10.5)
    save(fig, out)


def _curves(out: Path) -> None:
    import matplotlib.pyplot as plt
    e1 = load(_root() / "results/runs/final_e1_wsr.json")
    alpha = e1["settings"]["alpha"]
    drawn = {"ours": (OURS, 3.4, "-"), "ours_no_tree": (OURS, 1.4, ":"), "multiview_argmax": (BASE, 1.6, "--"),
             "frame_argmax": (EMPH, 1.6, "-"), "track_vote": (BASE, 1.4, "-."), "frame_climb": ("#5b6578", 1.6, "-")}
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    for m, (c, lw, ls) in drawn.items():
        run = e1["methods"][m]
        x, y = 100 * np.array(run["curve"]["tracks_named"]), 100 * np.array(run["curve"]["risk"])
        ax.plot(x, y, color=c, lw=lw, ls=ls, label=STYLES[m][0], zorder=3 if m == "ours" else 2)
        cal = run["calibrated"]
        if cal and cal.get("index", -1) >= 0:
            ax.plot(x[cal["index"]], y[cal["index"]], "o", ms=11 if m == "ours" else 7, color=c, mec=colour((9, 12, 20)),
                    mew=1.5, zorder=4)
    test = e1["methods"]["ours"]["test"]
    ax.annotate(f"certified: {100 * test['tracks_named']:.0f} % named", xy=(100 * test["tracks_named"],
                100 * test["risk"]), xytext=(100 * test["tracks_named"] + 5, 2.5), color=OURS,
                fontsize=12, fontweight="bold", arrowprops=dict(arrowstyle="->", color=OURS, lw=1.4))
    ax.axhline(100 * alpha, color=EMPH, ls="--", lw=1.2)
    ax.text(1, 100 * alpha + 0.6, f"declared rate {100 * alpha:.0f} %", color=EMPH, fontsize=11)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, None)
    ax.set_xlabel("objects named (%)")
    ax.set_ylabel("objects named wrongly (%)")
    ax.set_title("More objects named at the same error rate (100 unseen ScanNet scenes)")
    ax.legend(loc="upper left", fontsize=11)
    ax.text(100, -0.16 * ax.get_ylim()[1], "dots: the point each rule's calibration certified", ha="right",
            color=BASE, fontsize=10)
    save(fig, out)


def charts(out: Path) -> dict:
    _track(out / "track.png")
    _curves(out / "curves.png")
    return {"track.png": "`figures/track_naming.json`: `frames`, `colours`, `threshold`, `said`",
            "curves.png": "`results/runs/final_e1_wsr.json`: `methods.<m>.curve`, `methods.<m>.calibrated`, "
                          "`settings.alpha`"}
