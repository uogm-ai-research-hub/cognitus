"""Paper 03, selective extraction of spatial relations: the banner's numbers and two charts.

* ``scene.png``: the record of the paper's overview figure (one NYU Depth V2 frame of a reception room, detector
  masks, raw depth), drawn without the image: the support forest, every edge measured or inferred and named by the
  test that decided it; the states of ``on`` for every ordered pair, TRUE only along measured contacts and UNKNOWN
  in the rows of objects whose holder was only inferred; and the states of all thirteen relations in the frame.
* ``risk.png``: the support forest as a selective predictor on the 454 NYU Depth V2 test frames (Fig. 4):
  the precision of the holders decided so far against their share, adding the regions test by test, the measured
  tests first, for srm-v4 and its base configuration srm-v3, with the box rule, which decides every region.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from common import BASE, DIM, EMPH, OURS, REPO, Page, Stat, load, np, paper_dir, save

sys.path.insert(0, str(REPO / "tools" / "relation_extraction"))
from report import MEASURED, TESTS  # noqa: E402  (the forest's tests in the paper's order, and which are measured)
from cognitus_spatial.physical_relations import FALSE, LABELS, TRUE, UNKNOWN  # noqa: E402

FALSE_FILL = "#2c3547"                     # a FALSE state: present but quiet against the ground
TEST_NAMES = {"ground": "ground", "ground_contact": "ground contact", "contact": "contact",       # Table I
              "surrounded": "surrounded", "attached": "attached", "large": "size prior", "beneath": "beneath",
              "floor": "default floor", "cycle_broken": "broken cycle"}
FLOOR_TESTS = ("ground", "ground_contact")  # the floor and the objects seen standing on it


def _root() -> Path:
    return paper_dir("03")


def _cumulative(tests: dict) -> list:
    """(test, cumulative coverage %, cumulative precision %) adding the regions test by test, in ``report.TESTS``
    order (measured tests first), as the cumulative columns of ``tables.md`` (E5)."""
    total = sum(t["rows"] for t in tests.values())
    out, rows, right = [], 0, 0
    for t in TESTS + tuple(sorted(set(tests) - set(TESTS))):
        if t in tests:
            rows += tests[t]["rows"]
            right += tests[t]["right"]
            out.append((t, 100 * rows / total, 100 * right / rows))
    return out


def page() -> Page:
    res = _root() / "results"
    bench = load(res / "e2_benchmarks_all.json")["rates"]
    forced = [100 * v["forced"][0] for k, v in bench.items() if k.endswith("/given/measured/srm-v4/all")]
    e1 = load(res / "e1_support_final_test454.json")
    tests = e1["paths"]["every/raw/srm-v4"]
    floor = _cumulative({t: tests[t] for t in FLOOR_TESTS})[-1]
    share = sum(tests[t]["rows"] for t in FLOOR_TESTS) / sum(t["rows"] for t in tests.values())
    e7 = load(res / "e7_latency_nyu.json")
    wall = e7["engines"]["srm-v4"]["all"]["wall"]["p50"]
    watts = re.search(r"(\d+)\s*W", e7["power_mode"]).group(1)
    return Page(
        number="03",
        title="Measured or Unknown: Selective Extraction of Spatial Relations between Objects from a Single "
              "RGB-D Image",
        chips=[("relation engine", "srm-v4 · default")],
        stats=[
            Stat(f"{min(forced):.1f} to {max(forced):.1f} %",
                 "of the direction and distance questions of two public benchmarks answered right, with no "
                 "training",
                 "`results/e2_benchmarks_all.json`: `rates.<benchmark>/<source>/given/measured/srm-v4/all"
                 ".forced` over the four benchmark and source pairs (lowest, highest)"),
            Stat(f"{floor[2]:.1f} %",
                 f"of support holders right on the {100 * share:.0f} % of NYU Depth V2 regions that are floor or "
                 "seen standing on it",
                 "`results/e1_support_final_test454.json`: `paths.every/raw/srm-v4.ground` and "
                 "`.ground_contact` (`right` / `rows`; share: their `rows` over all tests' `rows`)"),
            Stat(f"{1000 / wall:.1f} / s",
                 f"scene graphs from one RGB-D image on the robot's Jetson Orin Nano at {watts} W, detector "
                 "included",
                 "`results/e7_latency_nyu.json`: `engines.srm-v4.all.wall.p50` (ms), `power_mode`"),
        ])


# ------------------------------------------------------------------------------------------- the worked example
def _forest_layout(edges: dict) -> tuple:
    """Rows and depths of the support forest drawn sideways: the holders on the left, each object one column to the
    right of its holder; an object's first child shares its row, every further child opens a row below."""
    children = {}
    for o, e in sorted(edges.items()):
        children.setdefault(e["holder"], []).append(o)
    place, groups, row = {}, [], 0

    def visit(o: int, depth: int) -> None:
        nonlocal row
        place[o] = (row, depth)
        for k, c in enumerate(children.get(o, [])):
            if k:
                row += 1
            visit(c, depth + 1)

    for root in (-1, None):                       # the floor, then the structure surfaces (wall, sill, shelf)
        if root not in children:
            continue
        first = row
        for c in children[root]:
            visit(c, 1)
            row += 1
        groups.append((root, first, row - 1))
        row += 0.6                                # a gap between the two roots
    return place, groups


def _scene(out: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import FancyBboxPatch, Patch

    rec = load(_root() / "figures/e9_scene_overview.json")
    names, edges = rec["names"], {e["object"]: e for e in rec["edges"]}
    n = len(names)
    tag = lambda o: f"{o + 1}  {names[o]}"        # noqa: E731  (numbered as in the paper's figure)
    frame = int(re.search(r"\d+", rec["source"]).group())

    fig = plt.figure(figsize=(15, 8.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.4, 1], height_ratios=[1, 0.075], wspace=0.26, hspace=0.3,
                          left=0.02, right=0.98, top=0.78, bottom=0.05)
    fig.text(0.02, 0.98, "One RGB-D frame: every holder is measured or inferred, and 'on' is stated only where "
             "the depth showed the contact", fontsize=17, fontweight="bold", va="top")
    fig.text(0.02, 0.932, f"srm-v4 on NYU Depth V2 frame {frame} (a reception room), computed from the detector's masks and "
             "names as it gave them and the raw depth", color=BASE, fontsize=12.5, va="top")

    # (a) the support forest, sideways
    ax = fig.add_subplot(gs[0, 0])
    place, groups = _forest_layout(edges)
    rows = max(r for r, _ in place.values())
    col = lambda d: 1.45 + (d - 1) * 2.45        # noqa: E731  (left edge of the boxes at depth d)
    box_w, box_h = 1.5, 0.62
    for root, first, last in groups:
        ax.add_patch(FancyBboxPatch((-0.12, first - 0.38), 0.12, last - first + 0.76, boxstyle="round,pad=0.02",
                                    fc=BASE, ec="none", alpha=0.75))
        ax.text(-0.3, (first + last) / 2, "floor" if root == -1 else "structure\nsurface", rotation=90,
                ha="center", va="center", color=BASE, fontsize=12.5, fontweight="bold", linespacing=1.0)
    for o, (r, d) in place.items():
        e = edges[o]
        c, ls = (OURS, "-") if e["measured"] else (EMPH, (0, (4, 3)))
        x = col(d)
        ax.add_patch(FancyBboxPatch((x, r - box_h / 2), box_w, box_h, boxstyle="round,pad=0.03,rounding_size=0.12",
                                    fc="#111621", ec=c, lw=1.6, ls=ls))
        ax.text(x + 0.1, r, tag(o), va="center", fontsize=12)
        end = 0.02 if e["holder"] in (-1, None) else col(d - 1) + box_w + 0.03
        ax.annotate("", xy=(end, r), xytext=(x - 0.03, r),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=1.8, ls=ls, mutation_scale=14, shrinkA=0,
                                    shrinkB=0))
        ax.text((end + x) / 2, r - 0.1, TEST_NAMES[e["test"]], ha="center", va="bottom", color=c, fontsize=10.5)
    ax.set_xlim(-0.55, col(max(d for _, d in place.values())) + box_w + 0.1)
    ax.set_ylim(rows + 0.55, -0.6)
    ax.axis("off")
    fig.text(0.02, 0.862, "Support forest: an arrow runs from an object to what holds it", fontsize=13.5,
             fontweight="bold", va="center")
    fig.text(0.02, 0.83, "The first test that succeeds decides the holder; the tests that read the depth come "
             "before the priors", color=BASE, fontsize=11.5, va="center")
    ax.legend(handles=[plt.Line2D([], [], color=OURS, lw=2, label="measured (the depth showed it)"),
                       plt.Line2D([], [], color=EMPH, lw=2, ls=(0, (4, 3)), label="inferred (a prior chose it)")],
              loc="lower right", bbox_to_anchor=(1.0, 0.0), fontsize=11.5, handlelength=2.0,
              borderaxespad=0)

    # (b) the states of 'on' for every ordered pair
    ax = fig.add_subplot(gs[0, 1])
    on = np.array(rec["relations"]["on"], float)
    np.fill_diagonal(on, np.nan)
    states = (UNKNOWN, FALSE, TRUE)
    ax.imshow(on, cmap=ListedColormap([EMPH, FALSE_FILL, OURS]), vmin=min(states), vmax=max(states))
    ax.set_xticks(range(n))
    ax.set_xticklabels([str(o + 1) for o in range(n)], fontsize=11)
    ax.set_yticks(range(n))
    ax.set_yticklabels([tag(o) for o in range(n)], fontsize=11.5)
    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax.grid(False)
    ax.grid(which="minor", color="#090c14", lw=2.2)
    ax.tick_params(which="both", length=0, pad=4)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.xaxis.tick_top()
    ax.apply_aspect()                             # the square matrix's box, to align the heading with it
    fig.text(ax.get_position().x0, 0.862, "on(i, j): does row object i rest on column object j?", fontsize=13.5,
             fontweight="bold", va="center")
    fig.text(ax.get_position().x0, 0.83, "TRUE: a measured contact. UNKNOWN here: the holder "
             "of i was only inferred", color=BASE, fontsize=11.5, va="center")
    for i, j in zip(*np.nonzero(on == TRUE)):
        ax.text(j, i, "T", ha="center", va="center", color="#090c14", fontsize=10, fontweight="bold")
    ax.legend(handles=[Patch(color=OURS, label="TRUE"), Patch(color=FALSE_FILL, label="FALSE"),
                       Patch(color=EMPH, label="UNKNOWN")], loc="upper center", bbox_to_anchor=(0.5, -0.02),
              ncol=3, fontsize=11.5, handlelength=1.2, columnspacing=1.4)

    # (c) all thirteen relations of the frame, one bar
    ax = fig.add_subplot(gs[1, :])
    allstates = np.array([rec["relations"][label] for label in LABELS])
    off = ~np.eye(n, dtype=bool)
    counts = [(s, int((allstates[:, off] == s).sum())) for s in (TRUE, FALSE, UNKNOWN)]
    total = sum(k for _, k in counts)
    left = 0
    for (s, k), c, word, ink in zip(counts, (OURS, FALSE_FILL, EMPH), ("TRUE", "FALSE", "UNKNOWN"),
                                    ("#090c14", "#eceff6", "#090c14")):
        ax.barh(0, k, left=left, color=c, height=1.0)
        ax.text(left + k / 2, 0, f"{k:,} {word}", ha="center", va="center", color=ink, fontsize=12,
                fontweight="bold")
        left += k
    ax.set_xlim(0, total)
    ax.set_ylim(-0.5, 0.5)
    ax.axis("off")
    ax.text(0, 0.78, f"All {len(LABELS)} relations of the frame (direction, distance, contact, support, visibility)"
            f" on its {n * (n - 1)} ordered pairs of objects: {total:,} states", fontsize=12.5, color=BASE,
            va="bottom")
    save(fig, out)


# ------------------------------------------------------------------------------------------- the risk curves
def _risk(out: Path) -> None:
    import matplotlib.pyplot as plt
    e1 = load(_root() / "results/e1_support_final_test454.json")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), sharey=True, gridspec_kw={"width_ratios": [1.25, 1],
                                                                               "wspace": 0.06})
    panels = (("every/raw", "every labelled region given", "regions", "floor and objects seen on it"),
              ("detector/raw", "the robot's detector masks", "objects", "objects seen standing on the floor"))
    for k, (ax, (setting, what, unit, floor)) in enumerate(zip(axes, panels)):
        for engine, c, lw, ms, z in (("srm-v3", BASE, 1.8, 6, 2), ("srm-v4", OURS, 3.2, 8, 3)):
            pts = _cumulative(e1["paths"][f"{setting}/{engine}"])
            cut = max(i for i, (t, _, _) in enumerate(pts) if t in MEASURED)
            x, y = np.array([p[1] for p in pts]), np.array([p[2] for p in pts])
            ax.plot(x[:cut + 1], y[:cut + 1], color=c, lw=lw, marker="o", ms=ms, zorder=z)
            ax.plot(x[cut:], y[cut:], color=c, lw=lw * 0.75, ls=(0, (4, 3)), marker="o", ms=ms, mfc="#090c14",
                    mec=c, mew=1.6, zorder=z)
        # the labels point at srm-v4's curve: pts and cut are those of the last engine drawn
        box = e1["rates"][f"{setting}/srm-v1/all"]["accuracy"][0] * 100
        ax.plot(100, box, marker="X", ms=11, color=BASE, zorder=3)
        ax.annotate(f"box rule: {box:.1f} %\n(decides every region)", xy=(100, box), xytext=(97, box + 1.5),
                    ha="right", va="bottom", color=BASE, fontsize=11)
        gx, gy = next((cx, cy) for t, cx, cy in pts if t == FLOOR_TESTS[-1])
        ax.annotate(f"{floor}:\n{gx:.1f} % of {unit}, {gy:.1f} % right", xy=(gx, gy),
                    xytext=(gx + 6, gy + 5.5), color=EMPH, fontsize=12 if k == 0 else 11, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=EMPH, lw=1.4))
        _, mx, my = pts[cut]
        ax.annotate(f"all measured tests:\n{mx:.1f} % of {unit}, {my:.1f} % right", xy=(mx, my),
                    xytext=(mx - 22, my - 17), color=OURS, fontsize=11.5, fontweight="bold", ha="center",
                    arrowprops=dict(arrowstyle="->", color=OURS, lw=1.3))
        last = pts[-1][2]
        ax.annotate(f"priors decide the rest:\n{last:.1f} % right", xy=(100, last), xytext=(83, last + 9),
                    color=OURS, fontsize=11, ha="center", arrowprops=dict(arrowstyle="->", color=OURS, lw=1.1))
        rows = sum(t["rows"] for t in e1["paths"][f"{setting}/srm-v4"].values())
        ax.set_title(f"({'ab'[k]}) {what}: {rows:,} {unit}", fontsize=14)
        ax.set_xlim(0, 103)
        ax.set_ylim(30, 101)
        ax.set_xlabel(f"{unit} given a holder so far (%)")
    axes[0].set_ylabel("holders right (%)")
    axes[0].legend(handles=[plt.Line2D([], [], color=OURS, lw=3.2, label="srm-v4 (the method)"),
                            plt.Line2D([], [], color=BASE, lw=1.8, label="srm-v3 (base configuration)"),
                            plt.Line2D([], [], color=DIM, lw=0, marker="o", ms=8, mfc="#8b96aa", mec="#8b96aa",
                                       label="measured test added"),
                            plt.Line2D([], [], color=DIM, lw=0, marker="o", ms=8, mfc="#090c14", mec="#8b96aa",
                                       mew=1.6, label="inferred test added (prior)")],
                   loc="lower left", fontsize=11.5)
    fig.suptitle("Holders the depth shows are right more often than holders a prior chose", x=0.125, y=1.03,
                 ha="left", fontsize=17, fontweight="bold")
    fig.text(0.125, 0.955, "NYU Depth V2, 454 test frames, raw depth: the support forest adds the regions each test "
             "decides, the measured tests first", color=BASE, fontsize=12.5)
    save(fig, out)


def charts(out: Path) -> dict:
    _scene(out / "scene.png")
    _risk(out / "risk.png")
    return {"scene.png": "`figures/e9_scene_overview.json`: `source`, `names`, `edges` (`holder`, `test`, "
                         "`measured`), `relations.on` and the twelve other `relations.<label>`",
            "risk.png": "`results/e1_support_final_test454.json`: `paths.<regions>/raw/<engine>` "
                        "(`rows`, `right` per test), `rates.<regions>/raw/srm-v1/all.accuracy` (box rule); "
                        "regions every and detector, engines srm-v4 and srm-v3"}
