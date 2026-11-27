"""Paper 02, depth-aware spatial relationship modelling: the banner's numbers and one chart.

* ``topdown.png``: the worked example of the method section (NYU Depth V2 frame 395, ``examples/``) seen from above:
  every object with usable depth at its back-projected position, its depth band from the near to the far edge, and
  its reliability state; the objects without usable depth are listed beside it.  ``reproduce.sh example`` rebuilds
  the example from the dataset and checks it value by value.
"""

from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

from common import BASE, EMPH, OURS, REPO, Page, Stat, load, paper_dir, save

sys.path.insert(0, str(REPO / "src" / "cognitus_spatial"))
from cognitus_spatial.engines import ENGINES  # noqa: E402

EXAMPLE = "examples/worked_example_frame395.json"
STATE = {"KNOWN": ("known", OURS), "NOISY": ("noisy", EMPH), "UNKNOWN": ("unknown", BASE)}


def page() -> Page:
    v1, v2 = ENGINES["srm-v1"].relations, ENGINES["srm-v2"].relations
    objects = load(paper_dir("02") / EXAMPLE)["objects"]
    states = Counter(o["quality"] for o in objects)
    return Page(
        number="02",
        title="Depth-Aware Spatial Relationship Modelling Framework for Real-time Perception and Decision",
        chips=[("relation engine", "srm-v2 · baseline")],
        stats=[
            Stat(f"{len(v2)}", f"relations for each ordered pair of objects; {len(v2) - len(v1)} of them need metric depth",
                 "`src/cognitus_spatial/cognitus_spatial/engines.py`: `ENGINES[\"srm-v2\"].relations` against "
                 "`ENGINES[\"srm-v1\"].relations`"),
            Stat(f"{len(objects)}", "objects of one NYU Depth V2 frame, each with a depth band, a 3D position and a "
                                    "reliability state",
                 f"`{EXAMPLE}`: `objects`"),
            Stat(" · ".join(str(states[s]) for s in STATE),
                 "objects with known, noisy and unknown depth: depth relations only where the depth is reliable",
                 f"`{EXAMPLE}`: `objects[].quality`"),
        ])


CHAR = 0.052                       # width of one label character in metres at this figure's scale


def _shown(label: str) -> str:
    """NYU's class "unknown" is an unlabelled object, not a depth state: shown as such to keep the two apart."""
    return "unlabelled" if label == "unknown" else label


def _topdown(out: Path) -> None:
    import matplotlib.pyplot as plt
    rec = load(paper_dir("02") / EXAMPLE)
    placed = [o for o in rec["objects"] if not any(math.isnan(v) for v in o["centroid_3d"])]
    unplaced = [o["label"] for o in rec["objects"] if o not in placed]
    fig, ax = plt.subplots(figsize=(11, 7.2))
    taken = []                                                     # label boxes already drawn (x0, x1, y)
    for o in sorted(placed, key=lambda o: o["d_p50"]):
        name, c = STATE[o["quality"]]
        x, z = o["centroid_3d"][0], o["d_p50"]
        ax.plot([x, x], [o["d_p10"], o["d_p90"]], color=c, lw=5, alpha=0.55, solid_capstyle="round")
        ax.plot(x, z, "o", ms=8, color=c, mec="#090c14", mew=1.2)
        text, w = _shown(o["label"]), CHAR * len(_shown(o["label"]))
        for dz in (0, 0.1, -0.1, 0.2, -0.2):                       # right of the dot, else left, else nudged
            spots = [(x + 0.06, x + 0.06 + w, "left"), (x - 0.06 - w, x - 0.06, "right")]
            free = [s for s in spots if all(s[1] < a or s[0] > b or abs(z + dz - y) > 0.09 for a, b, y in taken)]
            if free:
                break
        x0, x1, ha = (free or spots)[0]
        taken.append((x0, x1, z + dz))
        ax.text(x0 if ha == "left" else x1, z + dz, text, color=c, fontsize=10.5, va="center", ha=ha)
    ax.plot(0, 0, marker=(3, 0, 0), ms=18, color=OURS)
    ax.text(0, -0.25, "camera", color=OURS, ha="center", va="top", fontsize=11)
    xs = [o["centroid_3d"][0] for o in placed]
    reach = max(abs(min(xs)), abs(max(xs))) + 0.6
    ax.set_xlim(-reach, reach)
    ax.set_ylim(-0.6, max(o["d_p90"] for o in placed) + 0.4)
    ax.set_aspect("equal")
    ax.set_xlabel("left to right (m)")
    ax.set_ylabel("distance from the camera (m)")
    for state, (name, c) in STATE.items():
        if state != "UNKNOWN":
            ax.plot([], [], color=c, lw=5, alpha=0.7, label=f"{name} depth: band from near to far edge, dot at median")
    ax.legend(loc="upper left", fontsize=10.5)
    counts = Counter(_shown(u) for u in unplaced)
    listed = ", ".join(f"{k} x{v}" if v > 1 else k for k, v in counts.items())
    ax.text(0.99, 0.02, f"no usable depth, so no depth relation:\n{listed}", transform=ax.transAxes, ha="right",
            va="bottom", color=BASE, fontsize=10.5)
    ax.set_title(f"One frame seen from above: {len(rec['objects'])} objects, each with its measured depth band")
    save(fig, out)


def charts(out: Path) -> dict:
    _topdown(out / "topdown.png")
    return {"topdown.png": f"`{EXAMPLE}`: `objects[].centroid_3d`, `d_p10`, `d_p50`, `d_p90`, `quality`"}
