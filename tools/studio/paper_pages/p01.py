"""Paper 01, real-time spatial relationship modelling: the banner's numbers and two charts.

* ``rules.png``: the seven image-plane relations as the rules decide them, drawn on example boxes at the thresholds
  of the platform's ``SpatialConfig`` (the paper's defaults).
* ``cost.png``: per detector, the time of detection against the time of the relations and the scene graph
  (``performance/model_benchmark.csv``), on a log scale.
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

from common import BASE, EMPH, OURS, REPO, Page, Stat, colour, paper_dir, save

sys.path.insert(0, str(REPO / "src" / "cognitus_spatial"))
from cognitus_spatial.config import SpatialConfig  # noqa: E402

NAMES = {"yolov8n": "YOLOv8n", "yolov8s": "YOLOv8s", "yolov8m": "YOLOv8m", "yolov8l": "YOLOv8l",
         "fasterrcnn": "Faster R-CNN", "ssd": "SSD300"}


def _rows(name: str) -> list:
    with open(paper_dir("01") / "results" / name) as f:
        return list(csv.DictReader(f))


def page() -> Page:
    bench = _rows("performance/model_benchmark.csv")
    coco = _rows("coco_evaluation/model_comparison.csv")
    reasoning = max(float(r["Reasoning (ms)"]) for r in bench)
    share = max((float(r["Reasoning (ms)"]) + float(r["Representation (ms)"])) / float(r["Total (ms)"]) for r in bench)
    detection = [float(r["Detection (ms)"]) for r in bench]
    recall = [float(r["Recall"]) for r in coco]
    return Page(
        number="01",
        title="A Real-time Spatial Relationship Modelling Framework for Autonomous Systems on Edge Devices",
        authors="Naveed Islam  ·  Erhan Arslan  ·  Ahmed Nait Chabane  ·  Jawad Khan",
        affiliation="University of Greater Manchester  ·  CESI Engineering School  ·  Gachon University",
        chips=[("relation engine", "srm-v1 · baseline")],
        stats=[
            Stat(f"< {math.ceil(reasoning)} ms",
                 f"of spatial reasoning per frame with each of six detectors; detection takes "
                 f"{min(detection):,.0f} to {max(detection):,.0f} ms",
                 "`results/performance/model_benchmark.csv`: `Reasoning (ms)`, `Detection (ms)`"),
            Stat(f"{100 * share:.2f} %",
                 "of a frame's time at most goes to the relations and the scene graph",
                 "`results/performance/model_benchmark.csv`: (`Reasoning (ms)` + `Representation (ms)`) / "
                 "`Total (ms)`, the largest of the six detectors"),
            Stat(f"{min(recall):.2f} to {max(recall):.2f}",
                 "recall of the relations from each detector's boxes against COCO's annotated boxes, 1,000 images",
                 "`results/coco_evaluation/model_comparison.csv`: `Recall`"),
        ])


def _box(ax, x0, y0, x1, y1, c, name):
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=True, fc=c, alpha=0.16, ec=c, lw=2.2))
    ax.text(x0 + 6, y0 + 6, name, color=c, fontsize=11, va="top", fontweight="bold")
    return (x0 + x1) / 2, (y0 + y1) / 2


def _rules(out: Path) -> None:
    import matplotlib.pyplot as plt
    cfg = SpatialConfig()
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.3))
    a, b = OURS, EMPH

    ax = axes[0]                                                     # left of / right of
    ca = _box(ax, 20, 120, 120, 220, a, "A")
    cb = _box(ax, 200, 110, 300, 230, b, "B")
    ax.annotate("", xy=(cb[0], 260), xytext=(ca[0], 260), arrowprops=dict(arrowstyle="<->", color=colour((236, 240, 246))))
    ax.text((ca[0] + cb[0]) / 2, 272, f"centroid gap > tau_x = {cfg.tau_x:.0f} px", ha="center", va="top", fontsize=10)
    ax.set_title("A left of B · B right of A", loc="center", fontsize=13)

    ax = axes[1]                                                     # above / below
    ca = _box(ax, 110, 20, 210, 100, a, "A")
    cb = _box(ax, 100, 170, 220, 270, b, "B")
    ax.annotate("", xy=(250, cb[1]), xytext=(250, ca[1]), arrowprops=dict(arrowstyle="<->", color=colour((236, 240, 246))))
    ax.text(258, (ca[1] + cb[1]) / 2, f"gap >\ntau_y\n= {cfg.tau_y:.0f} px", va="center", fontsize=10)
    ax.set_title("A above B · B below A", loc="center", fontsize=13)

    ax = axes[2]                                                     # near
    ca = _box(ax, 60, 110, 140, 190, a, "A")
    cb = _box(ax, 190, 150, 260, 220, b, "B")
    ax.annotate("", xy=cb, xytext=ca, arrowprops=dict(arrowstyle="<->", color=colour((236, 240, 246))))
    ax.text(160, 250, f"centroid distance < lambda = {cfg.lambda_near:.0f} px", ha="center", va="top", fontsize=10)
    ax.set_title("A near B", loc="center", fontsize=13)

    ax = axes[3]                                                     # overlap
    _box(ax, 50, 70, 190, 210, a, "A")
    _box(ax, 120, 120, 270, 270, b, "B")
    ax.text(160, 290, f"IoU > eta = {cfg.eta_iou}", ha="center", va="top", fontsize=10)
    ax.set_title("A overlaps B", loc="center", fontsize=13)

    ax = axes[4]                                                     # on
    _box(ax, 110, 70, 200, 150, a, "A")
    _box(ax, 40, 160, 270, 230, b, "B")
    ax.annotate("", xy=(215, 160), xytext=(215, 150), arrowprops=dict(arrowstyle="<->", color=colour((236, 240, 246))))
    ax.text(222, 140, f"gap < epsilon\n= {cfg.epsilon_contact:.0f} px", fontsize=10, va="bottom")
    ax.text(155, 250, f"shared width > delta = {cfg.delta_overlap:.0f} px", ha="center", va="top", fontsize=10)
    ax.set_title("A on B", loc="center", fontsize=13)

    for ax in axes:
        ax.set_xlim(0, 320)
        ax.set_ylim(310, 0)                                          # image coordinates: y grows downwards
        ax.set_aspect("equal")
        ax.axis("off")
    fig.suptitle("Seven relations from two boxes, decided by fixed geometric rules (default thresholds)",
                 x=0.01, ha="left", fontsize=16, fontweight="bold", y=0.98)
    save(fig, out)


def _cost(out: Path) -> None:
    import matplotlib.pyplot as plt
    bench = _rows("performance/model_benchmark.csv")
    bench.sort(key=lambda r: float(r["Detection (ms)"]))
    fig, ax = plt.subplots(figsize=(10, 5.2))
    y = range(len(bench))
    det = [float(r["Detection (ms)"]) for r in bench]
    rel = [float(r["Reasoning (ms)"]) + float(r["Representation (ms)"]) for r in bench]
    ax.barh([i + 0.2 for i in y], det, height=0.36, color=BASE, label="object detection")
    ax.barh([i - 0.2 for i in y], rel, height=0.36, color=OURS, label="relations and scene graph (this framework)")
    for i, (d, r) in enumerate(zip(det, rel)):
        ax.text(d * 1.15, i + 0.2, f"{d:,.0f} ms", va="center", color=BASE, fontsize=11)
        ax.text(r * 1.15, i - 0.2, f"{r:.2f} ms", va="center", color=OURS, fontsize=11, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlim(0.08, 20000)
    ax.set_yticks(list(y))
    ax.set_yticklabels([NAMES[r["Model"]] for r in bench])
    ax.invert_yaxis()
    ax.set_xlabel("time per frame (ms, log scale)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=11)
    ax.set_title(f"Relations and scene graph: {min(rel):.1f} to {max(rel):.1f} ms a frame; "
                 f"detection: {min(det):,.0f} to {max(det):,.0f} ms")
    save(fig, out)


def charts(out: Path) -> dict:
    _rules(out / "rules.png")
    _cost(out / "cost.png")
    return {"rules.png": "the thresholds of `src/cognitus_spatial/cognitus_spatial/config.py` (`SpatialConfig`); "
                         "the boxes are drawn for illustration",
            "cost.png": "`results/performance/model_benchmark.csv`: `Detection (ms)`, `Reasoning (ms)`, "
                        "`Representation (ms)`"}
