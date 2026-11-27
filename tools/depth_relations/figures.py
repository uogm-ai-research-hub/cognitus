"""The result figures of the depth-aware paper, read from the run outputs (Figs. 2 and 4).

    python tools/depth_relations/figures.py --results-root <out>/eval --extent <out>/extent_agreement.json \\
        --calibration-root <out>/calibration --output <dir>

``fig_per_relation_r4.pdf``: per relation and corpus, the F1 of the three configurations (depth off, median,
full), each bar the mean over the three detectors of the per-detector mean over the test blocks, the whisker
the spread over the detectors; the depth-only Group C has no image-plane form, so its depth-off bars are
hatched.  ``fig_annotation_gap_r4.pdf``: the gap between the reference descriptor and the box descriptor at the
near edge, the median and the far edge per corpus, and on SUN RGB-D the median gap by box size, against the
ordering margin tau_d fitted on SUN RGB-D.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_calibrated_thresholds  # noqa: E402

DETS = [("ssd300", "SSD300"), ("yolov8s", "YOLOv8s"), ("faster_rcnn", "Faster R-CNN")]
CORP = [("sun_rgbd", "SUN RGB-D"), ("nyu_v2", "NYU Depth v2")]
CFG = [("depth_off", "depth off"), ("median", "median"), ("full", "full")]
COL = {"depth_off": "#B0B7BE", "median": "#6E9BC5", "full": "#1F4E79"}
REL = [("left_of", "left-of", "A"), ("right_of", "right-of", "A"),
       ("above", "above", "A"), ("below", "below", "A"),
       ("overlap_refined", "overlap", "A"),
       ("near_refined", "near", "B"), ("on_refined", "on", "B"),
       ("in_front_of", "in-front-of", "C"), ("behind", "behind", "C"),
       ("occludes", "occludes", "C"), ("occluded_by", "occluded-by", "C"),
       ("near_three_d", "3D-near", "C"), ("coplanar", "co-planar", "C")]

plt.rcParams.update({
    "font.family": "serif", "font.size": 8.5,
    "axes.linewidth": 0.7, "axes.edgecolor": "#444444",
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def load(root: Path, ds: str, det: str, cfg: str) -> dict:
    return json.loads((root / ds / det / cfg / "results.json").read_text())["across_replicates"]


def fig_relations(root: Path, out: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 4.45), sharex=True)
    w = 0.26
    x = np.arange(len(REL))
    for ax, (ds, dsname) in zip(axes, CORP):
        for k, (cfg, cname) in enumerate(CFG):
            cells = [load(root, ds, d, cfg)["per_relation"] for d, _ in DETS]
            mu, sd = [], []
            for key, _, _ in REL:
                vals = [c.get(key, {}).get("mean") for c in cells]
                vals = [v for v in vals if v is not None]
                mu.append(np.mean(vals) if vals else 0.0)
                sd.append(np.std(vals) if len(vals) > 1 else 0.0)
            bars = ax.bar(x + (k - 1) * w, mu, w, yerr=sd, capsize=1.6, color=COL[cfg], edgecolor="white",
                          linewidth=0.5, label=cname, error_kw={"elinewidth": 0.6, "ecolor": "#333333"})
            if cfg == "depth_off":
                for i, (_, _, grp) in enumerate(REL):
                    if grp == "C":
                        bars[i].set_hatch("///")
                        bars[i].set_edgecolor("#8A8F94")
        for xb in (4.5, 6.5):
            ax.axvline(xb, color="#999999", lw=0.7, ls=(0, (4, 3)))
        ax.set_ylim(0, 1.06)
        ax.set_ylabel("F1")
        ax.grid(axis="y", lw=0.4, color="#DDDDDD")
        ax.set_axisbelow(True)
        ax.set_title(dsname, fontsize=9, pad=14 if ds == "sun_rgbd" else 3, loc="left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for xt, lab in ((2.0, "A  image plane"), (5.5, "B  refined"), (10.0, "C  depth only")):
        axes[0].text(xt, 1.12, lab, ha="center", fontsize=7.6, color="#555555")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([n for _, n, _ in REL], rotation=38, ha="right")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, -0.15), fontsize=7.6, ncol=3, handlelength=1.2)
    fig.subplots_adjust(hspace=0.22)
    fig.savefig(out / "fig_per_relation_r4.pdf")
    plt.close(fig)


def fig_gap(extent_path: Path, tau_d: float, out: Path) -> None:
    e = json.loads(extent_path.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.4))
    ax = axes[0]
    keys = [("p10", "near edge"), ("p50", "median"), ("p90", "far edge")]
    x = np.arange(len(keys))
    w = 0.34
    for k, (ds, dsname) in enumerate(CORP):
        med = [e[ds][q]["median"] for q, _ in keys]
        p90 = [e[ds][q]["p90"] for q, _ in keys]
        ax.bar(x + (k - 0.5) * w, med, w, color=COL["full"] if k else COL["median"], edgecolor="white",
               linewidth=0.5, label=dsname + ", median object")
        ax.scatter(x + (k - 0.5) * w, p90, s=13, marker="_", linewidth=1.1, color="#B32D00", zorder=3)
    ax.axhline(tau_d, color="#333333", lw=0.8, ls=(0, (5, 3)))
    ax.text(2.42, tau_d * 1.1, r"$\tau_d$", fontsize=7.5, color="#333333", ha="right")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in keys])
    ax.set_ylabel("reference vs box descriptor, m")
    ax.scatter([], [], s=13, marker="_", linewidth=1.1, color="#B32D00", label="90th-percentile object")
    ax.legend(fontsize=6.4, loc="upper left")
    ax.grid(axis="y", lw=0.4, color="#DDDDDD", which="both")
    ax.set_axisbelow(True)

    ax = axes[1]
    ba = e["sun_rgbd"]["median_gap_by_box_area"]
    order = ["small", "medium", "large"]
    med = [ba[k]["median"] for k in order]
    p90 = [ba[k]["p90"] for k in order]
    n = [ba[k]["n"] for k in order]
    xb = np.arange(3)
    ax.bar(xb, med, 0.5, color=COL["median"], edgecolor="white", linewidth=0.5)
    ax.scatter(xb, p90, s=13, marker="_", linewidth=1.1, color="#B32D00", zorder=3)
    for i, (m, c) in enumerate(zip(med, n)):
        ax.text(i, m * 1.12, f"$n={c}$", ha="center", fontsize=6.4, color="#333333")
    ax.axhline(tau_d, color="#333333", lw=0.8, ls=(0, (5, 3)))
    ax.set_yscale("log")
    ax.set_xticks(xb)
    ax.set_xticklabels(order)
    ax.set_xlabel("SUN RGB-D object size")
    ax.set_ylabel("median-depth gap, m")
    ax.grid(axis="y", lw=0.4, color="#DDDDDD", which="both")
    ax.set_axisbelow(True)
    for a in axes:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.savefig(out / "fig_annotation_gap_r4.pdf")
    plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results-root", required=True, help="<root>/<dataset>/<detector>/<variant>/results.json")
    p.add_argument("--extent", required=True, help="extent_agreement.json")
    p.add_argument("--calibration-root", required=True, help="<root>/sun_rgbd/full/calibrated_thresholds.json")
    p.add_argument("--output", required=True, help="output directory")
    args = p.parse_args(argv)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    fig_relations(Path(args.results_root), out)
    sun = load_calibrated_thresholds(Path(args.calibration_root) / "sun_rgbd" / "full" / "calibrated_thresholds.json")
    fig_gap(Path(args.extent), sun["tau_d"], out)
    print(f"wrote {out / 'fig_per_relation_r4.pdf'} and {out / 'fig_annotation_gap_r4.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
