"""E9: the whole output of the proposed method on one frame of a recorded NYU Depth V2 sequence (the paper's
overview figure).

    python tools/relation_extraction/figure_scene.py run --seq <sequence dir> --frames 0:939:30 --out <dir>
    python tools/relation_extraction/figure_scene.py draw --run <dir>/frame_000300.npz --pdf <figure.pdf> \\
        --out <frame.json>

``run`` (a GPU): the product detector (its TensorRT engine on the robot), the product's input stage and srm-v4 with
the Kinect profile on the raw depth of a sequence the replay plays (a NYU Depth V2 raw scene converted by
``cognitus_sim.nyu_raw``: colour JPEGs, depth in millimetres, the colour camera's matrix in ``meta.json``).  Per
frame it keeps the colour image, the depth, the object masks and names, every support edge (holder, type, deciding
test, provenance) and the state of every relation on every ordered pair of objects; ``index.json`` lists the frames
with their counts, to choose one.
``draw`` (a CPU): (a) the masks and names, (b) the raw depth with its gaps, (c) the support forest (measured edges
solid, inferred dashed, a triangle for the floor), (d) the states of the thirteen relations as matrices.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cognitus_spatial.detection import relation_objects
from common import CONFIDENCE, DETECTOR, git_commit, physical_engines, write_json
from support import physical_holders

MEASURED, INFERRED = "#1f4e9c", "#d9741a"
STATE_COLOURS = {1: "#2e7d32", 0: "#d9d9d9", -1: "#e0a800"}          # TRUE, FALSE, UNKNOWN


def run(a) -> int:
    import cv2

    from cognitus_spatial import Detector
    from cognitus_spatial.physical_relations import LABELS
    from cognitus_spatial.profiles import physical
    meta = json.loads((a.seq / "meta.json").read_text())
    K = np.array(meta["camera_matrix"], float)
    start, stop, step = (int(v) for v in a.frames.split(":"))
    detector = Detector(a.detector, confidence=CONFIDENCE)
    config = physical("nyu_kinect")
    analyse = physical_engines()["srm-v4"]
    a.out.mkdir(parents=True, exist_ok=True)
    index = {"commit": git_commit(), "scene": meta["scene"], "frames": {}}
    for k in range(start, min(stop, meta["num_frames"]), step):
        bgr = cv2.imread(str(a.seq / "rgb" / f"{k:06d}.jpg"))
        depth_mm = cv2.imread(str(a.seq / "depth" / f"{k:06d}.png"), cv2.IMREAD_UNCHANGED)
        H, W = depth_mm.shape
        dets = relation_objects(detector(bgr))
        if len(dets) < 2:
            continue
        masks = [d.mask for d in dets]
        depth = depth_mm.astype(np.float32) / 1000.0
        depth[depth_mm == 0] = np.nan                       # no reading, as the labelled set's raw depth
        scene = analyse(depth, K, masks, [d.bbox for d in dets], config)
        n = len(dets)
        holder = physical_holders(scene, False)
        edges = []
        for o in range(n):
            e = scene.forest.edges.get(o + 1) if scene.forest is not None else None
            if e is None:
                continue
            h, typ = holder(o)
            to = None                                       # where the arrow ends: the holder's pixel nearest to
            if h != 0:                                      # just below the object (an object or a structure surface)
                if h <= n:
                    target = masks[h - 1]
                else:
                    grid = scene.regions.labels.shape
                    step_px = -(-H // grid[0])
                    target = np.kron(scene.regions.labels == h, np.ones((step_px, step_px), bool))[:H, :W]
                ys, xs = np.nonzero(masks[o])
                ty, tx = np.nonzero(target)
                if len(tx):
                    near = np.argmin((tx - xs.mean()) ** 2 + (ty - ys.max() - 20) ** 2)
                    to = [int(tx[near]), int(ty[near])]
            edges.append({"object": o, "holder": h - 1 if 0 < h <= n else (-1 if h == 0 else None), "type": typ,
                          "test": e.path, "measured": bool(e.measured), "to": to})
        states = np.stack([scene.relations.state[label][:n, :n] for label in LABELS])
        counts = {s: int((states == v).sum() - (n if v == 0 else 0) * len(LABELS))
                  for s, v in (("true", 1), ("false", 0), ("unknown", -1))}
        np.savez_compressed(a.out / f"frame_{k:06d}.npz", rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), depth=depth_mm,
                            masks=np.array([np.packbits(m) for m in masks]), names=np.array([d.label for d in dets]),
                            states=states, labels=np.array(LABELS), edges=json.dumps(edges))
        index["frames"][k] = {"objects": n, "names": [d.label for d in dets],
                              "measured": sum(e["measured"] for e in edges), **counts}
        print(k, n, counts, flush=True)
    write_json(a.out / "index.json", index)
    return 0


def draw(a) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Polygon
    f = np.load(a.run)
    rgb, depth, names, labels = f["rgb"], f["depth"], [str(v) for v in f["names"]], [str(v) for v in f["labels"]]
    H, W = depth.shape
    masks = [np.unpackbits(m)[:H * W].reshape(H, W).astype(bool) for m in f["masks"]]
    edges = json.loads(str(f["edges"]))
    n = len(names)
    centres = [(np.nonzero(m)[1].mean(), np.nonzero(m)[0].mean()) for m in masks]

    width, gap, title = 5.4, 0.12, 0.2                               # inches: the paper's text width
    img_w = (width - 2 * gap) / 3                                   # (a), (b), (c) side by side
    img_h = img_w * H / W
    cols, mat_left, mat_gap, mat_title, mat_row = 5, 0.18, 0.12, 0.17, 0.12  # thirteen matrices, five to a row
    rows = -(-len(labels) // cols)
    mat_w = (width - mat_left - (cols - 1) * mat_gap) / cols
    y3 = title + img_h + 0.26                                        # top of the matrices' block
    height = y3 + rows * (mat_title + mat_w + mat_row)
    fig = plt.figure(figsize=(width, height))

    def axes(x, y_top, w, h):                                      # from the figure's top-left corner, in inches
        return fig.add_axes([x / width, 1 - (y_top + h) / height, w / width, h / height])

    def tag(ax, o, size=5):
        ax.text(*centres[o], str(o + 1), fontsize=size, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))

    ax = axes(0, title, img_w, img_h)
    ax.set_title("(a) detector masks", fontsize=7.5, pad=2)
    ax.imshow(rgb)
    overlay = np.zeros((H, W, 4))
    for m, c in zip(masks, plt.cm.tab20(np.arange(n) % 20)):
        overlay[m] = (*c[:3], 0.5)
    ax.imshow(overlay)
    for o in range(n):
        tag(ax, o)
    ax.set_axis_off()

    bar = 0.24                                                      # room for the colour bar and its labels
    bw = img_w - bar
    ax = axes(img_w + gap, title + (img_h - bw * H / W) / 2, bw, bw * H / W)
    ax.set_title("(b) raw depth (black: none)", fontsize=7.5, pad=2)
    ax.set_facecolor("black")
    im = ax.imshow(np.ma.masked_where(depth == 0, depth / 1000.0), cmap="viridis")
    ax.set_xticks([])
    ax.set_yticks([])
    cax = axes(img_w + gap + bw + 0.03, title + (img_h - bw * H / W) / 2, 0.05, bw * H / W)
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=6, length=2, pad=1)
    cb.set_label("m", fontsize=6, labelpad=1)

    ax = axes(2 * (img_w + gap), title, img_w, img_h)
    ax.set_title("(c) support forest", fontsize=7.5, pad=2)
    ax.imshow(rgb, alpha=0.75)
    for e in edges:
        o, colour = e["object"], MEASURED if e["measured"] else INFERRED
        ax.contour(masks[o], levels=[0.5], colors=[colour], linewidths=0.9,
                   linestyles="solid" if e["measured"] else "dashed")
        cx, cy = centres[o]
        if e["holder"] == -1:
            by = np.nonzero(masks[o])[0].max()
            ax.add_patch(Polygon([[cx - 13, by + 2], [cx + 13, by + 2], [cx, by + 20]], closed=True, color=colour))
        elif e["to"] is not None:
            ax.annotate("", xy=e["to"], xytext=(cx, cy),
                        arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.1, mutation_scale=8,
                                        linestyle="solid" if e["measured"] else (0, (3, 2))))
        tag(ax, o)
    ax.set_xlim(0, W)
    ax.set_ylim(H + 20, 0)
    ax.set_axis_off()

    cmap = ListedColormap([STATE_COLOURS[-1], STATE_COLOURS[0], STATE_COLOURS[1]])
    fig.text(0.5, 1 - (y3 - 0.06) / height, "(d) the thirteen relations, row object $i$ to column object $j$",
             fontsize=7.5, ha="center", va="bottom")

    def slot(c):
        r, k = divmod(c, cols)
        return mat_left + k * (mat_w + mat_gap), y3 + r * (mat_title + mat_w + mat_row) + mat_title

    for c, label in enumerate(labels):
        ax = axes(*slot(c), mat_w, mat_w)
        m = f["states"][c].astype(float)
        np.fill_diagonal(m, np.nan)
        ax.imshow(m, cmap=cmap, vmin=-1, vmax=1)
        ax.set_title(label.replace("_", " "), fontsize=7, pad=1.5)
        ax.set_xticks(range(n), [str(o + 1) if o % 2 == 0 else "" for o in range(n)], fontsize=5.5)
        ax.set_yticks(range(n), [str(o + 1) for o in range(n)] if c % cols == 0 else [], fontsize=5.5)
        ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", lw=0.5)
        ax.tick_params(which="both", length=0, pad=1)

    x, y = slot(len(labels))                                        # the free slots: names and the legend
    ax = axes(x - 0.05, y - mat_title, width - x + 0.05, mat_title + mat_w)
    ax.set_axis_off()
    key = [f"{o + 1} {name}" for o, name in enumerate(names)]
    half = -(-n // 2)
    for c, column in enumerate((key[:half], key[half:])):
        ax.text(0.02 + 0.5 * c, 1.0, "\n".join(column), fontsize=6, va="top", ha="left", transform=ax.transAxes,
                linespacing=1.3)
    ax.legend(handles=[Line2D([], [], color=MEASURED, lw=1.2, label="measured edge"),
                       Line2D([], [], color=INFERRED, lw=1.2, ls=(0, (3, 2)), label="inferred edge"),
                       Patch(color=STATE_COLOURS[1], label="TRUE"), Patch(color=STATE_COLOURS[0], label="FALSE"),
                       Patch(color=STATE_COLOURS[-1], label="UNKNOWN")],
              loc="lower left", bbox_to_anchor=(0.0, -0.1), ncol=2, fontsize=6, frameon=False, handlelength=1.5,
              columnspacing=1.0)
    a.pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.pdf)
    record = {"commit": git_commit(), "source": str(a.run.name), "names": names, "edges": edges,
              "relations": {label: f["states"][c].tolist() for c, label in enumerate(labels)}}
    write_json(a.out, record)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seq", type=Path, required=True)
    r.add_argument("--frames", default="0:100000:30", help="start:stop:step")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--detector", default=str(DETECTOR))
    d = sub.add_parser("draw")
    d.add_argument("--run", type=Path, required=True)
    d.add_argument("--pdf", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    return run(a) if a.mode == "run" else draw(a)


if __name__ == "__main__":
    raise SystemExit(main())
