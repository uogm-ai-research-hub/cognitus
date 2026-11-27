"""The framework overview of the depth-aware paper (Fig. 1), drawn round the worked example.

    python tools/depth_relations/figure_framework.py --nyu-v2 <nyu> \\
        --example papers/02-depth-aware-spatial-relations/examples/worked_example_frame395.json --output <dir>

The figure's argument is that an object does not sit AT a depth, it OCCUPIES a range of depths: its spine is a
metric depth axis with five objects of NYU Depth V2 frame 395 drawn at their measured extents.  Every number is
read from the worked example (``worked_example.py``); the two input panels are rendered from the frame itself
(the annotated boxes on the colour image, and the depth map with everything outside the trusted range in one
flat colour), and the raw depth behind the picture box is read from the frame opened without the range.
Writes ``Framework_v4.pdf`` and ``.png``.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from cognitus_spatial.config import SpatialConfig  # noqa: E402

from fig_icons import icon  # noqa: E402
from fig_style import (  # noqa: E402
    FS_SMALL, FS_TITLE, INK, INK_SOFT, MOD1, MOD2, MOD3, NEUTRAL, RULE, TEXT_W_IN, arrow, aspect, band, fit,
    new_canvas, panel, save, tint, txt,
)
from nyu_v2 import NYUDepthV2Loader  # noqa: E402
from variants import DEPTH_RANGE  # noqa: E402

W_IN = TEXT_W_IN
H_IN = 6.10
FRAME = 395

BOXES = {"table": (435, 340, 635, 476), "monitor": (492, 126, 563, 190),
         "keyboard": (510, 199, 549, 213), "table2": (93, 283, 311, 476),
         "picture": (155, 51, 220, 104)}
D_MIN, D_MAX = DEPTH_RANGE
TAU_D = SpatialConfig().tau_d
OUT_OF_RANGE = (0.820, 0.286, 0.357)

# a plain note, only where the drawn band does not speak for itself
NOTE = {"table2": "one box, two surfaces",
        "picture": "all readings beyond range"}

Q_COLOUR = {"KNOWN": MOD2, "NOISY": MOD3, "UNKNOWN": NEUTRAL}

ROWS = ["table", "table2", "keyboard", "monitor", "picture"]
LABEL = {"table": "table", "table2": "table", "keyboard": "keyboard",
         "monitor": "monitor", "picture": "picture"}

DESCRIPTOR = [("layers",   "near edge, median and far edge"),
              ("band",     "band half-width along the optical axis"),
              ("ruler",    "coverage of the box by valid depth"),
              ("centroid", "back-projected centroid, in metres"),
              ("flag",     "reliability state")]

GROUPS = [("Group A: image plane", MOD1,
           ["left-of", "right-of", "above", "below", "overlap"]),
          ("Group B: depth-refined", MOD2, ["near", "on"]),
          ("Group C: depth only", MOD3,
           ["in-front-of", "behind", "occludes", "occluded-by", "3D-near", "co-planar"])]

GATE = [("KNOWN",   "all relations evaluated"),
        ("NOISY",   "two-known relations withheld, 3D-near kept"),
        ("UNKNOWN", "image-plane relations only")]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--nyu-v2", required=True, help="folder holding nyu_depth_v2_labeled.mat")
    p.add_argument("--example", required=True, help="worked_example_frame395.json")
    p.add_argument("--output", required=True, help="output directory")
    return p.parse_args(argv)


def load_objects(path):
    """The five drawn objects of the worked example, identified by their exact boxes."""
    run = json.loads(Path(path).read_text())
    objects = {}
    for o in run["objects"]:
        for name, box in BOXES.items():
            if tuple(o["bbox"]) == box and name not in objects:
                objects[name] = o
    missing = sorted(set(BOXES) - set(objects))
    if missing:
        raise ValueError(f"{path}: no object with the box of {missing}")
    return objects


def scene_panels(root):
    """The colour frame and the depth map rendered in the trusted range, plus the raw depth span of the picture."""
    sample = NYUDepthV2Loader(root_dir=root, depth_range=DEPTH_RANGE)[FRAME]
    raw = NYUDepthV2Loader(root_dir=root, depth_range=None)[FRAME].depth
    gt = {tuple(int(round(v)) for v in o["bbox_2d"]) for o in sample.gt_objects}
    missing = sorted(name for name, box in BOXES.items() if box not in gt)
    if missing:
        raise ValueError(f"frame {FRAME} has no annotated box for {missing}")
    depth = np.asarray(sample.depth, dtype=np.float64)
    shown = plt.get_cmap("viridis")(Normalize(vmin=D_MIN, vmax=D_MAX)(np.nan_to_num(depth, nan=D_MIN)))
    shown[~np.isfinite(depth), :3] = OUT_OF_RANGE
    x0, y0, x1, y1 = BOXES["picture"]
    patch = raw[y0:y1, x0:x1]
    patch = patch[np.isfinite(patch)]
    return np.asarray(sample.rgb), shown, (float(patch.min()), float(patch.max()))


def draw_boxes(sub):
    for name, (x0, y0, x1, y1) in BOXES.items():
        sub.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#FFD400", linewidth=0.8))
        below = name == "keyboard"           # the monitor box occupies the space above it
        sub.text(x1 if below else x0, y1 + 4 if below else y0 - 4, LABEL[name], fontsize=FS_SMALL,
                 color="#FFD400", ha="right" if below else "left", va="top" if below else "bottom")


def d2x(d, x0, x1, lo=D_MIN, hi=3.70):
    return x0 + (x1 - x0) * (d - lo) / (hi - lo)


def main(argv=None):
    args = parse_args(argv)
    OBJ = load_objects(args.example)
    rgb, depth_shown, PICTURE_RANGE = scene_panels(args.nyu_v2)
    fig, ax = new_canvas(H_IN, W_IN)
    AR = aspect(fig)

    # ============================================================ title strip
    txt(ax, 0.0, 0.972, "Framework overview",
        fs=FS_TITLE + 1.5, weight="bold")
    txt(ax, 0.0, 0.936,
        "Each pair test reads the depth bands and reliability states of both objects.",
        fs=FS_SMALL, style="italic", color=INK_SOFT)
    txt(ax, 1.0, 0.972, "Worked example: one NYU Depth v2 frame, five annotated objects",
        fs=FS_SMALL, ha="right", color=INK_SOFT)
    txt(ax, 1.0, 0.940, "annotated boxes (no detection error); default thresholds",
        fs=FS_SMALL, ha="right", color=INK_SOFT)
    ax.plot([0, 1], [0.916, 0.916], lw=0.8, color=RULE, zorder=2)

    # ======================================================= A - what we read
    ax0, ay0, aw, ah = 0.000, 0.545, 0.268, 0.380
    panel(ax, ax0, ay0, aw, ah, MOD1["fill"], MOD1["edge"])
    band(ax, ax0, ay0 + ah - 0.046, aw, 0.046, "1  Input",
         MOD1["head"], fs=FS_SMALL)

    for image, cap, yy in ((rgb, "five annotated boxes", 0.752),
                           (depth_shown, f"depth map; red: beyond {D_MAX:.2f} m", 0.593)):
        sub = fig.add_axes([ax0 + 0.016, yy, aw - 0.032, 0.112])
        sub.imshow(image, interpolation="nearest")
        if image is rgb:
            draw_boxes(sub)
        sub.set_xticks([]); sub.set_yticks([])
        for s in sub.spines.values():
            s.set_edgecolor(RULE); s.set_linewidth(0.6)
        fit(ax, ax0 + aw / 2, yy - 0.017, cap, aw - 0.04, fs=FS_SMALL,
            ha="center", color=INK_SOFT)

    icon(ax, "camera", ax0 + 0.030, 0.808, 0.024, AR, MOD1["head"])
    icon(ax, "depthmap", ax0 + 0.030, 0.649, 0.024, AR, MOD1["head"])

    # ================================================ B - the depth axis (spine)
    bx0, by0, bw, bh = 0.286, 0.545, 0.714, 0.380
    panel(ax, bx0, by0, bw, bh, "#FFFFFF", RULE)
    band(ax, bx0, by0 + bh - 0.046, bw, 0.046,
         "2  Depth bands and reliability states",
         MOD2["head"], fs=FS_SMALL)

    lab_x = bx0 + 0.010            # object name
    chip_x = bx0 + 0.072           # quality chip
    axl = bx0 + 0.138              # axis starts
    axr = bx0 + 0.452              # axis ends
    num_x = bx0 + 0.466            # note column
    base_y = by0 + 0.062
    row_h = 0.046
    row_y = [base_y + 0.034 + i * row_h for i in range(5)][::-1]
    top_y = row_y[0] + 0.026
    bot_y = row_y[-1] - 0.026

    x_clip = d2x(D_MAX, axl, axr)
    ax.add_patch(Rectangle((axl, bot_y), x_clip - axl, top_y - bot_y,
                           facecolor=tint(MOD2["head"], 0.93), edgecolor="none", zorder=1))
    ax.add_patch(Rectangle((x_clip, bot_y), axr - x_clip, top_y - bot_y,
                           facecolor="#F9F2F2", edgecolor="none",
                           hatch="////", lw=0.0, zorder=1))
    ax.plot([x_clip, x_clip], [bot_y, top_y], lw=1.0, color="#B03A3A", zorder=4)
    txt(ax, x_clip + 0.004, top_y + 0.008, f"beyond {D_MAX:.2f} m", fs=FS_SMALL,
        color="#B03A3A", va="bottom")

    ax.plot([axl, axr], [bot_y, bot_y], lw=0.9, color=INK, zorder=4)
    for d in (D_MIN, 1.00, 2.00, D_MAX):
        x = d2x(d, axl, axr)
        ax.plot([x, x], [bot_y, bot_y - 0.009], lw=0.8, color=INK, zorder=4)
        txt(ax, x, bot_y - 0.024, f"{d:.2f}", fs=FS_SMALL, ha="center", color=INK_SOFT)
    txt(ax, (axl + axr) / 2, bot_y - 0.044, "depth from the camera (m)",
        fs=FS_SMALL, ha="center", color=INK_SOFT)

    for key, y in zip(ROWS, row_y):
        o = OBJ[key]
        q = o["quality"]
        col = Q_COLOUR[q]
        txt(ax, lab_x, y, LABEL[key], fs=FS_SMALL, weight="bold")

        cw = 0.058
        ax.add_patch(FancyBboxPatch((chip_x, y - 0.010), cw, 0.020,
                                    boxstyle="round,pad=0,rounding_size=0.004",
                                    facecolor=col["fill"], edgecolor=col["head"],
                                    linewidth=0.7, zorder=5))
        txt(ax, chip_x + cw / 2, y, q.lower(), fs=FS_SMALL, ha="center",
            color=col["head"], weight="bold", z=6)

        if q == "UNKNOWN":
            lo, hi = PICTURE_RANGE
            xa, xb = d2x(lo, axl, axr), d2x(hi, axl, axr)
            ax.add_patch(Rectangle((xa, y - 0.009), xb - xa, 0.018,
                                   facecolor="#FFFFFF", edgecolor="#B03A3A",
                                   linewidth=0.8, linestyle=(0, (2, 1.6)), zorder=5))
            txt(ax, num_x, y, NOTE["picture"], fs=FS_SMALL, color="#B03A3A")
        else:
            xa, xb = d2x(o["d_p10"], axl, axr), d2x(o["d_p90"], axl, axr)
            xm = d2x(o["d_p50"], axl, axr)
            ax.add_patch(Rectangle((xa, y - 0.009), max(xb - xa, 0.0018), 0.018,
                                   facecolor=col["fill"], edgecolor=col["head"],
                                   linewidth=0.9, zorder=5))
            ax.add_patch(Ellipse((xm, y), 0.0068, 0.0068 * AR,
                                 facecolor=col["head"], edgecolor="none", zorder=7))
            if NOTE.get(key):
                txt(ax, num_x, y, NOTE[key], fs=FS_SMALL, color=INK_SOFT)

    # gap 1: table -> monitor, drawn in the clear lane above the top row
    xg0 = d2x(OBJ["table"]["d_p90"], axl, axr)
    xg1 = d2x(OBJ["monitor"]["d_p10"], axl, axr)
    yg = top_y - 0.012
    arrow(ax, (xg0, yg), (xg1, yg), color=MOD2["head"], lw=0.9, head=4.0,
          style="<|-|>", z=8)
    txt(ax, xg0 - 0.004, yg + 0.010,
        f"{OBJ['monitor']['d_p10'] - OBJ['table']['d_p90']:.3f} m gap: ordered pair",
        fs=FS_SMALL, ha="left", color=MOD2["head"], z=8)

    # gap 2: keyboard vs monitor, bracketed under their two rows
    xk = d2x(OBJ["keyboard"]["d_p90"], axl, axr)
    xm2 = d2x(OBJ["monitor"]["d_p10"], axl, axr)
    yk, ym = row_y[2], row_y[3]
    for xx in (xk, xm2):
        ax.plot([xx, xx], [ym - 0.009, yk + 0.009], lw=0.7, color="#B03A3A",
                ls=(0, (1.6, 1.4)), zorder=8)
    gap = OBJ["monitor"]["d_p10"] - OBJ["keyboard"]["d_p90"]
    assert gap < TAU_D, "the bracketed pair must lie inside the ordering margin"
    txt(ax, num_x, (yk + ym) / 2 + 0.010,
        f"gap of {gap:.3f} m, below the",
        fs=FS_SMALL, color="#B03A3A", z=8)
    txt(ax, num_x, (yk + ym) / 2 - 0.008,
        "ordering margin: not ordered",
        fs=FS_SMALL, color="#B03A3A", z=8)

    # ================================================ C - the seven numbers
    cx0, cy0, cw2, ch = 0.000, 0.152, 0.404, 0.372
    panel(ax, cx0, cy0, cw2, ch, MOD2["fill"], MOD2["edge"])
    band(ax, cx0, cy0 + ch - 0.050, cw2, 0.050,
         "3  Per-object descriptor", MOD2["head"], fs=FS_SMALL)

    yy = cy0 + ch - 0.088
    for kind, gloss in DESCRIPTOR:
        icon(ax, kind, cx0 + 0.028, yy, 0.024, AR, MOD2["head"])
        txt(ax, cx0 + 0.052, yy, gloss, fs=FS_SMALL, color=INK, va="center")
        yy -= 0.037

    ax.plot([cx0 + 0.016, cx0 + cw2 - 0.016], [yy + 0.014, yy + 0.014],
            lw=0.6, color=RULE)
    txt(ax, cx0 + 0.016, yy - 0.008, "reliability gate:",
        fs=FS_SMALL, weight="bold")
    yy -= 0.032
    for state, effect in GATE:
        col = Q_COLOUR[state]
        ax.add_patch(FancyBboxPatch((cx0 + 0.020, yy - 0.010), 0.062, 0.020,
                                    boxstyle="round,pad=0,rounding_size=0.004",
                                    facecolor=col["fill"], edgecolor=col["head"],
                                    linewidth=0.7, zorder=5))
        txt(ax, cx0 + 0.051, yy, state.lower(), fs=FS_SMALL, ha="center",
            color=col["head"], weight="bold", z=6)
        txt(ax, cx0 + 0.090, yy, effect, fs=FS_SMALL, color=INK_SOFT)
        yy -= 0.028
    icon(ax, "abstain", cx0 + cw2 - 0.030, cy0 + 0.030, 0.024, AR, INK_SOFT)

    # ================================================ D - the thirteen relations
    dx0, dy0, dw, dh = 0.420, 0.152, 0.580, 0.372
    panel(ax, dx0, dy0, dw, dh, "#FFFFFF", RULE)
    band(ax, dx0, dy0 + dh - 0.050, dw, 0.050,
         "4  Relation vocabulary", MOD3["head"], fs=FS_SMALL)

    txt(ax, dx0 + 0.016, dy0 + dh - 0.076,
        "Each relation is an explicit inequality on the boxes and the descriptors.",
        fs=FS_SMALL, color=INK_SOFT)
    txt(ax, dx0 + 0.016, dy0 + dh - 0.098,
        "No learned relation model and no camera tracking: one scene graph per frame.",
        fs=FS_SMALL, color=INK_SOFT)

    yy = dy0 + dh - 0.140
    for title, col, names in GROUPS:
        txt(ax, dx0 + 0.016, yy, title, fs=FS_SMALL, weight="bold", color=col["head"])
        xx = dx0 + 0.016
        yline = yy - 0.030
        for n in names:
            w = 0.030 + 0.0092 * len(n)
            if xx + w > dx0 + dw - 0.016:
                xx = dx0 + 0.016
                yline -= 0.026
            ax.add_patch(FancyBboxPatch((xx, yline - 0.010), w, 0.021,
                                        boxstyle="round,pad=0,rounding_size=0.005",
                                        facecolor=col["fill"], edgecolor=col["head"],
                                        linewidth=0.7, zorder=5))
            txt(ax, xx + w / 2, yline, n, fs=FS_SMALL, ha="center",
                color=col["head"], z=6)
            xx += w + 0.008
        yy = yline - 0.046
    icon(ax, "graph", dx0 + dw - 0.034, dy0 + dh - 0.088, 0.026, AR, MOD3["head"])

    # ================================================ context band
    ey0, eh = 0.006, 0.116
    for x0, w, head, lines, kinds in (
        (0.000, 0.492, "Target platform (not evaluated on the device)",
         ["LIMO Pro mobile robot with an ORBBEC Dabai RGB-D camera",
          "valid depth range 0.30-3.00 m, from the camera specification",
          "single-frame operation: no map and no tracking"],
         ["robot", "camera"]),
        (0.508, 0.492, "Experimental data",
         ["SUN RGB-D and NYU Depth v2, three detectors",
          "SSD300, YOLOv8s, Faster R-CNN; COCO weights, no fine-tuning",
          "timings on a desktop CPU: relative stage costs only"],
         ["cpu", "clock"])):
        panel(ax, x0, ey0, w, eh, "#FFFFFF", RULE, ls=(0, (2.4, 1.8)), lw=0.75)
        txt(ax, x0 + 0.016, ey0 + eh - 0.022, head, fs=FS_SMALL, weight="bold")
        for i2, ln in enumerate(lines):
            txt(ax, x0 + 0.016, ey0 + eh - 0.044 - i2 * 0.019, ln,
                fs=FS_SMALL, color=INK_SOFT)
        for jj, k in enumerate(kinds):
            icon(ax, k, x0 + w - 0.036 + jj * 0.024, ey0 + eh / 2 - 0.004,
                 0.022, AR, INK_SOFT)

    save(fig, "Framework_v4", args.output, ax=ax)


if __name__ == "__main__":
    main()
