"""E8: the support forest drawn over NYU Depth V2 test frames (the paper's qualitative figure).

    python tools/relation_extraction/figure_support.py --nyu <labeled.mat> --support <support_labels.mat> \\
        --frames 557 1146 966 --pdf <figure.pdf> --out <frames.json>

Setting of the drawn-object rows of the support results: the hand-drawn masks of the objects, raw depth, srm-v4.
Each object is outlined by the provenance of its support edge (measured: solid blue, inferred: dashed orange); an
arrow runs from the object's centre to the point of its holder nearest to just below the object (an object or a
structure surface), a triangle under the object marks the floor; a red cross at the end of the arrow or under the
triangle marks a holder that disagrees with the human support label (``support.score_rows``).  ``--out`` keeps
every edge drawn (object, holder, type, test, provenance, agreement) and the pairs left UNKNOWN, for the text.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from common import (K_NYU, STRUCTURE, Labelled, box_of, git_commit, physical_engines, support_rows,
                    write_json)
from support import physical_holders, region_instances, score_rows

MEASURED, INFERRED, WRONG = "#1f4e9c", "#d9741a", "#c0182a"


def frame(data: Labelled, rows_all, k: int, config):
    inst, names = data.instances(k)
    rows = rows_all[k]
    objects = [i for i, name in enumerate(names) if name not in STRUCTURE and inst[i].any()]
    masks = [inst[i] for i in objects]
    scene = physical_engines()["srm-v4"](data.depth(k, "raw"), K_NYU, masks, [box_of(m) for m in masks],
                                         config)
    to_object = {i: c for c, i in enumerate(objects)}
    object_instance = {o: i for i, o in to_object.items()}
    instance_map = np.full(inst[0].shape, -1, np.int64)
    for i, m in enumerate(inst):
        instance_map[m] = i
    grid = scene.regions.labels.shape
    step = -(-instance_map.shape[0] // grid[0])
    holder_instance = region_instances(scene, object_instance, instance_map[::step, ::step][:grid[0], :grid[1]])
    holder = physical_holders(scene, False)
    edges = []
    for o, i in enumerate(objects):
        e = scene.forest.edges.get(o + 1)
        if e is None:
            continue
        own = rows[rows[:, 0] == i + 1]
        verdict = None
        if len(own):
            c = score_rows(own, names, to_object, holder, holder_instance)
            verdict = bool(c["right"]) if c["rows"] else None
        h, typ = holder(o)
        if h == 0:
            target, name = None, "floor"
        elif h <= len(objects):
            target, name = masks[h - 1], names[objects[h - 1]]
        else:
            target = np.kron(scene.regions.labels == h, np.ones((step, step), bool))[:inst[0].shape[0],
                                                                                    :inst[0].shape[1]]
            name = "structure"
        edges.append({"object": names[i], "holder": name, "type": typ, "test": e.path, "measured": bool(e.measured),
                      "agrees": verdict, "_mask": masks[o], "_target": target})
    unknown = [(names[objects[a]], names[objects[b]], label) for a, b, label, _ in scene.relations.edges(-1)
               if a < len(objects) and b < len(objects)]
    return data.rgb(k), edges, unknown


def draw(ax, rgb, edges, title):
    from matplotlib.patches import Polygon
    ax.imshow(rgb)
    ax.set_xlim(8, rgb.shape[1] - 8)                     # the labelled set's blank border left out
    ax.set_ylim(rgb.shape[0] - 8, 8)
    ax.set_axis_off()
    ax.set_title(title, fontsize=9, pad=3)
    for e in edges:
        colour = MEASURED if e["measured"] else INFERRED
        ax.contour(e["_mask"], levels=[0.5], colors=[colour], linewidths=1.4,
                   linestyles="solid" if e["measured"] else "dashed")
        ys, xs = np.nonzero(e["_mask"])
        cx, cy = xs.mean(), ys.mean()
        if e["_target"] is None:
            bx, by = cx, ys.max()
            ax.add_patch(Polygon([[bx - 13, by + 2], [bx + 13, by + 2], [bx, by + 20]], closed=True, color=colour))
            hx, hy = bx, by + 31                         # just past the triangle's point, as past an arrow head
        else:
            ty, tx = np.nonzero(e["_target"])
            near = np.argmin((tx - cx) ** 2 + (ty - ys.max() - 25) ** 2)   # 25 px into the holder: visible head
            hx, hy = tx[near], ty[near]
            ax.annotate("", xy=(hx, hy), xytext=(cx, cy),
                        arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.6, mutation_scale=12,
                                        linestyle="solid" if e["measured"] else (0, (3, 2))))
        if e["agrees"] is False:                         # the cross sits at the holder end of the edge it judges
            ax.plot(hx, hy, marker="x", color=WRONG, markersize=9, mew=2.2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--nyu", type=Path, required=True)
    ap.add_argument("--support", type=Path, required=True)
    ap.add_argument("--frames", type=int, nargs="+", required=True)
    ap.add_argument("--pdf", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from cognitus_spatial.profiles import physical
    data, rows_all, config = Labelled(a.nyu), support_rows(a.support), physical("nyu_kinect")
    rows = -(-len(a.frames) // 2)                        # two panels per row, an odd last panel centred
    fig = plt.figure(figsize=(5.4, 2.25 * rows))         # the paper's text width, so marks print at this size
    grid = fig.add_gridspec(rows, 4)
    record = {"commit": git_commit(), "frames": {}}
    for n, k in enumerate(a.frames):
        r, c = divmod(n, 2)
        last = n == len(a.frames) - 1 and c == 0
        ax = fig.add_subplot(grid[r, 1:3] if last else grid[r, 2 * c:2 * c + 2])
        rgb, edges, unknown = frame(data, rows_all, k, config)
        draw(ax, rgb, edges, f"({'abcdefgh'[n]}) {data.scenes[k].rsplit('_', 1)[0].replace('_', ' ')}")
        record["frames"][str(k)] = {"scene": data.scenes[k],
                          "edges": [{key: v for key, v in e.items() if not key.startswith("_")} for e in edges],
                          "unknown": unknown}
    fig.subplots_adjust(left=0.005, right=0.995, top=0.95, bottom=0.005, wspace=0.06, hspace=0.12)
    a.pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.pdf)
    write_json(a.out, record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
