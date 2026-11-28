"""Fig. 1 of ``papers/05-hierarchical-object-naming``: what the detector says and what the robot says, on labelled
frames of the on-robot NYU Depth V2 run (Section IV-H, Table III).

    python tools/figures/track_naming_robot_frames.py draw <figures dir> --scenes <robot_nyu/scenes>
        --labelled nyu_depth_v2_labeled.mat          (needs the labelled set: on the robot)
    python tools/figures/track_naming_robot_frames.py tex <figures dir>     (the LaTeX again from the record)

**Draw.**  The rows are the stored rows of the run (``robot_nyu/scenes/<scene>.json``, written by
``tools/track_naming/nyu_pilot.py`` on the robot); nothing is measured again.  The judged objects are those of
Table III: matched to a track at their labelled frame, with an NYU class placed as a label sense.  The frames are
chosen by :data:`CRITERIA` from these rows alone: the frames whose shares of wrong names (the detector's and the
robot's) and of silence are closest to those of the whole run, so the figure shows the run as Table III measures
it.  For each frame the labelled image is read from the labelled set, cut to the evaluation crop, and drawn twice: in
the top row every judged object in the colour of the verdict on the detector's label at that frame, in the bottom
row the objects the robot names in the colour of the verdict on its name (a right name that is a category above the
object's own sense in its own colour), the objects it leaves unnamed faded into the background.  Written into the
figures folder: ``robot_frames.pdf`` (the panels, 300 dpi), ``robot_frames.json``
(every object, name, verdict and position the figure shows, the candidates and the criteria) and
``robot_frames.tex`` (Fig. 1, from the record).

**Tex.**  ``robot_frames.tex`` written again from ``robot_frames.json``: the labels are placed, the tallies counted
and the caption written from the record alone, so the reproduction checks it without the dataset.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for _folder in ("tools/figures", "tools/track_naming"):
    sys.path.insert(0, str(REPO / _folder))

JUDGED = ("label", "word")      # Table III: the NYU class is placed as a label sense
WRONG = ("wrong", "finer")      # the loss counts a finer name as wrong (Section III-E)
MIN_OBJECTS = 10                # a frame shows at least this many judged objects
FRAMES = 3
CRITERIA = (
    "C1 the judged objects of Table III: matched to a track at their labelled frame (mask IoU >= 0.5), NYU class "
    "placed as a label sense (source label or word).",
    f"C2 a labelled frame with at least {MIN_OBJECTS} judged objects, so that a panel shows a room rather than a "
    "few objects.",
    "C3 representative: over the frame's judged objects, the percentages named wrongly by the detector's label, "
    "named wrongly by the robot and left unnamed by the robot; the frame's distance is the sum of their absolute "
    "differences from the same percentages over all judged objects of the run, in percentage points.",
    f"Ranking: distance, smallest first; at most one frame per recording; the first {FRAMES} are drawn, in that "
    "order.",
)

DPI = 300
FIGURE_CM = 18.0                # IEEEtran's text width is 18.2 cm
SIDE_CM = 0.42                  # the column of the row titles
GAP_CM = 0.12                   # between panels
HEAD_CM = 0.40                  # the line of the column titles
LEGEND_CM = 0.42                # the legend under the panels
PANEL_CM = (FIGURE_CM - SIDE_CM - 2 * GAP_CM) / 3
WASH = 0.45                     # the background: grey, mixed this far towards white
TINT = 0.16                     # a shown object: its own colours, tinted this far towards its verdict's colour
OUTLINE_PX = (7, 3)             # outline of a shown object at 300 dpi: white casing and coloured line
FADED_PX = 2                    # outline of an object the robot leaves unnamed
COLOURS = {"right": (0, 158, 115), "general": (0, 114, 178), "wrong": (213, 94, 0), "none": (120, 120, 120),
           "faded": (150, 150, 150)}
TEX_COLOURS = {"right": "tnRight", "general": "tnGeneral", "wrong": "tnWrong", "none": "tnNone"}

TAG_CHAR = 0.104                # cm: mean advance of a character of the tags (5.5 pt bold Helvetica at 0.92)
TAG_PAD = 0.06                  # cm: inner space left and right of a tag's text
TAG_H = 0.25                    # cm: a tag's height
TAG_GAP = 0.03                  # cm: the least space between two tags
LEAD_FROM = 0.14                # cm: a tag moved further than this from its object gets a leader
OFFSETS = [(0.0, 0.0)] + [(dx, dy) for r in (1, 2, 3, 4) for dx, dy in
                          ((0, -0.29 * r), (0, 0.29 * r), (0.45 * r, 0), (-0.45 * r, 0),
                           (0.4 * r, -0.29 * r), (-0.4 * r, -0.29 * r), (0.4 * r, 0.29 * r), (-0.4 * r, 0.29 * r))]


# ---------------------------------------------------------------------------------------------- choosing frames
def judged_rows(scenes: Path) -> List[dict]:
    rows = []
    for path in sorted(scenes.glob("*.json")):
        if path.name != "summary.json":
            rows += [r for r in json.loads(path.read_text())["objects"] if r["matched"] and r["source"] in JUDGED]
    return rows


def shares(rows: Sequence[dict]) -> Dict[str, float]:
    n = len(rows)
    return {"detector_wrong": 100 * sum(r["frame_name"] in WRONG for r in rows) / n,
            "robot_wrong": 100 * sum(r["category_name"] in WRONG for r in rows) / n,
            "robot_silent": 100 * sum(r["category_name"] == "silent" for r in rows) / n}


def choose(rows: Sequence[dict]) -> Tuple[dict, List[dict]]:
    """The run's shares and the ranked candidate frames (C2, C3), the chosen ones marked."""
    run = shares(rows)
    frames: Dict[Tuple[str, int], List[dict]] = {}
    for r in rows:
        frames.setdefault((r["scene"], r["labelled"]), []).append(r)
    ranked = []
    for (scene, labelled), here in frames.items():
        if len(here) >= MIN_OBJECTS:
            s = shares(here)
            ranked.append({"scene": scene, "labelled": labelled, "objects": len(here),
                           **{k: round(v, 1) for k, v in s.items()},
                           "distance": round(sum(abs(s[k] - run[k]) for k in run), 2)})
    ranked.sort(key=lambda c: (c["distance"], c["scene"], c["labelled"]))
    used: set = set()
    for c in ranked:
        c["chosen"] = len(used) < FRAMES and c["scene"] not in used
        if c["chosen"]:
            used.add(c["scene"])
    return {k: round(v, 1) for k, v in run.items()} | {"objects": len(rows)}, ranked


# ---------------------------------------------------------------------------------------------- panels (robot)
def px(cm: float) -> int:
    return int(round(cm / 2.54 * DPI))


def panel_size(crop: Tuple[slice, slice]) -> Tuple[int, int]:
    rows, cols = crop[0].stop - crop[0].start, crop[1].stop - crop[1].start
    return px(PANEL_CM), int(round(px(PANEL_CM) * rows / cols))


def panels(image: np.ndarray, masks: Sequence[np.ndarray], top: Sequence[str], bottom: Sequence[Optional[str]],
           size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray, List[Tuple[float, float]], List[int]]:
    """The two panels of one frame (RGB at ``size``): ``top`` holds each object's colour key in the top row,
    ``bottom`` in the bottom row (None: unnamed, faded).  Also each object's anchor (the point of its mask furthest
    from the mask's border, in panel pixels) and its area in panel pixels."""
    import cv2

    w, h = size
    rgb = cv2.resize(image, (w, h), interpolation=cv2.INTER_CUBIC).astype(float)
    grey = rgb @ np.array([0.299, 0.587, 0.114])
    washed = np.repeat((WASH * 255 + (1 - WASH) * grey)[:, :, None], 3, axis=2)
    scaled = [cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) >= 0.5 for m in masks]
    anchors, areas = [], []
    for m in scaled:
        distance = cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
        y, x = np.unravel_index(int(distance.argmax()), distance.shape)
        anchors.append((float(x), float(y)))
        areas.append(int(m.sum()))
    out = []
    for keys in (top, bottom):
        canvas = washed.copy()
        for m, key in zip(scaled, keys):
            if key is not None:
                canvas[m] = (1 - TINT) * rgb[m] + TINT * np.array(COLOURS[key], dtype=float)
        canvas = np.clip(np.round(canvas), 0, 255).astype(np.uint8)
        for m, key in zip(scaled, keys):
            contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if key is None:
                cv2.drawContours(canvas, contours, -1, COLOURS["faded"], FADED_PX, cv2.LINE_AA)
            else:
                cv2.drawContours(canvas, contours, -1, (255, 255, 255), OUTLINE_PX[0], cv2.LINE_AA)
                cv2.drawContours(canvas, contours, -1, COLOURS[key], OUTLINE_PX[1], cv2.LINE_AA)
        out.append(canvas)
    return out[0], out[1], anchors, areas


def detector_key(verdict: str) -> str:
    return "wrong" if verdict in WRONG else "right" if verdict == "right" else "none"


def robot_key(verdict: str, general: bool) -> Optional[str]:
    if verdict == "silent":
        return None
    return "wrong" if verdict in WRONG else "general" if general else "right"


def draw(argv: Sequence[str]) -> None:
    import cv2
    from cognitus_spatial.track_naming import Tree, said_word
    from cognitus_spatial.vocabulary import vocabulary
    from nyu_pilot import NYU_CROP, LabelledSet
    from pointcloud import save_pdf

    p = argparse.ArgumentParser(prog="track_naming_robot_frames.py draw")
    p.add_argument("figures", type=Path)
    p.add_argument("--scenes", type=Path, required=True, help="robot_nyu/scenes of the paper's results")
    p.add_argument("--labelled", type=Path, required=True, help="nyu_depth_v2_labeled.mat")
    a = p.parse_args(argv)

    rows = judged_rows(a.scenes)
    run, ranked = choose(rows)
    tree, vocab = Tree.from_vocabulary(), vocabulary()
    labelled = LabelledSet(a.labelled)
    size = panel_size(NYU_CROP)
    gap = px(GAP_CM)
    sheet = np.full((2 * size[1] + gap, 3 * size[0] + 2 * gap, 3), 255, dtype=np.uint8)
    frames = []
    for column, c in enumerate([c for c in ranked if c["chosen"]]):
        lab = labelled.frame(c["labelled"])
        here = sorted((r for r in rows if r["scene"] == c["scene"] and r["labelled"] == c["labelled"]),
                      key=lambda r: r["object"])
        objects = lab.objects[NYU_CROP]
        masks = [objects == r["object"] + 1 for r in here]
        general = [r["category_name"] == "right" and r["category"] != r["truth"] for r in here]
        top = [detector_key(r["frame_name"]) for r in here]
        bottom = [robot_key(r["category_name"], g) for r, g in zip(here, general)]
        upper, lower, anchors, areas = panels(cv2.cvtColor(lab.image[NYU_CROP], cv2.COLOR_BGR2RGB), masks, top,
                                              bottom, size)
        x = column * (size[0] + gap)
        sheet[:size[1], x:x + size[0]] = upper
        sheet[size[1] + gap:, x:x + size[0]] = lower
        frames.append({**c, "objects": [{
            "object": r["object"], "nyu": r["nyu"], "truth": r["truth"],
            "detector": r["frame_label"], "detector_verdict": r["frame_name"], "detector_key": t,
            "robot": None if r["category"] is None else said_word(r["category"], tree, vocab),
            "robot_sense": r["category"], "robot_verdict": r["category_name"], "robot_key": b, "general": g,
            "anchor_cm": [round(ax / px(1.0), 3), round(ay / px(1.0), 3)], "area_px": area}
            for r, t, b, g, (ax, ay), area in zip(here, top, bottom, general, anchors, areas)]})
    record = {"criteria": list(CRITERIA), "run": run, "candidates": ranked, "frames": frames,
              "panel_cm": [round(size[0] / px(1.0), 4), round(size[1] / px(1.0), 4)], "gap_cm": round(gap / px(1.0), 4),
              "threshold": json.loads(next(p for p in sorted(a.scenes.glob("*.json"))
                                           if p.name != "summary.json").read_text())["threshold"]}
    a.figures.mkdir(parents=True, exist_ok=True)
    save_pdf(a.figures / "robot_frames.pdf", sheet)
    (a.figures / "robot_frames.json").write_text(json.dumps(record, indent=1) + "\n")
    (a.figures / "robot_frames.tex").write_text(figure_tex(record))


# ---------------------------------------------------------------------------------------------- the LaTeX
def f(x: float) -> str:
    return f"{x:.3f}".rstrip("0").rstrip(".") if abs(x) >= 5e-4 else "0"


def escaped(text: str) -> str:
    return text.replace("\\", "").replace("&", r"\&").replace("%", r"\%").replace("_", " ").replace("#", r"\#")


def overlaps(a: Sequence[float], b: Sequence[float]) -> bool:
    return not (a[2] + TAG_GAP <= b[0] or b[2] + TAG_GAP <= a[0] or a[3] + TAG_GAP <= b[1] or b[3] + TAG_GAP <= a[1])


def place(tags: Sequence[Tuple[str, Tuple[float, float], int]], size: Tuple[float, float],
          blocked: Sequence[Sequence[float]]) -> List[Tuple[float, float]]:
    """The centre of each tag (cm, y down from the panel's top): ``tags`` holds ``(text, anchor, area)``; smaller
    objects are placed first, each at the first offset from its anchor (:data:`OFFSETS`) where it lies inside the
    panel and clear of the tags placed before it and of ``blocked``; with no such offset, where it overlaps least."""
    W, H = size
    boxes = [tuple(b) for b in blocked]
    centres: List[Tuple[float, float]] = [(0.0, 0.0)] * len(tags)
    for i in sorted(range(len(tags)), key=lambda i: (tags[i][2], i)):
        text, (ax, ay), _ = tags[i]
        w = len(text) * TAG_CHAR + 2 * TAG_PAD
        best, best_cost = None, None
        for dx, dy in OFFSETS:
            cx = min(max(ax + dx, w / 2 + 0.04), W - w / 2 - 0.04)
            cy = min(max(ay + dy, TAG_H / 2 + 0.04), H - TAG_H / 2 - 0.04)
            box = (cx - w / 2, cy - TAG_H / 2, cx + w / 2, cy + TAG_H / 2)
            cost = sum(overlaps(box, b) for b in boxes)
            if best_cost is None or cost < best_cost:
                best, best_cost = (cx, cy, box), cost
            if cost == 0:
                break
        centres[i] = best[:2]
        boxes.append(best[2])
    return centres


def chip_box(text: str, x: float, y: float) -> Tuple[float, float, float, float]:
    plain = text.replace(r"\textbf{", "").replace("}", "")
    return (x, y, x + len(plain) * TAG_CHAR * 0.93 + 2 * TAG_PAD, y + TAG_H)


def tally(frame: dict, row: str) -> str:
    objs = frame["objects"]
    n = len(objs)
    if row == "detector":
        return rf"\textbf{{{sum(o['detector_key'] == 'wrong' for o in objs)}}} of {n} wrong"
    named = [o for o in objs if o["robot_key"] is not None]
    return rf"\textbf{{{sum(o['robot_key'] == 'wrong' for o in named)}}} of {n} wrong, {n - len(named)} unnamed"


def room(scene: str) -> str:
    words = scene.rsplit("_", 1)[0].replace("_", " ")
    return words[:1].upper() + words[1:]


def caption(record: dict) -> str:
    run, frames = record["run"], record["frames"]
    return (r"\caption{What the detector says and what the robot says with the proposed method, on three labelled "
            r"frames of NYU Depth V2 recordings processed by the robot (Section~\ref{sec:robot}, "
            r"Table~\ref{tab:robot}). Top: the label that the detector gives each judged object in that frame. "
            r"Bottom: the name that the robot gives it at that frame, with the threshold "
            rf"calibrated on ScanNet ($\hat\lambda = {record['threshold']:.2f}$); the objects that it leaves "
            r"unnamed are faded. Each name is judged by the loss of Section~\ref{sec:loss}. The frames are those, "
            rf"one per recording and with at least {counted(MIN_OBJECTS)} judged objects, whose shares of wrong "
            r"labels, wrong names and unnamed objects are closest to those of the whole run "
            rf"({run['detector_wrong']:.1f}\%, {run['robot_wrong']:.1f}\% and {run['robot_silent']:.1f}\% of the "
            rf"{run['objects']:,} objects).}}")


def counted(n: int) -> str:
    words = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")
    return words[n] if n < len(words) else str(n)


def figure_tex(record: dict) -> str:
    W, H = record["panel_cm"]
    gap = record["gap_cm"]
    out = [
        "% Fig. 1 (fig:robotframes), written by tools/figures/track_naming_robot_frames.py from robot_frames.json:",
        "% edit the script, not this file.",
        r"\begin{figure*}[t]",
        r"\centering",
        r"\definecolor{tnRight}{RGB}{0,158,115}\definecolor{tnGeneral}{RGB}{0,114,178}%",
        r"\definecolor{tnWrong}{RGB}{213,94,0}\definecolor{tnNone}{RGB}{120,120,120}"
        r"\definecolor{tnFaded}{RGB}{150,150,150}%",
        r"\begin{tikzpicture}[x=1cm,y=1cm,",
        r"  tag/.style={font=\fontsize{5.5}{6}\selectfont\sffamily\bfseries,text=white,rounded corners=1.2pt,"
        rf"inner xsep={f(TAG_PAD)}cm,inner ysep=0pt,minimum height={f(TAG_H)}cm,draw=white,line width=.3pt}},",
        r"  chip/.style={font=\fontsize{5.5}{6}\selectfont\sffamily,text=black,fill=white,fill opacity=.88,"
        rf"text opacity=1,rounded corners=1.2pt,inner xsep={f(TAG_PAD)}cm,inner ysep=0pt,minimum height={f(TAG_H)}cm,"
        r"anchor=north west},",
        r"  head/.style={font=\fontsize{7}{8.4}\selectfont\sffamily,inner sep=0pt},",
        r"  lead/.style={draw=white,line width=.9pt},",
        r"  leadc/.style={line width=.45pt},",
        r"]",
        rf"\node[anchor=north west,inner sep=0pt] at ({f(SIDE_CM)},{f(-HEAD_CM)}) "
        r"{\includegraphics[width=" + f(3 * W + 2 * gap) + r"cm]{figures/robot_frames.pdf}};",
    ]
    for i, title in enumerate(("Detector's label", "Robot's name")):
        y = -HEAD_CM - i * (H + gap) - H / 2
        out.append(rf"\node[head,rotate=90,font=\fontsize{{7}}{{8.4}}\selectfont\sffamily\bfseries] at "
                   rf"({f(SIDE_CM / 2 - 0.02)},{f(y)}) {{{title}}};")
    for column, frame in enumerate(record["frames"]):
        x0 = SIDE_CM + column * (W + gap)
        out.append(rf"\node[head,anchor=base west] at ({f(x0)},{f(-HEAD_CM + 0.12)}) "
                   rf"{{\textbf{{{escaped(room(frame['scene']))}}}}};")
        for i, row in enumerate(("detector", "robot")):
            y0 = -HEAD_CM - i * (H + gap)
            text = tally(frame, row)
            chip = chip_box(text, 0.06, 0.06)
            out.append(rf"\node[chip] at ({f(x0 + chip[0])},{f(y0 - chip[1])}) {{{text}}};")
            shown = [o for o in frame["objects"] if (o["detector_key"] if row == "detector" else o["robot_key"])]
            tags = [(o["detector"] if row == "detector" else o["robot"], tuple(o["anchor_cm"]), o["area_px"])
                    for o in shown]
            centres = place(tags, (W, H), [chip])
            for o, (text, (ax, ay), _), (cx, cy) in zip(shown, tags, centres):
                key = o["detector_key"] if row == "detector" else o["robot_key"]
                colour = TEX_COLOURS[key]
                if np.hypot(cx - ax, cy - ay) > LEAD_FROM:
                    a, c = (x0 + ax, y0 - ay), (x0 + cx, y0 - cy)
                    out.append(rf"\draw[lead] ({f(a[0])},{f(a[1])}) -- ({f(c[0])},{f(c[1])});")
                    out.append(rf"\draw[leadc,{colour}] ({f(a[0])},{f(a[1])}) -- ({f(c[0])},{f(c[1])});")
                    out.append(rf"\fill[{colour},draw=white,line width=.4pt] ({f(a[0])},{f(a[1])}) circle (.045);")
                out.append(rf"\node[tag,fill={colour}] at ({f(x0 + cx)},{f(y0 - cy)}) {{{escaped(text)}}};")
    swatch = r"\tikz[baseline=0pt]\fill[%s,rounded corners=1pt] (0,-.03) rectangle (.3,.17);"
    items = [swatch % TEX_COLOURS[key] + r"\," + text for key, text in (
        ("right", "right"), ("general", "right, a category above the object's own"), ("wrong", "wrong"),
        ("none", "a label with no sense in the vocabulary"))]
    items.append(r"\tikz[baseline=0pt]\draw[tnFaded,line width=.5pt,fill=black!8] (0,-.03) rectangle (.3,.17);"
                 r"\,unnamed by the robot")
    legend = r"\qquad ".join(items)
    out.append(rf"\node[head,anchor=north west,font=\fontsize{{6.3}}{{7.4}}\selectfont\sffamily] at "
               rf"({f(SIDE_CM)},{f(-HEAD_CM - 2 * H - gap - 0.1)}) {{{legend}}};")
    out += [r"\end{tikzpicture}", caption(record), r"\label{fig:robotframes}", r"\end{figure*}", ""]
    return "\n".join(out)


def tex(argv: Sequence[str]) -> None:
    p = argparse.ArgumentParser(prog="track_naming_robot_frames.py tex")
    p.add_argument("figures", type=Path)
    a = p.parse_args(argv)
    record = json.loads((a.figures / "robot_frames.json").read_text())
    (a.figures / "robot_frames.tex").write_text(figure_tex(record))


def main(argv: Optional[Sequence[str]] = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {"draw": draw, "tex": tex}
    if not argv or argv[0] not in commands:
        raise SystemExit(__doc__)
    commands[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
