"""Fig. 3 of ``papers/05-hierarchical-object-naming``: what every rule says against how
often it names wrongly, over its whole grid, on E1's test objects.

    python tools/figures/track_naming_curves.py papers/05-hierarchical-object-naming/results/runs/final_e1_wsr.json \
        --out <output_dir>/curves.tex

The run is ``tools/track_naming/run_oracle.py``'s JSON; each method's ``curve`` holds, per grid point from the
conservative end, the share of test tracks named wrongly at some frame (``risk``), named at least once
(``tracks_named``) and the hierarchical coverage (``coverage``).  One column, two panels sharing the risk axis:

* (a) the percentage of objects named wrongly against the percentage named;
* (b) the percentage of objects named wrongly against the coverage (the hierarchical coverage of the paper's reference).

Each curve runs over the rule's grid as measured, without the silent rule's (0, 0) prepended (a rule whose strictest
point already names most objects is drawn from there, not from the origin); the declared rate (``settings.alpha``,
as a percentage) is a dashed line; the point each rule's calibration certified (``calibrated.index``) is marked, and the
rules that certified none are named in the caption.  The rules are told apart without colour, by line pattern,
width and the mark of their certified point (:data:`STYLES`); the axis labels and legend are set at 8 and 7 pt, the
sizes the figure prints at, since it is drawn at the column's width.  The caption is short and factual; the paper's
text says what the curves show.
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# method in the run -> its name in the paper (Table I) and its pgfplots style; the order is the legend's and the
# drawing's: the paper's rule first, in a wide line, so that the thin lines of the rules near it stay visible over it
STYLES: Dict[str, Tuple[str, str]] = {
    "ours": ("proposed rule", "orange, line width=1.4pt, mark=*, mark size=2pt"),
    "ours_no_tree": ("no hierarchy", "orange!75!black, line width=0.9pt, densely dotted, mark=square*, "
                                     "mark size=1.7pt"),
    "ours_no_commitment": ("no commitment", "orange!75!black, line width=0.9pt, dash dot, mark=diamond*, "
                                            "mark size=2.3pt"),
    "ours_weighted": ("quality weights", "orange!65!black, line width=0.8pt, dashed, mark=triangle*, "
                                         "mark size=2.2pt"),
    "frame_argmax": ("frame label", "black, line width=0.6pt, mark=x, mark size=2.4pt"),
    "frame_climb": ("frame climb", "black!55, line width=0.7pt, loosely dashed"),
    "track_vote": ("track vote", "black!55, line width=0.7pt, dash dot dot"),
    "multiview_argmax": ("multi-view", "black, line width=0.6pt, densely dashed, mark=o, mark size=2pt"),
}
YMAX = 60                    # percent: the risk axis is cut here, well above the declared rate
WIDTH = 118                  # source columns (the paper's limit is 120)


def points(curve: dict, x: str, scale: float, index: int) -> Tuple[List[Tuple[float, float]], Optional[int]]:
    """The curve as (x, percentage wrong) points, repeats of the same point dropped, and the 1-based place of grid point
    ``index`` among them (None for -1, no certified point)."""
    out: List[Tuple[float, float]] = []
    place = None
    for k, (u, r) in enumerate(zip(curve[x], curve["risk"])):
        p = (round(u * scale, 2 if scale >= 100 else 4), round(r * 100, 2))
        if not out or out[-1] != p:
            out.append(p)
        if k == index:
            place = len(out)
    return out, place


def plot(style: str, pts: Sequence[Tuple[float, float]], place: Optional[int], extra: str = "") -> str:
    """One curve, its mark only at the 1-based point ``place`` (none without one)."""
    marks = (f", mark indices={{{place}}}, mark options={{solid}}, legend image post style={{mark indices={{2}}}}"
             if place else ", mark=none")                          # the legend's sample shows the mark in its middle
    coordinates = " ".join(f"({x:g},{y:g})" for x, y in pts)
    header = f"\\addplot[{style}{marks}{extra}] coordinates {{"
    return f"{source(header)}\n{source(coordinates, '  ')}}};"


def source(text: str, indent: str = "") -> str:
    """LaTeX source broken at spaces into lines of at most :data:`WIDTH` columns, the later ones indented."""
    return textwrap.fill(text, WIDTH, initial_indent=indent, subsequent_indent="  ", break_long_words=False,
                         break_on_hyphens=False)


def panel(run: dict, x: str, scale: float, xmax: float, tag: str, options: str, legend: bool) -> List[str]:
    """One axis: every rule's curve against ``x`` (scaled by ``scale``, cut at ``xmax``), the declared rate, the
    panel's tag."""
    alpha = float(run["settings"]["alpha"]) * 100
    out = [source(f"\\begin{{axis}}[tnc, xmin=0, xmax={xmax:g}, {options}]"),
           f"\\addplot[black!60, thin, dashed, forget plot] coordinates {{(0,{alpha:g}) ({xmax:g},{alpha:g})}};",
           f"\\node[font=\\scriptsize, anchor=south east, inner sep=1.5pt] at (axis cs:{xmax:g},{alpha:g}) "
           "{declared rate};",
           f"\\node[font=\\footnotesize, anchor=north west] at (rel axis cs:0,1) {{({tag})}};"]
    for method, (name, style) in STYLES.items():
        entry = run["methods"][method]
        pts, place = points(entry["curve"], x, scale, entry["calibrated"]["index"])
        out.append(plot(style, pts, place, "" if legend else ", forget plot"))
        if legend:
            out.append(f"\\addlegendentry{{{name}}}")
    out.append("\\end{axis}")
    return out


def caption(run: dict) -> str:
    """A short caption: what the panels plot and how to read the marks and the dashed line; the rules that certified
    no threshold are named.  What the curves show is said in the paper's text."""
    silent = [STYLES[m][0] for m in STYLES if run["methods"][m]["calibrated"]["index"] < 0]
    said = ""
    if silent:
        who = silent[0] if len(silent) == 1 else ", ".join(silent[:-1]) + " and " + silent[-1]
        said = f" {who[0].upper()}{who[1:]} {'certifies' if len(silent) == 1 else 'certify'} no threshold."
    return (f"\\caption{{The percentage of objects named wrongly against (a) the percentage of objects named and "
            f"(b) coverage, for every rule over its whole grid, with ground-truth tracks (E1). Marks: the certified "
            f"thresholds. Dashed: the declared rate, which bounds the mean of the scenes' shares, not this pooled "
            f"percentage. The vertical axis is cut at {YMAX}\\%.{said}}}")


def figure(run: dict, origin: str) -> str:
    """The LaTeX of the figure."""
    missing = set(STYLES) - set(run["methods"])
    if missing:
        raise ValueError(f"the run has no {sorted(missing)}")
    for method in STYLES:
        e = run["methods"][method]
        k = e["calibrated"]["index"]
        if k >= 0 and abs(e["curve"]["risk"][k] - e["test"]["risk"]) > 1e-12:
            raise ValueError(f"{method}: the certified point is not on the curve")
    xmax = max(max(e["curve"]["coverage"]) for e in run["methods"].values())
    xmax = -(-xmax * 10 // 1) / 10                                  # up to the next tenth
    lines = [f"% fig:curves, written by tools/figures/track_naming_curves.py from {origin}; do not edit by hand.",
             r"\begin{figure}[t]", r"\centering", r"\begin{tikzpicture}",
             r"\pgfplotsset{tnc/.style={width=\columnwidth, height=0.56\columnwidth, ymin=0, ymax=" + str(YMAX) +
             r", ytick={0,10,...," + str(YMAX) + r"},",
             r"  ylabel={Named wrongly (\%)}, tick label style={font=\scriptsize},",
             r"  label style={font=\footnotesize},",
             r"  xticklabel style={/pgf/number format/fixed}, every axis plot/.append style={line join=round},",
             r"  legend cell align=left}}"]
    lines += panel(run, "tracks_named", 100, 100, "a",
                   r"name=a, xtick={0,20,...,100}, xlabel={Objects named (\%)}", False)
    lines += panel(run, "coverage", 1, xmax, "b",
                   r"at={(a.below south west)}, anchor=above north west, yshift=-1mm, "
                   f"xtick={{0,0.2,...,{xmax:g}}}, xlabel={{Coverage}}, "
                   r"legend style={font=\scriptsize, at={(0.5,-0.3)}, anchor=north, legend columns=2, draw=none, "
                   r"/tikz/every even column/.append style={column sep=10pt}}", True)
    lines += [r"\end{tikzpicture}", source(caption(run)), r"\label{fig:curves}", r"\end{figure}", ""]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", type=Path, help="run_oracle.py's JSON of E1 (the paper's bound)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.write_text(figure(json.loads(a.run.read_text()), a.run.name))


if __name__ == "__main__":
    main()
