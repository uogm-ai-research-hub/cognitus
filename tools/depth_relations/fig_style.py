"""Shared style and drawing primitives for the depth-aware paper's diagrams.

Geometry of the IEEE Access class:
    columnwidth 85.29 mm -> 3.3579 in   (single column)
    textwidth  177.53 mm -> 6.9894 in   (double column, i.e. figure*)

The canvas width equals the LaTeX include width, so a matplotlib point is a printed point.  Nothing is drawn
below 7 pt, the size of the class's figure caption font.  Body type is Times and maths is STIX, so symbols in
a figure match the same symbols in the running text.  Callers pass their own output directory to ``save()``.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib._mathtext as _mathtext
import matplotlib.pyplot as plt

# mathtext ships a 0.7 shrink for each sub-/superscript level, which puts a 7 pt base's
# scripts at 4.9 pt -- below the 6 pt print floor, and 30% smaller than the subscripts the
# 10 pt body text produces.  0.86 lands a 7 pt base at 6.02 pt and an 8 pt base at 6.88 pt,
# at no cost in content.  TeX itself uses a similar ratio for scriptstyle.
_mathtext.SHRINK_FACTOR = 0.86
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import to_rgb

# ----------------------------------------------------------------------------- geometry
TEXT_W_IN = 177.53 / 25.4        # 6.9894
EXPORT_DPI = 600                 # 4193 px across; IEEE line-art grade

# ----------------------------------------------------------------------------- palette
# A CIELAB L* ladder for greyscale printing, checked for deuteranopia and protanopia.
INK = "#1A1A1A"
INK_SOFT = "#555555"
RULE = "#8C8C8C"
PAGE = "#FFFFFF"
FLOW = "#33393F"

MOD1 = dict(head="#3D668D", fill="#E1ECFC", edge="#3D668D", text="#FFFFFF")
MOD2 = dict(head="#02534C", fill="#D9EBE8", edge="#02534C", text="#FFFFFF")
MOD3 = dict(head="#5A4423", fill="#EDE3D5", edge="#5A4423", text="#FFFFFF")
NEUTRAL = dict(head="#555555", fill="#F4F4F2", edge=RULE, text="#FFFFFF")


def tint(hex_color, amount=0.72):
    """Blend a colour towards white.  amount=1 is white, 0 is the original."""
    r, g, b = to_rgb(hex_color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


# ----------------------------------------------------------------------------- type
# scale = 1.0, so these are literal printed point sizes.  7 pt is the hard floor.
FS_TITLE = 8.5
FS_BODY = 7.5
FS_SMALL = 7.0
FS_MIN = 7.0

SERIF = ["Nimbus Roman", "Times New Roman", "Liberation Serif", "DejaVu Serif"]


def apply_rc():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": SERIF,
        "mathtext.fontset": "stix",
        "font.size": FS_BODY,
        "text.color": INK,
        "axes.linewidth": 0.6,
        "savefig.facecolor": PAGE,
        "figure.facecolor": PAGE,
        "pdf.fonttype": 42,       # embed TrueType; IEEE rejects Type 3
        "ps.fonttype": 42,
    })


def new_canvas(height_in, width_in=TEXT_W_IN):
    apply_rc()
    fig = plt.figure(figsize=(width_in, height_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    reset_tracking()
    return fig, ax


def aspect(fig):
    """Multiply an x-fraction by this to get the equivalent y-fraction (square cells)."""
    return fig.get_figwidth() / fig.get_figheight()


# ----------------------------------------------------------------------------- shapes
def panel(ax, x, y, w, h, fill, edge, lw=0.9, r=0.008, z=1, ls="solid"):
    p = FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r,
                       boxstyle=f"round,pad={r},rounding_size={r}",
                       linewidth=lw, edgecolor=edge, facecolor=fill,
                       linestyle=ls, zorder=z)
    ax.add_patch(p)
    return p


def band(ax, x, y, w, h, label, color, fs=FS_TITLE, z=3, text_color="#FFFFFF",
         sub=None, fs_sub=FS_SMALL):
    """Solid header band carrying the module name (and an optional second line)."""
    r = 0.008
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r,
                                boxstyle=f"round,pad={r},rounding_size={r}",
                                linewidth=0, facecolor=color, zorder=z))
    if sub:
        t = txt(ax, x + w / 2, y + h * 0.63, label, fs=fs, ha="center",
                color=text_color, weight="bold", z=z + 1)
        t2 = txt(ax, x + w / 2, y + h * 0.27, sub, fs=fs_sub, ha="center",
                 color=text_color, z=z + 1)
        tracked(t, (x, y, w, h), "band:" + label)
        tracked(t2, (x, y, w, h), "band-sub:" + sub)
    else:
        t = txt(ax, x + w / 2, y + h / 2, label, fs=fs, ha="center",
                color=text_color, weight="bold", z=z + 1)
        tracked(t, (x, y, w, h), "band:" + label)


def txt(ax, x, y, s, fs=FS_BODY, ha="left", va="center", color=INK,
        weight="normal", style="normal", z=5, **kw):
    return ax.text(x, y, s, fontsize=fs, ha=ha, va=va, color=color,
                   fontweight=weight, fontstyle=style, zorder=z, **kw)


def arrow(ax, p0, p1, color=FLOW, lw=1.1, head=5.0, conn="arc3,rad=0", z=4,
          ls="solid", style="-|>", shrinkA=0, shrinkB=0):
    a = FancyArrowPatch(p0, p1,
                        arrowstyle=f"{style},head_width={head/2.8:.2f},"
                                   f"head_length={head/1.9:.2f}",
                        connectionstyle=conn, linewidth=lw, color=color,
                        shrinkA=shrinkA, shrinkB=shrinkB, zorder=z, linestyle=ls,
                        mutation_scale=1.0)
    ax.add_patch(a)
    return a


# ----------------------------------------------------------------------------- text fit
def text_extent(ax, artist):
    fig = ax.figure
    bb = artist.get_window_extent(renderer=fig.canvas.get_renderer())
    return (bb.width / (fig.get_figwidth() * fig.dpi),
            bb.height / (fig.get_figheight() * fig.dpi))


def fit(ax, x, y, s, max_w, fs=FS_BODY, floor=FS_MIN, **kw):
    """Place text, shrinking only down to the 7 pt floor.  Returns (artist, size, ok)."""
    t = txt(ax, x, y, s, fs=fs, **kw)
    while fs > floor + 1e-9:
        if text_extent(ax, t)[0] <= max_w:
            return t, fs, True
        fs = round(fs - 0.25, 3)
        t.set_fontsize(fs)
    return t, fs, text_extent(ax, t)[0] <= max_w


_TRACKED = []


def tracked(artist, box, tag):
    _TRACKED.append((artist, box, tag))
    return artist


def reset_tracking():
    _TRACKED.clear()


def audit(ax, margin=0.0008):
    """Every tracked string that leaves its declared box, plus every string under 7 pt."""
    fig = ax.figure
    r = fig.canvas.get_renderer()
    fw, fh = fig.get_figwidth() * fig.dpi, fig.get_figheight() * fig.dpi
    problems = []
    for artist, (bx, by, bw, bh), tag in _TRACKED:
        bb = artist.get_window_extent(renderer=r)
        x0, x1, y0, y1 = bb.x0 / fw, bb.x1 / fw, bb.y0 / fh, bb.y1 / fh
        if (x0 < bx - margin or x1 > bx + bw + margin
                or y0 < by - margin or y1 > by + bh + margin):
            problems.append(f"OVERFLOW  {tag}: ink x[{x0:.3f},{x1:.3f}] y[{y0:.3f},{y1:.3f}] "
                            f"box x[{bx:.3f},{bx+bw:.3f}] y[{by:.3f},{by+bh:.3f}]")
    for t in ax.texts:
        size = t.get_fontsize()
        body = t.get_text()
        if size < FS_MIN - 1e-6:
            problems.append(f"TOO SMALL {size:.2f} pt: {body[:40]!r}")
        # mathtext scripts render at 0.7 x base and audit() cannot see inside the layout,
        # so guard the base size of anything that carries one.
        if ("^" in body or "_" in body) and "$" in body:
            if size * _mathtext.SHRINK_FACTOR < 6.0 - 1e-6:
                problems.append(
                    f"SCRIPTS {size * _mathtext.SHRINK_FACTOR:.2f} pt "
                    f"(base {size:.2f}): {body[:44]!r}")
    return problems


def save(fig, stem, outdir, ax=None):
    import os
    os.makedirs(outdir, exist_ok=True)
    fig.canvas.draw()
    problems = audit(ax) if ax is not None else []
    png = os.path.join(outdir, stem + ".png")
    pdf = os.path.join(outdir, stem + ".pdf")
    fig.savefig(png, dpi=EXPORT_DPI, facecolor=PAGE)
    fig.savefig(pdf, facecolor=PAGE)
    plt.close(fig)
    if problems:
        print(f"[{stem}] {len(problems)} layout problem(s):")
        for p in problems:
            print("   ", p)
    else:
        print(f"[{stem}] layout clean")
    return png, pdf
