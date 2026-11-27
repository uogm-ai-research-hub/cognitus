"""Line icons for the depth-aware paper's diagrams.

The glyph vocabulary is shared with the diagrams of the earlier framework paper.  The
depth-specific kinds ("depthmap", "ruler", "band", "flag", "abstain", "layers", "cpu")
follow the same rules as the others:

  * only Rectangle, Ellipse and ax.plot are used -- no text, no image, no patch style
    that would rasterise on export;
  * one linewidth, lw = 0.7, for every stroke;
  * coordinates are fractions of the icon cell, x in [-0.5, 0.5] scaled by s and
    y in [-0.5, 0.5] scaled by s * AR, so a glyph stays square on the printed page
    whatever the figure's own aspect ratio is;
  * a single `color` carries the whole glyph, so an icon inherits the tone of the
    module panel it sits in and still reads in greyscale.

Usage:
    from fig_icons import icon, KINDS
    icon(ax, "depthmap", cx, cy, 0.019, AR, MOD2["head"])
"""

from matplotlib.colors import to_rgb
from matplotlib.patches import Ellipse, Rectangle

# Every kind icon() understands, in drawing-sheet order: the shared ones first,
# then the depth-aware additions.
KINDS_INHERITED = [
    "camera", "net", "dashbox", "list", "centroid", "pair", "cross", "circles",
    "contact", "node", "edge", "graph", "grid", "battery", "chip", "clock", "robot",
]
KINDS_NEW = [
    "depthmap", "ruler", "band", "flag", "abstain", "layers", "cpu",
]
KINDS = KINDS_INHERITED + KINDS_NEW


def _shade(color, amount):
    """Blend `color` towards white; amount=0 is the colour itself, 1 is white."""
    r, g, b = to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def icon(ax, kind, cx, cy, s, AR, color):
    """A small line icon centred on (cx, cy), s wide and s*AR tall."""
    h = s * AR
    lw = 0.7

    def R(x, y, w, hh, ls="solid", fill="none"):
        ax.add_patch(Rectangle((cx + x * s, cy + y * h), w * s, hh * h, facecolor=fill,
                               edgecolor=color, linewidth=lw, zorder=6, linestyle=ls))

    def D(x, y, r=0.055):
        ax.add_patch(Ellipse((cx + x * s, cy + y * h), r * 2 * s, r * 2 * h,
                             facecolor=color, edgecolor="none", zorder=7))

    def O(x, y, r):
        ax.add_patch(Ellipse((cx + x * s, cy + y * h), r * 2 * s, r * 2 * h,
                             facecolor="none", edgecolor=color, linewidth=lw, zorder=6))

    def L(x0, y0, x1, y1, ls="solid"):
        ax.plot([cx + x0 * s, cx + x1 * s], [cy + y0 * h, cy + y1 * h], lw=lw,
                color=color, zorder=6, linestyle=ls)

    if kind == "camera":
        R(-0.42, -0.26, 0.84, 0.52); R(-0.16, 0.26, 0.30, 0.10); O(0.0, 0.0, 0.17)
    elif kind == "net":
        D(-0.36, 0.26); D(0.36, 0.26); D(0.0, -0.30)
        L(-0.36, 0.26, 0.0, -0.30); L(0.36, 0.26, 0.0, -0.30); L(-0.36, 0.26, 0.36, 0.26)
    elif kind == "dashbox":
        R(-0.42, -0.32, 0.84, 0.64, ls=(0, (1.8, 1.4))); D(0.0, 0.0, 0.06)
    elif kind == "list":
        R(-0.34, -0.38, 0.68, 0.76)
        for yy in (0.20, 0.0, -0.20):
            L(-0.20, yy, 0.20, yy)
    elif kind == "centroid":
        R(-0.40, -0.30, 0.80, 0.60, ls=(0, (1.8, 1.4))); D(0.0, 0.0, 0.09)
    elif kind == "pair":
        O(-0.30, 0.0, 0.17); R(0.13, -0.17, 0.34, 0.34)
        L(-0.12, 0.0, 0.12, 0.0, ls=(0, (1.6, 1.2)))
    elif kind == "cross":
        L(-0.40, 0.0, 0.40, 0.0); L(0.0, -0.38, 0.0, 0.38)
        for dx in (0.40, -0.40):
            L(dx, 0.0, dx - 0.12 * (1 if dx > 0 else -1), 0.10)
            L(dx, 0.0, dx - 0.12 * (1 if dx > 0 else -1), -0.10)
        for dy in (0.38, -0.38):
            L(0.0, dy, 0.10, dy - 0.12 * (1 if dy > 0 else -1))
            L(0.0, dy, -0.10, dy - 0.12 * (1 if dy > 0 else -1))
    elif kind == "circles":
        O(-0.16, 0.0, 0.26); O(0.16, 0.0, 0.26)
    elif kind == "contact":
        R(-0.18, 0.04, 0.36, 0.26); R(-0.42, -0.34, 0.84, 0.30); L(-0.18, 0.03, 0.18, 0.03)
    elif kind == "node":
        O(0.0, 0.0, 0.30); D(0.0, 0.0, 0.09)
    elif kind == "edge":
        D(-0.32, -0.20); D(0.32, 0.20); L(-0.32, -0.20, 0.32, 0.20)
    elif kind == "graph":
        D(-0.34, -0.26); D(0.34, -0.26); D(0.0, 0.32)
        L(-0.34, -0.26, 0.34, -0.26); L(-0.34, -0.26, 0.0, 0.32); L(0.34, -0.26, 0.0, 0.32)
    elif kind == "grid":
        R(-0.38, -0.38, 0.76, 0.76)
        for u in (-0.13, 0.13):
            L(u, -0.38, u, 0.38); L(-0.38, u, 0.38, u)
    elif kind == "battery":
        R(-0.34, -0.30, 0.68, 0.60); R(-0.10, 0.30, 0.20, 0.08)
        R(-0.22, -0.18, 0.44, 0.30, fill=color)
    elif kind == "chip":
        R(-0.30, -0.30, 0.60, 0.60); R(-0.14, -0.14, 0.28, 0.28)
        for u in (-0.16, 0.16):
            L(u, 0.30, u, 0.44); L(u, -0.30, u, -0.44)
            L(0.30, u, 0.44, u); L(-0.30, u, -0.44, u)
    elif kind == "clock":
        # circle plus an hour hand and a longer minute hand
        O(0.0, 0.0, 0.36); L(0.0, 0.0, 0.0, 0.24); L(0.0, 0.0, 0.17, -0.05)

    # ------------------------------------------------------------------ new kinds
    elif kind == "robot":
        # body, two wheels, a short mast carrying a small camera box
        R(-0.40, -0.14, 0.80, 0.32)
        O(-0.22, -0.26, 0.11); O(0.22, -0.26, 0.11)
        L(0.0, 0.18, 0.0, 0.30)
        R(-0.11, 0.30, 0.22, 0.14)
    elif kind == "depthmap":
        # a depth image: four horizontal bands, near (dark) at the bottom
        R(-0.42, -0.34, 0.84, 0.68)
        for k, yy in enumerate((0.34, 0.17, 0.0, -0.17)):
            R(-0.42, yy - 0.17, 0.84, 0.17, fill=_shade(color, 0.74 - 0.20 * k))
        R(-0.42, -0.34, 0.84, 0.68)
    elif kind == "ruler":
        # a measuring bar: long edge plus alternating major and minor ticks
        R(-0.44, -0.15, 0.88, 0.30)
        for k in range(1, 6):
            u = -0.44 + k * 0.1467
            L(u, -0.15, u, -0.15 + (0.18 if k % 2 else 0.10))
    elif kind == "band":
        # a depth interval: near-edge tick, centre dot, far-edge tick
        L(0.0, -0.36, 0.0, 0.36)
        L(-0.20, 0.36, 0.20, 0.36)
        L(-0.20, -0.36, 0.20, -0.36)
        D(0.0, 0.0, 0.10)
    elif kind == "flag":
        # a pennant on a pole
        L(-0.24, -0.40, -0.24, 0.40)
        L(-0.24, 0.40, 0.30, 0.22)
        L(0.30, 0.22, -0.24, 0.04)
        L(-0.24, 0.04, -0.24, 0.40)
    elif kind == "abstain":
        # a circle struck through: the test declines to fire
        O(0.0, 0.0, 0.36)
        L(-0.2546, 0.2546, 0.2546, -0.2546)
    elif kind == "layers":
        # three offset rectangles, back to front; white fill keeps the stack readable
        for dx, dy in ((-0.14, 0.16), (0.0, 0.0), (0.14, -0.16)):
            R(dx - 0.28, dy - 0.20, 0.56, 0.40, fill="#FFFFFF")
    elif kind == "cpu":
        # a processor die with pins on all four sides
        R(-0.28, -0.28, 0.56, 0.56)
        for u in (-0.17, 0.0, 0.17):
            L(u, 0.28, u, 0.42); L(u, -0.28, u, -0.42)
            L(0.28, u, 0.42, u); L(-0.28, u, -0.42, u)
    else:
        raise ValueError(f"unknown icon kind: {kind!r}")
