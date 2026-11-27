"""What every paper page draws alike: the banner at the top of a paper's README, the chart style, the output paths.

A banner carries the series kicker, the title, the authors, the module version the paper defines and three headline
numbers, each read from the paper's stored results by its page module (``pNN.py``), never typed in by hand.  Charts
are matplotlib figures in the studio's palette and fonts (``brand.py``), written as PNG next to the banner in the
paper folder's ``media/``.
"""

from __future__ import annotations

import json
import lzma
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the studio folder: brand.py
from brand import (AFFILIATION, AMBER, BG, CYAN, FONTS, LINE, MUTED, PANEL, TEXT,  # noqa: E402
                   font, paste_logo)

REPO = Path(__file__).resolve().parents[3]
PAPERS = REPO / "papers"
W, H = 2400, 840                 # the banner, drawn at twice the size GitHub shows it


@dataclass
class Stat:
    value: str                   # the headline, e.g. "0.91"
    caption: str                 # what it is, in a few words
    source: str                  # the stored file and key it was read from (written beside the image)


@dataclass
class Page:
    number: str                  # "05"
    title: str
    chips: Sequence[Tuple[str, str]]          # (what, version), e.g. ("naming engine", "naming-v2 · default")
    stats: Sequence[Stat]
    authors: str = "Erhan Arslan  ·  Naveed Islam"
    affiliation: str = AFFILIATION
    charts: Dict[str, str] = field(default_factory=dict)   # chart file -> the stored files it is drawn from


def paper_dir(number: str) -> Path:
    """The folder ``papers/<number>-<slug>``."""
    (found,) = sorted(PAPERS.glob(f"{number}-*"))
    return found


def media_dir(number: str) -> Path:
    out = paper_dir(number) / "media"
    out.mkdir(exist_ok=True)
    return out


def load(path: Path):
    """A stored result: JSON, or JSON lines (``.jsonl`` / ``.jsonl.xz``) as a list."""
    opener = lzma.open if path.suffix == ".xz" else open
    with opener(path, "rt") as f:
        if ".jsonl" in path.name:
            return [json.loads(line) for line in f if line.strip()]
        return json.load(f)


def lines(path: Path) -> Iterator[dict]:
    """The records of a JSON lines file (``.xz`` or not), one at a time."""
    opener = lzma.open if path.suffix == ".xz" else open
    with opener(path, "rt") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


# ----------------------------------------------------------------------------------------------------- the banner
def _wrap(d: ImageDraw.ImageDraw, text: str, typeface, width: int) -> List[str]:
    """``text`` broken into lines no wider than ``width`` pixels."""
    words, out, line = text.split(), [], ""
    for w in words:
        trial = f"{line} {w}".strip()
        if d.textlength(trial, font=typeface) <= width or not line:
            line = trial
        else:
            out.append(line)
            line = w
    return out + [line]


def _backdrop() -> Image.Image:
    """The ground: dark, a measurement grid fading in from the right, and a cyan glow behind the numbers."""
    img = Image.new("RGB", (W, H), BG)
    glow = Image.new("L", (W, H), 0)
    ImageDraw.Draw(glow).ellipse((1500, -300, 2700, 1100), fill=70)
    glow = glow.filter(ImageFilter.GaussianBlur(220))
    img = Image.composite(Image.new("RGB", (W, H), (18, 58, 78)), img, glow)
    d = ImageDraw.Draw(img)
    for x in range(1080, W, 48):                       # dots of a depth grid, brighter towards the right edge
        for y in range(24, H, 48):
            a = (x - 1080) / (W - 1080)
            c = tuple(int(b + (l - b) * a * 0.9) for b, l in zip(BG, LINE))
            d.ellipse((x - 2, y - 2, x + 2, y + 2), fill=c)
    return img


def banner(page: Page, out: Path) -> None:
    """The page's banner: kicker, title, authors and logo on the left; the module chips; three numbers on the right."""
    img = _backdrop()
    d = ImageDraw.Draw(img)
    x0, left_w = 110, 1290
    kicker = f"COGNITUS RESEARCH   ·   PAPER {page.number}"
    d.text((x0, 92), kicker, font=font("Inter-SemiBold", 30), fill=CYAN)
    d.line((x0, 146, x0 + 120, 146), fill=AMBER, width=5)

    for size in (62, 56, 50):                          # a long title: smaller, until the chips clear the logo
        title_font = font("Inter-Bold", size)
        rows = _wrap(d, page.title, title_font, left_w)
        if 186 + len(rows) * size * 1.18 + 218 <= H - 180:
            break
    y = 186
    step = title_font.size * 1.18
    for row in rows:
        d.text((x0, y), row, font=title_font, fill=TEXT)
        y += step
    y += 30
    d.text((x0, y), page.authors, font=font("Inter-Medium", 32), fill=TEXT)
    y += 48
    d.text((x0, y), page.affiliation, font=font("Inter-Regular", 28), fill=MUTED)

    cx, cy = x0, y + 78                                # the module chips under the affiliation
    for what, version in page.chips:
        label, mono = f"{what}  ", version
        lw = d.textlength(label, font=font("Inter-Medium", 28))
        mw = d.textlength(mono, font=font("JetBrainsMono-Medium", 28))
        w = 34 + lw + mw + 34
        d.rounded_rectangle((cx, cy, cx + w, cy + 62), radius=31, fill=PANEL, outline=CYAN, width=2)
        d.text((cx + 34, cy + 14), label, font=font("Inter-Medium", 28), fill=MUTED)
        d.text((cx + 34 + lw, cy + 13), mono, font=font("JetBrainsMono-Medium", 28), fill=CYAN)
        cx += w + 22

    tx, tw, th, gap = 1500, 790, 200, 26                # the three numbers, stacked
    ty = (H - 3 * th - 2 * gap) // 2
    for i, stat in enumerate(page.stats[:3]):
        top = ty + i * (th + gap)
        d.rounded_rectangle((tx, top, tx + tw, top + th), radius=22, fill=PANEL, outline=LINE, width=2)
        d.rectangle((tx, top + 34, tx + 6, top + th - 34), fill=AMBER if i == 0 else CYAN)
        d.text((tx + 44, top + 30), stat.value, font=font("Inter-Bold", 76), fill=AMBER if i == 0 else TEXT)
        cap = _wrap(d, stat.caption, font("Inter-Regular", 27), tw - 88)[:2]
        for j, row in enumerate(cap):
            d.text((tx + 44, top + 122 + j * 34), row, font=font("Inter-Regular", 27), fill=MUTED)
    paste_logo(img, (x0 - 6, H - 156), 96)
    img.save(out, optimize=True)


def write_sources(page: Page, out: Path) -> None:
    """``media/SOURCES.md``: where every number on the banner and every chart comes from."""
    rows = "\n".join(f"| {s.value} | {s.caption} | {s.source} |" for s in page.stats)
    charts = "\n".join(f"| `{name}` | {source} |" for name, source in page.charts.items())
    out.write_text(textwrap.dedent(f"""\
        # Sources of the images

        Drawn by `python tools/studio/paper_pages {page.number}` from this paper's stored results; nothing on them
        is typed in by hand.

        | On the banner | What it is | Read from |
        |---|---|---|
        """) + rows + "\n\n| Chart | Drawn from |\n|---|---|\n" + charts + "\n")


# ----------------------------------------------------------------------------------------------------- the charts
def chart_style() -> None:
    """matplotlib in the studio's palette and fonts."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt
    for ttf in FONTS.glob("*.ttf"):
        font_manager.fontManager.addfont(str(ttf))
    hexa = lambda c: "#%02x%02x%02x" % c                 # noqa: E731
    plt.rcParams.update({
        "font.family": "Inter", "font.size": 13, "text.color": hexa(TEXT),
        "figure.facecolor": hexa(BG), "axes.facecolor": hexa(BG), "savefig.facecolor": hexa(BG),
        "axes.edgecolor": hexa(LINE), "axes.labelcolor": hexa(MUTED), "axes.titlecolor": hexa(TEXT),
        "axes.titlesize": 16, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 14,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": hexa(LINE), "grid.linewidth": 0.6, "grid.alpha": 0.8,
        "xtick.color": hexa(MUTED), "ytick.color": hexa(MUTED), "legend.frameon": False,
        "legend.labelcolor": hexa(TEXT), "lines.linewidth": 2.2,
    })


def colour(c: Tuple[int, int, int]) -> str:
    return "#%02x%02x%02x" % c


OURS, BASE, EMPH, DIM = colour(CYAN), colour(MUTED), colour(AMBER), colour(LINE)
LOSS = "#ff7a7a"                 # what goes wrong or is lost: a wrong name, a refused answerable question


def save(fig, out: Path) -> None:
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.25)
    import matplotlib.pyplot as plt
    plt.close(fig)


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f} %"


__all__ = ["BASE", "DIM", "EMPH", "LOSS", "OURS", "PAPERS", "REPO", "Page", "Stat", "banner", "chart_style", "colour",
           "lines", "load", "media_dir", "np", "paper_dir", "pct", "save", "write_sources"]
