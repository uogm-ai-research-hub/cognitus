"""The studio's identity, shared by the videos, the promotional stills and the paper pages: authors,
affiliation, logo, palette and fonts.

The logo is the University of Greater Manchester's primary identity mark in
white (from the university's brand logo pack), for dark backgrounds.  Its
image already carries the clear space the brand guidelines require around
the crest (at least half the crest's height), so it is placed as is and only
scaled.
"""

from pathlib import Path

from PIL import Image, ImageFont

AUTHORS = "Erhan Arslan  ·  Naveed Islam"
AFFILIATION = "University of Greater Manchester"
LOGO = Path(__file__).resolve().parents[2] / "media" / "brand" / "ugm_primary_white.png"
FONTS = Path(__file__).parent / "fonts"

# the palette (RGB): a dark ground, cyan for what is measured, amber for emphasis
BG = (9, 12, 20)
PANEL = (17, 22, 33)
LINE = (38, 46, 62)
TEXT = (236, 240, 246)
MUTED = (139, 150, 170)
CYAN = (61, 214, 245)
AMBER = (255, 181, 71)
GREY = (150, 160, 175)


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    """The studio font ``name`` (a file in ``fonts/`` without ``.ttf``, e.g. ``Inter-Bold``) at ``size`` pixels."""
    return ImageFont.truetype(str(FONTS / f"{name}.ttf"), size)


def logo(height: int) -> Image.Image:
    """The white logo scaled to ``height`` pixels (RGBA)."""
    img = Image.open(LOGO).convert("RGBA")
    return img.resize((round(img.width * height / img.height), height), Image.LANCZOS)


def paste_logo(canvas: Image.Image, xy, height: int, centred: bool = False) -> int:
    """Paste the logo at ``xy`` (top-left, or top-centre with ``centred``); returns its width."""
    mark = logo(height)
    x = xy[0] - mark.width / 2 if centred else xy[0]
    canvas.paste(mark, (int(x), int(xy[1])), mark)
    return mark.width
