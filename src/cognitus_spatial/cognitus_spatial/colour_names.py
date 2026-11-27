"""The colour of an object in basic colour names, measured from its pixels, and a colour word checked against it
(the method of ``papers/04-measurement-grounded-abstention``).

Pixels are named with the colour-name table of van de Weijer, Schmid, Verbeek and Larlus ("Learning Color Names for
Real-World Applications", IEEE TIP 18(7), 2009): for every sRGB value, quantised to 32 levels per channel, the
probability of each of the eleven basic colour terms of English (:data:`NAMES`), learned from real-world images.  The
table is the authors' ``w2c.txt`` (``lear.inrialpes.fr/people/vandeweijer/color_names.html``), fetched by the installer
with its SHA-256 sum (``models/manifest.json``: ``models/colour_names/w2c.txt``) and never kept in git.  An object's
colour is the mean of its pixels' probabilities over its mask, read as the identity histogram reads it
(``cognitus_spatial.appearance.mask_pixels``): a share per term, summing to 1.

A colour word is checked against the shares three ways (:func:`check`): held when the terms the word names
(:func:`terms`) take at least ``hold`` of the object; failed when they take less than ``fail`` while one other term
takes at least ``hold``; undecided otherwise (a mixed object, a colour between terms).  A word between two terms names
both ("beige": brown, white, yellow or orange), so a correction needs the object far from every reading of the word.
A word for several colours ("black and white") holds when each part holds and fails when one part fails.  A word
naming no term ("multicoloured", "wooden") is undecided.  ``hold`` and ``fail`` (:data:`THRESHOLDS`) are chosen on the
validation images of the authors' eBay evaluation set and measured on its test images
(``tools/answerability/colour_eval.py``).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from cognitus_spatial.appearance import mask_pixels

NAMES = ("black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow")
THRESHOLDS = (0.45, 0.25)                      # (hold, fail): a colour word holds from this share and fails below it
LEVELS = 32                                    # quantisation of each sRGB channel in the table

# words between or beside the basic terms: every term a speaker may mean by them
WORDS = {
    "gray": ("grey",), "silver": ("grey", "white"), "beige": ("brown", "white", "yellow", "orange"),
    "tan": ("brown", "orange", "yellow"), "cream": ("white", "yellow"), "ivory": ("white", "yellow"),
    "off white": ("white", "yellow", "grey"), "gold": ("yellow", "orange", "brown"),
    "golden": ("yellow", "orange", "brown"), "navy": ("blue",), "violet": ("purple", "pink"),
    "lavender": ("purple", "pink"), "lilac": ("purple", "pink"), "magenta": ("purple", "pink"),
    "maroon": ("red", "brown", "purple"), "burgundy": ("red", "brown", "purple"), "turquoise": ("blue", "green"),
    "teal": ("blue", "green"), "cyan": ("blue", "green"), "olive": ("green", "brown", "yellow"),
    "khaki": ("green", "brown", "yellow"), "charcoal": ("grey", "black"), "copper": ("orange", "brown"),
    "bronze": ("brown", "orange", "yellow"),
}
MODIFIERS = ("light", "dark", "bright", "pale", "deep", "pastel", "dull")
ISH = re.compile(r"^(red|blu|green|yellow|brown|grey|gray|pink|purpl|orang|whit|black)(d?ish)$")


class ColourNames:
    """The colour-name table: ``table[r + 32 g + 1024 b]`` (each channel quantised to 32 levels) the eleven terms'
    probabilities."""

    def __init__(self, table: np.ndarray):
        if table.shape != (LEVELS ** 3, len(NAMES)):
            raise ValueError(f"a colour-name table has {LEVELS ** 3} rows of {len(NAMES)} terms")
        self.table = table.astype(np.float32)

    @classmethod
    def read(cls, path: Path) -> "ColourNames":
        """The authors' ``w2c.txt``: per row the sRGB bin centre (r, g, b) and the eleven probabilities."""
        return cls.read_rows(np.loadtxt(path, dtype=np.float64))

    @classmethod
    def read_rows(cls, rows: np.ndarray) -> "ColourNames":
        rgb = np.floor(rows[:, :3] / (256 // LEVELS)).astype(int)
        table = np.zeros((LEVELS ** 3, len(NAMES)))
        table[rgb[:, 0] + LEVELS * rgb[:, 1] + LEVELS * LEVELS * rgb[:, 2]] = rows[:, 3:3 + len(NAMES)]
        return cls(table)

    def of_pixels(self, bgr: np.ndarray) -> np.ndarray:
        """Each BGR pixel's (N x 3, uint8) probabilities of the eleven terms (N x 11)."""
        q = np.asarray(bgr, dtype=np.int64) // (256 // LEVELS)
        return self.table[q[:, 2] + LEVELS * q[:, 1] + LEVELS * LEVELS * q[:, 0]]

    def shares(self, bgr: np.ndarray, mask: np.ndarray, bbox: Sequence[float]) -> np.ndarray:
        """The object's colour: the mean term probabilities over its mask (11 floats), or an empty array when too
        little of it can be read."""
        px = mask_pixels(bgr, mask, bbox)
        if not len(px):
            return np.zeros(0, dtype=np.float32)
        return self.of_pixels(px).mean(axis=0)


def terms(word: str) -> Tuple[Tuple[int, ...], ...]:
    """The basic terms a colour word names, one group per colour the word says ("black and white": two groups); empty
    when it names none."""
    groups = []
    for part in re.split(r"\s+and\s+|\s*/\s*|,\s*", word.strip().lower()):
        words = [w for w in part.replace("-", " ").split() if w not in MODIFIERS]
        if not words:
            continue
        name = " ".join(words)
        match = ISH.match(name)
        if match:
            name = {"blu": "blue", "purpl": "purple", "orang": "orange", "whit": "white",
                    "gray": "grey"}.get(match.group(1), match.group(1))
        if name == "gray":
            name = "grey"
        named = (name,) if name in NAMES else WORDS.get(name, ())
        if not named:
            return ()
        groups.append(tuple(NAMES.index(n) for n in named))
    return tuple(groups)


def check(shares: np.ndarray, word: str, hold: float, fail: float) -> Optional[bool]:
    """Whether an object whose colour is ``shares`` (:meth:`ColourNames.shares`) is ``word``: True, False or None
    (undecided, or no colour read, or a word naming no basic term)."""
    groups = terms(word)
    if not groups or len(shares) != len(NAMES):
        return None
    values = [_check_group(shares, group, hold, fail) for group in groups]
    if any(v is False for v in values):
        return False
    return True if all(v is True for v in values) else None


def _check_group(shares: np.ndarray, group: Tuple[int, ...], hold: float, fail: float) -> Optional[bool]:
    share = float(sum(shares[i] for i in group))
    if share >= hold:
        return True
    other = max(float(shares[i]) for i in range(len(NAMES)) if i not in group)
    if share < fail and other >= hold:
        return False
    return None
