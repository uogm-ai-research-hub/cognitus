"""The colour check (``cognitus_spatial.colour_names``): colour words to basic terms, and the three-valued check on colour shares."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cognitus_spatial.colour_names import LEVELS, NAMES, ColourNames, check, terms  # noqa: E402

HOLD, FAIL = 0.45, 0.25


def shares(**named):
    out = np.zeros(len(NAMES))
    for name, share in named.items():
        out[NAMES.index(name)] = share
    return out


def test_words_name_basic_terms_with_modifiers_synonyms_and_mixtures():
    assert terms("Light Blue") == ((NAMES.index("blue"),),)
    assert terms("gray") == terms("grey") == terms("greyish")
    assert terms("reddish") == ((NAMES.index("red"),),)
    assert terms("off-white") == ((NAMES.index("white"), NAMES.index("yellow"), NAMES.index("grey")),)
    assert terms("black and white") == ((NAMES.index("black"),), (NAMES.index("white"),))
    assert terms("wooden") == () and terms("multicoloured") == ()


def test_a_colour_holds_fails_or_stays_undecided():
    white = shares(white=0.7, grey=0.3)
    assert check(white, "white", HOLD, FAIL) is True
    assert check(white, "purple", HOLD, FAIL) is False
    assert check(white, "silver", HOLD, FAIL) is True                # grey or white together
    mixed = shares(red=0.35, pink=0.35, white=0.3)
    assert check(mixed, "red", HOLD, FAIL) is None                   # neither holds nor is far from it
    assert check(mixed, "blue", HOLD, FAIL) is None                  # no other term dominates
    assert check(np.zeros(0), "red", HOLD, FAIL) is None             # no colour read
    assert check(white, "wooden", HOLD, FAIL) is None


def test_a_word_for_two_colours_needs_both_and_fails_on_one():
    both = shares(black=0.5, white=0.5)
    assert check(both, "black and white", HOLD, FAIL) is True
    assert check(shares(black=0.9, grey=0.1), "black and white", HOLD, FAIL) is False


def test_the_table_is_read_by_bin_centre_and_names_pixels_by_their_bin():
    rows = []
    for b in range(LEVELS):
        for g in range(LEVELS):
            for r in range(LEVELS):
                p = np.zeros(len(NAMES))
                p[NAMES.index("red") if r > 20 and g < 8 and b < 8 else NAMES.index("grey")] = 1.0
                rows.append([8 * r + 3.5, 8 * g + 3.5, 8 * b + 3.5, *p])
    names = ColourNames.read_rows(np.array(rows))
    bgr = np.array([[0, 0, 250], [128, 128, 128]], dtype=np.uint8)
    assert [NAMES[int(i)] for i in names.of_pixels(bgr).argmax(axis=1)] == ["red", "grey"]
    image = np.zeros((40, 40, 3), np.uint8)
    image[:, :, 2] = 250
    mask = np.ones((40, 40), bool)
    assert NAMES[int(np.argmax(names.shares(image, mask, (0, 0, 39, 39))))] == "red"
