"""Matches what the speech recogniser wrote to the names the detector uses.

A recogniser that has not settled on a word writes something that sounds
like it ("trashkin" for "trash can"), and the brain then asks about an object
nobody can see.  ``match_names`` replaces such spans with the closest object
name, judged on three things:

* **sound**: the skeleton of a span and of a name must agree.  A skeleton
  keeps the consonants, merges letters that sound alike (c/k/q, s/z) and
  collapses repeats, and its first sound must be the same (as in Soundex), so
  a leading "a" or "the" is never swallowed.  Long skeletons may differ by
  about one letter ("refridgerator").
* **spelling**: the letters must also be close, so an ordinary word that only
  shares a skeleton with a name ("biscuit", "basket") is left alone.
* **evidence**: among names that fit equally well, one the robot has
  actually seen wins.

Spans of one to three adjacent words are tried, shortest first, so no
neighbouring word is absorbed; spans that already are names are kept.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Iterable, Optional, Sequence, Tuple

MIN_SKELETON = 4          # shorter skeletons ("cup", "box") fit too many ordinary words
LOOSE_SKELETON = 6        # from this length the skeletons may differ slightly
MIN_SOUND = 0.85          # skeleton similarity a loose match needs
MIN_SPELLING = 0.7        # spelling similarity every match needs
MAX_SPAN_WORDS = 3

_WORD = re.compile(r"[A-Za-z']+")
_ALIKE = str.maketrans({"c": "k", "q": "k", "z": "s"})


@lru_cache(maxsize=4096)            # the same names are compared with every span of every question
def letters(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower())


@lru_cache(maxsize=4096)
def skeleton(text: str) -> str:
    """First letter and consonants of ``text``, alike letters merged, repeats collapsed."""
    word = letters(text).translate(_ALIKE)
    if not word:
        return ""
    rest = re.sub(r"[aeiouy]", "", word[1:])
    return re.sub(r"(.)\1+", r"\1", word[0] + rest)


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def closest_name(said: str, names: Sequence[str], seen: Iterable[str] = ()) -> Optional[str]:
    """The object name ``said`` most plausibly is, or ``None`` if none fits."""
    key = skeleton(said)
    if len(key) < MIN_SKELETON:
        return None
    if not isinstance(seen, (set, frozenset)):
        seen = set(seen)
    best: Tuple[float, bool, str] = (0.0, False, "")
    for name in names:
        other = skeleton(name)
        if len(other) < MIN_SKELETON or other[0] != key[0]:
            continue
        sound = 1.0 if other == key else similarity(key, other)
        if sound < 1.0 and (min(len(key), len(other)) < LOOSE_SKELETON or sound < MIN_SOUND):
            continue
        spelling = similarity(letters(said), letters(name))
        if spelling < MIN_SPELLING:
            continue
        best = max(best, (sound + spelling, name in seen, name))
    return best[2] or None


def match_names(text: str, names: Sequence[str], seen: Iterable[str] = ()) -> str:
    """``text`` with misheard object names replaced by the names themselves."""
    seen = set(seen)
    known = {letters(n) for n in names}
    words = list(_WORD.finditer(text))
    out, cursor, i = [], 0, 0
    while i < len(words):
        step = 1
        for n in range(1, min(MAX_SPAN_WORDS, len(words) - i) + 1):
            span = words[i:i + n]
            if any(text[a.end():b.start()].strip(" -") for a, b in zip(span, span[1:])):
                break                                     # not adjacent words
            said = text[span[0].start():span[-1].end()]
            if letters(said) in known:
                step = n                                  # already a name: keep it as it is
                break
            name = closest_name(said, names, seen)
            if name is not None:
                out.append(text[cursor:span[0].start()] + name)
                cursor, step = span[-1].end(), n
                break
        i += step
    return "".join(out) + text[cursor:]
