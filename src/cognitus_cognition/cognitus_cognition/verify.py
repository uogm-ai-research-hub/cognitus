"""The grounding check of a reply (Brain v2): a robot that says only what it can measure.

What decides a fact is code: existence, counts, relations, comparisons and positions come from the robot's tools
(the answering engine, :mod:`answering`, and the memory), measured, and the model only phrases them; the prompt holds
it to the facts it was given.  Before a sentence is said, one thing is checked here: every distance it states must be
one the robot measured (within the rounding a person uses), the one concrete claim a sentence can make up that can be
checked without understanding English.

Object names are not checked to block a sentence.  A word-level reading of English took "a good spot", "2 meters"
("meter"), "no arms" and "a record" for objects and refused 18 sound sentences in 300 golden turns, while it caught no
invented object (the robot's dialogue trials): a rule that blocks sound speech and catches nothing
does not belong in the robot.  The objects a reply names that the evidence does not hold are noted in the turn's trace
instead (:func:`unmeasured_objects`), for review.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Set

from cognitus_spatial.vocabulary import vocabulary

from .brain import singular

# words the object vocabulary holds that speech uses for places, parts, directions, people and units, not as objects
EXEMPT = frozenset("""thing things room rooms place way bit top side front back stop hand hands light wall walls
floor ceiling left right middle corner area spot part piece kind lot head face eye eyes person people someone
anyone everyone time moment home house space edge surface ground object objects item items stuff camera view
world line end start step turn while look hello hey kogi cognitus robot me one two three four five six seven
eight nine ten dozen half pair couple meter meters metre metres""".split())
DETERMINERS = frozenset("""a an the my your his her its our their this that these those some any no another other
each every one two three four five six seven eight nine ten several many few both""".split())
DISTANCE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:m|metres?|meters?)\b", re.I)
CENTIMETRES = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:cm|centimetres?|centimeters?)\b", re.I)
WORD_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
                "ten": 10, "half a": 0.5}
WORD_DISTANCE = re.compile(r"\b(" + "|".join(WORD_NUMBERS) + r")\s+(?:metres?|meters?)\b", re.I)


def distances_in(text: str) -> List[float]:
    """The distances ``text`` states, in metres."""
    out = [float(m) for m in DISTANCE.findall(text)]
    out += [float(m) / 100.0 for m in CENTIMETRES.findall(text)]
    out += [float(WORD_NUMBERS[m.lower()]) for m in WORD_DISTANCE.findall(text)]
    return out


def unsupported(reply: str, evidence: Iterable[str], said: str = "") -> List[str]:
    """The distances ``reply`` states that no measurement in the evidence (context, tool results) rounds to; empty
    when there is none.  A distance the person ``said`` is no measurement: the reply may repeat it only next to a
    measured one ("not 3 metres: about 1.4"), never alone ("Is the cup 3 metres away?" "Yes, about 3 metres")."""
    measured = distances_in("\n".join(evidence))
    stated = distances_in(reply)
    if any(any(_rounds_to(d, m) for m in measured) for d in stated):
        measured += distances_in(said)
    return [f"states {d:g} m, which was not measured" for d in stated
            if not any(_rounds_to(d, m) for m in measured)]


def _rounds_to(said: float, measured: float) -> bool:
    """Whether ``said`` is ``measured`` as a person would round it: to a tenth, to a half, or to whole metres."""
    if abs(said - measured) <= max(0.05, 0.1 * measured):
        return True
    if said == int(said) and abs(said - measured) < 0.5:
        return True
    return abs(said * 2 - round(measured * 2)) < 1e-9


def objects_in(text: str, strict: bool = True) -> Set[str]:
    """The objects ``text`` names, as the vocabulary holds them, in the singular, longer names first ("trash can").
    ``strict``: only words inside a noun phrase (after a determiner or a number, at most two words before them,
    within one clause: "a giraffe", "the big lamp", "two chairs"); otherwise every word the vocabulary holds."""
    tokens = re.findall(r"[a-z]+|[.,!?;:]", text.lower())
    v, found, used = vocabulary(), set(), set()
    for n in (3, 2, 1):
        for i in range(len(tokens) - n + 1):
            gram_tokens = tokens[i:i + n]
            if any(k in used for k in range(i, i + n)) or not all(t.isalpha() for t in gram_tokens):
                continue
            gram = " ".join(gram_tokens)
            if gram in EXEMPT or (strict and not _in_noun_phrase(tokens, i)):
                continue
            form = singular(gram)
            if form not in EXEMPT and v.knows(form):
                found.add(form)
                used.update(range(i, i + n))
    return found


def _in_noun_phrase(tokens: List[str], i: int) -> bool:
    """Whether a determiner or a number comes at most three words before ``tokens[i]``, in the same clause."""
    for back in range(1, 4):
        if i - back < 0 or not tokens[i - back].isalpha():
            return False
        if tokens[i - back] in DETERMINERS:
            return True
    return False


def unmeasured_objects(reply: str, evidence: Iterable[str]) -> List[str]:
    """For the trace, not to block: the objects ``reply`` names that share no name, word or kind with anything in the
    evidence."""
    evidence_text = "\n".join(evidence)
    known = objects_in(evidence_text, strict=False)
    words = set(re.findall(r"[a-z]+", evidence_text.lower()))
    v = vocabulary()
    return [name for name in sorted(objects_in(reply))
            if name not in known and not any(w in words or singular(w) in known for w in name.split())
            and not v.match(name, sorted(known))]
