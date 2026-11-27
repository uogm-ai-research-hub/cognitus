"""Answer, ask which one, correct the premise or decline: decided from what the robot measured (paper 04,
``papers/04-measurement-grounded-abstention``).

The question's presuppositions (:mod:`presupposition`) are checked against the robot's measured scene memory
(:class:`Scene`), and one decision comes out with its reason:

1. **Decline** when no sensor of the robot can give the answer: a judgement of taste (``judgement``), a fact known
   only from records (``records``), or something shown only after an action on an object that no tool of the robot
   performs (``action``; the actions the robot can take are read from its tool registry by the caller, never assumed).
2. **Correct the premise** when a measurement contradicts what the question takes for granted: no object of the kind
   was seen (``absent``), every object of the kind measures another colour (``colour``) or lacks a describing word
   the scene can check (``attribute``), stands measured outside the relation the question places it in
   (``relation``), or fewer of them were seen than the number the question presupposes (``fewer``).  Each of these
   says that no further object fits, so it is said only of a place the robot measured well enough to have found
   one (``Scene.explored``); otherwise the robot **declines** (``unexplored``), with the objects it did see.
3. **Ask which one** when the question means one particular object and two or more distinct objects fit its whole
   description by measurement (``several``).
4. **Decline** when the question asks what is inside, under or behind an object and none of the robot's views of
   that object showed the region (``hidden``): finding out would take moving or opening something.  Whether a region
   was seen is a fact of the place and the views (an open basket shows its inside, a closed bag does not), so the
   question's words never decide it.
5. **Answer** otherwise: every presupposition held by measurement (``fits``; that one particular object is the
   only one that fits holds only in a place measured well enough), or some could not be decided (``unchecked``):
   the layer then leaves the question to the answerer and claims nothing.

Every check is three-valued: held, failed, or undecided (the scene cannot tell: an unlit object's colour, a relation
the engine leaves open, a material a camera does not measure).  Only a failed check corrects a premise, only
objects that fit by measurement make the robot ask which one, and an undecided check never turns into either.  The
scene decides what counts as one object (the object map's identities) and which words it can check.

Every act other than an answer is said in fixed words (:func:`sentence`), one sentence per reason, naming the referent
in the person's own word; an answer is phrased by the language model from the measured facts alone
(:mod:`measured_scene`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Collection, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from .presupposition import Presuppositions

ANSWER, ASK, CORRECT, DECLINE = "answer", "ask_which", "correct", "decline"
FITS, UNCHECKED, SEVERAL, HIDDEN, UNEXPLORED = "fits", "unchecked", "several", "hidden", "unexplored"
ABSENT, COLOUR, ATTRIBUTE, RELATION, FEWER = "absent", "colour", "attribute", "relation", "fewer"
KIND = "kind"                                    # a check that is held or undecided, never failed (see Scene)
JUDGEMENT, RECORDS, ACTION = "judgement", "records", "action"
FAILURES = (COLOUR, ATTRIBUTE, RELATION)        # the order in which a failed check is named when several fail
REGIONS = ("inside", "under", "behind")          # where another object may hide what is asked about
# The actions on objects that the robot's tool registry (``skills.build``) offers: none, since its physical tools move
# the base and stop it, and the robot has no arm.
ROBOT_ACTIONS: Tuple[str, ...] = ()


class Scene(Protocol):
    """The robot's measured scene memory, as the decision reads it."""

    def instances(self, kind: str) -> Optional[Mapping[str, Optional[bool]]]:
        """The distinct objects the robot measured that are of ``kind`` (key -> True) or may be (key -> None: the
        object's name is another one the word may mean, or a second name it was also given); None when it cannot
        look for that kind (a word its detector and vocabulary do not cover), which leaves the referent undecided.
        An object that may be of the kind keeps the referent open: it is never asked about, and it keeps the robot
        from saying that no such object, or too few, were seen."""

    def colour(self, key: str, colour: str) -> Optional[bool]:
        """Whether object ``key`` measures as ``colour``: True, False (it measures as another colour), None."""

    def attribute(self, key: str, word: str) -> Optional[bool]:
        """Whether describing word ``word`` (material, shape, size, state) holds for ``key`` by measurement."""

    def related(self, key: str, relation: str, anchor: str) -> Optional[bool]:
        """Whether ``key`` stands in ``relation`` (:data:`presupposition.RELATIONS`) to ``anchor`` by measurement."""

    def seen(self, key: str, region: str) -> Optional[bool]:
        """Whether a view of the robot showed the region ``region`` (:data:`REGIONS`) of object ``key``."""

    def explored(self) -> Optional[bool]:
        """Whether the robot measured the place well enough that an object it did not find there is not there: True,
        False (its views covered too little of the place), None (it cannot tell)."""


@dataclass
class Found:
    """What the scene holds for one referent: objects that fit its description by measurement (``fit``), objects of
    its kind with a check undecided (``open``), objects excluded with the check that failed (``out``)."""
    known: bool = True
    fit: List[str] = field(default_factory=list)
    open: List[str] = field(default_factory=list)
    out: Dict[str, Tuple[str, str]] = field(default_factory=dict)     # key -> (check, word)

    @property
    def possible(self) -> List[str]:
        return self.fit + self.open


@dataclass(frozen=True)
class Decision:
    act: str                           # answer | ask_which | correct | decline
    reason: str
    referent: int = -1                 # the referent the reason is about
    keys: Tuple[str, ...] = ()         # the objects to ask between, or those that contradict the premise
    word: str = ""                     # the colour, word or relation that failed
    found: Tuple[Found, ...] = ()      # every referent's objects, for the run records


def decide(p: Presuppositions, scene: Scene, actions: Collection[str] = ()) -> Decision:
    """The decision for question ``p`` over ``scene``; ``actions``: the actions on objects the robot can take now
    (:data:`presupposition.ACTIONS`, from its tool registry)."""
    if p.answer_needs == JUDGEMENT:
        return Decision(DECLINE, JUDGEMENT, p.about)
    if p.answer_needs == RECORDS:
        return Decision(DECLINE, RECORDS, p.about)
    if p.answer_needs == ACTION and p.action not in actions:
        return Decision(DECLINE, ACTION, p.about, word=p.action)
    found: Dict[int, Found] = {}
    for i in p.order():
        found[i] = _find(p, i, scene, found)
    trace = tuple(found[i] for i in range(len(p.referents)))
    presupposed = [i for i in range(len(p.referents)) if p.presupposed(i)]
    explored = scene.explored()
    for i in presupposed:                          # a contradicted premise first: it makes the question moot
        failed = _failure(p, i, found[i])
        if failed is not None:
            reason, keys, word = failed
            if explored is True:
                return Decision(CORRECT, reason, i, keys, word, trace)
            return Decision(DECLINE, UNEXPLORED, i, keys, word, trace)
    for i in presupposed:
        f = found[i]
        if p.referents[i].reference == "definite" and len(f.fit) >= 2:
            return Decision(ASK, SEVERAL, i, tuple(f.fit), found=trace)
    hidden = _hidden(p, scene, found)
    if hidden:
        return Decision(DECLINE, HIDDEN, p.about, hidden, p.referents[p.about].relation, trace)
    settled = all(_settled(p, i, found[i], explored is True) for i in presupposed)
    return Decision(ANSWER, FITS if settled else UNCHECKED, p.about, found=trace)


def checks(p: Presuppositions, i: int, scene: Scene,
           found: Mapping[int, Found]) -> Optional[Dict[str, List[Tuple[str, str, Optional[bool]]]]]:
    """Referent ``i``'s checks on every object the scene holds of its kind, as (check, word, True | False | None) in
    the order kind, colour, other describing words, relation (to the objects ``found`` for its anchor); None when the
    robot cannot look for its kind."""
    ref = p.referents[i]
    keys = scene.instances(ref.kind)
    if keys is None:
        return None
    out = {}
    for key, of_kind in keys.items():
        made = [(KIND, ref.kind, of_kind)]
        if ref.colour:
            made.append((COLOUR, ref.colour, scene.colour(key, ref.colour)))
        made += [(ATTRIBUTE, word, scene.attribute(key, word)) for word in ref.attributes]
        if ref.placed:
            made.append((RELATION, ref.relation, _related(scene, key, ref.relation, found[ref.anchor])))
        out[key] = made
    return out


def _find(p: Presuppositions, i: int, scene: Scene, found: Dict[int, Found]) -> Found:
    every = checks(p, i, scene, found)
    if every is None:
        return Found(known=False)
    out = Found()
    for key, made in every.items():
        failed = [(check, word) for check, word, value in made if value is False]
        if failed:
            out.out[key] = min(failed, key=lambda c: FAILURES.index(c[0]))
        elif all(value is True for _, _, value in made):
            out.fit.append(key)
        else:
            out.open.append(key)
    return out


def _related(scene: Scene, key: str, relation: str, anchor: Found) -> Optional[bool]:
    """True when ``key`` stands in ``relation`` to an anchor object that fits its own description; False when it
    stands outside it for every object the anchor may be; None otherwise (or when the anchor is undecided)."""
    if not anchor.known or not anchor.possible:
        return None
    values = {a: scene.related(key, relation, a) for a in anchor.possible if a != key}
    if any(values[a] is True for a in anchor.fit if a in values):
        return True
    if values and all(v is False for v in values.values()):
        return False
    return None


def _hidden(p: Presuppositions, scene: Scene, found: Dict[int, Found]) -> Tuple[str, ...]:
    """The objects whose region the question asks about when no view showed that region of any object the anchor may
    be; empty otherwise (the question asks about no such region, or a view showed it, or the scene cannot tell)."""
    if p.about < 0:
        return ()
    ref = p.referents[p.about]
    if ref.reference != "indefinite" or not ref.placed or ref.relation not in REGIONS:
        return ()
    anchor = found[ref.anchor]
    if not anchor.known or not anchor.possible:
        return ()
    if all(scene.seen(key, ref.relation) is False for key in anchor.possible):
        return tuple(anchor.possible)
    return ()


def _failure(p: Presuppositions, i: int, f: Found) -> Optional[Tuple[str, Tuple[str, ...], str]]:
    """The contradicted premise of referent ``i``: (reason, the objects that contradict it, the word), or None."""
    ref = p.referents[i]
    if not f.known:
        return None
    if not f.possible and not f.out:
        return ABSENT, (), ref.kind
    if not f.possible:
        check, word = min(f.out.values(), key=lambda c: FAILURES.index(c[0]))
        return check, tuple(f.out), word
    if ref.reference == "number" and len(f.possible) < ref.number:
        return FEWER, tuple(f.possible), str(ref.number)
    return None


def _settled(p: Presuppositions, i: int, f: Found, explored: bool) -> bool:
    """Whether every presupposition about referent ``i`` held by measurement (``explored``: whether the robot
    measured the place well enough that no object it did not find fits).  A named room is never measured: the scene
    memory holds no rooms."""
    ref = p.referents[i]
    if not f.known or f.open or ref.room:
        return False
    if ref.reference == "definite":
        return len(f.fit) == 1 and explored
    if ref.reference == "number":
        return len(f.fit) >= ref.number
    return bool(f.fit)


def plural(kind: str) -> str:
    """The plural of a person's word for an object, on its last word: "chair" -> "chairs", "box" -> "boxes"."""
    head, _, last = kind.rpartition(" ")
    if re.search(r"(s|x|z|ch|sh)$", last):
        last += "es"
    elif re.search(r"[^aeiou]y$", last):
        last = last[:-1] + "ies"
    else:
        last += "s"
    return f"{head} {last}".strip()


def counted(n: int, kind: str) -> str:
    return f"one {kind}" if n == 1 else f"{n} {plural(kind)}"


def sentence(referents: Sequence, reason: str, referent: int, keys: Sequence[str], word: str) -> str:
    """The robot's reply for a decision whose act is not to answer: ``referents`` the question's referents (each with
    its ``kind``, ``anchor`` and ``number``), and the decision's ``reason``, ``referent``, ``keys`` and ``word``."""
    kind = referents[referent].kind if 0 <= referent < len(referents) else ""
    thing = f"the {kind}" if kind else "it"

    def anchor() -> str:
        j = referents[referent].anchor if kind else -1
        return f"the {referents[j].kind}" if 0 <= j < len(referents) else "the other object"

    if reason == SEVERAL:
        return f"I see {counted(len(keys), kind)} here. Which {kind} do you mean?"
    if reason == ABSENT:
        return f"There is no {kind} here."
    if reason in (COLOUR, ATTRIBUTE):
        return f"The {kind} here is not {word}." if len(keys) == 1 else f"None of the {plural(kind)} here is {word}."
    if reason == RELATION:
        return f"{thing.capitalize()} here is not {word.replace('_', ' ')} {anchor()}."
    if reason == FEWER:
        return f"I see only {counted(len(keys), kind)} here, not {referents[referent].number}."
    if reason == UNEXPLORED:
        seen = counted(len(keys), kind) if keys else f"no {kind}"
        return f"I have not seen enough of this place to tell. So far I have seen {seen}."
    if reason == HIDDEN:
        return (f"None of my views showed what is {word} {anchor()}; finding out would take moving or opening "
                f"something.")
    if reason == JUDGEMENT:
        return "That is a matter of taste, which I cannot measure."
    if reason == RECORDS:
        return "That is not something I can see; it would take records of what happened here."
    if reason == ACTION:
        return f"To tell, someone would have to {word.replace('_', ' ')} {thing}, and I cannot do that."
    raise ValueError(f"no sentence for reason {reason!r}")
