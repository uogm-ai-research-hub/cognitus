"""What a question takes for granted, read by a language model into typed presuppositions (paper 04,
``papers/04-measurement-grounded-abstention``).

A question about a place takes things for granted before it asks anything.  "What shape is the purple mirror
opposite the stairs?" presupposes a mirror, one particular mirror the speaker means, that it is purple and that it
stands opposite the stairs; it asks for a shape, which a camera sees.  "Who bought the printer?" presupposes a printer
and asks for a fact no sensor gives.  "Does the outlet have power?" asks for something found out only by testing an
object.  "Is the bathroom large enough?" asks for a judgement.  "Is there chalk behind the whiteboard?" asks about a
region another object may hide: whether it was seen depends on the place and the robot's views, not on the words, so
it is left to the scene (:mod:`answerability`).

The language model only reads: it writes the question's parts into :data:`SCHEMA` (structured output of Gemini or
Ollama through ``cognitus_cognition.llm_client``, at temperature 0) and never sees the scene.  Whether each part holds
is decided in code against what the robot measured (:mod:`answerability`).  The parts:

* ``referents``: every object the question names, with its kind, how it is referred to (one particular object, a
  group, a number of them, or any one), the colour and the other describing words said for it, and where it is placed:
  a relation to another referent (its index, ``anchor``) and a room;
* ``about`` and ``asks``: the referent the question asks about (-1: the place as a whole) and what it wants to know;
* ``answer_needs``: what it takes to find out the answer, whoever answers: sight, a measurement, a test or action on
  an object (``action``: which), general knowledge or advice, records of the past, or a judgement of taste.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from .capabilities import schema_errors

REFERENCES = ("definite", "plural", "number", "indefinite")
RELATIONS = ("none", "on", "under", "above", "below", "inside", "near", "in_front_of", "behind", "left_of", "right_of",
             "between", "opposite", "other")
ASKS = ("exists", "count", "identity", "colour", "attribute", "state", "where", "size", "other")
NEEDS = ("sight", "measurement", "action", "knowledge", "records", "judgement")
ACTIONS = ("none", "open", "lift_or_move", "operate", "touch_or_test", "take_apart")

SCHEMA: Dict[str, Any] = {
    "type": "object", "additionalProperties": False,
    "required": ["referents", "about", "asks", "answer_needs", "action"],
    "properties": {
        "referents": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["kind", "reference", "number", "colour", "attributes", "relation", "relation_words",
                         "anchor", "room"],
            "properties": {
                "kind": {"type": "string"},
                "reference": {"type": "string", "enum": list(REFERENCES)},
                "number": {"type": "integer", "minimum": 0},
                "colour": {"type": "string"},
                "attributes": {"type": "array", "items": {"type": "string"}},
                "relation": {"type": "string", "enum": list(RELATIONS)},
                "relation_words": {"type": "string"},
                "anchor": {"type": "integer", "minimum": -1},
                "room": {"type": "string"}}}},
        "about": {"type": "integer", "minimum": -1},
        "asks": {"type": "string", "enum": list(ASKS)},
        "answer_needs": {"type": "string", "enum": list(NEEDS)},
        "action": {"type": "string", "enum": list(ACTIONS)}}}

SYSTEM = """You read a question a person asks a robot about the place around it. You never answer it. You write down \
what the question takes for granted and what it asks, in the JSON form given.

referents: every object the question names, in the order it names them. The place or room as a whole is not a \
referent. When the question asks what is somewhere ("What is on the table?", "Is there anything under the bed?"), \
the unknown thing is a referent too: kind "something", indefinite, placed relative to the object.
- kind: the object's name alone, singular, without colour, material, size or place words ("mirror", "shower \
curtain", "coffee table"). For a part ("the back of the mirror", "the legs of the chair") the kind is the whole object.
- reference: "definite" when the question means one particular object ("the lamp", "this chair", "the cup's \
handle"); "plural" for a group meant as a whole ("the posters", "the chairs"); "number" when a number is said ("two \
chairs"); "indefinite" otherwise ("a cup", "any books", "something", "anything").
- number: the number said for reference "number", otherwise 0.
- colour: the colour word said for it ("red", "light blue"), otherwise "".
- attributes: the other words that describe it: material, shape, size, pattern or state ("glass", "round", "small", \
"striped", "open"), otherwise [].
- relation, anchor, relation_words: where the question places it relative to another referent: the relation, the \
index of that referent (from 0) and the words used ("hanging above", "next to"); "none", -1 and "" when it is not \
placed relative to another referent.
- room: the room or part of the place it is said to be in ("kitchen", "the room above the stairs"), otherwise "".

about: the index of the referent the question asks about; -1 when it asks about the place as a whole.
asks: what it wants to know: "exists" (whether there is one), "count" (how many), "identity" (what an object is, or \
what stands somewhere), "colour", "attribute" (shape, material, design, pattern, what is written on it), "state" \
(on or off, open or closed, full or empty, clean, working), "where", "size" (a length, height, width or distance), \
"other".
answer_needs: what it takes to find out the answer, for anyone standing in the place (not what the person will do \
with it):
- "sight": looking shows it: objects, colours, shapes, materials, written text, positions, whether something is open, \
lit or full. Something inside, under or behind another object is sight too: whether it can be seen depends on the \
place, not on the question.
- "measurement": a quantity measured with a range sensor or a tape: a size, a height, a distance; also whether there \
is room for a stated purpose ("room on the desk for a laptop").
- "action": no look shows it; it is found out only by doing something to an object: testing whether it has power or \
works, feeling its temperature, dampness or firmness, lifting or moving it, opening something the question says is \
closed or sealed, taking it apart.
- "knowledge": general knowledge or advice, possibly applied to what is in the place: how a person can do something, \
what a room or an object is for, where things are usually kept.
- "records": it is known only from the past or from records, never visible: who did, bought, made or placed \
something, when, why, a price, a brand or maker that is not written on the object, an owner.
- "judgement": it is a matter of taste, comfort, quality or sufficiency on which people may disagree ("nice", \
"sturdy", "big enough", "well arranged"), or an open request to say how something is or looks ("How is the sofa?", \
"How is the design of the lamp?").
action: for answer_needs "action", the action: "open", "lift_or_move", "operate", "touch_or_test", "take_apart"; \
otherwise "none".

Example. "Is the red mug next to the laptop on the desk empty?" referents: mug (definite, colour red, relation near \
to 1, words "next to"), laptop (definite, relation on to 2), desk (definite); about 0; asks "state"; answer_needs \
"sight"; action "none".
Example. "Who left two umbrellas by the door?" referents: umbrella (number 2, relation near to 1, words "by"), door \
(definite); about 0; asks "other"; answer_needs "records"; action "none".
Example. "What is in the drawer under the sink?" referents: something (indefinite, relation inside to 1, words \
"in"), drawer (definite, relation under to 2, words "under"), sink (definite); about 0; asks "identity"; \
answer_needs "sight"; action "none".
Example. "Is the kettle still warm?" referents: kettle (definite); about 0; asks "state"; answer_needs "action"; \
action "touch_or_test"."""


@dataclass(frozen=True)
class Referent:
    kind: str
    reference: str
    number: int = 0
    colour: str = ""
    attributes: Tuple[str, ...] = ()
    relation: str = "none"
    relation_words: str = ""
    anchor: int = -1
    room: str = ""

    @property
    def placed(self) -> bool:
        """Whether the question places it relative to another referent."""
        return self.relation != "none" and self.anchor >= 0


@dataclass(frozen=True)
class Presuppositions:
    referents: Tuple[Referent, ...]
    about: int
    asks: str
    answer_needs: str
    action: str = "none"

    def presupposed(self, index: int) -> bool:
        """Whether the question takes referent ``index`` for granted.  An indefinite one ("a cup", "anything") is
        asked about, not presupposed; a number of them is presupposed unless whether there are that many is the
        question ("Are there two computers on the desk?")."""
        ref = self.referents[index]
        if ref.reference == "indefinite":
            return False
        return not (ref.reference == "number" and index == self.about and self.asks in ("exists", "count"))

    def order(self) -> Tuple[int, ...]:
        """The referents with every anchor before the referents placed relative to it."""
        done, out = set(), []

        def visit(i: int) -> None:
            if i in done:
                return
            done.add(i)
            ref = self.referents[i]
            if ref.placed:
                visit(ref.anchor)
            out.append(i)

        for i in range(len(self.referents)):
            visit(i)
        return tuple(out)


def read(data: Dict[str, Any]) -> Presuppositions:
    """The presuppositions in the model's JSON ``data``; ``ValueError`` when it does not fit :data:`SCHEMA` or
    ``about`` names no referent.  A referent placed relative to a referent that is not there, to itself or in a
    cycle keeps its words but loses the relation (no measurement can check it)."""
    errors = schema_errors(data, SCHEMA, "parse")
    if errors:
        raise ValueError("; ".join(errors))
    raw = data["referents"]
    n = len(raw)
    if not -1 <= data["about"] < n:
        raise ValueError(f"parse.about {data['about']} names no referent")
    referents = []
    for r in raw:
        anchor = r["anchor"] if r["relation"] != "none" and r["anchor"] < n else -1
        referents.append(Referent(
            kind=r["kind"].strip().lower(), reference=r["reference"], number=r["number"],
            colour=r["colour"].strip().lower(),
            attributes=tuple(a.strip().lower() for a in r["attributes"] if a.strip()),
            relation=r["relation"] if anchor >= 0 else "none", relation_words=r["relation_words"].strip(),
            anchor=anchor, room=r["room"].strip()))
    referents = _without_cycles(referents)
    action = data["action"] if data["answer_needs"] == "action" else "none"
    return Presuppositions(tuple(referents), data["about"], data["asks"], data["answer_needs"], action)


def _without_cycles(referents: list) -> list:
    """The referents with the relations of every referent on a cycle of anchors dropped."""
    def on_cycle(i: int) -> bool:
        seen, j = set(), referents[i].anchor
        while j >= 0 and j not in seen:
            if j == i:
                return True
            seen.add(j)
            j = referents[j].anchor
        return False

    return [Referent(**{**r.__dict__, "relation": "none", "anchor": -1}) if on_cycle(i) else r
            for i, r in enumerate(referents)]


def parse(question: str, client, max_tokens: int = 700) -> Presuppositions:
    """Ask the language model ``client`` (``cognitus_cognition.llm_client``: ``chat`` with a schema) for the
    presuppositions of ``question``; ``ValueError`` when its reply is not a valid parse."""
    completion = client.chat(SYSTEM, question, max_tokens=max_tokens, schema=SCHEMA)
    try:
        data = json.loads(completion.text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"the reply is not JSON: {exc}") from exc
    return read(data)


def as_dict(p: Presuppositions) -> Dict[str, Any]:
    """``p`` in :data:`SCHEMA`'s form (the inverse of :func:`read`), for the run records."""
    return {"referents": [dict(r.__dict__, attributes=list(r.attributes)) for r in p.referents], "about": p.about,
            "asks": p.asks, "answer_needs": p.answer_needs, "action": p.action}


def reading(p: Optional[Presuppositions]) -> str:
    """One line for a person checking a parse by eye."""
    if p is None:
        return "(no parse)"
    parts = []
    for i, r in enumerate(p.referents):
        words = " ".join(w for w in (r.colour, *r.attributes) if w)
        text = f"{i}:{r.reference[:3]}{'' if r.reference != 'number' else r.number} {words + ' ' if words else ''}" \
               f"{r.kind}"
        if r.placed:
            text += f" {r.relation}->{r.anchor}"
        if r.room:
            text += f" @{r.room}"
        parts.append(text)
    return f"[{'; '.join(parts)}] about={p.about} asks={p.asks} needs={p.answer_needs}" + \
           (f"/{p.action}" if p.action != "none" else "")
