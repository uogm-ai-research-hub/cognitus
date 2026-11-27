"""Answering engine ``answer-v1``: look up and answer from the measured scene (the answering of COGNITUS before
``answer-v2``; kept as the selectable baseline).

A question is a three-step exchange.  The objects it is about are found first: by their names when it names only
objects the robot knows, else by the language model (:data:`PARSE_PROMPT`, JSON).  Objects that are neither in view
nor in recent memory are then *searched for* by the perception side (:meth:`Brain.pending_search` /
:meth:`Brain.search_done`), which matches each name to the detector's labels by meaning ("sofa" is the detector's
"couch").  The answer request finally carries everything measured about those objects, found or not (:meth:`_focus`,
:meth:`_search_lines`, :meth:`_map_lines`), so the model only has to phrase it; what stands in a relation to an
object, which of two is closer, and whether there is one and how many are decided in code (:meth:`_verdict`), and an
object not found is said in fixed words, never as "there is none".

The look-up tool of the language-model brain (``skills.look_up_objects`` with this engine) fills :class:`Asked` from
its arguments and gets the same facts as a :class:`Lookup` (:meth:`prepare_lookup`, :meth:`lookup`).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import List, Mapping, Optional, Sequence, Tuple

import numpy as np

from cognitus_spatial import Found, QualityFlag
from cognitus_spatial.language import (NEAR_LABELS, RELATION_PHRASES, STALE_S, bearing_phrase, floor_height_phrase,
                                       measured_neighbours, relation_from, scene_facts, spoken_relations, voiced)
from cognitus_spatial.memory import ObjectRecord, seen_together
from cognitus_spatial.vocabulary import BROADER, KIND, NARROWER, SAME, vocabulary

from . import object_facts
from .brain import (ANSWER_INSTRUCTION, ANSWER_TOKENS, CAMERA_SILENT, PERSONA, QUESTION_WORDS, AnswerEngine, Request,
                    _gap, labels_in, named, singular)
from .clock import ago, when
from .onboarding import article

PARSE_PROMPT = PERSONA + (
    "Right now your only job is to extract the physical objects a question is about. Reply only with JSON of the form "
    "{\"objects\": [\"...\"]}, using short, lowercase, singular noun phrases such as \"sandwich maker\" or "
    "\"chair\". Leave the list empty if the question names no object."
)
# The parse reply's form, enforced by the language model server while it generates.
PARSE_SCHEMA = {"type": "object", "properties": {"objects": {"type": "array", "items": {"type": "string"}}},
                "required": ["objects"]}

# Relation a "what is <phrase> the X?" question asks for, keyed by its predicate.
RELATION_QUERY = (("in front of", "in_front_of"), ("behind", "behind"), ("on top of", "on"),
                  ("next to", "near"), ("near", "near"), ("beside", "near"), ("around", "near"),
                  ("left of", "left_of"), ("right of", "right_of"), ("on", "on"))
RELATION_QUERY_PHRASE = {"in_front_of": "in front of", "behind": "behind", "on": "on",
                         "near": "next to", "left_of": "to the left of", "right_of": "to the right of"}

# A question about where something is: a measured floor contact is part of its answer.
WHERE = re.compile(r"\bwhere\b")

# A question about others of a kind, or about more than the view: an earlier sighting is part of its answer.
OTHERS = re.compile(r"\b(another|other|others|else|more)\b")
BEYOND_VIEW = re.compile(r"\b(room|house|flat|apartment|place|altogether|total)\b")


@dataclass(frozen=True)
class Asked:
    """What a question asks about the objects it names, which decides the facts its answer gets: whether it counts
    them, asks whether there is one, where one is, what stands in a relation to one (``relation``), which of two is
    closer or farther (``compare``), and whether it asks beyond the view (other ones, the whole room).  Brain v2's
    model fills it as tool arguments; :meth:`of` reads it from the question's words (the rule-based path)."""
    counting: bool = False
    existence: bool = False
    where: bool = False
    about_others: bool = False           # it asks for the objects around one ("what is under the table?")
    relation: Optional[str] = None       # in_front_of | behind | on | near | left_of | right_of
    compare: Optional[str] = None        # closer | farther
    others: bool = False
    beyond: bool = False

    @staticmethod
    def of(question: str) -> "Asked":
        lowered = question.lower()
        others = bool(OTHERS.search(lowered))
        match = re.search(r"\b(closer|nearer|closest|nearest|further|farther|furthest|farthest)\b", lowered)
        compare = None if match is None else (
            "farther" if match.group(1) in ("further", "farther", "furthest", "farthest") else "closer")
        return Asked(counting=is_count_question(question), existence=is_existence_question(question),
                     where=bool(WHERE.search(lowered)), about_others=is_relational_question(question),
                     relation=relation_asked(question), compare=compare,
                     others=others, beyond=others or bool(BEYOND_VIEW.search(lowered)))


@dataclass
class Lookup:
    """Everything measured and remembered about the objects of a question: ``lines`` for the model to phrase,
    ``refs`` the objects the answer is about, ``said`` an answer decided in code and said in fixed words."""
    lines: List[str]
    refs: List[str]
    said: str = ""


class LookupAnswers(AnswerEngine):
    name = "answer-v1"
    title = "Look up and answer from the measured scene"
    reference = "platform engineering (the answering of COGNITUS before answer-v2; baseline)"
    first_kind = "parse"

    def __init__(self, brain) -> None:
        super().__init__(brain)
        self._targets: Optional[List[str]] = []   # the objects the question is about (None: not known yet)
        self._fixed_answer = ""                   # an answer decided in code, said in fixed words

    # ------------------------------------------------------------------ the brain's turn
    def begin(self, question: str, now: float) -> Optional[Request]:
        """The objects a question names only things the robot knows: no parse call is needed, the answer follows
        (after a search, when one is needed); otherwise the model is asked what it is about."""
        b = self.brain
        self.reset()
        known = labels_in(question, b._known_labels() + list(b._vocabulary), b.names)
        if known and not self._names_unknown_object(question, known + self._names_for(known)):
            self._set_targets(known)
            return None if b._search else self.answer(now)
        self._targets = None
        return Request("parse", f"Question: {question}", [], max_tokens=40, question=question, system=PARSE_PROMPT,
                       schema=PARSE_SCHEMA)

    def waiting(self) -> bool:
        return self._targets is None or self.brain._search is not None

    def take(self, request: Request, text: str) -> Optional[str]:
        """The model's parse: the objects it names that the question mentions, beside those it names by name."""
        b = self.brain
        known = labels_in(request.question, b._known_labels() + list(b._vocabulary), b.names)
        said = known + self._names_for(known)
        named_ = [as_in_question(t, request.question) for t in parse_objects(text)]
        named_ = [t for t in named_ if mentioned(t, request.question)
                  and not any(t in k or k in t for k in said)]    # "pot" is the known "potted plant"
        self._set_targets(known + named_)
        return None

    def reset(self) -> None:
        self._targets, self._fixed_answer = [], ""

    # ------------------------------------------------------------------ the facts
    def _map_lines(self) -> List[str]:
        """What the object map knows of the objects a question names that are neither in view nor seen a moment
        ago: where each was and when (two at most per name, nearest or latest first)."""
        if self.brain.objects is None:
            return []
        lines = []
        records = self.brain.memory.visible() + self.brain._recently_seen()
        found = {f.query for f in self.brain._search_result.found} if self.brain._search_result else set()
        wall, ok = self.brain.episodic.store.wall(), self.brain.episodic.clock_ok()
        for target in self._targets:
            if named(records, self.brain._name_of(target)) or target in found:
                continue                                # measured now: the focus or search lines say it
            for obj in object_facts.choose(self.brain._mapped(target), self.brain.pose)[:2]:
                lines.append(object_facts.map_line(obj, self.brain.objects, wall, ok, self.brain.pose, called=target))
        return lines

    def _set_targets(self, targets: List[str]) -> None:
        """The objects the current question is about; those not seen recently are searched for."""
        self._targets = targets
        recent = self.brain.memory.visible() + self.brain.memory.recently_seen()
        missing = [t for t in targets if not of_kind(recent, self.brain._name_of(t), weak=False)]
        self.brain._search = missing or None

    @staticmethod
    def _names_unknown_object(question: str, known: Sequence[str]) -> bool:
        """Whether the question may name something beyond ``known`` ("the kettle next to the toaster oven")."""
        rest = question.lower()
        for label in sorted(known, key=len, reverse=True):
            rest = re.sub(rf"\b{re.escape(label)}(e?s)?\b", " ", rest)
        words = set(re.findall(r"[a-z]+", rest)) - QUESTION_WORDS
        return bool(words)

    def _names_for(self, labels: Sequence[str]) -> List[str]:
        """The names people used for ``labels`` (matched by meaning before)."""
        return [name for name, label in self.brain.names.items() if label in labels and name not in labels]

    def answer(self, now: float) -> Request:
        question = self.brain._question
        if self.brain._silent_since is not None:
            text = (f"No new view has reached me for {max(0.0, now - self.brain._silent_since):.0f} seconds, so I "
                    "can't tell what is around me right now.")
            return Request("answer", "", [], max_tokens=0, question=question, text=text)
        asked = Asked.of(question)
        focus_lines, refs, resolved = self._question_facts(question, asked)
        focus = ("\n\nOBJECTS THE QUESTION IS ABOUT:\n" + "\n".join(focus_lines)) if focus_lines else ""
        memory_lines = self.brain._memory_lines(question, self._targets)
        memory = ("\n\nFROM MY MEMORY OF THIS SESSION:\n" + "\n".join(memory_lines)) if memory_lines else ""
        # only the facts the question needs: an answer decided in code needs its objects, a question naming
        # objects a little of the view around them, a general one the whole view
        if resolved:
            facts = scene_facts(self.brain.memory, max_objects=0, max_recent=0, with_relations=False)
        elif focus_lines:
            facts = scene_facts(self.brain.memory, max_objects=3, max_recent=1, with_relations=False)
        else:
            facts = scene_facts(self.brain.memory, max_objects=5, max_recent=3)
        verdict = self._verdict(question, asked)
        if self._fixed_answer:                 # nothing found: said in fixed words, never "there is none"
            text, self._fixed_answer = self._fixed_answer, ""
            return Request("answer", "", [], max_tokens=0, question=question, text=text)
        user = (f"SCENE FACTS:\n{facts}{self.brain._told()}{focus}{memory}\n\nA person asks: \"{question}\"\n"
                f"{ANSWER_INSTRUCTION}{verdict}")
        return Request("answer", user, refs, max_tokens=ANSWER_TOKENS, question=question)

    def _question_facts(self, question: str, asked: Asked) -> Tuple[List[str], List[str], bool]:
        """The measured lines about the question's objects (in view, found by the search, in the place's map, and a
        relation or comparison decided in code), the objects they are about, and whether one was decided."""
        lines, refs = self._focus(question, asked)
        lines += self._search_lines()
        lines += self._map_lines()
        resolved = self._resolve_relation_query(asked) or self._resolve_comparison(asked)
        if resolved:
            lines.append(resolved[0])
            refs = resolved[1]
        return lines, refs, bool(resolved)

    def prepare_lookup(self, objects: Sequence[str]) -> Optional[List[str]]:
        """Brain v2: the objects a question names (as the person named them), held while it is answered; returns the
        names to search the recent views for first (not in view, not seen a moment ago), or None."""
        targets = [singular(o) for o in dict.fromkeys(o.strip().lower() for o in objects) if o]
        self._set_targets(targets)
        self.brain._search_result = None
        return self.brain._search

    def lookup(self, question: str, asked: Asked) -> Lookup:
        """Brain v2: everything measured and remembered about the objects of :meth:`prepare_lookup` (and the search
        that followed, :meth:`search_done`) for ``question`` asked as ``asked``; the answer to an existence or
        counting question decided here, as in :meth:`_answer_request`.  The objects are let go afterwards."""
        self._fixed_answer = ""
        if self.brain._silent_since is not None:      # no view: the memory's "in view" is the last frame's, not now
            self._targets, self.brain._search, self.brain._search_result = [], None, None
            return Lookup([CAMERA_SILENT], [], CAMERA_SILENT)
        lines, refs, _ = self._question_facts(question, asked)
        memory = self.brain._memory_lines(question, self._targets)
        if memory:
            lines += ["From my memory:"] + memory
        lines += [line.strip() for line in self.brain._told().split("\n") if line.strip()]
        verdict = self._verdict(question, asked).strip()
        said, self._fixed_answer = self._fixed_answer, ""
        if verdict:
            lines.append(verdict)
        self._targets, self.brain._search, self.brain._search_result = [], None, None
        return Lookup(lines, refs, said)

    def _verdict(self, question: str, asked: Asked) -> str:
        """For existence and counting questions the answer is decided here, not by the model.

        Only what is measured is counted: the objects of the asked kind in view now that were in view in the same
        frames (:func:`seen_together`; two records that never shared a frame may be one object whose track broke).
        By default the answer says only that ("I can see one chair right now").  An earlier sighting, out of view
        now, is added only when the question asks about the room or about others ("Is there another chair?"), as
        what it is: one seen a moment ago somewhere else.  Not seen this session, the place's object map answers:
        yes from the map, with when it was last seen, or that it was not there when the robot last looked.  An
        object for which the asked label is only an alternative makes the answer a hedged yes.
        """
        counting, others, beyond = asked.counting, asked.others, asked.beyond
        if not (counting or asked.existence) or not self._targets:
            return ""
        visible, earlier = self.brain.memory.visible(), self.brain._recently_seen()
        found = {f.query for f in (self.brain._search_result.found if self.brain._search_result else [])}
        for target in self._targets:
            kind = self.brain._name_of(target)
            now = seen_together(named(visible, kind))
            before = seen_together(named(earlier, kind))
            if now:
                return self._seen_now(target, now, before if beyond else [], counting, others)
            if before:
                n = "one" if len(before) == 1 else f"{len(before)} of them"
                seen = f"I cannot see one right now; I saw {n} {ago(self.brain.memory.stamp - before[0].last_seen)}."
                if counting or others:
                    return f" The answer: {seen} Say that, and where it was then, relative to me."
                return (f" The answer is yes, from earlier: {seen} Start with 'Yes,' say that, and where it was "
                        "then, relative to me.")
            if kind in found or target in found:
                return (f" The answer is yes: start with 'Yes,' and say where the {target} is, relative to me and "
                        "to the objects next to it.")
        for target in self._targets:
            maybe = of_kind(visible + earlier, self.brain._name_of(target))
            if maybe:
                return (f" The answer is probably yes: start with 'Yes, I think so,' say that the object "
                        f"{maybe[0].name} looks like a {target}, though it could also be a "
                        f"{vocabulary().spoken(maybe[0].label)}, "
                        "and where it is.")
        wall, now_ok = self.brain.episodic.store.wall(), self.brain.episodic.clock_ok()
        for target in self._targets:                 # not seen this session: what the place's map knows
            mapped = self.brain._mapped(target)
            present = [o for o in mapped if not o.gone]
            if present:
                latest = max(present, key=lambda o: o.last_seen)
                seen = when(latest.last_seen, latest.seen_clock_ok, wall, now_ok)
                saw = f"one {seen}" if len(present) == 1 else f"{len(present)} of them, the last one {seen}"
                if counting:
                    return (f" The answer: I can't see one right now; from my map of this place, I saw {saw}. Say "
                            "that, and where it was.")
                return (f" The answer is yes, from my map of this place: I saw {saw}. Start with 'Yes,' say that, "
                        "and where it was.")
            if mapped:
                self._fixed_answer = (f"I saw {article(target)} here before, but it wasn't there when I last "
                                      "looked.")
                return ""
        target = self._targets[0]
        if self.brain._search_result is not None and self.brain._search_result.frames_searched == 0:
            self._fixed_answer = (f"Hmm, I haven't spotted {article(target)} yet, and I can't look back through "
                                  "my recent views right now.")
            return ""
        self.brain._watch[self.brain._name_of(target)] = (self.brain.memory.stamp, question)
        self._fixed_answer = f"Hmm, I haven't spotted {article(target)} yet. I'll keep my eyes open for it."
        return ""

    def _seen_now(self, target: str, now: List[ObjectRecord], before: List[ObjectRecord], counting: bool,
                  others: bool) -> str:
        """The verdict when objects of the asked kind are in view: how many I can see, and (``before``) those seen
        a moment ago somewhere else."""
        n = len(now)
        if n == 1:
            seen = f"I can see {'only ' if others and not before else ''}one {target} right now."
            where = f"where the {target} is, relative to me and to the objects next to it"
        else:
            seen = f"I can see {n} of them right now."
            where = f"where each {target} is, relative to me"
        if before:
            m = "one" if len(before) == 1 else f"{len(before)} of them"
            seen += f" {ago(self.brain.memory.stamp - before[0].last_seen).capitalize()} I saw {m} somewhere else."
            where += ", then the earlier sighting"
        if counting or (others and n == 1):          # another one is not certain: the measurement is told as it is
            text = f" The answer: {seen} Say how many I can see and {where}."
        else:
            text = f" The answer is yes: {seen} Start with 'Yes,' say how many I can see and {where}."
        rec = now[0]
        other = other_kinds(rec)
        if n == 1 and other and rec.certainty < self.brain.certain_share:
            text += f" Add that it could also be a {other[0]}."
        return text

    def _resolve_relation_query(self, asked: Asked) -> Optional[Tuple[str, List[str]]]:
        """'What is <relation> the X?': pick the answer objects from measured relations, in code.

        Every object of the asked kind is tried (a kitchen can have two toasters).  When several of them
        stand in the relation to something, each is answered for, told apart by its direction from me.
        """
        relation = asked.relation
        if relation is None:
            return None
        records = self.brain.memory.visible() + self.brain.memory.recently_seen()
        anchors = best_per_label(records, [self.brain._name_of(t) for t in self._targets])
        if not anchors:
            return None
        first = anchors[0]
        kind = self._called(first)
        same = [r for r in of_kind(records, first.label) if r is not first]
        same.sort(key=lambda r: (not r.has_position, -r.sightings))
        answered = []
        for anchor in [first] + same:
            hits, items = self._relation_hits(anchor, relation)
            if items:
                answered.append((anchor, hits, items))
        phrase = RELATION_QUERY_PHRASE[relation]
        if not answered:
            return (f"ANSWER: I see nothing {phrase} the {kind} right now. Say exactly this, naturally.", [first.name])
        if len(answered) == 1:
            anchor, hits, items = answered[0]
            listing = ", ".join(dict.fromkeys(items))
            return (f"ANSWER: {phrase} the {self._called(anchor)}: {listing}. Say exactly these, naturally.",
                    [anchor.name] + [o.name for o, _ in hits])
        parts, refs = [], []
        for anchor, hits, items in answered[:3]:
            parts.append(f"the {kind} {direction_of(anchor)}: {', '.join(dict.fromkeys(items))}")
            refs += [anchor.name] + [o.name for o, _ in hits]
        return (f"ANSWER: there are {len(answered)} of them; {phrase} " + "; ".join(parts) +
                ". Say exactly these, naturally, telling them apart by where they are.", refs)

    def _relation_hits(self, anchor: ObjectRecord, asked: str) -> Tuple[List[Tuple[ObjectRecord, float]], List[str]]:
        """Objects in view that stand in relation ``asked`` to ``anchor``, nearest first, and how to name them."""
        spoken = vocabulary().spoken
        others = [r for r in self.brain.memory.visible() if r is not anchor and spoken(r.label) != spoken(anchor.label)]
        others = list({spoken(o.label): o for o in reversed(others)}.values())[::-1]   # one per kind, nearest first
        if asked == "near":
            # the engine's near edges and their measured gaps between surfaces, never a gap between centroids
            gaps = {o.name: (o, d) for o, d in measured_neighbours(anchor, self.brain.memory)}
            hits = sorted((gaps[o.name] for o in others if o.name in gaps), key=lambda p: p[1])[:3]
            items = [f"{spoken(o.label)} ({d:.1f} m from the {self._called(anchor)})" for o, d in hits]
            if not hits:                     # near edges without a measured gap (the srm-v1 image-plane rule)
                near = {(a.name, b.name) for a, label, b, _ in spoken_relations(self.brain.memory, visible_only=False)
                        if label in NEAR_LABELS}
                hits = [(o, 0.0) for o in others if (o.name, anchor.name) in near or (anchor.name, o.name) in near][:3]
                items = [spoken(o.label) for o, _ in hits]
        else:
            said = {a.name: voiced(self.brain.memory, a, label, b)
                    for a, label, b, _ in spoken_relations(self.brain.memory, visible_only=False)
                    if label == asked and b is anchor}
            hits = sorted(((o, 0.0) for o in others if said.get(o.name)), key=lambda p: _gap(p[0], anchor))[:3]
            items = [f"{spoken(o.label)} (it seems to be)" if said[o.name] == "seems_on" else spoken(o.label)
                     for o, _ in hits]
        return hits, items

    def _resolve_comparison(self, asked: Asked) -> Optional[Tuple[str, List[str]]]:
        """'Which is closer to you, the A or the B?': compare the measured distances in code."""
        if asked.compare is None or len(self._targets) < 2:
            return None
        records = self.brain.memory.visible() + self.brain.memory.recently_seen()
        found = best_per_label(records, [self.brain._name_of(t) for t in self._targets])
        refs = [r.name for r in found]
        measured = [r for r in found if r.has_position and r.distance_ok]
        now = self.brain.memory.stamp
        # an object the memory does not hold under the asked name may have been found by the search in the view
        # just taken: its measured distance counts like a remembered one
        if self.brain._search_result is not None:
            measured += [_hit_record(f) for f in self.brain._search_result.found if f.query in self._targets
                         and not of_kind(found, self.brain._name_of(f.query)) and _hit_measured(f, now)]
        if len(measured) < 2:
            missing = [t for t in self._targets if not of_kind(measured, self.brain._name_of(t))]
            return (f"ANSWER: I can only compare objects whose distance I measured; I have no distance for the "
                    f"{', '.join(missing)}. Say so.", refs)
        a, b = measured[:2]
        old = [r for r in (a, b) if not (r.visible and now - r.measured_at <= STALE_S)]
        if old or abs(a.measured_at - b.measured_at) > STALE_S:
            # positions measured at different times (and maybe from elsewhere): not compared
            seen = "; ".join(f"the {self._called(r)} {r.distance:.1f} m away, when I last saw it "
                             f"{now - r.last_seen:.0f} s ago" if r in old else
                             f"the {self._called(r)} {r.distance:.1f} m away now" for r in (a, b))
            return (f"ANSWER: I can only compare objects I can see at the same time: {seen}. Say that I cannot "
                    "compare them now, and what I measured.", refs)
        if abs(a.distance - b.distance) <= tie_band(a.distance, b.distance, self.brain.depth_noise or DEPTH_NOISE):
            return (f"ANSWER: the {self._called(a)} ({a.distance:.1f} m) and the {self._called(b)} "
                    f"({b.distance:.1f} m) are about the "
                    "same distance from me. Say exactly this, naturally.", refs)
        near_first = sorted((a, b), key=lambda r: r.distance)
        far = asked.compare == "farther"
        a, b = (near_first[1], near_first[0]) if far else near_first
        word = "further from" if far else "closer to"
        return (f"ANSWER: the {self._called(a)} ({a.distance:.1f} m) is {word} me than the {self._called(b)} "
                f"({b.distance:.1f} m). "
                "Say exactly this, naturally.", [r.name for r in (a, b) if r.track_id >= 0])

    def _search_lines(self) -> List[str]:
        result = self.brain._search_result
        if result is None:
            return []
        lines = []
        now = self.brain.memory.stamp
        names = {t: r.name for t, r in self.brain.memory.objects.items() if r.name}
        for f in result.found:
            lines.append(f"- {found_sentence(f, now, camera_height=self.brain.memory.camera_height, names=names)}")
        missing = [q for q in result.queries if q not in {f.query for f in result.found}]
        mapped = [q for q in missing if self.brain._mapped(q)]          # the place's map says where it was
        missing = [q for q in missing if q not in mapped]
        if mapped and result.frames_searched:
            lines.append(f"- Not in my recent views: {', '.join(mapped)}; my map of this place says where it was "
                         "(below).")
        if missing and result.frames_searched == 0:
            lines.append(f"- I could not search my recent views for: {', '.join(missing)} (search unavailable). "
                         "Say that you cannot tell right now.")
        elif missing:
            lines.append(f"- I searched my last {result.frames_searched} views for: {', '.join(missing)}. "
                         "Not found in them. Say you have not seen it so far; never say it is not there "
                         "(it may be out of view).")
            if result.similar:
                seen = ", ".join(found_sentence(f, now, short=True, camera_height=self.brain.memory.camera_height)
                                 for f in result.similar[:4])
                lines.append(f"  Things I did see there: {seen}")
        return lines

    def _focus(self, question: str, asked: Asked) -> Tuple[List[str], List[str]]:
        """Everything measured about the objects a question names, resolved before the model sees it.

        For each named object (in view first, then recently seen): its
        distance, direction and height, the objects the engine measured next
        to it with their gaps, and every stable relation it takes part in,
        directional ones included.
        """
        records = self.brain.memory.visible() + self.brain._recently_seen()
        names = [self.brain._name_of(t) for t in self._targets]
        labels = [n for n in names if of_kind(records, n)] or labels_in(question, sorted(self.brain._recent_labels()))
        if not labels:
            return [], []
        lines, refs = [], []
        stable = spoken_relations(self.brain.memory, visible_only=False)
        # "what is in front of the X?" asks for the *other* objects; phrase relations with them as subject
        about_others = asked.about_others
        for rec in best_per_label(records, labels):
            lines.append(f"- {self.brain._describe(rec, self.brain.memory.stamp)}")
            refs.append(rec.name)
            near = measured_neighbours(rec, self.brain.memory)[:3]
            if near:
                lines.append("  next to: " + ", ".join(f"{o.name} ({d:.1f} m between them)" for o, d in near))
            if asked.where and on_the_floor(rec):
                lines.append("  it stands on the floor (contact measured)")
            pairs = [(a, spoken, b, attrs) for a, label, b, attrs in stable
                     if (a is rec or b is rec) and label in RELATION_PHRASES and not same_kind(a.label, b.label)
                     for spoken in [voiced(self.brain.memory, a, label, b)] if spoken]
            # depth relations first, then directions, closest neighbours first, one relation per neighbour
            pairs.sort(key=lambda p: (p[1] in ("left_of", "right_of", "above", "below"),
                                      _gap(p[0] if p[2] is rec else p[2], rec)))
            rels, used = [], set()
            for a, label, b, attrs in pairs:
                other = a if b is rec else b
                if other.name in used:
                    continue
                text = relation_from(other if about_others else rec, a, label, b, attrs)
                if text:
                    rels.append(text)
                    used.add(other.name)
            if rels:
                lines.append("  relations: " + "; ".join(rels[:4]))
        return lines, refs

    def _called(self, rec: ObjectRecord) -> str:
        """What to call ``rec`` in an answer: the person's own word when it names the object (they said "sofa":
        the couch is the sofa), else the name the robot says for its label."""
        word = next((t for t in self._targets if named([rec], self.brain._name_of(t))), None)
        return word if word is not None and vocabulary().knows(word) else vocabulary().spoken(rec.label)


def parse_objects(text: str) -> List[str]:
    """Object phrases from the model's JSON reply (empty on malformed output)."""
    try:
        objects = json.loads(text).get("objects", [])
    except (ValueError, AttributeError):
        return []
    return [str(o).lower().strip() for o in objects if str(o).strip()][:3]


def _hit_measured(f: Found, now: float) -> bool:
    """A search hit whose distance can be compared with what is in view now: measured in the view just taken, with
    a clean depth reading (the conditions under which :func:`found_sentence` states its distance)."""
    return (now - f.stamp <= STALE_S and math.isfinite(f.distance) and bool(np.all(np.isfinite(f.features.p_3d)))
            and f.features.q is not QualityFlag.NOISY)


def _hit_record(f: Found) -> ObjectRecord:
    """A search hit as the record of an object in view, named as the person named it."""
    return ObjectRecord(track_id=-1, name=f.query, label=f.query, first_seen=f.stamp, last_seen=f.stamp,
                        confidence=f.confidence, distance=f.distance, position=np.asarray(f.features.p_3d, float),
                        measured_at=f.stamp, bbox=tuple(f.bbox), bearing_deg=f.bearing_deg)


def found_sentence(f: Found, now: float, short: bool = False, camera_height: float = float("nan"),
                   names: Optional[Mapping[int, str]] = None) -> str:
    """A search hit as a fact line, measured by the same depth layer as everything else; its relations are said
    with the other objects' names (``names``: track -> name; an object without one is left out)."""
    feats = f.features
    where = bearing_phrase(f.bearing_deg) if math.isfinite(f.bearing_deg) else "where I looked then"
    if np.all(np.isfinite(feats.p_3d)) and feats.q is not QualityFlag.NOISY and math.isfinite(f.distance):
        height = floor_height_phrase(f.low_m + camera_height, f.high_m + camera_height, camera_height)
        where = f"{f.distance:.1f} m from me, {where}" + (f", {height}" if height else "")
    if short:
        return f"{vocabulary().spoken(f.label)} ({where})"
    age = now - f.stamp
    when = "in view now" if age < 1.5 else f"seen {age:.0f} s ago"
    order = ("on", "attached_to", "occludes", "in_front_of", "behind", "near_three_d", "near", "left_of", "right_of")
    best = {}
    for label, track in f.relations:
        other = (names or {}).get(track)
        if other is None or same_kind(other.split("#")[0], f.label):
            continue                     # "the trash can is left of the trash can" says nothing
        if label in order and (other not in best or order.index(label) < order.index(best[other])):
            best[other] = label
    ranked = sorted(best.items(), key=lambda kv: order.index(kv[1]))[:3]
    rels = [f"it {RELATION_PHRASES[label]} {other}" for other, label in ranked]
    text = f"{f.query}: FOUND by searching for it ({when}), {where}"
    return text + (f"; {'; '.join(rels)}" if rels else "")


def as_in_question(phrase: str, question: str) -> str:
    """Widen an extracted phrase to the words the person actually used ("towel" -> "paper towel")."""
    stop = {"a", "an", "the", "any", "some", "is", "are", "there", "of", "or", "and", "closer", "near", "to",
            "what", "where", "which", "next", "behind", "on", "in", "you", "see"}
    words = re.findall(r"[a-z]+", question.lower())
    head = phrase.split()[-1] if phrase.split() else phrase
    for n in (3, 2):
        for i in range(len(words) - n + 1):
            gram = words[i:i + n]
            if gram[-1].rstrip("s") == head.rstrip("s") and not stop & set(gram[:-1]):
                return " ".join(gram)
    return phrase


def mentioned(phrase: str, question: str) -> bool:
    """Whether the head word of an extracted phrase occurs in the question (rejects invented objects)."""
    head = phrase.split()[-1].rstrip("s") if phrase.split() else ""
    return bool(head) and head in question.lower()


def relation_asked(question: str) -> Optional[str]:
    """The relation a 'what is ... the X?' question asks about, if it is one."""
    if not is_relational_question(question):
        return None
    q = question.lower()
    for phrase, relation in RELATION_QUERY:
        if re.search(rf"\b{phrase}\b", q):
            return relation
    return None


def is_relational_question(question: str) -> bool:
    """'What is on / behind / next to the X?': the answer is the objects related to X."""
    return bool(re.search(r"\b(what|which|who|anything|something)\b.*\b(in front of|behind|on|next to|near|"
                          r"beside|under|above|below|left of|right of|around)\b", question.lower()))


def is_count_question(question: str) -> bool:
    return bool(re.search(r"\bhow many\b", question.lower()))


def is_existence_question(question: str) -> bool:
    return bool(re.match(r"\s*(cognitus,?\s*)?(is|are) there\b|\s*(do|can) you see\b|\s*have you seen\b",
                         question.lower()))


def same_kind(a: str, b: str) -> bool:
    """Whether two labels are said alike: "the table is left of the table" says nothing."""
    return vocabulary().same_kind(a, b)


def other_kinds(rec: ObjectRecord) -> List[str]:
    """What else ``rec`` could be, by the names said for its alternative labels, other than its own kind."""
    own = vocabulary().spoken(rec.label)
    return [k for k in dict.fromkeys(vocabulary().spoken(a) for a in rec.alternatives) if k != own]


def of_kind(records: Sequence[ObjectRecord], name: str, weak: bool = True) -> List[ObjectRecord]:
    """Objects ``name`` names (:func:`named`), then those it is an alternative for; when there are none (and
    ``weak``), those it is broader or narrower than ("table" for a counter, "trash can" for a bin), which speech then
    names as they are."""
    v = vocabulary()
    strong = named(records, name)
    alternatives = [r for r in records if r not in strong and r.alternatives
                    and any(how in (SAME, KIND) for _, how in (v.match(name, list(r.alternatives))
                                                             or [(a, SAME) for a in r.alternatives if a == name]))]
    if strong or alternatives or not weak:
        return strong + alternatives
    hits = v.match(name, list(dict.fromkeys(r.label for r in records))) or []
    weak = {label for label, how in hits if how in (BROADER, NARROWER)}
    return [r for r in records if r.label in weak]


def on_the_floor(rec: ObjectRecord) -> bool:
    """Whether srm-v3 measured the object's base on the floor (said only when asked where it is)."""
    s = rec.support
    return bool(s and s.get("measured") and s.get("holder_kind") == "floor" and s.get("type") == "below")


def direction_of(rec: ObjectRecord) -> str:
    """Where an object is from me, for telling two of a kind apart ("on my left")."""
    return bearing_phrase(rec.bearing_deg) if math.isfinite(rec.bearing_deg) else "that I saw earlier"


# sensor depth noise a + b z^2 (metres) behind the tie band of a comparison until the camera's own law is measured
# (the camera mount's noise law, /cognitus/camera/mount)
DEPTH_NOISE = (0.0011, 0.0016)


def tie_band(da: float, db: float, noise: Tuple[float, float] = DEPTH_NOISE) -> float:
    """Below this difference two measured distances are "about the same": 0.1 m, or two standard deviations of the
    difference where the sensor is noisier."""
    a, b = noise
    return max(0.1, 2.0 * math.hypot(a + b * da ** 2, a + b * db ** 2))


def best_per_label(records: Sequence[ObjectRecord], labels: Sequence[str]) -> List[ObjectRecord]:
    """One object per asked label: the nearest in view, else the most recently seen.

    Objects committed to the label come before those for which it is only an alternative.  Speaking
    about two sinks at once confuses a small model ("the sink is closer to me than the sink").
    """
    best: List[ObjectRecord] = []
    for label in dict.fromkeys(labels):
        found = [r for r in of_kind(records, label) if all(r is not b for b in best)]
        if found:
            best.append(found[0])
    order = {id(r): k for k, r in enumerate(records)}     # nearest in view first, as the records come
    return sorted(best, key=lambda r: order[id(r)])[:4]
