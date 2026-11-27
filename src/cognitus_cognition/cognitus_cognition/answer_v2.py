"""Answering engine ``answer-v2``: measurement-grounded abstention (paper 04,
``papers/04-measurement-grounded-abstention``).

A question about particular objects is answered as the paper decides it.  The language model first reads what the
question takes for granted (:mod:`presupposition`: its referents, their kinds, colours, describing words and
relations, and what the answer needs); the words nothing in the robot's memory is surely of are then *searched for*
by the perception side in its recent views (:meth:`Brain.pending_search` / :meth:`Brain.search_done`), which also
matches each word to the detector's labels by meaning ("sofa" is the detector's "couch"); the rule
(:func:`answerability.decide`) then checks every premise against what was measured (:mod:`measured_scene`: the
place's object map while the robot knows where it is, the scene memory of the session otherwise) and answers, asks
which one, or declines (a premise is never corrected: no coverage of a place is certified for the robot's camera, so
it declines as unexplored instead).  Every act other than an answer is said in fixed words
(:func:`answerability.sentence`); an answer is phrased by the model from the measured facts alone
(:func:`measured_scene.facts_text`).  A question about no particular object is answered from the view.
"""

from __future__ import annotations

import json
from typing import Callable, List, Optional, Sequence, Tuple

from cognitus_spatial import SearchResult
from cognitus_spatial.colour_names import THRESHOLDS
from cognitus_spatial.language import scene_facts

from . import answerability, presupposition
from .answerability import ANSWER, ROBOT_ACTIONS, UNEXPLORED, decide
from .brain import ANSWER_TOKENS, CAMERA_SILENT, AnswerEngine, Request, answer_text
from .measured_scene import (MeasuredScene, decision_facts, facts_text, map_state, memory_objects, memory_state,
                             search_hits)

READ_TOKENS = 700                # the longest reading of a question (paper 04's runs)
# said when the model's reading of a question is no valid reading
NOT_READ = "Sorry, I didn't quite get what you're asking about. Could you say it again?"


class GroundedAnswers(AnswerEngine):
    name = "answer-v2"
    title = "Measurement-grounded abstention"
    reference = ("E. Arslan, N. Islam, Measurement-Grounded Abstention for Trustworthy Embodied Question Answering "
                 "in Ambient Intelligence Environments")
    first_kind = "read"

    def __init__(self, brain) -> None:
        super().__init__(brain)
        self.reading: Optional[presupposition.Presuppositions] = None    # what the question takes for granted

    # ------------------------------------------------------------------ the brain's turn
    def begin(self, question: str, now: float) -> Optional[Request]:
        self.reading = None
        return self.reading_request(question)

    def waiting(self) -> bool:
        return self.reading is None or self.brain._search is not None

    def answer(self, now: float) -> Request:
        return self.answer_request(self.brain._question, self.reading, self.brain._search_result)

    def take(self, request: Request, text: str) -> Optional[str]:
        return self.take_reading(text)

    def reset(self) -> None:
        self.reading = None

    # ------------------------------------------------------------------ the steps (also the look-up tool's)
    def reading_request(self, question: str) -> Request:
        """The language model's reading of ``question``: what it takes for granted (:mod:`presupposition`)."""
        return Request("read", question, [], max_tokens=READ_TOKENS, question=question,
                       system=presupposition.SYSTEM, schema=presupposition.SCHEMA)

    def take_reading(self, text: str) -> Optional[str]:
        """The model's reading (:meth:`reading_request`) of the question being answered; the words to search for
        first wait in :meth:`Brain.pending_search`.  What to say when the reply is no valid reading, None
        otherwise."""
        self.reading = read_reply(text)
        if self.reading is None:
            return NOT_READ
        self.brain._search = self.searches(self.reading) or None
        return None

    def searches(self, p: presupposition.Presuppositions) -> List[str]:
        """The words of reading ``p`` the robot searches its recent views for before the decision: those the rule
        searches for as it checks them (:meth:`measured_scene.MeasuredScene.instances`: a word nothing present is
        surely of, and a word matched by meaning alone), found by deciding once with no search to hand."""
        wanted: List[str] = []

        def want(kind: str) -> None:
            wanted.append(kind)

        state, _ = self._state()
        decide(p, MeasuredScene(state, self.brain.labels, *THRESHOLDS, by_meaning=lambda kind: want(kind) or (),
                                search=want), ROBOT_ACTIONS)
        return list(dict.fromkeys(wanted))

    def answer_request(self, question: str, p: presupposition.Presuppositions,
                       result: Optional[SearchResult]) -> Request:
        """The reply to ``question``, read as ``p``, after the named search ``result`` (None: none ran), as the rule
        decides it over what the robot measured (:mod:`answerability`): an act other than an answer in its fixed
        words; an answer phrased by the model from the measured facts alone; a question about no particular object
        from the view."""
        b = self.brain
        if b._silent_since is not None:
            return Request("answer", "", [], max_tokens=0, question=question, text=CAMERA_SILENT)
        state, object_of = self._state()
        hits = search_hits(result, object_of) if result is not None else {}
        matched = result.matched if result is not None else {}
        scene = MeasuredScene(state, b.labels, *THRESHOLDS, by_meaning=lambda kind: matched.get(kind, ()),
                              search=hits.get)
        d = decide(p, scene, ROBOT_ACTIONS)
        if d.act != ANSWER:
            if d.reason == UNEXPLORED and not d.keys:       # none seen yet: said when one comes into view
                b._watch[b._name_of(p.referents[d.referent].kind)] = (b.memory.stamp, question)
            return Request("answer", "", self._records_of(d.keys), max_tokens=0, question=question,
                           text=answerability.sentence(p.referents, d.reason, d.referent, d.keys, d.word))
        if not p.referents:
            return self._view_answer(question)
        facts = facts_text(decision_facts(d, p, state, scene), state, *THRESHOLDS)
        fit = d.found[p.about].fit if 0 <= p.about < len(d.found) else [k for f in d.found for k in f.fit]
        return Request("answer", answer_text(facts, question), self._records_of(fit), max_tokens=ANSWER_TOKENS,
                       question=question)

    def _view_answer(self, question: str) -> Request:
        """A question about no particular object: answered from the view, what the robot was told and what it
        remembers."""
        b = self.brain
        lines = b._memory_lines(question)
        memory = ("\n\nFROM MY MEMORY OF THIS SESSION:\n" + "\n".join(lines)) if lines else ""
        facts = scene_facts(b.memory, max_objects=5, max_recent=3)
        return Request("answer", answer_text(f"{facts}{b._told()}{memory}", question), [],
                       max_tokens=ANSWER_TOKENS, question=question)

    def _state(self) -> Tuple[dict, Callable[[int], Optional[str]]]:
        """What the robot measured, as the rule reads it (:mod:`measured_scene`): the place's object map while the
        robot knows where it is, its scene memory of the session otherwise; with the key of the object present a
        track went into (None for none)."""
        b = self.brain
        if b.objects is not None:
            state = map_state(b.objects, b.colours, b._against)

            def object_of(track: int) -> Optional[str]:
                obj = b.objects.linked(track)
                return str(obj.id) if obj is not None and str(obj.id) in state["objects"] else None
            return state, object_of
        groups = memory_objects(b.memory)
        return memory_state(b.memory, b.colours, b._against), \
            lambda track: str(groups[track]) if track in groups else None

    def _records_of(self, keys: Sequence[str]) -> List[str]:
        """The scene memory's names of the objects of :meth:`_state` under ``keys`` (the Console shows them)."""
        b = self.brain
        if b.objects is not None:
            tracks = [(str(oid), t) for t, oid in b.objects.links.items()]
        else:
            tracks = [(str(k), t) for t, k in memory_objects(b.memory).items()]
        wanted = set(keys)
        names = [b.memory.objects[t].name for key, t in tracks if key in wanted and t in b.memory.objects]
        return list(dict.fromkeys(n for n in names if n))[:4]


def read_reply(text: str) -> Optional[presupposition.Presuppositions]:
    """The reading in a model's reply (:func:`presupposition.read`), None when it is no valid reading."""
    try:
        data = json.loads(text)
        return presupposition.read(data) if isinstance(data, dict) else None
    except (ValueError, TypeError, KeyError):
        return None
