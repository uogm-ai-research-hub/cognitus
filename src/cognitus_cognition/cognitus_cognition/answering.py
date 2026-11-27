"""The brain's answering engines: how a question about particular objects is answered, one engine per version.

Each version stays selectable after a newer one becomes the default (the pattern of the relation engines,
``cognitus_spatial.engines``), so every result can be rerun on the code it came from.  The brain takes its engine by
name (``Brain.answer_engine``; the node's ``answer_engine`` parameter):

==============  =====================================================  ==============================================
engine          what it does                                           module
==============  =====================================================  ==============================================
``answer-v1``   looks up what was measured about the objects a         :mod:`answer_v1` (baseline)
                question names and lets the model phrase it, with
                counts, relations and comparisons decided in code
``answer-v2``   measurement-grounded abstention: every premise of the  :mod:`answer_v2` (paper 04, default)
                question checked against the measurements; answer,
                ask which one, or decline in fixed words
==============  =====================================================  ==============================================
"""

from __future__ import annotations

from typing import Dict, Optional, Type

from .answer_v1 import LookupAnswers
from .answer_v2 import GroundedAnswers
from .brain import READING_KINDS, AnswerEngine

ANSWER_ENGINES: Dict[str, Type[AnswerEngine]] = {e.name: e for e in (LookupAnswers, GroundedAnswers)}
LATEST_ANSWER = "answer-v2"

__all__ = ["ANSWER_ENGINES", "LATEST_ANSWER", "READING_KINDS", "AnswerEngine", "answer_engine"]


def answer_engine(name: Optional[str] = None) -> Type[AnswerEngine]:
    """The answering engine called ``name`` (None: the latest)."""
    name = name or LATEST_ANSWER
    try:
        return ANSWER_ENGINES[name]
    except KeyError:
        raise KeyError(f"unknown answer engine {name!r}; available: {', '.join(sorted(ANSWER_ENGINES))}") from None
