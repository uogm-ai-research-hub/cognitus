"""Activation and onboarding: the robot introduces itself, then asks what to keep an eye out for.

ROS-free, like :class:`~cognitus_cognition.brain.Brain`; the brain node drives it.

**Self-introduction.**  When the Console's "Activate" button is pressed, the
robot greets in fixed words, short: "Hi, I'm Kogi!"; what
it can do is shown on the System view and said when asked.  The hardware
discovery report (``/cognitus/platform``, shape ``cognitus.platform/1`` of
``cognitus_platform.discovery``) decides only whether the question can be
answered (a microphone or a touchscreen) and whether the wake hint ("Say Hey
Kogi to talk to me.") closes what the robot says (a microphone).

**Onboarding.**  Then the robot asks one question at a site: the objects to
keep an eye out for.  It asks nothing about the person or the room: it cannot
tell who is in front of it, so a name it was told would be greeted to everyone
and given to the language model as present,
and where it is comes from the place estimate.  The answer is repeated back
("Keys and laptop, is that right?") and kept only after a yes; a no, an answer
it cannot use, or silence (``answer_timeout_s`` after the question has been
spoken) makes it ask again, and after ``max_attempts`` the question is left
for the next activation.  A correction in place of a yes or no ("no, my
laptop") is taken as the new answer.  Misheard object names are matched with
:mod:`.hearing` against the search vocabulary.  The question can also be
answered by touch (:meth:`Onboarding.on_touch`); :meth:`Onboarding.state`
exposes it with its options for the Console.  The confirmed answer is stored in
the site's profile (:class:`ProfileStore`); the brain watches for those
objects permanently and adds them to its vocabulary (:class:`Profile`).  A site
whose profile is complete is not asked again.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections import deque
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

from cognitus_spatial import INDOOR_VOCABULARY

from .conversation import WAKE_PHRASE, is_stop, split_wake
from .hearing import match_names

STEP = "objects"                    # the question, as the Console's answers name it
INPUT = "multi"                     # its Console input: toggle chips over the vocabulary, a field, Done
QUESTION = "Is there anything you'd like me to keep an eye out for? You can also say nothing."

GREETING = "Hi, I'm Kogi!"              # the whole self-introduction: short
WAKE_HINT = f"Say {WAKE_PHRASE} to talk to me."

YES = frozenset("yes yeah yep yup yah ya aye correct right exactly sure affirmative indeed absolutely ok okay "
                "true mhm mm-hmm uh-huh".split())
NO = frozenset("no nope nah wrong incorrect negative not nay".split())
NOTHING = frozenset({"nothing", "none", "no", "nope", "nah", "nothing in particular", "not really", "no thanks",
                     "no thank you", "nothing really", "skip"})

# Words that are never part of an object phrase: the person did not answer.
NOT_AN_ANSWER = frozenset("what sorry pardon repeat again don't dont know understand huh hmm um uh "
                          "excuse who why how".split()) | YES | NO
FILLERS = r"(?:(?:hi|hello|hey|well|um+|uh+|oh|so|okay|ok|sure|yes|yeah|no)[,.!]?\s+)*"
OBJECTS_LEAD = re.compile(FILLERS + r"(?:(?:i'm interested in|i am interested in|i care about|please watch for|"
                                    r"watch for|watch|look out for|look for|keep an eye on|keep an eye out for|"
                                    r"please find|find)\s+)?(.*)$", re.I)
DETERMINERS = frozenset("the my our your a an some any all those these this that his her their".split())
STOP_WORDS = frozenset("and nice thanks thank please".split())

MAX_OBJECT_WORDS = 3
MAX_OBJECTS = 5

def article(noun: str) -> str:
    return ("an " if noun[:1].lower() in "aeiou" else "a ") + noun


# --------------------------------------------------------------------------------------------- discovery report
def has_microphone(report: Optional[Dict[str, Any]]) -> bool:
    """Whether the robot can hear a wake phrase (unknown without a report: assumed)."""
    return report is None or bool((report.get("audio") or {}).get("microphones"))


def can_answer(report: Optional[Dict[str, Any]]) -> bool:
    """Whether a person can answer the robot: a microphone, or a touchscreen (unknown without a report)."""
    if report is None:
        return True
    displays = report.get("displays") or [{}]
    return bool((report.get("audio") or {}).get("microphones")) or bool(displays[0].get("touch"))


# --------------------------------------------------------------------------------------------- profile
@dataclass
class Profile:
    """What the robot was told at one site: the objects to keep an eye out for (empty until confirmed)."""

    site: str
    objects: List[str] = field(default_factory=list)
    complete: bool = False

    def facts(self) -> List[str]:
        """Lines for the language model's fact block: the objects to watch for, marked as told."""
        return [f"WATCHED FOR: {', '.join(self.objects)} (I was asked to keep an eye out for these)"] \
            if self.objects else []

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: Dict[str, Any]) -> "Profile":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})


class ProfileStore:
    """One JSON file per site in ``directory``, written atomically, so a power cut never leaves half a profile."""

    def __init__(self, directory: str):
        self.directory = Path(directory)

    def path(self, site: str) -> Path:
        return self.directory / ((re.sub(r"[^A-Za-z0-9_.-]+", "_", site).strip("._") or "site") + ".json")

    def load(self, site: str) -> Profile:
        path = self.path(site)
        if not path.exists():
            return Profile(site)
        try:
            data = json.loads(path.read_text())
            profile = Profile.from_json(data)
        except (ValueError, TypeError, AttributeError):
            return Profile(site)                 # unreadable: start again rather than stop the robot
        if set(data) - set(profile.to_json()):
            try:
                self.save(profile)               # written by an earlier version: what is no longer kept goes
            except OSError:
                pass
        return profile

    def save(self, profile: Profile) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(self.directory), suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(profile.to_json(), f, indent=1)
        os.replace(tmp, self.path(profile.site))


# --------------------------------------------------------------------------------------------- answers
def yes_or_no(text: str) -> Tuple[Optional[bool], str]:
    """``(True | False | None, rest)``: the verdict a reply opens with, and what follows it ("no, my laptop")."""
    lowered = text.strip().lower()
    if re.match(r"^(?:(?:yes,? )?(?:that's|that is|you're|you are) (?:right|correct)|that's (?:it|me|my name)|"
                r"you got it)\b", lowered):
        return True, ""
    if re.match(r"^(?:(?:that's|that is) (?:wrong|not right|not it)|not quite)\b", lowered):
        return False, ""
    words = list(re.finditer(r"[a-z'-]+", lowered))
    if not words:
        return None, ""
    first = words[0].group()
    rest = text.strip()[words[0].end():].lstrip(" ,.!-")
    if first in YES:
        return True, rest
    if first in NO or (first == "know" and len(words) == 1):      # "Know." is how a recogniser writes a lone "no"
        return False, re.sub(r"^(?:no|not)\b[,.!]?\s*", "", rest, flags=re.I)
    return None, text.strip()


def _words(text: str) -> List[str]:
    return re.findall(r"[A-Za-z][A-Za-z'-]*", text)


def parse_objects(text: str, vocabulary: Sequence[str] = (),
                  match: Optional[Callable[[str], Optional[str]]] = None) -> Optional[List[str]]:
    """The objects in "my keys and the laptop" (``[]`` for "nothing"), misheard names matched to ``vocabulary``
    and, with ``match`` (e.g. :meth:`cognitus_spatial.naming.NameMatcher.match`), to the detector's labels."""
    woke, rest = split_wake(text)
    text = rest if woke else text                       # "Kogi, the keys": the name is no object
    body = OBJECTS_LEAD.match(text.strip())
    for said in (text, body.group(1) if body else ""):  # with and without its fillers ("no, nothing")
        plain = re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", said.lower())).strip()
        if plain in NOTHING or plain.split(" ")[0] in ("nothing", "none") or \
                (plain and all(w in NOTHING for w in plain.split(" "))):
            return []
    items = re.split(r",|&|\band\b|\bor\b", body.group(1) if body else text, flags=re.I)
    objects: List[str] = []
    for item in items:
        words = [w.lower() for w in _words(item)]
        while words and words[0] in DETERMINERS:
            words.pop(0)
        words = [w for w in words if w not in STOP_WORDS and w not in YES and w not in NO]
        if not words or any(w in NOT_AN_ANSWER for w in words):
            continue
        phrase = match_names(" ".join(words[:MAX_OBJECT_WORDS]), list(vocabulary))
        if match is not None:
            phrase = match(phrase) or phrase
        if phrase not in objects:
            objects.append(phrase)
    return objects[:MAX_OBJECTS] or None


def spoken_list(items: Sequence[str]) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# --------------------------------------------------------------------------------------------- the dialogue
@dataclass
class Speech:
    """Something to say now: ``kind`` is "introduction" or "onboarding"; ``step`` is set when it asks."""

    kind: str
    text: str
    step: str = ""


@dataclass
class Onboarding:
    """The activation and onboarding dialogue of one site, driven by the brain node.

    Inputs: :meth:`on_activate` (Activate button, discovery report), :meth:`begin_onboarding`, :meth:`on_heard`
    (transcripts), :meth:`on_touch` (Console answers), :meth:`person_speaking`, :meth:`spoke_until`.  Outputs:
    :meth:`next_utterance`, :meth:`state` (Console), :attr:`active` (the brain stays quiet while true) and
    :attr:`profile` (for the brain).
    """

    store: ProfileStore
    site: str = "home"
    vocabulary: Sequence[str] = INDOOR_VOCABULARY     # object names for matching misheard objects of interest
    match_object: Optional[Callable[[str], Optional[str]]] = None   # phrase -> detector label (NameMatcher.match)
    answer_timeout_s: float = 8.0     # silence after the question (once it has been spoken) before it is asked again
    max_attempts: int = 3             # tries before the question is left for the next activation

    def __post_init__(self):
        self.profile = self.store.load(self.site)
        self.phase = "idle"                     # idle | introducing | onboarding | done
        self._can_answer = True                 # a microphone or a touch screen to answer with
        self._hint = ""                         # how to wake the robot, said when it can hear
        self._onboard = True                    # the question follows the introduction
        self._closing = ""                      # said after an introduction without the question
        self._queue: Deque[Speech] = deque()
        self._pending: List[str] = []           # sentences said before the question
        self._open = False                      # the question is being asked
        self._candidate: Optional[List[str]] = None   # an answer waiting for a yes
        self._attempts = 0
        self._asked = False                     # the question has been handed out
        self._listen_from = math.inf            # when the person's turn began
        self._person_until = -math.inf

    # ------------------------------------------------------------ inputs
    def on_activate(self, report: Optional[Dict[str, Any]], onboard: bool = True, closing: str = "") -> bool:
        """The Activate button: the robot says who it is.  ``report`` is the JSON of ``/cognitus/platform``
        (``None``: not received yet; the robot is taken to hear and be answered).  ``onboard`` False: introduce only,
        then ``closing``; the question can follow later with :meth:`begin_onboarding`.  ``False`` when the robot is
        already introducing itself or asking."""
        if self.active:
            return False
        self._can_answer = can_answer(report)
        self._hint = WAKE_HINT if has_microphone(report) else ""
        self._onboard, self._closing = onboard, closing
        self.phase = "introducing"
        self._introduce(GREETING)
        return True

    def on_sleep(self) -> None:
        """The Sleep button: whatever was being said or asked is dropped; the next Activate starts afresh (a
        confirmed answer stays)."""
        self.phase = "idle"
        self._queue.clear()
        self._pending = []
        self._open, self._candidate = False, None
        self._asked = False
        self._listen_from = math.inf

    def on_heard(self, text: str) -> bool:
        """A transcript of what the person said.  ``True`` when onboarding took it, so the brain must not answer
        it as a question."""
        if not self.active or is_stop(text):            # "stop" goes to the brain's reflex, whatever is asked
            return False
        if self.phase == "onboarding" and self._asked and text.strip():
            self._handle(text)
        return True

    def on_touch(self, step: str, value: Any) -> bool:
        """An answer given on the Console for ``step``: "yes" / "no" to a confirmation, typed text, a list of
        objects (``[]``: nothing), or "skip".  A touch answer needs no confirmation.  ``False`` if ``step`` is not
        the question being asked or the value is no answer."""
        if self.phase != "onboarding" or step != self.step or not self._asked:
            return False
        if isinstance(value, (list, tuple)):
            answer = self._parse(", ".join(map(str, value))) if value else []
        else:
            value = str(value).strip()
            if value.lower() == "skip":
                self._skip()
                return True
            if self._candidate is not None and value.lower() in ("yes", "no"):
                self._verdict(value.lower() == "yes")
                return True
            answer = self._parse(value)
        if answer is None:
            return False
        self._commit(answer)
        return True

    def begin_onboarding(self, lead: str = "") -> bool:
        """Ask the question an introduction without it left out (the robot now sees through its own camera).
        ``False`` when there is nothing to ask: not introduced yet, already asking or asked, profile complete, or
        no way to answer."""
        if self.active or self.phase == "idle" or self._onboard or self.profile.complete or not self._can_answer:
            return False
        self._onboard = True
        self._pending = [lead] if lead else []
        self._ask()
        return True

    def person_speaking(self, until: float) -> None:
        """A person is talking until ``until`` (``math.inf`` while not yet known); the silence timeout counts
        from the end of their speech, so a transcript still on its way is not taken for silence."""
        self._person_until = until
        if self._asked and until != math.inf:
            self._listen_from = max(self._listen_from, until)

    def spoke_until(self, stamp: float) -> None:
        """Speech playback ended at ``stamp``: the person's turn starts there."""
        if self._asked:
            self._listen_from = max(self._listen_from, stamp)

    # ------------------------------------------------------------ outputs
    @property
    def active(self) -> bool:
        """Activation and onboarding own the conversation (until their last sentence is handed out): the brain
        neither narrates nor answers meanwhile."""
        return self.phase in ("introducing", "onboarding") or bool(self._queue)

    @property
    def step(self) -> Optional[str]:
        """The question being asked, if any."""
        return STEP if self.phase == "onboarding" and self._open else None

    def next_utterance(self, now: float) -> Optional[Speech]:
        """What to say now, or ``None``.  Call while :attr:`active` and the robot is not speaking."""
        if now < self._person_until:
            return None
        if self.phase == "onboarding" and self._asked and now - self._listen_from >= self.answer_timeout_s:
            self._retry("Sorry, I didn't hear you.")
        if not self._queue:
            return None
        speech = self._queue.popleft()
        if speech.step:
            self._asked, self._listen_from = True, now
            self.phase = "onboarding"
        elif not self._queue and self.phase == "introducing":
            self.phase = "done"                  # nothing to ask
        return speech

    def state(self) -> Dict[str, Any]:
        """For the Console: the phase, the pending question with its input kind and options, and the profile."""
        question = None
        if self.step is not None and self._asked:
            confirming = self._candidate is not None
            question = {"step": STEP, "kind": "confirm" if confirming else "answer",
                        "text": self._confirm_text(self._candidate) if confirming else QUESTION,
                        "input": "yes_no" if confirming else INPUT,
                        "options": ["yes", "no"] if confirming else list(self.vocabulary),
                        "candidate": self._candidate, "attempt": self._attempts + 1,
                        "max_attempts": self.max_attempts}
        return {"phase": self.phase, "site": self.site, "question": question, "profile": self.profile.to_json()}

    # ------------------------------------------------------------ dialogue
    def _introduce(self, text: str) -> None:
        if not self._onboard or self.profile.complete or not self._can_answer:
            closing = "" if self._onboard else self._closing
            self._queue.append(Speech("introduction", " ".join(t for t in (text, closing, self._hint) if t)))
            return
        self._queue.append(Speech("introduction", text))
        self._ask()

    def _ask(self, prefix: str = "") -> None:
        self._open, self._candidate = True, None
        self._say(" ".join(self._pending + ([prefix] if prefix else []) + [QUESTION]))

    def _confirm(self, answer: List[str], prefix: str = "") -> None:
        self._candidate = answer
        self._say(" ".join(([prefix] if prefix else []) + [self._confirm_text(answer)]))

    def _say(self, text: str) -> None:
        """Queue the question (or its confirmation); the person's turn starts once it is handed out."""
        self._pending = []
        self._asked, self._listen_from = False, math.inf
        self._queue.append(Speech("onboarding", text, STEP))

    def _handle(self, text: str) -> None:
        if self._candidate is None:
            answer = self._parse(text)
            if answer is None:
                self._retry("Sorry, I didn't catch that.")
            else:
                self._confirm(answer)
            return
        verdict, rest = yes_or_no(text)
        correction = self._parse(rest) if rest and verdict is not True else None
        if verdict is True or correction == self._candidate:     # "yes", or the answer said again
            self._verdict(True)
        elif correction is not None:
            self._confirm(correction)                          # "no, my laptop": confirm the new answer
        elif verdict is False:
            self._verdict(False)
        else:
            self._retry("Just say yes or no, please.")

    def _verdict(self, yes: bool) -> None:
        if yes:
            self._commit(self._candidate)
        else:
            self._retry("Oh, sorry.", confirm=False)

    def _retry(self, prefix: str, confirm: Optional[bool] = None) -> None:
        """Ask again (the confirmation, while one is pending and ``confirm`` is not False), or leave the question
        for the next activation once it has been tried ``max_attempts`` times."""
        self._attempts += 1
        if self._attempts >= self.max_attempts:
            self._skip()
        elif self._candidate is not None and confirm is not False:
            self._confirm(self._candidate, prefix)
        else:
            self._ask(prefix)

    def _parse(self, text: str) -> Optional[List[str]]:
        return parse_objects(text, self.vocabulary, self.match_object)

    def _commit(self, answer: List[str]) -> None:
        self.profile.objects, self.profile.complete = list(answer), True
        self.store.save(self.profile)
        self._finish(f"I'll keep an eye out for {spoken_list(answer)}." if answer else "All right.")

    def _skip(self) -> None:
        """Nothing is stored, so the next activation asks again."""
        self._finish("Let's leave that for later.")

    def _finish(self, said: str) -> None:
        self._open, self._candidate, self._attempts = False, None, 0
        self._queue.append(Speech("onboarding", " ".join(self._pending + [said, "I'm ready to look around now."]
                                                               + ([self._hint] if self._hint else []))))
        self._pending = []
        self._asked, self._listen_from = False, math.inf
        self.phase = "done"

    # ------------------------------------------------------------ wording
    @staticmethod
    def _confirm_text(answer: List[str]) -> str:
        listed = spoken_list(answer) if answer else "nothing in particular"
        return f"{listed[:1].upper()}{listed[1:]}, is that right?"
