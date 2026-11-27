"""Who the robot is talking to: the wake phrase, the conversation window, and what kind of sentence it heard.

Speech the microphone picks up (``/cognitus/heard``) is not answered on its own: a person first says the wake phrase
(``WAKE_PHRASE``, "Hey Kogi": short, read as written by speakers of many languages, and it echoes COGNITUS; speech
recognition may write the name as "Cogi", "Kogie" or, after the greeting, "corgi"), the robot says that it is
listening, and for ``window_s`` after the last sentence each sentence is taken as part of the conversation, without
the wake phrase again.  The full name COGNITUS still wakes the robot.  A sentence is

* a **question about the surroundings** when it names something the robot can see or asks where, what, how far or
  how many ("what is on the table?", "is there a cup?"): it is answered from measured facts only;
* a **goodbye** ("thanks", "bye", "that's all"): the conversation ends;
* otherwise **small talk** ("how are you?"): a short reply that never states what the robot sees.

Questions a scenario or the Console asks (``/cognitus/question``) need no wake phrase.
"""

from __future__ import annotations

import difflib
import math
import random
import re
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Tuple, Union

WAKE_PHRASE = "Hey Kogi"
FULL_NAME = "cognitus"
# "Kogi" as speech recognition writes it: these wake the robot on their own ...
NAME_SPELLINGS = frozenset({"kogi", "kogie", "kogy", "kogee", "koggi", "koggie", "koggy", "cogi", "cogie", "cogy",
                            "cogee", "coggi", "coggie", "coggy", "kogii"})
# ... and these, common words, only right after a greeting ("Hey corgi", "Hey cookie").
NAME_AFTER_GREETING = frozenset({"corgi", "corgie", "corgis", "cookie", "kokie", "cokie", "gogi", "yogi", "cocky",
                                 "kogis", "cogs", "cog", "kog", "foggy", "doggy", "goggy"})
SAY_HEY = frozenset({"hey", "hi", "hello", "ok", "okay", "hay", "he", "eh", "ey", "hei", "heh", "hej"})
# Words before the name: greetings, and what the recogniser writes for "hey" ("very cognitive", "and cognitive",
# "then Kogi": heard so live 2026-10-26, where it went to the model as a sentence and the robot turned again).
GREETINGS = SAY_HEY | {"a", "very", "and", "then"}
# "Hey Kogi" written as one word.
GLUED = re.compile(r"^(hey|hay|he|hi|a)?(kog+(i|ie|y|ee)|cog+(i|ie|y|ee))$")

# A person "speaking" with no end reported after this long: the end was lost (the speech recogniser died, a message went
# missing; an utterance is cut at 15 s), and the robot must not stay silent for good (the brain and the voice alike).
PERSON_SPEAKING_MAX_S = 30.0

# What the robot says when woken and when a conversation ends (several, so it does not sound like a recording).
WAKE_REPLIES = ("Yes? I'm all ears.", "Hey! What's up?", "I'm here. What can I do for you?", "That's me! Go ahead.")
GOODBYE_REPLIES = (f"Anytime! Just say {WAKE_PHRASE} if you need me.",
                   f"Okay, I'll be right here. Say {WAKE_PHRASE} whenever you like.",
                   f"Bye for now! {WAKE_PHRASE} brings me back.")
GOODBYE = re.compile(r"^\W*(thanks|thank you|thank you very much|bye|goodbye|good bye|that's all|that is all|"
                     r"stop listening|never mind|nevermind)\b[\W\w]{0,20}$", re.IGNORECASE)
# words that make a sentence a question about the surroundings
SCENE_WORDS = {"see", "seen", "saw", "look", "looking", "where", "find", "show", "room", "around", "near", "nearest",
               "next", "beside", "behind", "front", "under", "below", "above", "inside", "closer", "closest",
               "nearer", "far", "farther", "further", "furthest", "distance", "many", "object", "objects", "things"}


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z']+", text.lower())


def _is_name(word: str, greeted: bool) -> bool:
    """The robot's name ("Kogi", or the full "COGNITUS") as speech recognition may spell it; a common word that
    sounds like it counts only right after a greeting."""
    if word in NAME_SPELLINGS or GLUED.match(word):
        return True
    if word.startswith(("cogni", "kogni")) or difflib.SequenceMatcher(None, word, FULL_NAME).ratio() >= 0.75:
        return True
    return greeted and word in NAME_AFTER_GREETING


def split_wake(text: str) -> Tuple[bool, str]:
    """Whether ``text`` starts with the wake phrase (greeting optional), and what follows it."""
    words = re.findall(r"\S+", text)
    bare = [re.sub(r"[^a-z']", "", w.lower()).strip("'") for w in words]
    for k, word in enumerate(bare[:3]):
        if all(w in GREETINGS for w in bare[:k]) and _is_name(word, greeted=k > 0 and bare[k - 1] in SAY_HEY):
            return True, " ".join(words[k + 1:]).strip(" ,.!?")
    return False, text.strip()


def pick(replies: Sequence[str], last: str = "") -> str:
    """One of ``replies``, not the one said last time."""
    return random.choice([r for r in replies if r != last] or list(replies))


# Stage 3: "stop" ends any motion at once, whatever else is said; a request to move starts with a motion verb (after
# "please", "can you" ...), so "where did you go?" stays a question.
STOP = re.compile(r"\b(stop|halt|freeze)\b", re.I)
POLITE = r"^\W*(?:(?:please|now|ok|okay|so)[,\s]+)*(?:(?:can|could|would|will)\s+you\s+)?(?:please\s+)?"
MOVE = re.compile(POLITE + r"(?:go|come|move|drive|turn|face|approach|back|head|rotate|get\s+closer|explore|"
                           r"look\s+around|return)\b", re.I)


def is_stop(text: str) -> bool:
    return bool(STOP.search(text))


def is_motion_request(text: str) -> bool:
    return bool(MOVE.match(text))


def is_scene_question(text: str, labels: Iterable[str] = ()) -> bool:
    """A question about the surroundings: it names something the robot knows, or asks where, how far, how many."""
    words = set(_words(re.sub(r"\bsee you\b", " ", text.lower())))     # "see you later" is not about the view
    if words & SCENE_WORDS:
        return True
    lowered = " " + " ".join(_words(text)) + " "
    return any(f" {label} " in lowered or f" {label}s " in lowered for label in labels if label)


@dataclass
class Conversation:
    window_s: float = 20.0           # a conversation ends this long after the last sentence

    def __post_init__(self):
        self.awake_until = -math.inf

    @property
    def awake(self) -> bool:
        return math.isfinite(self.awake_until)

    def is_open(self, now: float) -> bool:
        """Whether sentences are taken without the wake phrase at ``now``."""
        return now <= self.awake_until

    def hear(self, text: str, now: float,
             labels: Union[Iterable[str], Callable[[], Iterable[str]]] = ()) -> List[Tuple[str, str]]:
        """What to do with a heard sentence: a list of ``(action, text)``, action one of ``wake`` (say that you are
        listening), ``stop`` (end any motion at once), ``move`` (a request to move), ``question``, ``chat``,
        ``goodbye``; nothing when the robot was not addressed.  ``labels`` (the
        names of what the robot knows) may be a function: it is called only for a sentence addressed to the robot."""
        woke, rest = split_wake(text)
        actions: List[Tuple[str, str]] = []
        if woke:
            actions.append(("wake", ""))
        elif now > self.awake_until:
            self.awake_until = -math.inf
            return []
        self.awake_until = now + self.window_s
        if not rest:
            return actions
        if GOODBYE.match(rest):
            self.awake_until = -math.inf
            return actions + [("goodbye", rest)]
        if is_stop(rest):
            return actions + [("stop", rest)]
        if is_motion_request(rest):
            return actions + [("move", rest)]
        known = labels() if callable(labels) else labels
        return actions + [("question" if is_scene_question(rest, known) else "chat", rest)]

    def address(self, text: str, now: float, said_at: Optional[float] = None) -> Tuple[bool, Optional[str]]:
        """Brain v2: whether ``text`` wakes the robot, and what is said to it (None when the robot was not addressed;
        what it means is the language model's to understand, not this class's).  ``said_at``: when the person
        stopped speaking, if known: a sentence finished inside the window is addressed however long its decoding
        took."""
        woke, rest = split_wake(text)
        if not woke and (now if said_at is None else min(now, said_at)) > self.awake_until:
            self.awake_until = -math.inf
            return False, None
        self.awake_until = now + self.window_s
        end = re.search(r"[?!.]+\s*$", text)               # the sentence's own end ("?") helps the model
        if rest and end and not rest.endswith(end.group().strip()):
            rest += end.group().strip()
        return woke, rest

    def keep(self, now: float, began: float) -> None:
        """The robot has just spoken (from ``began``): a conversation still open when it began stays open for another
        window, so the person may answer; one that had closed stays closed (the robot's own comments open none)."""
        if self.is_open(began):
            self.awake_until = max(self.awake_until, now + self.window_s)

    def end(self) -> None:
        self.awake_until = -math.inf
