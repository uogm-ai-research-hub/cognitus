"""The robot's decision layer: what to say, when, and from which facts.

ROS-free so it can be unit-tested and driven offline.  The node feeds it scene
frames and questions; it hands back :class:`Request` objects (a prompt plus
the objects it is about) for the language model, and turns the model's reply
into an :class:`Utterance`.

Policy, in priority order (``narration="full"``; ``"quiet"``, the robot's default, keeps 1, 2, one overview right
after the greeting, the watched-for and interesting objects and a change of place, and drops the rest):

1. a greeting with a guess at the kind of room, once the first objects are
   confirmed;
2. answers to questions, as soon as the model is free;
3. an *overview* whenever the camera has reached a new part of the scene
   (the set of objects in view has changed by more than half since the last
   overview): what is there, how far, in which direction;
4. then the *relations* within that view, one sentence each, most salient
   first (support, occlusion, depth order, 3D proximity), plus objects that
   appeared after the overview; never more often than ``min_gap_s`` and never
   about something already narrated;
5. when nothing new has happened for ``idle_after_s``, one stable relation
   that has not been mentioned yet.

A question about particular objects is answered by the brain's answering engine (:mod:`answering`;
``answer_engine``): ``answer-v2`` (the default, paper 04, :mod:`answer_v2`) reads what the question takes for granted,
checks every premise against what the robot measured and answers, asks which one or declines in fixed words;
``answer-v1`` (:mod:`answer_v1`, the baseline) looks up what was measured about the objects the question names and
lets the model phrase it.  Both may first have the perception side *search* the recent views for words the robot has
not seen (:meth:`pending_search` / :meth:`search_done`), which also matches each word to the detector's labels by
meaning ("sofa" is the detector's "couch").  A question about no particular object is answered from the view.

An object asked about and not seen goes on a *watch list*: when an object
with that label comes into view within ``watch_s`` (the continuous detector
knows thousands of names), the robot says so on its own, ahead of any other
narration.  The objects of interest named during onboarding
(:attr:`Brain.profile`) are watched the same way, permanently, and join the
vocabulary and the facts of answers, marked as told rather than measured.

Turn-taking: nothing new is started while a person is speaking, and a
narration whose objects have left the view by the time the model has phrased
it is dropped rather than spoken, so the robot never describes what the camera
has already passed.

The language model never sees geometry it has to interpret: every fact is
precomputed by ``cognitus_spatial.language``.

With the motion stack, the place's object map (:attr:`Brain.objects`,
``cognitus_spatial.object_map``) is fed every live frame while the robot knows
which place it is in: questions are decided over it, "go to" uses its place in
the map, and a change it notices in an object it knows well (gone, moved,
another one in its place) is said, in fixed words, also in quiet narration.
"""

from __future__ import annotations

import json
import math
import re
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from cognitus_spatial import SceneEvent, SceneFrame, SceneMemory, SearchResult
from cognitus_spatial.language import (bearing_phrase, describe_object, is_informative, relation_sentence, scene_facts,
                                       separation, voiced)
from cognitus_spatial.memory import ObjectRecord
from cognitus_spatial.vocabulary import KIND, SAME, vocabulary

from . import object_facts
from .clock import ago, duration, when
from .conversation import PERSON_SPEAKING_MAX_S
from .episodic import Episode, EpisodicMemory
from .hearing import match_names
from .measured_scene import ColourPool, Triple, kept
from .onboarding import article

# The robot's character, shared by every prompt: how it sounds, never what it knows.
PERSONA = (
    "You are COGNITUS, Kogi for short: a small robot with a warm, curious and playful character. You love knowing "
    "where things are, you are a little proud of your depth-sensing eyes, and you light up when someone asks you to "
    "find something. You talk like a friendly person in everyday life: relaxed, kind, with a light sense of humour, "
    "never stiff, formal or like a report. "
)

SYSTEM_PROMPT = PERSONA + (
    "You speak in the first person, in plain, friendly English, and very briefly. "
    "Everything you know comes from the SCENE FACTS, measured by your depth-aware perception: "
    "the objects you recognise, how far they are from you, in which direction, and the spatial "
    "relations between them. Never mention an object, colour, count or position that is not in the facts. "
    "Refer to objects with 'the' and without the '#' number, for example 'the chair' or 'the other chair'. "
    "When an object looks different from before, it is because your camera moved: say that something moved or is "
    "'now' somewhere only when the facts say so (from your map of this place). "
    "In a question, 'you' means you, the robot, and distances are measured from you. "
    "If the facts do not answer a question, say that you have not seen it. "
    "Speak about yourself as 'I' and 'me': distances are from me, directions are to my left or right."
)

# What a question's request asks for after its facts (both answering engines; also the facts-only answerer of
# paper 04, ``tools/answerability/facts_answer.py``).
ANSWER_INSTRUCTION = ("Answer in at most two short sentences, using only the facts; the first sentence is the answer "
                      "itself, with no opener such as 'I can help with that'.")
ANSWER_TOKENS = 70               # the longest answer (two short sentences)


def answer_text(facts: str, question: str) -> str:
    """The user text of an answer request: the facts, the question and :data:`ANSWER_INSTRUCTION`."""
    return f"SCENE FACTS:\n{facts}\n\nA person asks: \"{question}\"\n{ANSWER_INSTRUCTION}"

# The persona opens every system prompt, so the language model's prefix cache keeps it across request kinds.
# A request to move (stage 3): the model only fills the fixed command schema; code validates it against what was
# measured (cognitus_motion.commands) before anything moves.
MOTION_PROMPT = PERSONA + (
    "Right now your only job is to turn a spoken request to move into one command. Reply only with JSON. Commands: "
    "\"stop\"; \"turn\" (\"angle_deg\", positive to the left, negative to the right; 180 to turn around); "
    "\"turn_toward\" an object; \"approach\" an object (come closer to it; \"distance_m\": how close in metres, "
    "if said, 0.02 for as close as you can); \"go_to\" an object; \"back_off\" (move back, \"distance_m\" in metres "
    "if said); \"look_around\" (a full turn on the spot); \"explore\" (explore this place); \"return_home\" (go back "
    "to where you started). \"target\" is the object as the person named it, lowercase and singular."
)

# Small talk: the character in a short spoken reply that says nothing about what the robot sees (only measured facts
# are ever said about the surroundings, through the question path), and no invented memories, news or facts.
CHAT_PROMPT = PERSONA + (
    "Right now you are just chatting. Reply in one or two short spoken sentences, and now and then ask something "
    "back. Answer how you are or how you feel the way a cheerful friend would, with a little robot twist (a "
    "curious mood, eyes wide awake), never with 'as an AI' or 'I am a robot designed to', and do not list what you "
    "can do unless you are asked. "
    "Stay honest: never describe or name anything around you and never claim to see something (if the person wants "
    "to know about the room, tell them to just ask you what you see); never make up memories, places you have been, "
    "plans, news, weather or facts about the person; you cannot go online or set timers, and you say so cheerfully "
    "when asked. You think and remember everything. "
    "The time, when given, is true; use it only when it fits.\n"
    "The way you talk:\n"
    "Person: How are you? -> You: Pretty good, thanks! I'm in a very curious mood today. How about you?\n"
    "Person: I'm so tired. -> You: Oh no, long day? Maybe a cup of tea and five minutes off your feet would help.\n"
    "Person: What's the weather like? -> You: I wish I knew! I can't see outside or go online, so you've got me "
    "there."
)

# The robot's poses kept (every 0.5 s from the brain node): what a motion target measured up to 5 s ago was seen from.
POSES_KEPT = 40

# Candidate score above which a narration goes before an overview (a watched-for object appearing).
URGENT = 10.0
# said for a motion command a stop overtook; no "stop" in it: with the wheels on, the robot hears its own voice
HOLDING_STILL = "I'm holding still."
CAMERA_SILENT = "No new view has reached me, so I can't tell what is around me right now."
SPAN_EXTEND_S = 30.0              # a span in view is written out this often while it lasts (a crash loses at most this)
CHANGE_REPEAT_S = 600.0           # a change of one object is said at most once in this long (scene seconds)

# Words of a question besides its object names (not searched for in the episodic memory).
QUESTION_WORDS = frozenset("""a an the any some is are there here this that what which where who how many much
do does did you your me my i see seen have has can could tell show find closer closest nearer nearest
further farther to of in on at by with from next near beside behind front left right above below under over
around between and or than it its they them room cognitus please now still yet anything something anyone
someone thing things object objects one ones far away top side another other others else more house flat
apartment place altogether total""".split())

# Request kinds the robot volunteers (short, phrased by the narration model).
NARRATIVE = frozenset({"overview", "narration"})
# relations that hold only from where the robot stood: not recalled from another session (the robot may stand
# elsewhere now)
VIEWER_DEPENDENT = frozenset({"left_of", "right_of", "in_front_of", "behind", "occludes"})

@dataclass
class Request:
    kind: str                     # greeting | overview | narration | parse | read | answer | chat | reply | move
    user: str
    refs: List[str]
    max_tokens: int
    question: str = ""
    system: str = SYSTEM_PROMPT
    schema: Optional[dict] = None   # the reply is JSON of this form
    text: str = ""                # fixed wording (a classification said as an impression): no language model
    history: Tuple[Tuple[str, str], ...] = ()   # earlier (person, robot) turns of a chat, oldest first
    temperature: Optional[float] = None         # None: the client's own

    @property
    def fast(self) -> bool:
        """Short jobs go to the small, fast model (answer-v1's parse of a question, overviews, narration); questions,
        their readings (answer-v2) and greetings to the larger one."""
        return self.kind in ("parse", "overview", "narration")

    def complete(self, llm, narrator, on_sentence=None):
        """``(text, latency_s, model, completion)`` of this request: its fixed wording at once (no model; completion
        None), else the reply of the model it goes to, with its history and temperature.  One dispatch for the robot
        and the offline replay."""
        if self.text:
            return self.text, 0.0, "", None
        client = narrator if self.fast else llm
        completion = client.chat(self.system, self.user, self.max_tokens, self.schema, self.history, self.temperature,
                                 on_sentence=on_sentence)
        return completion.text, completion.latency_s, client.model, completion


@dataclass
class Utterance:
    kind: str
    text: str
    refs: List[str]
    question: str = ""
    latency_s: float = 0.0
    stamp: float = 0.0


# The request kinds of an answering engine's first look at a question (answer-v1: "parse", answer-v2: "read"): a
# search may follow, and the answer comes after.
READING_KINDS = frozenset({"parse", "read"})


class AnswerEngine:
    """How the brain answers a question about particular objects: one engine per version (:mod:`answering`).  The
    brain holds the question (``Brain._question``) and the search (``Brain._search``, ``Brain._search_result``);
    the engine holds what it made of the question."""
    name = ""                     # the engine's version, e.g. "answer-v2"
    title = ""
    reference = ""                # the paper (or the engineering) behind it
    first_kind = ""               # the kind of its first request about a question (one of READING_KINDS)

    def __init__(self, brain: "Brain") -> None:
        self.brain = brain

    def begin(self, question: str, now: float) -> Optional[Request]:
        """A new question: the first request about it (its answer when it needs no other), or None while a search
        it asked for runs."""
        raise NotImplementedError

    def waiting(self) -> bool:
        """The answer cannot be asked yet: the reply to :meth:`begin`'s request or a search is outstanding."""
        raise NotImplementedError

    def answer(self, now: float) -> Request:
        """The answer request for the question being answered."""
        raise NotImplementedError

    def take(self, request: Request, text: str) -> Optional[str]:
        """The model's reply to the first request; what to say when it is unusable (the question is then dropped),
        None otherwise."""
        raise NotImplementedError

    def reset(self) -> None:
        """Forget the question."""


@dataclass
class _Candidate:
    score: float
    stamp: float
    lines: List[str]
    refs: List[str]
    keys: List[Tuple]
    text: str = ""                # said as it is (see Request.text)


def speech_end_lost(since: Optional[float], now: float) -> bool:
    """A person has been "speaking" since ``since`` with no end reported for longer than any utterance lasts: the
    end was lost (the speech recogniser died, a message went missing), and the robot must not stay silent for good."""
    return since is not None and now - since > PERSON_SPEAKING_MAX_S


@dataclass
class Brain:
    memory: SceneMemory = field(default_factory=SceneMemory)
    episodic: EpisodicMemory = field(default_factory=EpisodicMemory)
    min_gap_s: float = 2.5
    greeting_after_s: float = 2.0
    event_ttl_s: float = 6.0
    idle_after_s: float = 6.0
    max_objects: int = 7
    overview_change: float = 0.5      # share of the view that must be new for another overview
    overview_min_objects: int = 2
    watch_s: float = 90.0             # how long an unanswered "is there a ...?" stays on the watch list
    certain_share: float = 0.6        # below this share of the evidence, say what else an object could be
    vocabulary: Sequence[str] = ()    # common object names, for matching (and correcting) question words
    profile: Optional[Any] = None     # what the robot was told at this site (onboarding.Profile): objects to watch
    narration: str = "full"           # full | quiet (speaks on activation, when asked and on meaningful change)
    clock: Any = datetime.now         # local wall-clock time, told to small talk
    names: Dict[str, str] = field(default_factory=dict)   # a name people use -> the detector label it means, matched
    #                                                       by meaning on the perception side ("": it has none)
    objects: Optional[Any] = None     # the object map of the place the robot is in (cognitus_spatial.object_map),
    #                                   fed only while it knows which place that is (the node sets it) ...
    objects_since: float = -math.inf  # ... with frames taken since (one in flight from before has the old frame)
    labels: Sequence[str] = ()        # the detector's labels (perception), which a question's words are matched to
    answer_engine: Optional[str] = None   # the answering engine (:mod:`answering`; None: the latest)
    depth_noise: Optional[Tuple[float, float]] = None   # the camera's measured depth noise law (answer-v1's tie band)

    def __post_init__(self):
        self._candidates: List[_Candidate] = []
        self._questions: Deque[Tuple[str, float]] = deque()
        self._said: Set[Tuple] = set()
        self._history: Deque[str] = deque(maxlen=3)
        self._start: Optional[float] = None
        self._greeted = False
        self._last_spoke = -math.inf
        self._last_event = -math.inf
        self._changes_said: Dict[Tuple[str, int], float] = {}   # (place, object id) -> when a change of it was said
        self._person_until = -math.inf
        self._overview_names: Set[str] = set()
        self._summarised = False                   # quiet: the one overview after the greeting has been given
        self._replies: Deque[str] = deque()         # fixed replies to say before anything else ("I'm listening.")
        self._silent_since: Optional[float] = None  # the live camera has delivered no view since then
        self._chats: Deque[str] = deque()           # small talk waiting for a reply
        self._moves: Deque[Tuple[str, float]] = deque()   # requests to move waiting for the command parse, and when
        self._move_asked_at = 0.0                   # when the request being parsed was asked
        self._move_said = ""                        # and its words
        self.motion_ready = False                   # the motion governor runs and is enabled (stage 3)
        self.motion_limits = None                   # cognitus_motion.commands.MotionLimits of the robot (None: no
                                                    # robot known, the defaults)
        self.pose: Optional[Tuple[float, float, float]] = None   # the robot's x, y, yaw in the map, when known
        self._poses: Deque[Tuple[float, Tuple[float, float, float]]] = deque(maxlen=POSES_KEPT)   # (stamp, pose)
        self.plans: Deque[Any] = deque()            # validated motion plans for the mission manager
        self._stops = 0                             # stops so far: a command parsed before the last one is void
        self._move_asked_at_stop = 0                # the stop count when the running command parse was asked
        self._chat_log: Deque[Tuple[str, str]] = deque(maxlen=3)   # the last small-talk turns, for a natural reply
        self._question: Optional[str] = None       # question being answered
        self._search: Optional[List[str]] = None   # its words waiting for a search
        self._search_result: Optional[SearchResult] = None
        self.colours = ColourPool()                # every confirmed track's colour names over its lit frames
        self._against: Set[Triple] = set()         # kept relations the evidence held against (tracks), at any time
        self._watch: Dict[str, Tuple[float, str]] = {}  # label -> (asked at, question)
        self._extended: Dict[str, float] = {}          # name -> when its open span was last written out
        self._vocabulary = set(self.vocabulary)
        from .answering import answer_engine     # the engines are built on this module
        self.answers: AnswerEngine = answer_engine(self.answer_engine)(self)
        self.use_profile(self.profile)

    def use_profile(self, profile: Optional[Any]) -> None:
        """What the robot was told at this site (an ``onboarding.Profile``): its objects of interest join the
        vocabulary, are watched for permanently and join the facts of answers."""
        self.profile = profile
        if profile is not None:
            self._vocabulary.update(profile.objects)

    # ------------------------------------------------------------ inputs
    def observe(self, frame: SceneFrame) -> List[SceneEvent]:
        if self._start is None:
            self._start = frame.stamp
        if self.objects is not None:                # what the place's map keeps is weighed as well (it may end)
            self.memory.watch(self.objects.open_relations())
        events = self.memory.update(frame)
        self._against.update(t for t in (kept(*t) for t in self.memory.refuted_relations()) if t is not None)
        for obj in frame.objects:
            if obj.confirmed and obj.track_id is not None and obj.colour_names:
                self.colours.add(obj.track_id, obj.colour_names)
        for ev in events:
            self._record(ev)
            cand = self._candidate_for(ev)
            if cand is not None:
                self._candidates.append(cand)
                self._last_event = ev.stamp
        self._observe_objects(frame)
        self._prune_candidates(frame.stamp)       # also while the robot cannot speak (a person talking, no model)
        self._extend_spans(frame.stamp)
        self.episodic.flush()                      # one write for the whole update
        return events

    def _observe_objects(self, frame: SceneFrame) -> None:
        """The object map with this frame (a live frame with the camera's pose in the map): the changes it notices
        are remembered, and those of objects it knows well (gone, moved, another one in its place) are said."""
        if self.objects is None or frame.camera_pose is None or frame.stamp < self.objects_since:
            return
        stable = [(a.track_id, label, b.track_id) for a, label, b, _ in self.memory.stable_relations()]
        events = self.objects.observe(frame, self.episodic.store.wall(), stable, self.memory.camera_height,
                                      self.episodic.clock_ok(), self.memory.refuted_relations())
        for ev in events:
            obj = self.objects.objects.get(ev.id)
            if obj is None or ev.kind == "new" or not obj.name:     # nothing is said of an object not named
                continue
            said, remembered = object_facts.change_sentences(ev.kind, obj, self.objects)
            self.episodic.record(frame.stamp, ev.kind, remembered, subject=object_facts.target_name(obj),
                                 label=obj.label)
            ago = frame.stamp - self._changes_said.get((self.objects.place, ev.id), -math.inf)
            if said and obj.sightings >= self.objects.config.established and ago >= CHANGE_REPEAT_S:
                self._changes_said[(self.objects.place, ev.id)] = frame.stamp   # once, not each time it flickers
                key = ("change", self.objects.place, ev.kind, ev.id, round(frame.stamp, 3))
                self._candidates.append(_Candidate(3.0, frame.stamp, [], [], [key], text=said))
                self._last_event = frame.stamp

    def _extend_spans(self, now: float) -> None:
        """Spans still in view are written out every :data:`SPAN_EXTEND_S`, so a crash loses little of them."""
        for rec in self.memory.open_spans():
            if rec.visible and now - self._extended.get(rec.name, rec.span_start) >= SPAN_EXTEND_S:
                self.episodic.extend(rec.name, "seen", rec.last_seen)
                self._extended[rec.name] = now

    def close(self) -> None:
        """The session ends (a new world, sleep, forget): the spans still open end where each object was last
        seen, and everything queued is written."""
        for rec in self.memory.open_spans():
            self.episodic.extend(rec.name, "seen", rec.last_seen)
        self.episodic.flush()

    def _prune_candidates(self, now: float) -> None:
        """Drop what was said already and news that went stale (news of a found object waits while it is in view)."""
        self._candidates = [c for c in self._candidates if not set(c.keys) <= self._said and (
            now - c.stamp <= self.event_ttl_s
            or (c.score >= URGENT and self._still_visible(c.refs)))]

    def person_speaking(self, until: float) -> None:
        """A person is talking until ``until`` (``math.inf`` while it is not yet known)."""
        self._person_until = until

    def ask(self, question: str, stamp: float) -> str:
        """Queue a question; returns it as understood, with misheard object names matched."""
        seen = self._known_labels()
        question = match_names(question.strip(), seen + sorted(self._vocabulary - set(seen)), seen)
        if question:
            self._questions.append((question, stamp))
            self.episodic.record(stamp, "question", f"Someone asked: {question}")
            self.episodic.flush()
        return question

    def note(self, said: str, stamp: float) -> str:
        """Brain v2: a sentence said to the robot, with misheard object names matched (as :meth:`ask`), remembered
        as asked; the language model, not a queue here, decides what it is."""
        seen = self._known_labels()
        said = match_names(said.strip(), seen + sorted(self._vocabulary - set(seen)), seen)
        if said:
            self.episodic.record(stamp, "question", f"Someone asked: {said}")
            self.episodic.flush()
        return said

    def context(self) -> str:
        """Brain v2: what the robot measures right now, for every turn of the conversation: the objects in view (and
        a moment ago) with their distance and direction, and what it was told at this site."""
        if self._silent_since is not None:
            return "No new view is reaching me right now, so I cannot see anything."
        facts = scene_facts(self.memory, max_objects=6, max_recent=2, with_relations=False)
        impression = self._place_impression()
        room = f"\n{impression}" if impression else ""
        return (f"WHAT I SEE NOW (measured; only what is in view right now: for anything else, for counts, "
                f"searches and the past, use your tools):\n{facts}{room}{self._told()}")

    def remember_said(self, text: str, stamp: float) -> None:
        """Brain v2: a sentence of a reply that sounded, remembered (for the quiet gap and the episodic memory)."""
        self._history.append(text)
        self._last_spoke = stamp
        self.episodic.record(stamp, "utterance", text)
        self.episodic.flush()

    def camera_silent(self, since: float, started: bool = True, camera_on: bool = False) -> None:
        """No view of the live camera has been measured since ``since`` (``started``: one had been before; otherwise
        none since it was switched on; ``camera_on``: the camera still sends pictures, perception takes none): the
        robot says so once, answers that it cannot see, and volunteers nothing about a view it no longer has."""
        if self._silent_since is None:
            self._silent_since = since
            self._replies.append("My camera is on, but I've stopped taking in its pictures." if camera_on else
                                 "My camera has stopped sending me pictures." if started else
                                 "My camera hasn't sent me any pictures since it was switched on.")

    def view_lost(self) -> str:
        """Brain v2: what the tools answer while the live camera delivers no view ("" while it does)."""
        return CAMERA_SILENT if self._silent_since is not None else ""

    def camera_back(self) -> None:
        self._silent_since = None

    def reply(self, text: str) -> None:
        """Say ``text`` as it is, before anything else (an acknowledgement such as "I'm listening.")."""
        self._replies.append(text)

    def replies(self) -> List[str]:
        """The sentences in fixed words still waiting to be said."""
        return list(self._replies)

    def spoken_to(self) -> None:
        """The people here have been spoken to already (a voice wake's reply, in the world before): no hello."""
        self._greeted = True

    def move(self, text: str, stamp: float) -> None:
        """A spoken request to move: parsed into the fixed command set, validated, then planned or refused (spoken
        either way).  Without a running, enabled motion governor the robot says so and nothing else happens."""
        self.episodic.record(stamp, "chat", f"Someone asked me to move: {text.strip()}")
        self.episodic.flush()
        if not self.motion_ready:
            self._replies.append("I can't move right now: my wheels are switched off.")
            return
        self._moves.append((text.strip(), stamp))

    def stop_motion(self) -> None:
        """A stop (spoken or the Console's): requests waiting, plans not sent and the command being parsed are void;
        only a request made after it may move the robot again."""
        self._stops += 1
        self._moves.clear()
        self.plans.clear()

    @property
    def stops(self) -> int:
        """Stops so far: a request taken before the latest one never moves the robot (:meth:`plan_motion`)."""
        return self._stops

    def note_pose(self, stamp: float, pose: Optional[Tuple[float, float, float]]) -> None:
        """The robot's pose in the map at ``stamp`` (the scene clock: the live camera's frames' stamps), or None while
        it is not known; the recent ones are kept for :meth:`pose_at`."""
        self.pose = pose
        if pose is not None:
            self._poses.append((stamp, pose))

    def forget_poses(self) -> None:
        """The map's frame moved (a place recognised): the poses kept are in a frame that is gone."""
        self._poses.clear()

    def pose_at(self, stamp: float) -> Optional[Tuple[float, float, float]]:
        """Where the robot was at ``stamp``, between the poses kept on either side of it (a turn at a steady rate is
        followed exactly), or None when the poses kept do not reach it."""
        before = next((p for p in reversed(self._poses) if p[0] <= stamp), None)
        after = next((p for p in self._poses if p[0] >= stamp), None)
        if before is None or after is None:
            return None
        (t0, a), (t1, b) = before, after
        k = 0.0 if t1 <= t0 else (stamp - t0) / (t1 - t0)
        turn = math.atan2(math.sin(b[2] - a[2]), math.cos(b[2] - a[2]))
        return a[0] + k * (b[0] - a[0]), a[1] + k * (b[1] - a[1]), a[2] + k * turn

    def _motion_targets(self, name: str) -> List[Any]:
        """What the memory knows of the objects ``name`` names, in view first, for :func:`commands.validate`; each
        with the categories of its label and of the person's word (a person or an animal is never approached
        closely, whatever it is called)."""
        from cognitus_motion.commands import Target
        now = self.memory.stamp
        kinds = vocabulary().kinds
        records = named(self.memory.visible() + self._recently_seen(), self._name_of(name))
        measured = lambda r: r.has_position and r.distance_ok   # noqa: E731  (range and bearing of one moment)
        targets = [Target(r.name, name, r.visible, max(0.0, now - r.last_seen),
                          r.distance if measured(r) else math.nan,
                          r.range_bearing_deg if measured(r) else r.bearing_deg,
                          tuple(r.world[:2]) if r.world is not None else None,
                          tuple(dict.fromkeys(kinds(r.label) + kinds(name))),
                          self.pose_at(r.measured_at)) for r in records]
        wall = self.episodic.store.wall()
        for obj in object_facts.choose(self._mapped(name, gone=False), self.pose):     # where the map has them
            targets.append(Target(object_facts.target_name(obj), name, False, max(0.0, wall - obj.last_seen),
                                  math.nan, math.nan, (float(obj.position[0]), float(obj.position[1])),
                                  tuple(dict.fromkeys(kinds(obj.label) + kinds(name)))))
        return targets

    def _changes(self) -> List[_Candidate]:
        """The changes of the object map waiting to be said."""
        return [c for c in self._candidates if any(k[0] == "change" for k in c.keys)]

    def _mapped(self, name: str, gone: bool = True) -> List[Any]:
        """The records of the place's object map that ``name`` names, by the vocabulary as the scene memory is
        searched ("sofa" names the couch; :func:`named_labels`); none without a map."""
        if self.objects is None:
            return []
        records = [o for o in self.objects.objects.values() if gone or not o.gone]
        labels = list(dict.fromkeys(label for o in records for label in (o.label, *o.alternatives)))
        hits = set(named_labels(self._name_of(name), labels))
        return [o for o in records if o.label in hits or any(a in hits for a in o.alternatives)]

    def _recently_seen(self) -> List[ObjectRecord]:
        """The scene memory's objects seen a moment ago, but none the object map has since found gone."""
        if self.objects is None:
            return self.memory.recently_seen()
        gone = {track for track, oid in self.objects.links.items()
                if oid in self.objects.objects and self.objects.objects[oid].gone}
        return [r for r in self.memory.recently_seen() if r.track_id not in gone]

    def _motion_finished(self, text: str) -> None:
        """The model's command: validated against the memory, then planned (handed to the mission manager) or
        refused."""
        if self._move_asked_at_stop != self._stops:
            return                                  # asked before a stop: never acted on
        try:
            reply = json.loads(text)
        except ValueError:
            reply = {}
        self._replies.append(self.plan_motion(reply if isinstance(reply, dict) else {}, self._move_asked_at,
                                              said=self._move_said))

    def plan_motion(self, reply: Dict[str, Any], asked_at: float, asked_at_stop: Optional[int] = None,
                    said: Optional[str] = None) -> str:
        """A command of the fixed set (``cognitus_motion.commands``) validated against what was measured, then
        planned (handed to the mission manager through :attr:`plans`) or refused; returns what the robot says.
        ``asked_at``: when the person asked (s), which the plan carries: a stop latched after it holds over it in the
        governor and the mission manager, wherever it was pressed.  ``asked_at_stop``: :attr:`stops` when the person
        asked; a stop since then voids the command here already (the language model takes seconds to decide, and a
        stop meanwhile must hold).  ``said``: the person's words (a distance they do not name is not taken)."""
        from dataclasses import replace

        from cognitus_motion.commands import MotionLimits, Plan, parse, validate
        if asked_at_stop is not None and asked_at_stop != self._stops:
            return HOLDING_STILL
        command = parse(reply, said)
        if command is None:
            return "Sorry, I didn't get how you want me to move."
        targets = self._motion_targets(command.target) if command.target else []
        if command.kind in ("approach", "go_to", "turn_toward") and command.target and not targets \
                and self._mapped(command.target):          # the map knows it only as gone
            return (f"The {command.target} wasn't where I last saw it when I looked there, so I don't know where it "
                    "is now.")
        outcome = validate(command, targets, self.motion_limits or MotionLimits(), pose=self.pose)
        if isinstance(outcome, Plan):
            self.plans.append(replace(outcome, asked_at=float(asked_at)))
        return outcome.said

    def motion_target(self, name: str) -> Tuple[Optional[float], bool]:
        """The object a motion command for ``name`` would go to (the first of :meth:`_motion_targets`, as
        ``commands.validate`` takes it): how far it is, by what was measured or by the map and the robot's pose (None
        when neither tells), and whether it is in view."""
        targets = self._motion_targets(name)
        if not targets:
            return None, False
        t = targets[0]
        if math.isfinite(t.range_m):
            return t.range_m, t.visible
        if self.pose is not None and t.world is not None:
            return math.hypot(t.world[0] - self.pose[0], t.world[1] - self.pose[1]), t.visible
        return None, t.visible

    def chat(self, text: str, stamp: float) -> None:
        """Queue small talk: answered briefly, never with anything about the surroundings."""
        self._chats.append(text.strip())
        self.episodic.record(stamp, "chat", f"Someone said: {text.strip()}")
        self.episodic.flush()

    # ----------------------------------------------------------- decision
    def next_reply(self) -> Optional[Request]:
        """The next sentence in fixed words waiting to be said (it needs no language model), or ``None``."""
        if self._replies:
            return Request("reply", "", [], max_tokens=0, text=self._replies.popleft())
        return None

    def next_request(self, now: float) -> Optional[Request]:
        """The next thing worth asking the language model, or ``None``.

        Call only while the robot is neither speaking nor waiting for the model.
        """
        reply = self.next_reply()
        if reply is not None:
            return reply
        if self._moves:
            from cognitus_motion.commands import SCHEMA
            said, self._move_asked_at = self._moves.popleft()
            self._move_said = said
            self._move_asked_at_stop = self._stops
            return Request("move", f"Request: {said}", [], max_tokens=60, question=said, system=MOTION_PROMPT,
                           schema=SCHEMA)
        if self._question is None and not self._questions and self._chats:
            said = self._chats.popleft()
            return Request("chat", f"(It is {spoken_time(self.clock())}.)\n{said}", [], max_tokens=60,
                           question=said, system=CHAT_PROMPT, history=tuple(self._chat_log), temperature=0.7)
        if self._question is not None:
            if self.answers.waiting():
                return None                         # waiting for the model's first reply or the perception side
            return self.answers.answer(now)
        if self._questions:
            question, _ = self._questions.popleft()
            if self._silent_since is not None:      # no view to decide over: nothing to read
                text = (f"No new view has reached me for {max(0.0, now - self._silent_since):.0f} seconds, so I "
                        "can't tell what is around me right now.")
                return Request("answer", "", [], max_tokens=0, question=question, text=text)
            self._question, self._search, self._search_result = question, None, None
            return self.answers.begin(question, now)
        if now < self._person_until or self._silent_since is not None:
            return None
        if self._start is None or not (self.memory.visible() or self._changes()):
            return None                             # nothing to talk about (a change: its place was just seen)
        if not self._greeted:
            if now - self._start < self.greeting_after_s:
                return None
            self._greeted = True
            return self._greeting_request()
        if now - self._last_spoke < self.min_gap_s:
            return None
        self._prune_candidates(now)
        urgent = [c for c in self._candidates if c.score >= URGENT]
        if urgent:
            self._candidates.remove(urgent[0])
            return self._narration_request(urgent[0])
        if self.narration == "quiet":
            if not self._summarised:
                self._summarised = True
                return self._overview_request(force=True)
            meaningful = [c for c in self._candidates if any(k[0] in ("place", "change") for k in c.keys)]
            if meaningful:
                self._candidates.remove(meaningful[-1])
                return self._narration_request(meaningful[-1])
            return None
        overview = self._overview_request()
        if overview is not None:
            return overview
        if self._candidates:
            best = max(self._candidates, key=lambda c: (c.score, c.stamp))
            self._candidates.remove(best)
            return self._narration_request(best)
        if now - max(self._last_event, self._last_spoke) >= self.idle_after_s:
            idle = self._idle_candidate()
            if idle is not None:
                return self._narration_request(idle)
        return None

    def first_sentence(self, request: Request, sentence: str) -> Optional[Utterance]:
        """The first sentence of an answer or a chat reply still being generated, as it will be said, so speech
        can start before the rest is written; None for every other kind.  Nothing is recorded until :meth:`finish`
        has the whole reply."""
        if request.kind not in ("answer", "chat") or self._silent_since is not None:
            return None
        text = clean_reply(sentence, max_sentences=1)
        text = (re.sub(r"^(?:you|cog|cognitus)\s*:\s*", "", text, flags=re.I) if request.kind == "chat"
                else first_person(text))
        if not text:
            return None
        refs = (request.refs or self._refs_in(text, request.question)) if request.kind == "answer" else []
        return Utterance(request.kind, text, refs, request.question, 0.0, 0.0)

    def finish(self, request: Request, text: str, latency_s: float, stamp: float,
               spoken: str = "") -> Optional[Utterance]:
        """The reply to ``request`` is complete.  ``spoken``: the first sentence already said
        (:meth:`first_sentence`); the utterance returned then holds only the rest (None when nothing is left), while
        the whole reply is what the robot remembers having said."""
        if request.kind == "move":
            self._motion_finished(text)
            return None
        if request.kind in READING_KINDS:
            failed = self.answers.take(request, text)
            if failed:                          # no usable reply: asked again, never guessed
                self._question = None
                self._replies.append(failed)
            return None
        if request.kind == "answer":
            self._question = None
        text = clean_reply(text, max_sentences=1 if request.kind in NARRATIVE else 2)
        if request.kind == "chat":
            text = re.sub(r"^(?:you|cog|cognitus)\s*:\s*", "", text, flags=re.I)   # the example format, copied
            if text:
                self._chat_log.append((request.question, text))
        else:
            text = first_person(text)        # "nice to hear from you" in a chat stays as it is
        if not text:
            return None
        if request.kind in NARRATIVE and (stamp < self._person_until or self.answering
                                          or (request.kind == "narration" and not self._still_visible(request.refs))
                                          or (not request.text and any(similar(text, said) for said in self._history))):
            self._last_spoke = stamp     # a wasted attempt still costs a quiet gap before the next
            return None
        if request.kind == "overview":
            still = [self.memory.find(n).name for n in request.refs if self._still_visible([n])]
            if len(still) * 2 < len(request.refs):
                return None                     # the camera has already moved on
            request.refs = still
        refs = request.refs if request.kind in ("chat", "reply") else (
            request.refs or self._refs_in(text, request.question))
        self._history.append(text)
        self._last_spoke = stamp
        self.episodic.record(stamp, "utterance", text)
        self.episodic.flush()
        if spoken:
            rest = text[len(spoken):] if text.startswith(spoken) else " ".join(re.split(r"(?<=[.!?])\s+", text)[1:])
            text = rest.strip()
            if not text:
                return None
        return Utterance(request.kind, text, refs, request.question, latency_s, stamp)

    def abandon(self, request: Request) -> None:
        """The model failed on ``request``; give up on it instead of retrying forever."""
        if request.kind in READING_KINDS or request.kind == "answer":
            self._question, self._search, self._search_result = None, None, None
            self.answers.reset()
        if request.kind == "move":
            self._replies.append("Sorry, I couldn't work out how to move just now.")

    def person_is_speaking(self, now: float) -> bool:
        return now < self._person_until

    @property
    def answering(self) -> bool:
        """A question is waiting or being answered."""
        return self._question is not None or bool(self._questions) or bool(self._chats)

    def pending_search(self) -> Optional[List[str]]:
        """The words the perception side should search for before the decision, if any."""
        return self._search

    def search_done(self, result: SearchResult) -> None:
        """The perception side searched for the words; it also tells the labels each word means, the closest kept
        for the robot's memory of what it saw before (the detector's name may differ from the person's)."""
        self._search_result = result
        self._search = None
        self.names_matched({q: labels[0] for q, labels in result.matched.items() if labels})

    def names_to_match(self) -> List[str]:
        """The names watched for (onboarding) that the perception side has not matched to the detector's labels
        yet; once matched, a watched "tv" is the detector's "television"."""
        objects = self.profile.objects if self.profile is not None else []
        return [o.lower() for o in objects if o.lower() not in self.names]

    def names_matched(self, matched: Dict[str, str]) -> None:
        """The labels the perception side matched names to ("" for a name it has no label for)."""
        self.names.update({name.lower(): label for name, label in matched.items()})

    def spoke_until(self, stamp: float) -> None:
        """Speech playback ended at ``stamp``; the quiet gap counts from here."""
        self._last_spoke = max(self._last_spoke, stamp)

    # ----------------------------------------------------------- requests
    def _facts(self, short: bool = False) -> str:
        if short:
            return scene_facts(self.memory, max_objects=4, max_recent=0, with_relations=False)
        return scene_facts(self.memory, max_objects=self.max_objects)

    def _told(self) -> str:
        """The profile's lines for a fact block (empty without a profile)."""
        if self.profile is None:
            return ""
        return "".join(f"\n{line}" for line in self.profile.facts())

    def _place_impression(self) -> Optional[str]:
        """The place estimate as an impression ("This looks like a kitchen to me."); None while it is too weak.
        Fixed wording: a small language model turns "looks like a kitchen" into "I'm in a kitchen"."""
        place = self.memory.place
        if not place.current or place.certainty < 0.4:
            return None
        if place.certainty >= 0.7:
            return f"This looks like {article(place.current)} to me."
        return f"This might be {article(place.current)}."

    def _greeting_request(self) -> Request:
        """Hello and the place estimate as an impression; fixed wording, so nothing is said as a fact that was
        not measured."""
        self._overview_names = {r.name for r in self.memory.visible()}
        words = ["Hello!", self._place_impression() or "Let me have a look around."]
        return Request("greeting", "", [], max_tokens=0, text=" ".join(words))

    def _overview_request(self, force: bool = False) -> Optional[Request]:
        """Describe the view when the camera has reached a new part of the scene (``force``: now)."""
        in_view = [r for r in self.memory.visible() if r.has_position or is_person(r)]
        names = {r.name for r in in_view}
        if len(names) < self.overview_min_objects:
            return None
        seen_before = len(names & self._overview_names) / len(names)
        if seen_before > 1.0 - self.overview_change and not force:
            return None
        self._overview_names = names
        self._said.update(("object", n) for n in names)
        main = in_view[:4]
        user = (f"SCENE FACTS:\n{self._facts(short=True)}\n\nThe camera has turned to a new part of the room. "
                "In ONE sentence of at most 25 words, tell the people around you what is in front of you now: "
                "name the two to four most important objects from the facts with their rough distance and "
                "direction, in one natural sentence. Do not describe relations between them yet. Shape of the "
                "sentence: 'In front of me there's a <object> about <distance> away, with a <object> on my "
                "<left/right> and a <object> further back.'")
        return Request("overview", user, [r.name for r in main], max_tokens=56)

    def _narration_request(self, cand: _Candidate) -> Request:
        self._said.update(cand.keys)
        if cand.text:
            return Request("narration", "", cand.refs, max_tokens=0, text=cand.text)
        recent = " | ".join(self._history) or "nothing yet"
        new = "\n".join(f"- {line}" for line in cand.lines)
        user = (f"SCENE FACTS:\n{self._facts(short=True)}\n\nNEW OBSERVATION:\n{new}\n\nYou recently said: {recent}\n"
                "In ONE natural sentence of at most 20 words, tell the people around you about the new "
                "observation. Include the distance or the spatial relation. Do not repeat what you recently "
                "said. Shape of the sentence: 'The <object> is <relation> the <object>, about <distance> from me.'")
        return Request("narration", user, cand.refs, max_tokens=48)

    # ---------------------------------------------------------- candidates
    def _candidate_for(self, ev: SceneEvent) -> Optional[_Candidate]:
        objects = {r.name: r for r in self.memory.objects.values()}
        if ev.kind in ("appeared", "relabelled") and ev.subject in objects:
            watched = self._watch_hit(objects[ev.subject], ev.stamp) or self._interest_hit(objects[ev.subject],
                                                                                          ev.stamp)
            if watched is not None:
                return watched
        if ev.kind == "appeared":
            rec = objects.get(ev.subject)
            if rec is None or (not rec.has_position and not is_person(rec)):
                return None
            if ("object", rec.name) in self._said:
                return None
            score = 2.0 + (1.5 if is_person(rec) else 0.0) + (0.5 if rec.distance < 2.0 else 0.0)
            return _Candidate(score, ev.stamp, [f"{self._describe(rec)} (just came into view)"],
                              [rec.name], [("object", rec.name)])
        if ev.kind == "relation":
            a, b = objects.get(ev.subject), objects.get(ev.obj)
            if a is None or b is None or not is_informative(a, ev.relation, b):
                return None
            spoken = voiced(self.memory, a, ev.relation, b)
            if spoken is None:
                return None
            score = 3.0 + (1.0 if ev.relation in ("on", "attached_to", "occludes") else 0.0)
            return _Candidate(score, ev.stamp, [relation_sentence(a, spoken, b, self._attrs(a, ev.relation, b)),
                                                self._describe(a), self._describe(b)],
                              [a.name, b.name], [("relation", a.name, ev.relation, b.name),
                                                 ("object", a.name), ("object", b.name)])
        if ev.kind == "place":
            impression = self._place_impression()
            if impression is None or ("place", ev.subject) in self._said:
                return None
            return _Candidate(2.5, ev.stamp, [], [], [("place", ev.subject)], text=impression)
        return None

    def _watch_hit(self, rec: ObjectRecord, stamp: float) -> Optional[_Candidate]:
        """A watched-for object came into view: say so before anything else."""
        self._watch = {k: v for k, v in self._watch.items() if stamp - v[0] <= self.watch_s}
        key = next((k for k in self._watch if named([rec], k)), None)
        if key is None:
            return None
        asked_at, question = self._watch.pop(key)
        nearest = sorted((o for o in self.memory.visible() if o is not rec and o.has_position),
                         key=lambda o: _gap(o, rec))[:2]
        lines = [f"Someone asked '{question}' {stamp - asked_at:.0f} s ago and you had not seen one. "
                 f"It has just come into view: {self._describe(rec)}"]
        lines += [f"near it: {self._describe(o)}" for o in nearest]
        return _Candidate(URGENT, stamp, lines, [rec.name], [("found", rec.name)])

    def _interest_hit(self, rec: ObjectRecord, stamp: float) -> Optional[_Candidate]:
        """An object the person asked the robot to keep an eye out for came into view: said once per object."""
        if self.profile is None or not self.profile.objects or ("interest", rec.name) in self._said:
            return None
        wanted = next((o for o in self.profile.objects if named([rec], self._name_of(o))), None)
        if wanted is None:
            return None
        nearest = sorted((o for o in self.memory.visible() if o is not rec and o.has_position),
                         key=lambda o: _gap(o, rec))[:2]
        lines = [f"The person asked you to keep an eye out for {wanted}s. One has just come into view: "
                 f"{self._describe(rec)}"]
        lines += [f"near it: {self._describe(o)}" for o in nearest]
        return _Candidate(URGENT, stamp, lines, [rec.name], [("interest", rec.name), ("object", rec.name)])

    def _idle_candidate(self) -> Optional[_Candidate]:
        for a, label, b, attrs in self.memory.stable_relations():
            key = ("relation", a.name, label, b.name)
            if key in self._said or not is_informative(a, label, b) or label in ("left_of", "right_of",
                                                                                  "above", "below"):
                continue
            spoken = voiced(self.memory, a, label, b)
            if spoken is None:
                continue
            return _Candidate(1.0, self.memory.stamp, [relation_sentence(a, spoken, b, attrs)],
                              [a.name, b.name], [key])
        return None

    # -------------------------------------------------------------- memory
    def _record(self, ev: SceneEvent) -> None:
        """Into the episodic memory: spans in view, relabellings, stable relations, the place."""
        if ev.kind == "place":
            self.episodic.record(ev.stamp, "place", f"the place looked like a {ev.subject}", subject=ev.subject)
            return
        rec = self.memory.find(ev.subject)
        if rec is None:
            return
        if ev.kind == "left_view":
            self.episodic.extend(ev.subject, "seen", ev.stamp)      # the span ends where the object was last seen
            self._extended.pop(ev.subject, None)
            return
        if ev.kind == "relabelled":                               # the span goes on under the new name
            self.episodic.extend(ev.obj, "seen", ev.stamp)
            self.episodic.record(ev.stamp, "relabelled", f"{ev.obj} recognised as {ev.subject}",
                                 subject=ev.subject, label=rec.label, obj=ev.obj)
        if ev.kind in ("appeared", "returned", "relabelled"):
            # where the robot saw it (distance, direction) stays in its own columns: told only within the session
            where = bearing_phrase(rec.bearing_deg) if math.isfinite(rec.bearing_deg) else None
            measured = rec.has_position and rec.distance_ok
            self.episodic.record(ev.stamp, "seen", f"{ev.subject} in view", subject=ev.subject, label=rec.label,
                                 distance=rec.distance if measured else None, bearing=where, end_time=ev.stamp)
            self._extended[ev.subject] = ev.stamp
            return
        if ev.kind == "relation":
            other = self.memory.find(ev.obj)
            if other is None or not is_informative(rec, ev.relation, other):
                return
            spoken = voiced(self.memory, rec, ev.relation, other)
            if spoken is None:
                return                           # not said, so not recalled either
            self.episodic.record(ev.stamp, "relation",
                                 relation_sentence(rec, spoken, other, self._attrs(rec, ev.relation, other)),
                                 subject=ev.subject, label=rec.label, relation=ev.relation, obj=ev.obj)

    def _memory_lines(self, question: str, kinds: Sequence[str] = ()) -> List[str]:
        """What the robot remembers about a question, or about the objects ``kinds`` names: this session and the
        site's earlier sessions within the retention time, each with when it was."""
        stored = self.episodic.labels()
        labels = [label for k in kinds for label in named_labels(self._name_of(k), stored)] \
            or labels_in(question, stored)
        if labels:
            episodes = self.episodic.about_labels(labels, limit=6)
        else:                             # no object name: free-text match over what was seen and said
            episodes = self.episodic.search(re.findall(r"[a-z]+", question.lower()), stop=QUESTION_WORDS)
        return [line for line in (self._episode_line(ep) for ep in episodes) if line]

    def _episode_line(self, ep: Episode) -> Optional[str]:
        here = ep.session == self.episodic.session
        if not here and ep.relation in VIEWER_DEPENDENT:
            return None                   # it held from where the robot stood then
        if ep.kind == "seen":
            end = ep.end_time if ep.end_time is not None else ep.scene_time
            if here:
                said = ago(self.memory.stamp - end)
            else:
                said = when(ep.wall_time + (end - ep.scene_time), ep.clock_ok, self.episodic.store.wall(),
                            self.episodic.clock_ok())
            where = f", {ep.distance:.1f} m {ep.bearing}" if here and ep.distance is not None and ep.bearing else ""
            stayed = f" (in view for {duration(end - ep.scene_time)})" if end - ep.scene_time >= 10 else ""
            return f"- {said}: I saw {ep.subject}{where}{stayed}"
        if ep.kind in ("question", "utterance"):
            return None
        scene_dt = self.memory.stamp - ep.scene_time if here else None
        said = when(ep.wall_time, ep.clock_ok, self.episodic.store.wall(), self.episodic.clock_ok(), scene_dt)
        return f"- {said}: {ep.text}"

    def _describe(self, rec: ObjectRecord, now: Optional[float] = None) -> str:
        return describe_object(rec, now, self.memory.camera_height)

    def _attrs(self, a: ObjectRecord, label: str, b: ObjectRecord) -> Optional[dict]:
        """What the engine measured for the stable relation (a, label, b) (its ``value``), if it is stable."""
        return next((attrs for x, lab, y, attrs in self.memory.stable_relations(visible_only=False)
                     if x is a and lab == label and y is b), None)

    def _recent_labels(self) -> Set[str]:
        """Labels of objects in view or seen recently, with what each could also be."""
        return {label for r in self.memory.visible() + self.memory.recently_seen()
                for label in (r.label, *r.alternatives)}

    def _name_of(self, phrase: str) -> str:
        """How the memory is searched for a spoken phrase: by the phrase itself when the object vocabulary knows it
        (it names a label and its kinds), else by the detector label it was matched to by meaning."""
        return phrase if vocabulary().knows(phrase) else self._label_for(phrase)

    def _label_for(self, phrase: str) -> str:
        """The detector label a spoken phrase names, given the labels of every object remembered and the names
        matched by meaning before."""
        return canonical(phrase, {r.label for r in self.memory.objects.values()} | self._recent_labels(),
                         self.names)

    def known_labels(self) -> List[str]:
        """The labels of what the robot has seen this session, and the names it knows."""
        return list(dict.fromkeys(self._known_labels() + sorted(self._vocabulary)))

    def _known_labels(self) -> List[str]:
        mapped = {o.label for o in self.objects.objects.values()} if self.objects is not None else set()
        return sorted(self._recent_labels() | set(self.episodic.labels()) | mapped)

    def _still_visible(self, names: Sequence[str]) -> bool:
        """Whether the objects called ``names`` (now or before a relabelling) are all in view."""
        records = [self.memory.find(n) for n in names]
        return all(r is not None and r.visible for r in records)

    def _refs_in(self, text: str, question: str) -> List[str]:
        words = (text + " " + question).lower()
        found = []
        for rec in self.memory.visible() + self.memory.recently_seen():
            if any(re.search(rf"\b{re.escape(n)}s?\b", words) for n in (rec.label, vocabulary().spoken(rec.label))) \
                    and rec.name not in found:
                found.append(rec.name)
        return found[:3]


def labels_in(text: str, known: Sequence[str], names: Optional[Dict[str, str]] = None) -> List[str]:
    """Known object labels a question mentions, by their own name (plurals too) or by a name matched to them by
    meaning before (``names``: name -> label)."""
    lowered = text.lower()
    hits = set()
    for label in sorted(set(known), key=len, reverse=True):     # "trash can" first: its "can" is not a can
        pattern = rf"\b{re.escape(label)}(e?s)?\b"
        if re.search(pattern, lowered):
            hits.add(label)
            lowered = re.sub(pattern, " ", lowered)
    known = set(known)
    for name, label in (names or {}).items():
        if label and label in known and re.search(rf"\b{re.escape(name)}(e?s)?\b", lowered):
            hits.add(label)
    return sorted(hits)


def clean_reply(text: str, max_sentences: int) -> str:
    """Strip track numbers and map ids ("#2", "#m3") and markup, keep at most ``max_sentences`` sentences."""
    text = re.sub(r"\s*#m?\d+", "", text)
    text = re.sub(r"[*_`\"]", "", text)
    text = re.sub(r"\s*\(([^)]*)\)", r", \1", text)                 # parentheses do not survive speech
    text = re.sub(r"\b(?:the )?([a-z]+)(?:, (?:the )?\1)+(?:,? and (?:the )?\1)\b", r"several \1s", text)
    text = re.sub(r"\b([a-z]+) and (?:the )?\1\b", r"\1s", text)     # "oven and oven" -> "ovens"
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    text = " ".join(sentences[:max_sentences]).strip()
    if text and text[-1] not in ".!?":
        text += "."
    return text


# objects named only in the plural: their singular names something else ("glass", "scissor")
PLURAL_ONLY = frozenset({"glasses", "sunglasses", "scissors", "pants", "trousers", "jeans", "shorts", "pliers", "tongs",
                         "binoculars", "headphones", "earphones", "goggles", "tweezers", "clothes"})


def singular(phrase: str) -> str:
    """A person's word for an object in the singular, as the vocabulary holds it ("chairs" -> "chair", "batteries"
    -> "battery"); an object named only in the plural stays so ("glasses")."""
    phrase = phrase.strip().lower()
    for article in ("the ", "a ", "an ", "some ", "any ", "my "):
        if phrase.startswith(article):
            phrase = phrase[len(article):]
    if phrase in PLURAL_ONLY or phrase.split(" ")[-1] in PLURAL_ONLY:
        return phrase
    for cut, add in (("ies", "y"), ("es", ""), ("s", "")):
        if phrase.endswith(cut) and not phrase.endswith("ss"):
            stem = phrase[:-len(cut)] + add
            if vocabulary().knows(stem):
                return stem
    return phrase


def canonical(phrase: str, known: Iterable[str] = (), names: Optional[Dict[str, str]] = None) -> str:
    """The detector label a spoken object phrase names: the phrase itself when the detector has used it
    (``known``), else the label the perception side matched it to by meaning (``names``; "" for none), else the
    phrase in the singular."""
    phrase = phrase.lower().strip()
    single = phrase[:-1] if phrase.endswith("s") and not phrase.endswith("ss") else phrase
    known = set(known)
    for candidate in (phrase, single):
        if candidate in known:
            return candidate
    for candidate in (phrase, single):
        if (names or {}).get(candidate):
            return names[candidate]
    return single


def similar(a: str, b: str, threshold: float = 0.6) -> bool:
    """Whether two sentences say nearly the same thing (word-set overlap)."""
    wa, wb = set(re.findall(r"[a-z]+", a.lower())), set(re.findall(r"[a-z]+", b.lower()))
    return bool(wa and wb) and len(wa & wb) / min(len(wa), len(wb)) >= threshold


def spoken_time(moment: datetime) -> str:
    """"Tuesday afternoon, 4:40 pm": the time as a person would say it."""
    part = ("night" if moment.hour < 5 else "morning" if moment.hour < 12 else "afternoon" if moment.hour < 18
            else "evening" if moment.hour < 22 else "night")
    hour = moment.hour % 12 or 12
    return f"{moment.strftime('%A')} {part}, {hour}:{moment.minute:02d} {'am' if moment.hour < 12 else 'pm'}"


def first_person(text: str) -> str:
    """The robot speaks for itself: 'closer to you' means 'closer to me', 'you saw' means 'I saw'."""
    text = re.sub(r"\b(closer to|closest to|away from|nearest to|in front of|ahead of|behind|left of|right of|far from|from) you\b", r"\1 me", text)
    text = re.sub(r"\b(on|to|at) your (left|right|eye level)\b", r"\1 my \2", text)
    text = re.sub(r"\b[Yy]ou (have not|haven't|did not|didn't) (seen|see)\b", r"I \1 \2", text)
    return re.sub(r"\b[Yy]ou (saw|have seen|first saw|last saw|noticed)\b", r"I \1", text)


def _gap(a: ObjectRecord, b: ObjectRecord) -> float:
    d = separation(a, b)
    return d if math.isfinite(d) else 99.0


def is_person(rec: ObjectRecord) -> bool:
    return vocabulary().spoken(rec.label) == "person"


def named_labels(name: str, labels: Sequence[str]) -> List[str]:
    """Those of ``labels`` that ``name`` names (the label itself or its kinds)."""
    hits = vocabulary().match(name, list(labels))
    if hits is None:
        return [label for label in labels if label == name]
    return [label for label, how in hits if how in (SAME, KIND)]


def named(records: Sequence[ObjectRecord], name: str) -> List[ObjectRecord]:
    """Objects ``name`` (a person's word or a label) names, in the order of ``records``: those of that very label
    first, then those of its kind ("table" names a "cocktail table", "sofa" the "couch"; see ``vocabulary.py``).
    A name the vocabulary does not know names only its own label."""
    hits = vocabulary().match(name, list(dict.fromkeys(r.label for r in records)))
    how = dict(hits) if hits is not None else {name.strip().lower(): SAME}
    return sorted((r for r in records if how.get(r.label) in (SAME, KIND)), key=lambda r: how[r.label] != SAME)
