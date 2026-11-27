"""COGNITUS's capabilities as tools (Brain v2): what the robot can look up, recall and do, declared once for the
language model and run through :class:`capabilities.Gate`.

Every tool is built on code that already decides facts: a question about particular objects is answered by the
brain's answering engine (:mod:`answering`; the look-up tool takes the engine's form: ``answer-v2`` reads what the
question takes for granted, searches the recent views, checks every premise and answers from the measured facts alone,
asks which one or says in fixed words what it cannot tell; ``answer-v1`` measures, counts, relates and compares the
objects the model names and the model phrases the result), the episodic memory and the place's object map recall, and
motion goes through
the fixed command set, its validation against what was measured (``cognitus_motion.commands``), the mission manager
and the governor.  A tool reaches the brain only through ``robot.dispatch`` (on the node's executor thread, where the
brain lives) and never moves anything itself.

The tools offered follow the robot: without a mobile base whose governor runs enabled the motion tools are not
offered at all, so the model cannot ask for them; ``confirm`` lists the physical actions the person must say yes to
first (starting to explore, going back to where it started, going to something not in view or
farther than :data:`CONFIRM_BEYOND_M`).
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Sequence

from cognitus_spatial import SearchResult
from cognitus_spatial.language import scene_facts

from .answer_v1 import Asked, Lookup
from .answer_v2 import NOT_READ, read_reply
from .answering import LATEST_ANSWER
from .brain import Brain, Request, clean_reply, first_person, singular
from .capabilities import PHYSICAL, READ, TALK, Registry, Tool, ToolResult

CONFIRM_BEYOND_M = 3.0          # a "go to" farther than this, or to something out of view, is asked first
ASKS = ("where", "exists", "count", "around", "compare", "describe")      # answer-v1's look-up arguments
RELATIONS = ("on", "near", "in_front_of", "behind", "left_of", "right_of")


class Robot:
    """What the tools need from the robot, implemented by the brain's node (and by a fake in tests):

    * ``dispatch(fn)``: run ``fn(brain)`` where the brain lives and return its result;
    * ``search(phrases)``: search the recent views for ``phrases`` (blocking, with a timeout) -> ``SearchResult``;
    * ``ask(request)``: the reply of the conversation's language model to a brain's ``Request`` (blocking);
    * ``motion_ready()``: a mobile base's governor runs enabled and its navigation is ready; ``active()``: the robot
      was activated;
    * ``stop()``: stop all motion now (the governor's latch);
    * ``end_conversation()``: the conversation window closes;
    * ``sleep()``: the robot goes to sleep once its reply has been said (as after the Sleep button);
    * ``place()``: what the robot knows of where it is (dict);
    * ``said_last``: the person's sentence being answered;
    * ``asked_at_stop``: the brain's stop count when that turn began (:attr:`Brain.stops`): a stop since voids the
      turn's motion, however long the model took to ask for it;
    * ``asked_at``: when the person asked (s, ROS time: the end of their sentence), carried by the turn's plans, so a
      stop latched after it holds over them wherever it was pressed (the Console, the stop model).
    """

    said_last: str = ""
    asked_at_stop: Optional[int] = None
    asked_at: float = 0.0

    def dispatch(self, fn: Callable[[Brain], Any]) -> Any:
        raise NotImplementedError

    def search(self, phrases: Sequence[str]) -> SearchResult:
        raise NotImplementedError

    def ask(self, request: Request) -> str:
        raise NotImplementedError

    def motion_ready(self) -> bool:
        return False

    def active(self) -> bool:
        return False

    def stop(self) -> None:
        raise NotImplementedError

    def end_conversation(self) -> str:
        raise NotImplementedError

    def sleep(self) -> None:
        raise NotImplementedError

    def place(self) -> Dict[str, Any]:
        return {}


def build(robot: Robot, answer_engine: str = LATEST_ANSWER) -> Registry:
    """The registry of COGNITUS's tools for ``robot``, its look-up tool in the form of ``answer_engine``."""
    return Registry([LOOK_UP[answer_engine](robot), describe_view(robot), recall(robot), where_am_i(robot),
                     *motion(robot), stop(robot), end_conversation(robot), go_to_sleep(robot)])


# --------------------------------------------------------------------------------------------------------- reading
def look_up_v1(robot: Robot) -> Tool:
    """answer-v1: the objects the model names and what it asks about them, measured and decided by the engine."""

    def run(args: Dict[str, Any]) -> ToolResult:
        ask = args["ask"]
        asked = Asked(counting=ask == "count", existence=ask == "exists", where=ask == "where",
                      about_others=ask == "around", relation=args.get("relation") if ask == "around" else None,
                      compare=args.get("compare", "closer") if ask == "compare" else None,
                      others=bool(args.get("others")), beyond=bool(args.get("others") or args.get("whole_place")))
        phrases = robot.dispatch(lambda brain: brain.answers.prepare_lookup(plain(args["objects"])))
        if phrases:
            result = robot.search(phrases)
            robot.dispatch(lambda brain: brain.search_done(result))
        found: Lookup = robot.dispatch(lambda brain: brain.answers.lookup(robot.said_last, asked))
        return ToolResult(facts=found.lines, said=found.said, refs=found.refs)

    return Tool(
        "look_up_objects",
        "Everything the robot measured and remembers about specific objects the person names: where each is "
        "(distance and direction from the robot, what it stands on or next to), whether there is one, how many, "
        "what is on / next to / in front of / behind one, or which of two is closer. Objects not in view are "
        "searched for in the robot's recent views and its map of this place. Use it for every question about a "
        "particular object; never answer such a question from memory of the conversation.",
        {"type": "object", "additionalProperties": False, "required": ["objects", "ask"],
         "properties": {
             "objects": {"type": "array", "items": {"type": "string"},
                         "description": "the objects as the person named them, singular, e.g. ['cup'] or "
                                        "['bottle', 'bowl'] for a comparison"},
             "ask": {"type": "string", "enum": list(ASKS),
                     "description": "where: where is it; exists: is there one; count: how many; around: what is "
                                    "on/near/in front of/behind it (give relation); compare: which of two is closer "
                                    "or farther (give compare); describe: anything else about it"},
             "relation": {"type": "string", "enum": list(RELATIONS),
                          "description": "for ask=around: the relation asked about"},
             "compare": {"type": "string", "enum": ["closer", "farther"], "description": "for ask=compare"},
             "others": {"type": "boolean", "description": "the person asks about another / other ones"},
             "whole_place": {"type": "boolean",
                             "description": "the person asks about the whole room or house, not only the view"}}},
        READ, run)


def look_up_v2(robot: Robot) -> Tool:
    """answer-v2: the person's question as it was asked, decided by the engine's rule."""

    def run(args: Dict[str, Any]) -> ToolResult:
        question = str(args.get("question", "")).strip() or robot.said_last
        p = read_reply(robot.ask(robot.dispatch(lambda brain: brain.answers.reading_request(question))))
        if p is None:
            return ToolResult(said=NOT_READ)
        words = robot.dispatch(lambda brain: brain.answers.searches(p))
        result = robot.search(words) if words else None
        if result is not None:                  # the labels each word means, kept for what the robot saw before
            robot.dispatch(lambda brain: brain.names_matched({q: labels[0] for q, labels in result.matched.items()}))
        answer: Request = robot.dispatch(lambda brain: brain.answers.answer_request(question, p, result))
        said = answer.text or first_person(clean_reply(robot.ask(answer), max_sentences=2))
        if not said:
            return ToolResult(status="failed", reason="the answer could not be phrased")
        return ToolResult(said=said, refs=answer.refs)

    return Tool(
        "look_up_objects",
        "Answers a question about particular objects the person names (whether there is one, where it is, how many, "
        "its colour, what it is on or next to, which one) from what the robot measured: it reads what the question "
        "takes for granted, searches the robot's recent views for what it has not seen, checks every premise against "
        "its measurements, and answers, asks which one is meant, or says what it cannot tell. Use it for every "
        "question about a particular object; never answer such a question from memory of the conversation. Say its "
        "reply as it is.",
        {"type": "object", "additionalProperties": False, "required": ["question"],
         "properties": {"question": {"type": "string",
                                     "description": "the person's question about the objects, in their own words"}}},
        READ, run)


def describe_view(robot: Robot) -> Tool:
    def run(args: Dict[str, Any]) -> ToolResult:
        def view(brain: Brain) -> ToolResult:
            if brain.view_lost():
                return ToolResult(said=brain.view_lost())
            facts = scene_facts(brain.memory, max_objects=brain.max_objects)
            impression = brain._place_impression()
            lines = [line for line in facts.split("\n") if line.strip()] + ([impression] if impression else [])
            return ToolResult(facts=lines, refs=[r.name for r in brain.memory.visible()][:4])
        return robot.dispatch(view)

    return Tool(
        "describe_view",
        "What the robot sees right now, measured: the objects in view with their distance and direction, how they "
        "relate, and what kind of room this looks like. Use it when the person asks what the robot sees or to "
        "describe the surroundings.",
        {"type": "object", "properties": {}}, READ, run)


def recall(robot: Robot) -> Tool:
    def run(args: Dict[str, Any]) -> ToolResult:
        def remember(brain: Brain) -> ToolResult:
            kinds = [singular(o) for o in plain(args.get("objects", []))]
            lines = brain._memory_lines(args.get("about") or robot.said_last, kinds)
            return ToolResult(facts=lines or ["Nothing in my memory matches that."])
        return robot.dispatch(remember)

    return Tool(
        "recall",
        "What the robot remembers from earlier in this place (this session and the past two days): what it saw, "
        "when, what it was asked and what changed. Use it for questions about the past, e.g. 'when did you last "
        "see my keys?' or 'what happened earlier?'.",
        {"type": "object", "additionalProperties": False, "required": ["about"],
         "properties": {"about": {"type": "string", "description": "what to remember, in a few words"},
                        "objects": {"type": "array", "items": {"type": "string"},
                                    "description": "objects named, singular"}}},
        READ, run)


def where_am_i(robot: Robot) -> Tool:
    def run(args: Dict[str, Any]) -> ToolResult:
        place = robot.place()
        impression = robot.dispatch(lambda brain: brain._place_impression())
        lines = []
        if place.get("name"):
            lines.append(f"This place is called {place['name']}.")
        if place.get("known"):
            lines.append("I have been in this place before." if place.get("visited_before") else
                         "This is a place I am mapping now.")
        lines.append(impression or "I can't tell yet what kind of room this is.")
        return ToolResult(facts=lines)

    return Tool(
        "where_am_i",
        "Where the robot is: the place's name if it has one, whether it has been here before, and what kind of "
        "room it looks like.",
        {"type": "object", "properties": {}}, READ, run)


# -------------------------------------------------------------------------------------------------------- acting
def motion(robot: Robot) -> List[Tool]:
    """One tool per motion command of the fixed set (``cognitus_motion.commands``): a separate action reads more
    clearly to a model than one tool with a command field (a model called a missing "look_around" tool when it was
    a field's value).  Each runs through :meth:`Brain.plan_motion`, which validates it against what was measured and
    hands a plan to the mission manager or refuses; its sentence is said as it is."""
    target = {"type": "string", "description": "the object as the person named it, singular"}
    distance = {"type": "number", "minimum": 0, "maximum": 8, "description": "metres, if the person said"}
    specs = (
        ("turn", "Turn on the spot: angle_deg positive to the left, negative to the right, 180 to turn around.",
         {"angle_deg": {"type": "number", "minimum": -360, "maximum": 360}}, ["angle_deg"]),
        ("turn_toward", "Turn to face an object.", {"target": target}, ["target"]),
        ("approach", "Come closer to an object (distance_m: how close, if said).",
         {"target": target, "distance_m": distance}, ["target"]),
        ("go_to", "Drive to an object, also one out of view that the map of this place knows.", {"target": target},
         ["target"]),
        ("back_off", "Move straight back a little (distance_m, if said).", {"distance_m": distance}, []),
        ("look_around", "Turn a full circle on the spot, looking at everything around.", {}, []),
        ("explore", "Explore this place on my own, mapping it.", {}, []),
        ("return_home", "Drive back to where I started.", {}, []),
    )
    return [_motion_tool(robot, *spec) for spec in specs]


def _motion_tool(robot: Robot, name: str, description: str, properties: Dict[str, Any],
                 required: List[str]) -> Tool:
    def run(args: Dict[str, Any]) -> ToolResult:
        command = dict(args, command=name)
        if args.get("target"):
            command["target"] = plain([args["target"]])[0]
        return ToolResult(said=robot.dispatch(lambda brain: brain.plan_motion(command, robot.asked_at,
                                                                              robot.asked_at_stop,
                                                                              robot.said_last or None)))

    def confirm(args: Dict[str, Any]) -> Optional[str]:
        if name == "explore":
            return "Shall I explore this place on my own?"
        if name == "return_home":
            return "Shall I drive back to where I started?"
        if name == "go_to" and args.get("target"):
            goal = plain([args["target"]])[0]
            distance, in_view = robot.dispatch(lambda brain: brain.motion_target(goal))   # the one it would go to
            if distance is not None and (distance > CONFIRM_BEYOND_M or not in_view):
                far = f"{distance:.0f} metres" if distance >= 1.5 else f"{distance:.1f} metres"
                return f"The {goal} is about {far} away. Shall I go there?"
        return None

    schema = {"type": "object", "additionalProperties": False, "properties": properties}
    if required:
        schema["required"] = required
    return Tool(name, description + " I check it against what I measured and refuse what is unsafe; say my reply "
                "as it is.", schema, PHYSICAL, run, available=lambda: robot.motion_ready() and robot.active(),
                confirm=confirm)


def stop(robot: Robot) -> Tool:
    def run(args: Dict[str, Any]) -> ToolResult:
        robot.stop()
        return ToolResult(said="Stopping.")

    return Tool(
        "stop",
        "Stop all motion at once. Use it whenever the person wants the robot to stop, wait, hold on or not move.",
        {"type": "object", "properties": {}}, PHYSICAL, run)


def end_conversation(robot: Robot) -> Tool:
    def run(args: Dict[str, Any]) -> ToolResult:
        return ToolResult(said=robot.end_conversation())

    return Tool(
        "end_conversation",
        "The person is done talking to the robot (thanks, bye, that's all, never mind). Do not use it when they "
        "also ask or say something else: answer that instead.",
        {"type": "object", "properties": {}}, TALK, run)


def go_to_sleep(robot: Robot) -> Tool:
    def run(args: Dict[str, Any]) -> ToolResult:
        robot.sleep()
        # not the wake phrase: its echo must not wake the robot it put to sleep
        return ToolResult(said="Going to sleep. Wake me whenever you need me.")

    return Tool(
        "go_to_sleep",
        "The person asks the robot itself to go to sleep (sleep now, go to sleep, you can rest now): it stops "
        "looking and listening until someone says Hey Kogi or presses Activate. Never for the word in another "
        "sentence (I didn't sleep well, the cat is sleeping).",
        {"type": "object", "properties": {}}, TALK, run)


# the look-up tool of each answering engine (:mod:`answering`)
LOOK_UP: Dict[str, Callable[[Robot], Tool]] = {"answer-v1": look_up_v1, "answer-v2": look_up_v2}


def plain(names: Sequence[str]) -> List[str]:
    """Object names as a person says them: the memory's "#2" numbers, the map's "#m3" ids and stray spaces taken off
    ("cup#1" -> "cup"), which the model sometimes copies from its context."""
    return [re.sub(r"\s*#m?\d+", "", str(n)).strip() for n in names if str(n).strip()]

