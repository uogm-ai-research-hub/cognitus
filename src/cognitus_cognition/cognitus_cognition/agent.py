"""One turn of the conversation (Brain v2): what a person said, understood by the language model and answered or acted
on through the robot's declared tools.

A turn is a short loop (at most ``max_steps`` model calls):

1. the model gets the robot's context (its state and the measured scene, built by the node), the last turns of the
   conversation and the tools offered now.  A past turn keeps its tool calls with their results as agent frameworks
   keep them, but not the facts of then (those may be stale): without its calls a turn reads as if the robot had
   answered "turn left" with the words "Turning left." alone, and the model learnt to do the same (seen live
   2026-10-26: "Turning around." said, nothing turned).  A turn that held an action for a yes keeps that call and its
   "ask first", so the model sees how the question came about and asks for the action again rather than repeating
   the question's words;
2. it answers with a reply, or with tool calls;
3. every call passes the gate (:class:`capabilities.Gate`) and runs; a physical action the person must agree to is
   held and asked about first ("Shall I explore this place on my own?"), and the conversation waits for the answer:
   the person's next sentence is read as the answer to that question before anything else (a narrow call of the
   language model: yes, no or something else; the human-in-the-loop approval of agent frameworks): a yes runs the
   held action through the gate again, a no drops it, anything else (a no with something else after it too: "no,
   where is the cup?") leaves the question behind and is a turn of its own;
4. results decided in code (a motion plan's sentence, "Stopping.", a goodbye, "I haven't spotted a cup yet") are
   said as they are, with no second model call; measured facts go back to the model, which phrases them;
5. every distance a sentence states is checked against what was measured before it is said
   (:func:`verify.unsupported`; facts themselves are decided in code by the tools): from a step that offers no tools
   the first sentence as soon as it is written (so speech starts early), else when the step has ended without a call
   (words a model writes before a call, such as "Sure, I'll go there", are never said before the gate decided; the
   wait is the rest of a short reply, 0.06 s at the median of the golden set); an unsupported first sentence makes the
   model answer once more, a later one is dropped, and with nothing left a fixed sentence is said; objects a reply
   names that nothing measured are noted in the trace (:func:`verify.unmeasured_objects`), not blocked;
6. a model that cannot be reached (no network, quota, a server error) is said aloud, never met with silence, in the
   words of the mode in use; a fault in the turn's own code is said as such (and traced as a fault, not as a lost
   connection); a check the gate cannot make fails that call, which the model explains; stopping works without it.

Each turn is traced (:mod:`.trace`): every step with its time.
"""

from __future__ import annotations

import json
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, NamedTuple, Optional, Tuple

from .brain import PERSONA
from .capabilities import TALK, Call, Gate, Registry, Tool, ToolResult
from .llm_client import ModelTurn, model_message, tool_message, user_message
from .trace import Tracer, TurnTrace
from .verify import unmeasured_objects, unsupported

SYSTEM_PROMPT = PERSONA + (
    "You are the voice of this robot, and you know only what your context and your tools tell you. "
    "You have wheels, a depth camera, a microphone and a voice, but no arms: you cannot pick up, carry, bring, open, "
    "press or switch anything; say so kindly and offer what you can do instead. "
    "Your context says what you measure right now; your tools look up objects, recall the past and move you. "
    "Rules:\n"
    "- For any question about a particular object (where it is, whether there is one, how many, what is on, near, "
    "in front of or behind it, which of two is closer) call look_up_objects; never answer it from the "
    "conversation or from your context alone.\n"
    "- For what you see or the surroundings in general, use describe_view; for the past, recall; for where you are, "
    "where_am_i.\n"
    "- To move, use the motion tools (turn, turn_toward, approach, go_to, back_off, look_around, explore, "
    "return_home), and never say you will move without calling one; whenever the person wants you to stop, wait or "
    "hold still, call stop.\n"
    "- When the person is done (thanks, bye, that's all) call end_conversation, unless they also ask something.\n"
    "- When the person asks you to go to sleep, call go_to_sleep.\n"
    "- When a tool result has say_exactly, say exactly that and nothing more.\n"
    "- Say only what the context and the tool results hold: never an object, colour, count, distance or position "
    "that is not in them. If they do not answer the question, say that you have not seen it.\n"
    "- If the request is unclear (which of two cups?), ask one short question back.\n"
    "- What the person says reaches you through speech recognition and may be misheard: if a sentence makes no "
    "sense as said, or names something that is no object one finds in a room, say kindly that you did not catch it "
    "and ask them to say it again; never look such a word up.\n"
    "- When you call a tool, write no words in that turn: speak once you have its result.\n"
    "- Otherwise just chat, warmly and briefly, without claiming to see anything that is not in your context.\n"
    "Speak in the first person ('I', 'me'; distances are from me, directions to my left or right), in one or two "
    "short spoken sentences, without lists, numbers like '#2' or markup. 'You' in a question means you, the robot. "
    "In tool arguments name objects plainly ('cup', 'chair'), never with a '#' number.")
# fixed sentences; none holds "stop" or the wake phrase: with the wheels on or the voice echo-cancelled, the robot
# hears its own voice
OFFLINE = "I can't reach my thinking in the cloud right now. Ask me again in a moment."
OFFLINE_LOCAL = "My thinking isn't answering right now. Ask me again in a moment."
FAULT = "Something went wrong while I thought about that. Ask me again, please."
NOT_READY = "My thinking is still starting up. Ask me again in a moment."
NO_KEY = "My thinking in the cloud isn't set up yet: its key goes into the Console's settings."
UNSURE = "Sorry, I'm not sure about that right now."
DECLINED = "Okay, I won't."
# the answer reader: one question, one of three answers (never the conversation's model choosing among tools)
ANSWER_SYSTEM = (
    "You read a person's reply to a question a robot has just asked them, and say what the reply is: \"yes\" when it "
    "agrees (yes, sure, go ahead, please do, okay, of course), \"no\" when it only declines or holds off (no, not now, "
    "wait, don't, maybe later, no thanks), \"other\" when it asks or says something else instead, after a no as well "
    "(no, where is the cup?; no, the other one). The reply comes through speech recognition and may be misheard; a "
    "reply you cannot read as yes or no is \"other\".")
ANSWER_SCHEMA = {"type": "object", "required": ["answer"],
                 "properties": {"answer": {"type": "string", "enum": ["yes", "no", "other"]}}}


class Exchange(NamedTuple):
    """One turn of the conversation as the model sees it again: what the person said, what the robot said, and the
    model's calls with their results in between (messages; :func:`past`)."""
    said: str
    text: str
    held: Tuple[Dict[str, Any], ...] = ()


@dataclass
class Reply:
    """What the robot says for a turn: ``text`` the whole of it (what it remembers saying), ``first`` the sentence
    already said while it was written (empty when none), ``kind`` answer | confirm | offline | failed (a fault in the
    turn's code), ``refs`` the objects it is about."""
    text: str
    kind: str = "answer"
    refs: List[str] = field(default_factory=list)
    first: str = ""
    latency_s: float = 0.0
    model: str = ""


class Agent:
    def __init__(self, client, registry: Registry, gate: Optional[Gate] = None, tracer: Optional[Tracer] = None,
                 history_turns: int = 4, max_steps: int = 3, max_tokens: int = 90, offline: str = OFFLINE):
        self.client = client
        self.offline = offline                  # said when the model cannot be reached (the mode's words)
        self.registry = registry
        self.gate = gate or Gate()
        self.tracer = tracer or Tracer(None)
        self.max_steps = max_steps
        self.max_tokens = max_tokens
        self.history: Deque[Exchange] = deque(maxlen=history_turns)
        self.pending: Optional[Call] = None       # a physical call waiting for the person's answer ...
        self.question = ""                        # ... to this question
        self._conversation = 0                    # counts resets: a turn begun before one writes nothing back

    def reset(self) -> None:
        """A new conversation: nothing said before, nothing waiting for a yes (a turn still running from before
        writes neither)."""
        self.history.clear()
        self.pending, self.question = None, ""
        self._conversation += 1

    def cut_short(self, sounded: str) -> None:
        """The person cut the last reply short: the conversation keeps only what sounded of it (``sounded``, empty
        when nothing did), as voice agents truncate an interrupted turn; a question of it that never sounded waits
        for no yes."""
        if not self.history:
            return
        last, held = self.history.pop(), None
        if self.pending is not None and last.text not in sounded:
            self.pending, self.question = None, ""
            held = last.held[:-2]                   # the calls before the held one, without the call and its ask
        if sounded:
            self.history.append(Exchange(last.said, sounded, last.held if held is None else held))

    def drop_pending(self) -> None:
        """A stop: the physical action waiting for a yes is dropped (a yes after it finds nothing to run)."""
        self.pending, self.question = None, ""

    def respond(self, said: str, context: str, on_sentence: Optional[Callable[[str], None]] = None) -> Reply:
        trace = TurnTrace(said, since=self.tracer.forgets)
        evidence = [context]                     # what was measured: the context, then the tools' facts
        messages = [m for turn in self.history
                    for m in (user_message(turn.said), *turn.held, model_message(ModelTurn(text=turn.text)))]
        messages.append(user_message(f"{context}\n\nThe person says: \"{said}\""))
        pending, question = self.pending, self.question
        self.pending, self.question = None, ""
        conversation = self._conversation
        refs: List[str] = []
        first = ""
        called: List[Dict[str, Any]] = []            # this turn's calls and results, as the history keeps them
        try:
            if pending is not None:                  # the conversation waits for the answer to the robot's question
                try:
                    answer = self._read_answer(question, said, trace)
                except Exception as exc:  # the model cannot be reached: said aloud; the question still waits
                    trace.step("failed", error=f"{type(exc).__name__}: {str(exc)[:200]}")
                    if conversation == self._conversation:
                        self.pending, self.question = pending, question
                    return self._done(trace, conversation, said, self.offline, refs, first, kind="offline")
                if answer == "no":
                    return self._done(trace, conversation, said, DECLINED, refs, first)
                if answer == "yes":
                    result = self._run(pending, trace, confirmed=True)
                    if result.said:                  # decided in code (a motion plan's sentence): said as it is
                        return self._done(trace, conversation, said, result.said, refs + result.refs, first)
                    # not run after all (the world changed while it waited): the model tells the person why
                    evidence += result.facts
                    messages[-1] = user_message(
                        f"{context}\n\nYou asked: \"{question}\" The person says: \"{said}\", which is a yes. Doing it "
                        f"gave: {json.dumps(result.for_model())}. Tell the person, briefly.")
                # anything else leaves the question behind: the sentence is a turn of its own (the question is in
                # the history, so "what about the kitchen?" is understood)
            for step in range(self.max_steps):
                # the last step offers no tools: the model phrases what the earlier steps' tools returned
                last = step == self.max_steps - 1
                tools = [] if last else self.registry.declarations()
                streamed: List[str] = []

                def early(sentence: str) -> None:
                    text = speakable(sentence)
                    if text and on_sentence is not None and not first and not unsupported(text, evidence, said):
                        streamed.append(text)
                        on_sentence(text)

                try:
                    turn = self.client.converse(SYSTEM_PROMPT, messages, tools, self.max_tokens,
                                                on_sentence=None if tools else early)  # a call may still follow
                except Exception as exc:  # the model cannot be reached: said aloud, never silence
                    trace.step("failed", error=f"{type(exc).__name__}: {str(exc)[:200]}")
                    return self._done(trace, conversation, said, self.offline, refs, first, kind="offline")
                trace.step("model", first_s=round(turn.first_s, 3), latency_s=round(turn.latency_s, 3),
                           calls=[{"name": c.name, "args": c.args} for c in turn.calls], text=turn.text)
                first = first or (streamed[0] if streamed else "")
                if not turn.calls:
                    text, dropped, lead_kept = self._checked(turn.text, evidence, said, first)
                    if dropped:
                        trace.step("unsupported", problems=dropped)
                    unmeasured = unmeasured_objects(text, [*evidence, said])
                    if unmeasured:
                        trace.step("note", unmeasured_objects=unmeasured)
                    if not lead_kept and not first and step + 1 < self.max_steps:   # its answer fell, not a detail
                        messages += [model_message(turn), user_message(
                            "That reply said what was not measured (" + "; ".join(dropped) + "). Answer again, "
                            "using only the context and the tool results.")]
                        continue
                    return self._done(trace, conversation, said, text or first or UNSURE, refs, first,
                                      held=tuple(called))
                messages.append(model_message(turn))
                results, decided = [], []
                for k, call in enumerate(turn.calls):
                    result = self._run(call, trace)
                    if result.status == "confirm":       # held: the conversation waits for the person's answer
                        if conversation == self._conversation:
                            self.pending, self.question = call, result.question
                        answered = [(c, r.for_model()) for c, r in results] + [(call, result.for_model())]
                        answered += [(c, {"status": "not run"}) for c in turn.calls[k + 1:]]
                        return self._done(trace, conversation, said, result.question, refs + result.refs, first,
                                          kind="confirm", held=(*called, messages[-1], tool_message(answered)))
                    refs += result.refs
                    results.append((call, result))
                    evidence += result.facts + ([result.said] if result.said else [])
                    if result.said:
                        decided.append(result.said)
                called += [messages[-1], tool_message([(call, past(result)) for call, result in results])]
                if decided and len(decided) == len(results):     # all decided in code: said as it is
                    return self._done(trace, conversation, said, " ".join(decided), refs, first, held=tuple(called))
                messages.append(tool_message([(call, result.for_model()) for call, result in results]))
            return self._done(trace, conversation, said, UNSURE, refs, first, held=tuple(called))
        except Exception as exc:  # a fault in the turn's own code: said as such, never silence
            trace.step("fault", error=f"{type(exc).__name__}: {str(exc)[:200]}")
            return self._done(trace, conversation, said, FAULT, refs, first, kind="failed")

    def _read_answer(self, question: str, said: str, trace: TurnTrace) -> str:
        """What the person's sentence is to the robot's ``question``: "yes", "no" or "other" (one narrow call of the
        language model, JSON at temperature 0; a reply it cannot read is "other")."""
        started = trace.elapsed()
        completion = self.client.chat(ANSWER_SYSTEM, f"The robot asked: \"{question}\"\nThe person replied: \"{said}\"",
                                      max_tokens=64, schema=ANSWER_SCHEMA)   # Gemini spaces its JSON out
        try:
            answer = json.loads(completion.text).get("answer")
        except (ValueError, AttributeError):
            answer = None
        answer = answer if answer in ("yes", "no") else "other"
        trace.step("answer", question=question, answer=answer, ms=round((trace.elapsed() - started) * 1000))
        return answer

    def _run(self, call: Call, trace: TurnTrace, confirmed: bool = False) -> ToolResult:
        """``call`` through the gate and, when it passes, run (``confirmed``: the person said yes to it)."""
        try:
            verdict = self.gate.check(call, self.registry, confirmed=confirmed)
        except Exception as exc:  # a check that could not be made (the brain too busy to answer) fails the call
            verdict = ToolResult(status="failed", reason=f"{type(exc).__name__}: {str(exc)[:120]}")
        if verdict is not None:
            trace.step("gate", name=call.name, args=call.args, status=verdict.status,
                       reason=verdict.reason or verdict.question)
            return verdict
        tool: Tool = self.registry.tools[call.name]
        started = trace.elapsed()
        try:
            result = tool.run(call.args)
        except Exception as exc:  # a tool's failure is the model's to explain, not the turn's end
            result = ToolResult(status="failed", reason=f"{type(exc).__name__}: {str(exc)[:120]}")
        trace.step("tool", name=call.name, args=call.args, effect=tool.effect, status=result.status,
                   ms=round((trace.elapsed() - started) * 1000), facts=len(result.facts), said=result.said)
        if tool.effect == TALK and call.name == "end_conversation":
            self.history.clear()
        return result

    @staticmethod
    def _checked(text: str, evidence: List[str], said: str, first: str) -> Tuple[str, List[str], bool]:
        """The reply's sentences that the evidence supports (the first one, already said, kept as it is), what was
        wrong with those dropped, and whether its first sentence stays."""
        sentences = [speakable(s) for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
        kept, dropped = [], []
        for k, sentence in enumerate(sentences):
            if not sentence:
                continue
            if k == 0 and first and sentence == first:
                kept.append(sentence)
                continue
            problems = unsupported(sentence, evidence, said)
            if problems:
                dropped += problems
            else:
                kept.append(sentence)
        return " ".join(kept[:2]), dropped, bool(kept) and kept[0] == next(s for s in sentences if s)

    def _done(self, trace: TurnTrace, conversation: int, said: str, text: str, refs: List[str], first: str,
              kind: str = "answer", held: Tuple[Dict[str, Any], ...] = ()) -> Reply:
        record = trace.finish(said=text, kind=kind, first=first)
        self.tracer.write(record, trace.since)
        if kind not in ("offline", "failed") and conversation == self._conversation:
            self.history.append(Exchange(said, text, held))
        return Reply(text, kind, list(dict.fromkeys(refs))[:3], first, record["total_s"],
                     getattr(self.client, "model", ""))


def past(result: ToolResult) -> Dict[str, Any]:
    """A tool's result as a later turn reads it again: what it did, not the facts it measured then."""
    return {k: v for k, v in result.for_model().items() if k != "facts"}


def speakable(sentence: str) -> str:
    """A sentence as the robot says it: the memory's track numbers ("cup#2") and text markup taken off, nothing
    else changed (the model writes in the robot's own first person; rewriting its words garbles ordinary English)."""
    text = re.sub(r"\s*#\d+", "", sentence)
    text = re.sub(r"[*`\"]", "", text).replace("_", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text + "." if text and text[-1] not in ".!?" else text
