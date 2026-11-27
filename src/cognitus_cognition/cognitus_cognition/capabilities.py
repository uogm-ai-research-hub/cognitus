"""What the robot can do, declared as tools a language model may ask for, and the gate every request passes.

The language model never acts.  It reads what a person said and the robot's context, and answers with a reply or with
calls to the tools offered to it (Brain v2).  A tool is declared
once, robot-independently: its name, what it is for and when to use it, its arguments as a JSON schema, its effect
(``read``: only looks at what was measured or remembered; ``talk``: changes the conversation; ``physical``: moves the
robot), when it is offered (``available``: a mobile base's tools only while its governor runs enabled) and whether it
must be confirmed by the person first (``confirm``).

Every call passes :class:`Gate` before it runs: an unknown or unoffered tool is refused, its arguments are checked
against the schema, and a call that needs the person's "yes" is held until it is given.  A refused call goes back to
the model as a result with its reason, so the model can say why; nothing it asks for runs unchecked.  This is the
split of Google's robotics orchestration, NASA JPL's ROSA and Rasa's CALM: the model interprets and chooses, code
validates, executes and owns safety and facts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

READ, TALK, PHYSICAL = "read", "talk", "physical"
EFFECTS = (READ, TALK, PHYSICAL)


@dataclass
class ToolResult:
    """What a tool returns: ``facts`` for the model to phrase (measured or remembered, never guessed), or ``said``,
    words decided in code and spoken as they are; ``refs``: the objects the reply is about (the Console shows them,
    the face looks at them); ``allowed``: names and numbers a reply may contain besides the person's own words (the
    grounding check); ``status``: ok, refused (with ``reason``), failed, or confirm (``question`` asked first)."""
    status: str = "ok"
    facts: List[str] = field(default_factory=list)
    said: str = ""
    refs: List[str] = field(default_factory=list)
    allowed: List[str] = field(default_factory=list)
    reason: str = ""
    question: str = ""
    data: Dict[str, Any] = field(default_factory=dict)

    def for_model(self) -> Dict[str, Any]:
        """The result as the model reads it."""
        if self.status == "refused":
            return {"status": "refused", "reason": self.reason}
        if self.status == "failed":
            return {"status": "failed", "reason": self.reason}
        if self.status == "confirm":
            return {"status": "waiting for the person's yes", "ask": self.question}
        out: Dict[str, Any] = {"status": "ok"}
        if self.facts:
            out["facts"] = self.facts
        if self.said:
            out["say_exactly"] = self.said
        return out


@dataclass(frozen=True)
class Call:
    """A tool call the model asked for (``id``: the provider's, when it gives one)."""
    name: str
    args: Dict[str, Any]
    id: str = ""


@dataclass
class Tool:
    name: str
    description: str
    parameters: Dict[str, Any]
    effect: str
    run: Callable[[Dict[str, Any]], ToolResult]
    available: Callable[[], bool] = lambda: True
    confirm: Optional[Callable[[Dict[str, Any]], Optional[str]]] = None   # the question to ask first, or None

    def __post_init__(self):
        if self.effect not in EFFECTS:
            raise ValueError(f"tool {self.name}: effect {self.effect!r} is none of {EFFECTS}")
        if self.parameters.get("type") != "object":
            raise ValueError(f"tool {self.name}: its parameters must be a JSON schema of an object")

    def declaration(self) -> Dict[str, Any]:
        """The tool as a function declaration: the form every provider takes (Gemini, OpenAI, Ollama)."""
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


class Registry:
    """The tools of this robot; :meth:`offered` are those available now."""

    def __init__(self, tools: Sequence[Tool] = ()):
        self.tools: Dict[str, Tool] = {}
        for tool in tools:
            self.add(tool)

    def add(self, tool: Tool) -> None:
        if tool.name in self.tools:
            raise ValueError(f"tool {tool.name} declared twice")
        self.tools[tool.name] = tool

    def offered(self) -> List[Tool]:
        return [t for t in self.tools.values() if t.available()]

    def declarations(self) -> List[Dict[str, Any]]:
        return [t.declaration() for t in self.offered()]


class Gate:
    """Every call the model asks for, checked before it runs.  ``confirmed``: calls the person has said yes to."""

    def check(self, call: Call, registry: Registry, confirmed: bool = False) -> Optional[ToolResult]:
        """None when ``call`` may run; otherwise the result to hand back instead (refused, or a question first)."""
        tool = registry.tools.get(call.name)
        if tool is None:
            return ToolResult(status="refused", reason=f"there is no tool called {call.name}")
        if not tool.available():
            return ToolResult(status="refused", reason=f"{call.name} cannot be used right now")
        problems = schema_errors(call.args, tool.parameters)
        if problems:
            return ToolResult(status="refused", reason="; ".join(problems))
        if tool.confirm is not None and not confirmed:
            question = tool.confirm(call.args)
            if question:
                return ToolResult(status="confirm", question=question)
        return None


def schema_errors(value: Any, schema: Dict[str, Any], where: str = "arguments") -> List[str]:
    """What is wrong with ``value`` against ``schema`` (the subset tools use: type, properties, required, enum, items,
    minimum, maximum, additionalProperties false); empty when it fits."""
    errors: List[str] = []
    kind = schema.get("type")
    if kind is not None and not _is(value, kind):
        return [f"{where} should be {kind}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{where} should be one of {', '.join(map(str, schema['enum']))}")
    if kind in ("number", "integer"):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{where} should be at least {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{where} should be at most {schema['maximum']}")
    if kind == "array" and "items" in schema:
        for k, item in enumerate(value):
            errors += schema_errors(item, schema["items"], f"{where}[{k}]")
    if kind == "object":
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                errors.append(f"{where}.{name} is missing")
        for name, item in value.items():
            if name in properties:
                errors += schema_errors(item, properties[name], f"{where}.{name}")
            elif schema.get("additionalProperties") is False:
                errors.append(f"{where}.{name} is not an argument")
    return errors


def _is(value: Any, kind: str) -> bool:
    if kind == "object":
        return isinstance(value, dict)
    if kind == "array":
        return isinstance(value, list)
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return True
