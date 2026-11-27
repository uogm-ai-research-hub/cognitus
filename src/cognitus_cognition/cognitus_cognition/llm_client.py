"""The brain's language model clients: a local Ollama server (:class:`OllamaClient`) or Google Gemini in the cloud
(:class:`GeminiClient`), behind one interface (``model``, ``ready``, ``warm_up``, ``unload``, ``placement``,
``chat``), chosen by the language model mode (local or cloud).

Local: a minimal client for a local Ollama server.

The language model runs in its own process (an ``ollama`` container on the
PC, the Jetson build of Ollama on the robot) and is reached over HTTP, so the
brain never loads model weights itself and a slow generation never blocks the
ROS executor.

A reply can be streamed: the first complete sentence is handed over as soon as
it is generated (``on_sentence``), so the robot starts speaking while the rest
is still being written.  Every completion keeps Ollama's own timings (prefill
and decoding), which show whether the prompt prefix was reused from its cache.

Every request carries the same settings, so the server keeps one runner for
the model (a changed context size would load it again):

* a context window of ``context`` tokens: the brain's prompts take under 1k,
  and the model's key/value cache grows with the window (Ollama's own default
  on the robot is 4k);
* thinking switched off: a reasoning model (Qwen3) thinks by default, which
  costs seconds and tokens a spoken answer cannot use; a model without
  thinking accepts the switch;
* for a reply that must be JSON, the schema it must follow (``format``),
  enforced by the server while it generates.

Brain v2 talks to a model through :meth:`converse`: a conversation of messages (a person's turn, the model's turn
with the tool calls it asked for, the results of those calls) and the tools offered now (function declarations,
:mod:`.capabilities`); the model answers with a reply or with tool calls (:class:`ModelTurn`).  Both clients speak
it: Gemini through its function calling, Ollama through its ``tools``; automatic execution is never used, every call
goes back to the brain, which checks it before it runs.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import requests

from .capabilities import Call

# the end of a sentence in a growing reply: a full stop, ! or ? followed by a space (so "1.5 m" is not one)
SENTENCE_END = re.compile(r"[.!?](?=\s)")


@dataclass
class Completion:
    text: str
    latency_s: float
    prompt_tokens: int
    output_tokens: int
    prefill_s: float = 0.0          # Ollama's prompt evaluation time (short when its prefix cache was reused)
    decode_s: float = 0.0


@dataclass
class ModelTurn:
    """The model's answer in a conversation: a reply (``text``) or the tool calls it asks for (``calls``), with the
    time to its first output (``first_s``) and to its end; ``raw``: the provider's own form of the turn, handed back
    unchanged in the next request (Gemini 3 keeps its reasoning signature in it)."""
    text: str = ""
    calls: List[Call] = field(default_factory=list)
    latency_s: float = 0.0
    first_s: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    raw: Any = None


def user_message(text: str) -> Dict[str, Any]:
    return {"role": "user", "text": text}


def model_message(turn: ModelTurn) -> Dict[str, Any]:
    return {"role": "model", "text": turn.text, "calls": list(turn.calls), "raw": turn.raw}


def tool_message(results: Sequence[Tuple[Call, Dict[str, Any]]]) -> Dict[str, Any]:
    """The results of the calls of the model's last turn, in their order."""
    return {"role": "tool", "results": list(results)}


def first_sentence(text: str) -> Optional[str]:
    """The first complete sentence of a reply being generated, once a space follows its end."""
    match = SENTENCE_END.search(text)
    return text[:match.end()].strip() if match else None


class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "qwen3:1.7b",
                 temperature: float = 0.3, num_thread: int = 0, keep_alive: str = "24h",
                 timeout_s: float = 60.0, context: int = 2048):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.num_thread = num_thread
        self.keep_alive = keep_alive
        self.timeout_s = timeout_s
        self.context = context          # tokens of prompt and reply together (0: the server's default)

    def ready(self) -> bool:
        """True once the server answers and has the configured model."""
        try:
            tags = requests.get(f"{self.base_url}/api/tags", timeout=3).json()
        except (requests.RequestException, ValueError):
            return False
        names = {m["name"] for m in tags.get("models", [])}
        return self.model in names or f"{self.model}:latest" in names

    def warm_up(self, system: str = "You are a robot.") -> None:
        """Load the weights now, and put ``system`` (the prompt most requests start with) in the server's prefix
        cache, so the first real request is not the slow one."""
        self.chat(system, "Say OK.", max_tokens=2)

    def unload(self) -> None:
        """Release the model's memory now, when it is loaded (the next request loads it again).  Asked only then:
        Ollama loads a model that is not loaded to answer a request to unload it."""
        if self.placement() is None:
            return
        requests.post(f"{self.base_url}/api/generate", timeout=self.timeout_s,
                      json={"model": self.model, "keep_alive": 0}).raise_for_status()

    def placement(self) -> Optional[Tuple[int, int]]:
        """``(bytes in GPU memory, bytes in all)`` of the loaded model, None when it is not loaded."""
        try:
            running = requests.get(f"{self.base_url}/api/ps", timeout=3).json().get("models", [])
        except (requests.RequestException, ValueError):
            return None
        for m in running:
            if m.get("name") in (self.model, f"{self.model}:latest"):
                return int(m.get("size_vram", 0)), int(m.get("size", 0))
        return None

    def chat(self, system: str, user: str, max_tokens: int = 80, schema: Optional[dict] = None,
             history: Sequence[Tuple[str, str]] = (), temperature: Optional[float] = None,
             on_sentence: Optional[Callable[[str], None]] = None) -> Completion:
        """One reply to ``user``; ``history``: earlier (user, assistant) turns, oldest first; ``schema``: the reply
        is JSON of this form (generated at temperature 0).  With ``on_sentence``, the reply is streamed and its
        first complete sentence is passed to it as soon as it is there (once; not for a reply that is a single
        sentence until its end)."""
        temperature = self.temperature if temperature is None else temperature
        options = {"temperature": 0.0 if schema is not None else temperature, "num_predict": max_tokens}
        if self.context:
            options["num_ctx"] = self.context
        if self.num_thread:
            options["num_thread"] = self.num_thread
        body = {
            "model": self.model, "stream": on_sentence is not None, "keep_alive": self.keep_alive,
            "think": False, "options": options,
            "messages": [{"role": "system", "content": system}]
                        + [m for said, reply in history for m in ({"role": "user", "content": said},
                                                                  {"role": "assistant", "content": reply})]
                        + [{"role": "user", "content": user}],
        }
        if schema is not None:
            body["format"] = schema
        started = time.perf_counter()
        if on_sentence is None:
            reply = requests.post(f"{self.base_url}/api/chat", timeout=self.timeout_s, json=body)
            reply.raise_for_status()
            final = reply.json()
            text = final["message"]["content"]
        else:
            text, told, final = "", False, {}
            with requests.post(f"{self.base_url}/api/chat", timeout=self.timeout_s, json=body, stream=True) as reply:
                reply.raise_for_status()
                for line in reply.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    text += chunk.get("message", {}).get("content", "")
                    if not told:
                        sentence = first_sentence(text)
                        if sentence:
                            told = True
                            on_sentence(sentence)
                    if chunk.get("done"):
                        final = chunk
        return Completion(text=text.strip(), latency_s=time.perf_counter() - started,
                          prompt_tokens=int(final.get("prompt_eval_count", 0)),
                          output_tokens=int(final.get("eval_count", 0)),
                          prefill_s=final.get("prompt_eval_duration", 0) * 1e-9,
                          decode_s=final.get("eval_duration", 0) * 1e-9)

    def converse(self, system: str, messages: Sequence[Dict[str, Any]], tools: Sequence[Dict[str, Any]] = (),
                 max_tokens: int = 120, temperature: Optional[float] = None,
                 on_sentence: Optional[Callable[[str], None]] = None) -> ModelTurn:
        """The model's next turn in ``messages`` with ``tools`` offered (Ollama's tool calling), streamed: the first
        sentence of a reply goes to ``on_sentence`` as soon as it is there."""
        options = {"temperature": self.temperature if temperature is None else temperature, "num_predict": max_tokens}
        if self.context:
            options["num_ctx"] = self.context
        if self.num_thread:
            options["num_thread"] = self.num_thread
        body = {"model": self.model, "stream": True, "keep_alive": self.keep_alive, "think": False,
                "options": options, "messages": [{"role": "system", "content": system}] + _ollama_messages(messages)}
        if tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        started = time.perf_counter()
        text, calls, told, first_s, final = "", [], False, 0.0, {}
        with requests.post(f"{self.base_url}/api/chat", timeout=self.timeout_s, json=body, stream=True) as reply:
            reply.raise_for_status()
            for line in reply.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                message = chunk.get("message", {})
                piece = message.get("content", "")
                for k, c in enumerate(message.get("tool_calls") or []):
                    fn = c.get("function", {})
                    calls.append(Call(fn.get("name", ""), dict(fn.get("arguments") or {}), f"call_{len(calls) + k}"))
                if (piece or calls) and not first_s:
                    first_s = time.perf_counter() - started
                text += piece
                if on_sentence is not None and not told and not calls:
                    sentence = first_sentence(text)
                    if sentence:
                        told = True
                        on_sentence(sentence)
                if chunk.get("done"):
                    final = chunk
        return ModelTurn(text=text.strip(), calls=calls, latency_s=time.perf_counter() - started, first_s=first_s,
                         prompt_tokens=int(final.get("prompt_eval_count", 0)),
                         output_tokens=int(final.get("eval_count", 0)))


# Gemini models in the order Brain v2 uses them: the fastest first (the robot answers as soon as it can):
# gemini-2.5-flash-lite's first sentence 0.56 s median against 1.00 s for gemini-3.1-flash-lite, which chose the right
# tool in 96 of 100 golden turns against 91 (the robot's dialogue trials). The other answers a request the first
# could not (overload, a server error, a timeout) and takes over when Google retires the first.
GEMINI_MODELS = ("gemini-2.5-flash-lite", "gemini-3.1-flash-lite")
# a request without an answer by then is given up: the shortest deadline Google's API accepts (it refuses a request
# with less, measured 2026-10-09: "Minimum allowed deadline is 10s"), over five times the slower model's first
# sentence at the 95th percentile (1.84 s)
GEMINI_TIMEOUT_S = 10.0
# The signature Google documents for a function call a Gemini 3 model did not make itself (another model's, in a turn
# that fell back to it mid-way): without one, 3.x refuses the request (measured 2026-10-10: "Function call is missing
# a thought_signature", 400; with it, the answer).
FOREIGN_CALL_SIGNATURE = b"skip_thought_signature_validator"


class GeminiClient:
    """Google Gemini through Google's Python SDK (``google-genai``), behind :class:`OllamaClient`'s interface: the
    cloud mode of the brain's language model.

    * The models are tried in ``models`` order: a model Google has withdrawn (404) is dropped for the rest of the run
      and the next one answers; a request the first could not answer for a passing reason (overload, a server error,
      a timeout, a dropped connection) goes to the next once, unless part of its reply was already said.
    * Thinking is switched off where a model allows it (2.5: budget 0) or set to its least (3.x: "minimal"): a spoken
      reply cannot wait for it.
    * A reply that must be JSON is asked with Gemini's structured output (``response_json_schema``), at temperature 0.
    * A reply can be streamed: the first complete sentence goes to ``on_sentence`` as soon as it is there.
    * ``unload`` and ``placement`` have nothing to do: no weights on the robot.
    The API key is never logged nor kept anywhere but here (the node reads it from its private file)."""

    def __init__(self, api_key: str, models: Sequence[str] = GEMINI_MODELS, temperature: float = 0.3,
                 timeout_s: float = GEMINI_TIMEOUT_S, client=None):
        if not api_key and client is None:
            raise ValueError("no Gemini API key")
        from google.genai import types
        self._types = types
        if client is None:
            from google import genai
            client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
        self.client = client
        self.models: List[str] = list(models)
        self.temperature = temperature
        self.last_error = ""

    @property
    def model(self) -> str:
        return self.models[0]

    def ready(self) -> bool:
        """True once a model of the list answers (the key works and the model exists); a withdrawn one is dropped."""
        while self.models:
            try:
                self.client.models.get(model=self.model)
                self.last_error = ""
                return True
            except Exception as exc:  # network, key or withdrawn model
                self.last_error = _short(exc)
                if not (_withdrawn(exc) and len(self.models) > 1):
                    return False
                self.models.pop(0)
        return False

    def warm_up(self, system: str = "You are a robot.") -> None:
        """One short request: the connection is opened and the key checked before the first real one."""
        self.chat(system, "Say OK.", max_tokens=2)

    def unload(self) -> None:
        """Nothing to release: no weights on the robot."""

    def placement(self) -> Optional[Tuple[int, int]]:
        return None

    def _config(self, model: str, system: str, max_tokens: int, schema: Optional[dict], temperature: float):
        types = self._types
        if "2.5" in model:
            thinking = types.ThinkingConfig(thinking_budget=0)
        elif model.startswith("gemini-3"):
            thinking = types.ThinkingConfig(thinking_level="minimal")
        else:
            thinking = None
        kwargs = dict(system_instruction=system, max_output_tokens=max_tokens,
                      temperature=0.0 if schema is not None else temperature, thinking_config=thinking)
        if schema is not None:
            kwargs.update(response_mime_type="application/json", response_json_schema=schema)
        return types.GenerateContentConfig(**kwargs)

    def chat(self, system: str, user: str, max_tokens: int = 80, schema: Optional[dict] = None,
             history: Sequence[Tuple[str, str]] = (), temperature: Optional[float] = None,
             on_sentence: Optional[Callable[[str], None]] = None) -> Completion:
        """As :meth:`OllamaClient.chat`: one reply to ``user`` after ``history`` (earlier (user, assistant) turns)."""
        types = self._types
        temperature = self.temperature if temperature is None else temperature
        contents = [types.Content(role=role, parts=[types.Part(text=text)])
                    for said, reply in history for role, text in (("user", said), ("model", reply))]
        contents.append(types.Content(role="user", parts=[types.Part(text=user)]))
        return self._each_model(on_sentence, lambda model, told: self._generate(
            model, contents, self._config(model, system, max_tokens, schema, temperature), told,
            time.perf_counter()))

    def _each_model(self, on_sentence, attempt):
        """``attempt(model, on_sentence)`` with the models in order: a withdrawn model is dropped for good and the
        next tried; a passing failure is tried once more on the next model, unless a sentence was already said."""
        said: List[str] = []
        told = None if on_sentence is None else (lambda sentence: (said.append(sentence), on_sentence(sentence)))
        for model in list(self.models):
            try:
                return attempt(model, told)
            except Exception as exc:
                self.last_error = _short(exc)
                if _withdrawn(exc) and model in self.models and len(self.models) > 1:
                    self.models.remove(model)           # Google withdrew it: the next one answers from now on
                    continue
                if said or model == self.models[-1] or not _passing(exc):
                    raise
        raise RuntimeError(self.last_error or "no Gemini model left")

    def _generate(self, model, contents, config, on_sentence, started) -> Completion:
        usage = None
        if on_sentence is None:
            reply = self.client.models.generate_content(model=model, contents=contents, config=config)
            text, usage = reply.text or "", reply.usage_metadata
        else:
            text, told = "", False
            for chunk in self.client.models.generate_content_stream(model=model, contents=contents, config=config):
                text += chunk.text or ""
                usage = chunk.usage_metadata or usage
                if not told:
                    sentence = first_sentence(text)
                    if sentence:
                        told = True
                        on_sentence(sentence)
        return Completion(text=text.strip(), latency_s=time.perf_counter() - started,
                          prompt_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
                          output_tokens=int(getattr(usage, "candidates_token_count", 0) or 0))

    def converse(self, system: str, messages: Sequence[Dict[str, Any]], tools: Sequence[Dict[str, Any]] = (),
                 max_tokens: int = 120, temperature: Optional[float] = None,
                 on_sentence: Optional[Callable[[str], None]] = None) -> ModelTurn:
        """The model's next turn in ``messages`` with ``tools`` offered (Gemini's function calling, never executed
        automatically), streamed: the first sentence of a reply goes to ``on_sentence`` as soon as it is there."""
        types = self._types
        temperature = self.temperature if temperature is None else temperature
        contents = self._contents(messages)

        def attempt(model, told):
            config = self._config(model, system, max_tokens, None, temperature)
            turn = _signed(contents) if model.startswith("gemini-3") else contents
            if tools:
                config.tools = [types.Tool(function_declarations=[
                    types.FunctionDeclaration(name=t["name"], description=t["description"],
                                              parameters_json_schema=t["parameters"]) for t in tools])]
                config.automatic_function_calling = types.AutomaticFunctionCallingConfig(disable=True)
            return self._stream_turn(model, turn, config, told, time.perf_counter())
        return self._each_model(on_sentence, attempt)

    def _contents(self, messages: Sequence[Dict[str, Any]]) -> list:
        types = self._types
        contents = []
        for m in messages:
            if m["role"] == "user":
                contents.append(types.Content(role="user", parts=[types.Part(text=m["text"])]))
            elif m["role"] == "model":
                if m.get("raw") is not None:
                    contents.append(m["raw"])        # as the model gave it: its reasoning signature stays with it
                    continue
                parts = [types.Part(text=m["text"])] if m.get("text") else []
                parts += [types.Part(function_call=types.FunctionCall(name=c.name, args=c.args, id=c.id or None))
                          for c in m.get("calls", [])]
                contents.append(types.Content(role="model", parts=parts))
            else:
                contents.append(types.Content(role="user", parts=[
                    types.Part(function_response=types.FunctionResponse(id=call.id or None, name=call.name,
                                                                        response=result))
                    for call, result in m["results"]]))
        return contents

    def _stream_turn(self, model, contents, config, on_sentence, started) -> ModelTurn:
        text, calls, parts, told, first_s, usage = "", [], [], False, 0.0, None
        for chunk in self.client.models.generate_content_stream(model=model, contents=contents, config=config):
            usage = chunk.usage_metadata or usage
            candidate = chunk.candidates[0] if chunk.candidates else None
            for part in (candidate.content.parts or []) if candidate and candidate.content else []:
                parts.append(part)
                if part.function_call is not None:
                    fc = part.function_call
                    calls.append(Call(fc.name, dict(fc.args or {}), fc.id or f"call_{len(calls)}"))
                elif part.text and not part.thought:
                    text += part.text
                if (calls or text) and not first_s:
                    first_s = time.perf_counter() - started
            if on_sentence is not None and not told and not calls:
                sentence = first_sentence(text)
                if sentence:
                    told = True
                    on_sentence(sentence)
        return ModelTurn(text=text.strip(), calls=calls, latency_s=time.perf_counter() - started, first_s=first_s,
                         prompt_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
                         output_tokens=int(getattr(usage, "candidates_token_count", 0) or 0),
                         raw=self._types.Content(role="model", parts=parts))


def _signed(contents: list) -> list:
    """``contents`` with the placeholder signature on every function call that has none (one another model made)."""
    out = []
    for content in contents:
        parts = content.parts or []
        if content.role == "model" and any(p.function_call is not None and not p.thought_signature for p in parts):
            parts = [p.model_copy(update={"thought_signature": FOREIGN_CALL_SIGNATURE})
                     if p.function_call is not None and not p.thought_signature else p for p in parts]
            content = content.model_copy(update={"parts": parts})
        out.append(content)
    return out


def _ollama_messages(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for m in messages:
        if m["role"] == "user":
            out.append({"role": "user", "content": m["text"]})
        elif m["role"] == "model":
            entry: Dict[str, Any] = {"role": "assistant", "content": m.get("text", "")}
            if m.get("calls"):
                entry["tool_calls"] = [{"function": {"name": c.name, "arguments": c.args}} for c in m["calls"]]
            out.append(entry)
        else:
            out += [{"role": "tool", "tool_name": call.name, "content": json.dumps(result)}
                    for call, result in m["results"]]
    return out


def _withdrawn(exc: Exception) -> bool:
    """Google answered that the model does not exist (any more) for this key."""
    return getattr(exc, "code", None) == 404 or "NOT_FOUND" in str(exc)


def _passing(exc: Exception) -> bool:
    """A failure another model may not share: overload, a server error, a timeout or a dropped connection; not a
    request or key Google refused (400, 401, 403), which every model would refuse alike."""
    return getattr(exc, "code", None) not in (400, 401, 403)


def _short(exc: Exception) -> str:
    return f"{type(exc).__name__}: {str(exc)[:200]}"

