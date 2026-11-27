"""The language model clients: a streamed reply hands over its first sentence early, and the timings are kept; a model
not loaded is not asked to unload (Ollama would load it first); the Gemini client (cloud mode) asks JSON with the schema, keeps thinking off, and a model Google withdrew gives way to the
next one."""

import json
import types

from cognitus_cognition import llm_client
from cognitus_cognition.llm_client import OllamaClient, first_sentence


def test_a_sentence_ends_at_a_full_stop_followed_by_a_space():
    assert first_sentence("The cup is 1.5 m") is None                    # a decimal point is not an end
    assert first_sentence("Yes, the cup is 1.5 m from me.") is None      # not sure yet: nothing followed it
    assert first_sentence("Yes, the cup is 1.5 m from me. It sits") == "Yes, the cup is 1.5 m from me."


class Streamed:
    """A streamed /api/chat answer, chunk by chunk."""

    def __init__(self, pieces, final):
        self.lines = [json.dumps({"message": {"content": p}, "done": False}).encode() for p in pieces]
        self.lines.append(json.dumps(dict(final, done=True, message={"content": ""})).encode())

    def raise_for_status(self):
        pass

    def iter_lines(self):
        return iter(self.lines)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_a_streamed_reply_gives_its_first_sentence_once_and_its_timings(monkeypatch):
    pieces = ["Yes", ", the kettle", " is next to the", " toaster.", " It is about", " 2 m away."]
    final = {"prompt_eval_count": 410, "eval_count": 18, "prompt_eval_duration": 250_000_000,
             "eval_duration": 900_000_000}
    sent = {}

    def post(url, timeout, json, stream=False):
        sent.update(json)
        return Streamed(pieces, final)

    monkeypatch.setattr(llm_client.requests, "post", post)
    heard = []
    completion = OllamaClient().chat("system", "Is there a kettle?", on_sentence=heard.append)
    assert sent["stream"] is True
    assert heard == ["Yes, the kettle is next to the toaster."]
    assert completion.text == "Yes, the kettle is next to the toaster. It is about 2 m away."
    assert (completion.prompt_tokens, completion.output_tokens) == (410, 18)
    assert abs(completion.prefill_s - 0.25) < 1e-9 and abs(completion.decode_s - 0.9) < 1e-9


class Answered:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


def test_a_model_is_asked_to_unload_only_while_it_is_loaded(monkeypatch):
    loaded, posted = [], []
    monkeypatch.setattr(llm_client.requests, "get", lambda url, timeout: Answered({"models": list(loaded)}))
    monkeypatch.setattr(llm_client.requests, "post", lambda url, timeout, json: posted.append(json) or Answered({}))
    client = OllamaClient(model="qwen3:1.7b")
    client.unload()
    assert posted == []
    loaded.append({"name": "qwen3:1.7b", "size_vram": 1, "size": 2})
    client.unload()
    assert posted == [{"model": "qwen3:1.7b", "keep_alive": 0}]


def test_every_request_has_the_same_window_no_thinking_and_a_schema_when_json_is_needed(monkeypatch):
    sent = []

    def post(url, timeout, json, stream=False):
        sent.append(json)
        return Answered({"message": {"content": '{"objects": ["kettle"]}'}, "prompt_eval_count": 90,
                         "eval_count": 8})

    monkeypatch.setattr(llm_client.requests, "post", post)
    schema = {"type": "object", "properties": {"objects": {"type": "array", "items": {"type": "string"}}}}
    client = OllamaClient(context=2048)
    completion = client.chat("system", "Where is the kettle?", max_tokens=40, schema=schema)
    client.chat("system", "Hello!", temperature=0.7)
    parse, chat = sent
    assert completion.text == '{"objects": ["kettle"]}'
    assert parse["format"] == schema and parse["options"]["temperature"] == 0.0
    assert "format" not in chat and chat["options"]["temperature"] == 0.7
    for body in sent:                     # one runner: the same window every time; a reasoning model does not think
        assert body["think"] is False and body["options"]["num_ctx"] == 2048


# ------------------------------------------------------------------ Gemini (cloud mode)
class Withdrawn(Exception):
    code = 404


class Chunk:
    def __init__(self, text, usage=None):
        self.text, self.usage_metadata = text, usage


class Models:
    """google-genai's ``client.models`` as far as GeminiClient uses it; ``gone``: models Google withdrew."""

    def __init__(self, gone=()):
        self.gone, self.calls = set(gone), []

    def _check(self, model):
        if model in self.gone:
            raise Withdrawn(f"404 NOT_FOUND {model}")

    def get(self, model):
        self._check(model)

    def generate_content(self, model, contents, config):
        self._check(model)
        self.calls.append((model, contents, config))
        return Chunk('{"objects": ["kettle"]}', types.SimpleNamespace(prompt_token_count=12, candidates_token_count=5))

    def generate_content_stream(self, model, contents, config):
        self._check(model)
        self.calls.append((model, contents, config))
        for piece in ("Yes, the kettle", " is on the counter. It is", " next to the sink."):
            yield Chunk(piece)
        yield Chunk("", types.SimpleNamespace(prompt_token_count=40, candidates_token_count=14))


def gemini(gone=()):
    import pytest
    pytest.importorskip("google.genai")
    from cognitus_cognition.llm_client import GeminiClient
    models = Models(gone)
    return GeminiClient("", client=types.SimpleNamespace(models=models)), models


def test_gemini_streams_the_first_sentence_once_and_reports_the_tokens():
    client, models = gemini()
    heard = []
    done = client.chat("system", "Where is the kettle?", history=[("hello", "hi there")], on_sentence=heard.append)
    assert heard == ["Yes, the kettle is on the counter."]
    assert done.text == "Yes, the kettle is on the counter. It is next to the sink."
    assert (done.prompt_tokens, done.output_tokens) == (40, 14)
    model, contents, config = models.calls[0]
    assert model == "gemini-2.5-flash-lite" and [c.role for c in contents] == ["user", "model", "user"]
    assert config.thinking_config.thinking_budget == 0 and config.system_instruction == "system"   # the fastest


def test_gemini_asks_for_json_with_the_schema_and_a_withdrawn_model_gives_way_to_the_next():
    client, models = gemini(gone={"gemini-2.5-flash-lite"})
    schema = {"type": "object", "properties": {"objects": {"type": "array", "items": {"type": "string"}}}}
    assert client.ready() and client.model == "gemini-3.1-flash-lite"
    done = client.chat("parse", "Is there a kettle?", schema=schema)
    model, _, config = models.calls[0]
    assert model == "gemini-3.1-flash-lite" and done.text == '{"objects": ["kettle"]}'
    assert config.response_json_schema == schema and config.temperature == 0.0
    assert config.response_mime_type == "application/json" and config.thinking_config.thinking_level is not None
    late, models = gemini()
    models.gone.add("gemini-2.5-flash-lite")                         # withdrawn while running
    late.chat("system", "hello")
    assert late.model == "gemini-3.1-flash-lite"
    nothing, _ = gemini(gone={"gemini-2.5-flash-lite", "gemini-3.1-flash-lite"})
    assert not nothing.ready()                                       # none answers: not ready, the reason kept
    assert "NOT_FOUND" in nothing.last_error


class Busy(Exception):
    code = 503


class Refused(Exception):
    code = 400


def test_a_passing_failure_goes_to_the_next_model_once_and_a_refused_request_does_not():
    import pytest
    client, models = gemini()
    first, second = client.models
    original = models.generate_content_stream

    def busy_first(model, contents, config):
        if model == first:
            raise Busy("503 UNAVAILABLE")
        yield from original(model, contents, config)
    models.generate_content_stream = busy_first
    heard = []
    done = client.chat("system", "Where is the kettle?", on_sentence=heard.append)
    assert done.text.startswith("Yes, the kettle") and heard == ["Yes, the kettle is on the counter."]
    assert [m for m, _, _ in models.calls] == [second] and client.model == first      # the first stays first

    def refused(model, contents, config):
        raise Refused("400 API_KEY_INVALID")
        yield
    models.generate_content_stream, models.calls = refused, []
    with pytest.raises(Refused):
        client.chat("system", "hello", on_sentence=heard.append)                      # every model would refuse it


# ------------------------------------------------------------------ conversations with tools (Brain v2)
def _part(text=None, call=None):
    fc = types.SimpleNamespace(name=call[0], args=call[1], id=call[2]) if call else None
    return types.SimpleNamespace(text=text, function_call=fc, thought=None)


def _chunk(*parts, usage=None):
    content = types.SimpleNamespace(parts=list(parts))
    return types.SimpleNamespace(candidates=[types.SimpleNamespace(content=content)], usage_metadata=usage)


class ToolModels(Models):
    """A model that first asks for a tool, then answers in two streamed pieces."""

    def generate_content_stream(self, model, contents, config):
        self._check(model)
        self.calls.append((model, contents, config))
        if len(self.calls) == 1:
            yield _chunk(_part(call=("look_up_objects", {"objects": ["cup"], "ask": "where"}, "call_7")))
            return
        yield _chunk(_part("The cup is on the table. "))
        yield _chunk(_part("It is 1.4 m away."), usage=types.SimpleNamespace(prompt_token_count=60,
                                                                               candidates_token_count=12))


def test_gemini_converses_with_tools_and_hands_its_turn_back_unchanged():
    import pytest
    pytest.importorskip("google.genai")
    from cognitus_cognition.capabilities import Call
    from cognitus_cognition.llm_client import GeminiClient, model_message, tool_message, user_message
    models = ToolModels()
    client = GeminiClient("", client=types.SimpleNamespace(models=models))
    tools = [{"name": "look_up_objects", "description": "measured facts",
              "parameters": {"type": "object", "properties": {"objects": {"type": "array"}}}}]
    messages = [user_message("where is the cup?")]
    turn = client.converse("system", messages, tools)
    assert turn.calls == [Call("look_up_objects", {"objects": ["cup"], "ask": "where"}, "call_7")] and not turn.text
    _, _, config = models.calls[0]
    assert config.automatic_function_calling.disable is True
    assert config.tools[0].function_declarations[0].name == "look_up_objects"
    messages += [model_message(turn), tool_message([(turn.calls[0], {"status": "ok", "facts": ["cup#1: 1.4 m"]})])]
    heard = []
    answer = client.converse("system", messages, tools, on_sentence=heard.append)
    assert answer.text == "The cup is on the table. It is 1.4 m away." and not answer.calls
    assert heard == ["The cup is on the table."] and (answer.prompt_tokens, answer.output_tokens) == (60, 12)
    _, contents, _ = models.calls[1]
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert contents[1] is turn.raw                      # the model's own turn, unchanged
    response = contents[2].parts[0].function_response
    assert (response.name, response.id, response.response["facts"]) == ("look_up_objects", "call_7", ["cup#1: 1.4 m"])


def test_a_gemini_3_model_taking_over_a_turn_gets_another_model_s_calls_signed():
    import pytest
    genai_types = pytest.importorskip("google.genai.types")
    from cognitus_cognition.llm_client import FOREIGN_CALL_SIGNATURE, GeminiClient, tool_message, user_message
    from cognitus_cognition.capabilities import Call
    call = genai_types.Part(function_call=genai_types.FunctionCall(name="look_up_objects", args={}, id="c1"))
    own = genai_types.Part(function_call=genai_types.FunctionCall(name="describe_view", args={}, id="c2"),
                           thought_signature=b"its own")
    raw = genai_types.Content(role="model", parts=[call, own])          # 2.5's step: one call unsigned
    messages = [user_message("where is the cup?"), {"role": "model", "raw": raw},
                tool_message([(Call("look_up_objects", {}, "c1"), {"facts": []})])]
    for model, signed in (("gemini-2.5-flash-lite", None), ("gemini-3.1-flash-lite", FOREIGN_CALL_SIGNATURE)):
        models = ToolModels()
        GeminiClient("", models=(model,), client=types.SimpleNamespace(models=models)).converse("system", messages)
        _, contents, _ = models.calls[0]
        assert contents[1].parts[0].thought_signature == signed, model     # 3.x refuses it unsigned (measured)
        assert contents[1].parts[1].thought_signature == b"its own"        # a call's own signature stays
    assert raw.parts[0].thought_signature is None                         # the turn kept unchanged


def test_ollama_converses_with_tools_in_its_own_message_form(monkeypatch):
    from cognitus_cognition.capabilities import Call
    from cognitus_cognition.llm_client import ModelTurn, model_message, tool_message, user_message
    sent = []

    class ToolStream(Streamed):
        def __init__(self):
            call = {"function": {"name": "end_conversation", "arguments": {}}}
            self.lines = [json.dumps({"message": {"content": "", "tool_calls": [call]}, "done": False}).encode(),
                          json.dumps({"message": {"content": ""}, "done": True, "prompt_eval_count": 30,
                                      "eval_count": 4}).encode()]

    monkeypatch.setattr(llm_client.requests, "post", lambda url, timeout, json, stream=False:
                        sent.append(json) or ToolStream())
    tools = [{"name": "end_conversation", "description": "done", "parameters": {"type": "object", "properties": {}}}]
    earlier = ModelTurn(calls=[Call("look", {"objects": ["cup"]}, "call_0")])
    messages = [user_message("where is the cup?"), model_message(earlier),
                tool_message([(earlier.calls[0], {"status": "ok"})]), user_message("thanks, that's all")]
    turn = OllamaClient().converse("system", messages, tools)
    assert [c.name for c in turn.calls] == ["end_conversation"] and turn.output_tokens == 4
    body = sent[0]
    assert body["tools"] == [{"type": "function", "function": tools[0]}] and body["stream"] is True
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "tool", "user"]
    assert body["messages"][2]["tool_calls"] == [{"function": {"name": "look", "arguments": {"objects": ["cup"]}}}]
    assert body["messages"][3] == {"role": "tool", "tool_name": "look", "content": '{"status": "ok"}'}
