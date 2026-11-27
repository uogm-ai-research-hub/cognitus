"""Tools, the registry and the gate every call the language model asks for passes."""

import pytest

from cognitus_cognition.capabilities import Call, Gate, Registry, Tool, ToolResult, schema_errors

LOOK = {"type": "object", "additionalProperties": False, "required": ["objects", "ask"],
        "properties": {"objects": {"type": "array", "items": {"type": "string"}},
                       "ask": {"type": "string", "enum": ["where", "count"]},
                       "distance_m": {"type": "number", "minimum": 0.0, "maximum": 8.0}}}


def tool(name="look", effect="read", available=True, confirm=None):
    return Tool(name, "what was measured", LOOK if name == "look" else {"type": "object", "properties": {}}, effect,
                run=lambda args: ToolResult(facts=[str(args)]), available=lambda: available, confirm=confirm)


def test_only_available_tools_are_offered_and_declared_as_functions():
    registry = Registry([tool("look"), tool("go", "physical", available=False)])
    assert [t.name for t in registry.offered()] == ["look"]
    assert registry.declarations() == [{"name": "look", "description": "what was measured", "parameters": LOOK}]
    with pytest.raises(ValueError):
        registry.add(tool("look"))
    with pytest.raises(ValueError):
        Tool("x", "", {"type": "object"}, "teleport", run=lambda a: ToolResult())


def test_the_gate_refuses_unknown_unavailable_and_malformed_calls_with_a_reason():
    gate, registry = Gate(), Registry([tool("look"), tool("go", "physical", available=False)])
    assert gate.check(Call("look", {"objects": ["cup"], "ask": "where"}), registry) is None
    assert "no tool called fly" in gate.check(Call("fly", {}), registry).reason
    assert gate.check(Call("go", {}), registry).reason == "go cannot be used right now"
    refused = gate.check(Call("look", {"objects": "cup", "ask": "why", "speed": 2}), registry)
    assert refused.status == "refused"
    assert "arguments.objects should be array" in refused.reason
    assert "arguments.ask should be one of where, count" in refused.reason
    assert "arguments.speed is not an argument" in refused.reason
    assert refused.for_model() == {"status": "refused", "reason": refused.reason}


def test_a_call_that_needs_a_yes_is_held_until_it_is_given():
    gate = Gate()
    registry = Registry([tool("go", "physical", confirm=lambda args: "Shall I go to the kitchen?")])
    held = gate.check(Call("go", {}), registry)
    assert held.status == "confirm" and held.for_model()["ask"] == "Shall I go to the kitchen?"
    assert gate.check(Call("go", {}), registry, confirmed=True) is None


def test_schema_errors_cover_types_bounds_and_items():
    assert schema_errors({"objects": ["cup"], "ask": "count", "distance_m": 2}, LOOK) == []   # an int is a number
    assert schema_errors({"objects": [1], "ask": "count"}, LOOK) == ["arguments.objects[0] should be string"]
    assert schema_errors({"objects": [], "ask": "where", "distance_m": 9.5}, LOOK) == \
        ["arguments.distance_m should be at most 8.0"]
    assert schema_errors({"ask": "where"}, LOOK) == ["arguments.objects is missing"]
    assert schema_errors(True, {"type": "number"}) == ["arguments should be number"]


def test_a_result_reads_to_the_model_as_facts_or_words_to_say():
    assert ToolResult(facts=["cup#1: 1.4 m"]).for_model() == {"status": "ok", "facts": ["cup#1: 1.4 m"]}
    assert ToolResult(said="Stopping.").for_model() == {"status": "ok", "say_exactly": "Stopping."}
    assert ToolResult(status="failed", reason="no map").for_model() == {"status": "failed", "reason": "no map"}
