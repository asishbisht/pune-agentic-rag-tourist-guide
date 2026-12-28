import json
from langchain_core.messages import HumanMessage, ToolMessage
from src.agents.graph import format_fallback_response


def tool_result(name, value):
    return ToolMessage(
        content=json.dumps({"ok": True, "data": {"value": value}, "error": None}),
        tool_call_id=f"call_{name}_{value}",
        name=name,
    )


def test_fallback_does_not_reuse_previous_turn_tool_results():
    messages = [
        HumanMessage(content="Earlier query"),
        tool_result("get_weather", "old weather"),
        HumanMessage(content="New query"),
        tool_result("get_route", "current route"),
    ]
    response = format_fallback_response(messages)
    assert "current route" in response
    assert "old weather" not in response
