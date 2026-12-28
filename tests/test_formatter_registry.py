
import json

from langchain_core.messages import ToolMessage

from src.agents.graph import format_fallback_response


def test_unknown_tool_uses_generic_formatter():

    historical_data = {
        "place": "Shaniwar Wada",
        "built_in": 1732,
        "built_by": "Bajirao I",
        "historical_significance": "Seat of the Peshwas"
    }

    tool_message = ToolMessage(
        content=json.dumps({
            "ok": True,
            "data": historical_data,
            "error": None
        }),
        tool_call_id="history_001",
        name="get_historical_information"
    )

    response = format_fallback_response([tool_message])

    print("\nGeneric formatter test:\n")
    print(response)

    assert "[SUCCESS] get_historical_information" in response
    assert '"place": "Shaniwar Wada"' in response
    assert '"built_in": 1732' in response


if __name__ == "__main__":
    test_unknown_tool_uses_generic_formatter()
