
import json
from unittest.mock import patch

from langchain_core.messages import (
    HumanMessage,
    ToolMessage
)

from src.agents.graph import graph


def test_fallback_with_existing_results():

    messages = [
        HumanMessage(
            content=(
                "Check weather in Pune and find "
                "the route from Shaniwar Wada "
                "to Aga Khan Palace."
            )
        ),

        # Simulated weather failure
        ToolMessage(
            content=json.dumps({
                "ok": False,
                "data": None,
                "error": {
                    "code": "timeout",
                    "message": "Weather service timed out."
                }
            }),
            tool_call_id="weather_001",
            name="get_weather"
        ),

        # Simulated successful Maps result
        ToolMessage(
            content=json.dumps({
                "ok": True,
                "data": {
                    "origin": "Shaniwar Wada, Pune",
                    "destination": "Aga Khan Palace, Pune",
                    "distance_km": 8.63,
                    "duration_minutes": 22,
                    "travel_mode": "DRIVE"
                },
                "error": None
            }),
            tool_call_id="maps_001",
            name="get_route"
        )
    ]

    # Simulate Gemini becoming unavailable
    with patch(
        "src.agents.graph.invoke_model",
        side_effect=RuntimeError("Simulated Gemini failure")
    ):
        result = graph.invoke({
            "messages": messages,
            "fallback_required": False
        })

    print("\nFallback response:")
    print(result["messages"][-1].content)


if __name__ == "__main__":
    test_fallback_with_existing_results()
