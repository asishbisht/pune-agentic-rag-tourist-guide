
import requests
from unittest.mock import Mock, patch

from langchain_core.messages import HumanMessage, AIMessage

from src.agents.graph import graph


def test_partial_tool_failure_with_gemini_failure():

    # Gemini's first response requests both tools
    gemini_tool_request = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "get_weather",
                "args": {"city": "Pune"},
                "id": "weather_call_001",
                "type": "tool_call"
            },
            {
                "name": "get_route",
                "args": {
                    "origin": "Shaniwar Wada",
                    "destination": "Aga Khan Palace, Pune",
                    "travel_mode": "DRIVE"
                },
                "id": "maps_call_001",
                "type": "tool_call"
            }
        ]
    )

    # Simulate a successful Google Maps HTTP response
    maps_response = Mock()
    maps_response.raise_for_status.return_value = None
    maps_response.json.return_value = {
        "routes": [
            {
                "distanceMeters": 8630,
                "duration": "1320s"
            }
        ]
    }

    # First Gemini call requests tools.
    # Second Gemini call fails.
    with patch(
        "src.agents.graph.invoke_model",
        side_effect=[
            gemini_tool_request,
            RuntimeError("Simulated Gemini failure")
        ]
    ), patch(
        "src.tools.weather.requests.get",
        side_effect=requests.exceptions.Timeout
    ), patch(
        "src.tools.maps.requests.post",
        return_value=maps_response
    ):

        result = graph.invoke({
            "messages": [
                HumanMessage(
                    content=(
                        "Check Pune weather and find the route "
                        "from Shaniwar Wada to Aga Khan Palace."
                    )
                )
            ],
            "fallback_required": False
        })

    response = result["messages"][-1].content

    print("\nComplete recovery response:\n")
    print(response)

    assert "[FAILED] get_weather" in response
    assert "[SUCCESS] get_route" in response
    assert "8.63 km" in response
    assert "22 minutes" in response


if __name__ == "__main__":
    test_partial_tool_failure_with_gemini_failure()