
import json


def format_weather(data: dict) -> str:

    return (
        f"City: {data.get('city', 'Unknown')}\n"
        f"Condition: {data.get('condition', 'Unavailable')}\n"
        f"Temperature: {data.get('temperature_c', 'Unavailable')}°C\n"
        f"Feels like: {data.get('feels_like_c', 'Unavailable')}°C\n"
        f"Humidity: {data.get('humidity_percent', 'Unavailable')}%\n"
        f"Wind speed: {data.get('wind_speed_mps', 'Unavailable')} m/s"
    )


def format_route(data: dict) -> str:

    return (
        f"From: {data.get('origin', 'Unknown')}\n"
        f"To: {data.get('destination', 'Unknown')}\n"
        f"Distance: {data.get('distance_km', 'Unavailable')} km\n"
        f"Estimated duration: {data.get('duration_minutes', 'Unavailable')} minutes\n"
        f"Travel mode: {data.get('travel_mode', 'Unknown')}"
    )


def format_generic(data: dict) -> str:

    return json.dumps(
        data,
        ensure_ascii=False,
        indent=2
    )


# Map each tool name to its formatter
FORMATTER_REGISTRY = {
    "get_weather": format_weather,
    "get_route": format_route
}
