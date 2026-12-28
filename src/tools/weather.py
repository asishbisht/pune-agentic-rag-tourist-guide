
import os
from datetime import datetime, timezone
import requests

from dotenv import load_dotenv
from langchain_core.tools import tool
from src.tools.tool_result import success, failure

# Load API keys from .env
load_dotenv()


@tool
def get_weather(city: str) -> str:
    """Get current weather conditions for a city in India."""

    if not isinstance(city, str) or not city.strip():
        return failure("invalid_city", "Please provide a valid city name.")

    city = city.strip()
    api_key = os.getenv("OPENWEATHER_API_KEY")

    if not api_key:
        return failure(
            "missing_api_key",
            "Weather API key is missing."
        )

    url = "https://api.openweathermap.org/data/2.5/weather"

    params = {
        "q": f"{city},IN",
        "appid": api_key,
        "units": "metric"
    }

    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        weather_data = {
            "city": data["name"],
            "country": data["sys"]["country"],
            "condition": data["weather"][0]["description"],
            "temperature_c": data["main"]["temp"],
            "feels_like_c": data["main"]["feels_like"],
            "humidity_percent": data["main"]["humidity"],
            "wind_speed_mps": data["wind"]["speed"],
            "observed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")
        }

        return success(weather_data)

    except requests.exceptions.Timeout:
        return failure(
            "timeout",
            "Weather service timed out."
        )

    except requests.exceptions.HTTPError:
        status = response.status_code

        if status == 401:
            return failure(
                "authentication_error",
                "Weather API authentication failed. Check the API key."
            )

        elif status == 404:
            return failure(
                "city_not_found",
                f"City '{city}' was not found."
            )

        elif status == 429:
            return failure(
                "rate_limit",
                "Weather API request limit reached."
            )

        return failure(
            "http_error",
            f"Weather API returned HTTP error {status}."
        )

    except requests.exceptions.RequestException:
        return failure(
            "connection_error",
            "Unable to connect to the weather service."
        )

    except (KeyError, IndexError, ValueError):
        return failure(
            "invalid_response",
            "Weather service returned an unexpected response."
        )
