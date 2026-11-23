
import os
import requests

from dotenv import load_dotenv
from langchain_core.tools import tool

# Load API keys from .env
load_dotenv(override=True)


@tool
def get_weather(city: str) -> str:
    """Get current weather conditions for a city in India."""

    api_key = os.getenv("OPENWEATHER_API_KEY")

    if not api_key:
        return "Weather API key is missing."

    url = "https://api.openweathermap.org/data/2.5/weather"

    params = {
        "q": f"{city},IN",
        "appid": api_key,
        "units": "metric"
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=10
        )

        response.raise_for_status()

        data = response.json()

        city_name = data["name"]
        country = data["sys"]["country"]
        description = data["weather"][0]["description"]
        temperature = data["main"]["temp"]
        feels_like = data["main"]["feels_like"]
        humidity = data["main"]["humidity"]
        wind_speed = data["wind"]["speed"]

        return (
            f"Weather in {city_name}, {country}: "
            f"{description}. "
            f"Temperature: {temperature}°C. "
            f"Feels like: {feels_like}°C. "
            f"Humidity: {humidity}%. "
            f"Wind speed: {wind_speed} m/s."
        )

    except requests.exceptions.HTTPError:
        status = response.status_code

        if status == 401:
            return "Weather API authentication failed. Check the API key."
        elif status == 404:
            return f"City '{city}' was not found."
        elif status == 429:
            return "Weather API request limit reached."

        return f"Weather API returned HTTP error {status}."

    except requests.exceptions.RequestException:
        return "Unable to connect to the weather service."

    except (KeyError, IndexError, ValueError):
        return "Weather service returned an unexpected response."
