
import os
import requests

from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv(override=True)


@tool
def get_route(
    origin: str,
    destination: str,
    travel_mode: str = "DRIVE"
) -> str:
    """
    Get the route distance and estimated travel duration
    between two locations using Google Maps Routes API.
    """

    api_key = os.getenv("GOOGLE_MAPS_API_KEY")

    if not api_key:
        return "Google Maps API key is missing."

    # Normalise travel mode
    mode_mapping = {
        "DRIVE": "DRIVE",
        "DRIVING": "DRIVE",
        "WALK": "WALK",
        "WALKING": "WALK",
        "BICYCLE": "BICYCLE",
        "CYCLING": "BICYCLE",
        "BICYCLING": "BICYCLE",
        "TRANSIT": "TRANSIT",
        "PUBLIC TRANSPORT": "TRANSIT"
    }

    travel_mode = travel_mode.strip().upper()

    if travel_mode not in mode_mapping:
        return (
            f"Invalid travel mode: {travel_mode}. "
            "Choose driving, walking, cycling or transit."
        )

    travel_mode = mode_mapping[travel_mode]

    url = "https://routes.googleapis.com/directions/v2:computeRoutes"

    # Request body
    payload = {
        "origin": {
            "address": origin
        },
        "destination": {
            "address": destination
        },
        "travelMode": travel_mode,
        "units": "METRIC"
    }

    # Request headers
    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": api_key,
        "X-Goog-FieldMask": (
            "routes.distanceMeters,routes.duration"
        )
    }

    try:
        response = requests.post(
            url,
            json=payload,
            headers=headers,
            timeout=20
        )

        response.raise_for_status()

        data = response.json()

        routes = data.get("routes", [])

        if not routes:
            return "Google Maps could not find a route."

        route = routes[0]

        distance_meters = route["distanceMeters"]
        duration_seconds = float(
            route["duration"].removesuffix("s")
        )

        distance_km = distance_meters / 1000
        duration_minutes = duration_seconds / 60

        return (
            f"Route from {origin} to {destination}: "
            f"Distance: {distance_km:.2f} km. "
            f"Estimated duration: {duration_minutes:.0f} minutes. "
            f"Travel mode: {travel_mode}."
        )

    except requests.exceptions.HTTPError:
        status = response.status_code

        if status == 400:
            return "Invalid route request. Check the locations and parameters."

        elif status == 403:
            return (
                "Google Maps API access denied. "
                "Check your API key, permissions and API availability."
            )

        elif status == 404:
            return "Google Maps routing endpoint was not found."

        elif status == 429:
            return "Google Maps API usage limit reached."

        return f"Google Maps returned HTTP error {status}."

    except requests.exceptions.RequestException:
        return "Unable to connect to Google Maps."

    except (KeyError, TypeError, ValueError):
        return "Google Maps returned an unexpected response."
