
import os
import math
import requests

from dotenv import load_dotenv
from langchain_core.tools import tool
from src.tools.tool_result import success, failure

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

    # 1. Validate input locations.
    if not isinstance(origin, str) or not origin.strip():
        return failure(
            "invalid_origin",
            "Origin must be a non-empty string."
        )

    if not isinstance(destination, str) or not destination.strip():
        return failure(
            "invalid_destination",
            "Destination must be a non-empty string."
        )

    origin = origin.strip()
    destination = destination.strip()

    # 2. Validate travel mode.
    if not isinstance(travel_mode, str):
        return failure(
            "invalid_travel_mode",
            "Travel mode must be a string."
        )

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
        return failure(
            "invalid_travel_mode",
            f"Unsupported travel mode: {travel_mode}."
        )

    travel_mode = mode_mapping[travel_mode]

    # 3. Validate API key.
    api_key = os.getenv("GOOGLE_MAPS_API_KEY")

    if not api_key:
        return failure(
            "missing_api_key",
            "Google Maps API key is missing."
        )

    # 4. Prepare API request.
    url = "https://routes.googleapis.com/directions/v2:computeRoutes"

    payload = {
        "origin": {"address": origin},
        "destination": {"address": destination},
        "travelMode": travel_mode,
        "units": "METRIC"
    }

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

        # 5. Validate API response structure.
        if not isinstance(data, dict):
            return failure(
                "invalid_response",
                "Google Maps returned an unexpected response structure."
            )

        routes = data.get("routes")

        if not isinstance(routes, list):
            return failure(
                "invalid_response",
                "Google Maps returned an invalid routes field."
            )

        if not routes:
            return failure(
                "route_not_found",
                "Google Maps could not find a route."
            )

        route = routes[0]

        if not isinstance(route, dict):
            return failure(
                "invalid_response",
                "Google Maps returned an invalid route object."
            )

        # 6. Validate distance.
        distance_meters = route.get("distanceMeters")

        if (
            isinstance(distance_meters, bool)
            or not isinstance(distance_meters, (int, float))
            or not math.isfinite(distance_meters)
            or distance_meters < 0
        ):
            return failure(
                "invalid_response",
                "Google Maps returned an invalid route distance."
            )

        # 7. Validate duration.
        duration = route.get("duration")

        if not isinstance(duration, str) or not duration.endswith("s"):
            return failure(
                "invalid_response",
                "Google Maps returned an invalid route duration."
            )

        try:
            duration_seconds = float(duration.removesuffix("s"))
        except ValueError:
            return failure(
                "invalid_response",
                "Google Maps returned a non-numeric route duration."
            )

        if (
            not math.isfinite(duration_seconds)
            or duration_seconds < 0
        ):
            return failure(
                "invalid_response",
                "Google Maps returned an invalid route duration."
            )

        # 8. Prepare standardized successful result.
        route_data = {
            "origin": origin,
            "destination": destination,
            "distance_km": round(distance_meters / 1000, 2),
            "duration_minutes": round(duration_seconds / 60),
            "travel_mode": travel_mode
        }

        return success(route_data)

    except requests.exceptions.Timeout:
        return failure(
            "timeout",
            "Google Maps request timed out."
        )

    except requests.exceptions.HTTPError:
        status = response.status_code

        if status == 400:
            return failure(
                "invalid_request",
                "Invalid route request. Check the locations and parameters."
            )

        elif status == 403:
            return failure(
                "access_denied",
                "Google Maps API access denied. Check API permissions."
            )

        elif status == 404:
            return failure(
                "endpoint_not_found",
                "Google Maps routing endpoint was not found."
            )

        elif status == 429:
            return failure(
                "rate_limit",
                "Google Maps API usage limit reached."
            )

        return failure(
            "http_error",
            f"Google Maps returned HTTP error {status}."
        )

    except requests.exceptions.RequestException:
        return failure(
            "connection_error",
            "Unable to connect to Google Maps."
        )

    except ValueError:
        return failure(
            "invalid_response",
            "Google Maps returned an invalid JSON response."
        )
