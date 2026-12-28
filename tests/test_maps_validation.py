
from unittest.mock import Mock, patch

from src.tools.maps import get_route


def run_test(name, api_response, expected_code):

    with patch(
        "src.tools.maps.requests.post"
    ) as mock_post:

        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = api_response

        mock_post.return_value = mock_response

        result = get_route.invoke({
            "origin": "Shaniwar Wada, Pune",
            "destination": "Aga Khan Palace, Pune",
            "travel_mode": "DRIVE"
        })

        print(f"\n{name}:")
        print(result)

        assert f'"code": "{expected_code}"' in result


def test_invalid_routes():

    run_test(
        "Invalid distance",
        {
            "routes": [{
                "distanceMeters": "banana",
                "duration": "1320s"
            }]
        },
        "invalid_response"
    )

    run_test(
        "Negative distance",
        {
            "routes": [{
                "distanceMeters": -500,
                "duration": "1320s"
            }]
        },
        "invalid_response"
    )

    run_test(
        "Invalid duration",
        {
            "routes": [{
                "distanceMeters": 8630,
                "duration": "banana"
            }]
        },
        "invalid_response"
    )

    run_test(
        "Empty routes",
        {"routes": []},
        "route_not_found"
    )

    run_test(
        "Missing distance",
        {
            "routes": [{
                "duration": "1320s"
            }]
        },
        "invalid_response"
    )


if __name__ == "__main__":
    test_invalid_routes()
