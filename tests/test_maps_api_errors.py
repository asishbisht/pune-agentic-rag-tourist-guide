
from unittest.mock import Mock, patch

from src.tools.maps import get_route


def test_http_error():

    with patch("src.tools.maps.requests.post") as mock_post:

        response = Mock()
        response.status_code = 403
        response.raise_for_status.side_effect = Exception("HTTP error")

        # Use the actual Requests HTTPError exception.
        import requests
        response.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=response
        )

        mock_post.return_value = response

        result = get_route.invoke({
            "origin": "Shaniwar Wada, Pune",
            "destination": "Aga Khan Palace, Pune",
            "travel_mode": "DRIVE"
        })

        print("\nHTTP error:")
        print(result)

        assert '"code": "access_denied"' in result


def test_malformed_response():

    with patch("src.tools.maps.requests.post") as mock_post:

        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"unexpected": "response"}

        mock_post.return_value = response

        result = get_route.invoke({
            "origin": "Shaniwar Wada, Pune",
            "destination": "Aga Khan Palace, Pune",
            "travel_mode": "DRIVE"
        })

        print("\nMalformed API response:")
        print(result)

        assert '"code": "invalid_response"' in result


if __name__ == "__main__":
    test_http_error()
    test_malformed_response()
