
import requests
from unittest.mock import patch

from src.tools.maps import get_route


def run_test(name, exception, expected_code):

    with patch(
        "src.tools.maps.requests.post",
        side_effect=exception
    ):

        result = get_route.invoke({
            "origin": "Shaniwar Wada, Pune",
            "destination": "Aga Khan Palace, Pune",
            "travel_mode": "DRIVE"
        })

    print(f"\n{name}:")
    print(result)

    assert f'"code": "{expected_code}"' in result


def test_connection_failures():

    run_test(
        "Request timeout",
        requests.exceptions.Timeout(),
        "timeout"
    )

    run_test(
        "Connection failure",
        requests.exceptions.ConnectionError(),
        "connection_error"
    )


if __name__ == "__main__":
    test_connection_failures()
