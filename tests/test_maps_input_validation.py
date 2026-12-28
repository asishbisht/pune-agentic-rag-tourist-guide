
from pydantic import ValidationError

from src.tools.maps import get_route


def run_test(name, arguments, expected_code):

    result = get_route.invoke(arguments)

    print(f"\n{name}:")
    print(result)

    assert f'"code": "{expected_code}"' in result


def test_invalid_inputs():

    # Test 1: Empty origin
    run_test(
        "Empty origin",
        {
            "origin": "",
            "destination": "Aga Khan Palace, Pune",
            "travel_mode": "DRIVE"
        },
        "invalid_origin"
    )

    # Test 2: Blank destination
    run_test(
        "Blank destination",
        {
            "origin": "Shaniwar Wada, Pune",
            "destination": "   ",
            "travel_mode": "DRIVE"
        },
        "invalid_destination"
    )

    # Test 3: Unsupported travel mode
    run_test(
        "Unsupported travel mode",
        {
            "origin": "Shaniwar Wada, Pune",
            "destination": "Aga Khan Palace, Pune",
            "travel_mode": "FLYING"
        },
        "invalid_travel_mode"
    )

    # Test 4: Non-string travel mode
    try:
        get_route.invoke({
            "origin": "Shaniwar Wada, Pune",
            "destination": "Aga Khan Palace, Pune",
            "travel_mode": 123
        })

    except ValidationError:
        print("\nNon-string travel mode:")
        print("Passed: Rejected by Pydantic validation.")

    else:
        raise AssertionError(
            "Expected Pydantic to reject non-string travel_mode."
        )


if __name__ == "__main__":
    test_invalid_inputs()
