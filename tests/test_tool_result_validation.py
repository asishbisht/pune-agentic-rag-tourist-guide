
from src.agents.graph import extract_tool_result


def test_invalid_results():

    test_cases = [
        ("", "empty_tool_output"),
        ("{invalid json}", "invalid_tool_output"),
        ("[]", "unsupported_output"),
        ('"Hello"', "unsupported_output"),
        ('{"temperature": 27}', "invalid_tool_structure"),
        (
            '{"ok": true, "data": null, "error": null}',
            "invalid_tool_structure"
        )
    ]

    for content, expected_code in test_cases:

        result = extract_tool_result(content)

        actual_code = result["error"]["code"]

        print(
            f"Input: {content!r} | "
            f"Expected: {expected_code} | "
            f"Actual: {actual_code}"
        )

        assert actual_code == expected_code
def test_valid_results():

    valid_cases = [
        {
            "ok": True,
            "data": {"city": "Pune"},
            "error": None
        },
        {
            "ok": False,
            "data": None,
            "error": {
                "code": "timeout",
                "message": "Weather service timed out."
            }
        }
    ]

    for content in valid_cases:

        result = extract_tool_result(content)

        assert result == content

    print("Both valid result cases passed.")
if __name__ == "__main__":
    test_invalid_results()
    test_valid_results()