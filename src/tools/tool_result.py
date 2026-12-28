
import json


def success(data: dict) -> str:
    """Create a standardized successful tool result."""

    result = {
        "ok": True,
        "data": data,
        "error": None
    }

    return json.dumps(result, ensure_ascii=False)


def failure(code: str, message: str) -> str:
    """Create a standardized failed tool result."""

    result = {
        "ok": False,
        "data": None,
        "error": {
            "code": code,
            "message": message
        }
    }

    return json.dumps(result, ensure_ascii=False)
