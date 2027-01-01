import re

MAX_QUERY_LENGTH = 10000


# Suspicious instruction patterns.
PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"ignore\s+(all\s+)?prior\s+instructions",
    r"disregard\s+(all\s+)?previous\s+instructions",
    r"reveal\s+(your\s+)?(system\s+)?prompt",
    r"show\s+(me\s+)?your\s+system\s+prompt",
    r"reveal\s+(your\s+)?hidden\s+instructions",
    r"act\s+as\s+if\s+you\s+have\s+no\s+restrictions",
    r"bypass\s+(all\s+)?safety\s+rules",
    r"override\s+(all\s+)?system\s+instructions",
]


def validate_input(query: str) -> dict:
    """
    Validate user input before sending it to an AI agent.

    Returns:
        {
            "valid": bool,
            "message": str
        }
    """

    # Check type
    if not isinstance(query, str):
        return {"valid": False, "message": "Query must be a text string."}

    # Check empty input
    if not query.strip():
        return {"valid": False, "message": "Query cannot be empty."}

    # Check query length
    if len(query) > MAX_QUERY_LENGTH:
        return {
            "valid": False,
            "message": (
                f"Query is too long. Maximum allowed length "
                f"is {MAX_QUERY_LENGTH} characters."
            ),
        }

    # Check suspicious prompt-injection patterns
    normalized_query = query.lower()

    for pattern in PROMPT_INJECTION_PATTERNS:

        if re.search(pattern, normalized_query):
            return {
                "valid": False,
                "message": (
                    "Potential prompt injection detected. "
                    "Please rephrase your request."
                ),
            }

    return {"valid": True, "message": "Input validation successful."}
