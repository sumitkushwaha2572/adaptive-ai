MAX_OUTPUT_LENGTH = 30000


def validate_output(response) -> dict:
    """
    Validate an AI-generated response before returning it.
    """

    # Check for missing output
    if response is None:
        return {"valid": False, "message": "AI generated an empty response."}

    # Check response type
    if not isinstance(response, str):
        return {"valid": False, "message": "AI response must be a text string."}

    # Check empty or whitespace-only response
    if not response.strip():
        return {"valid": False, "message": "AI generated an empty response."}

    # Check output length
    if len(response) > MAX_OUTPUT_LENGTH:
        return {
            "valid": False,
            "message": "AI response exceeded the maximum allowed length.",
        }

    return {"valid": True, "message": "Output validation successful."}


def validate_agent_result(result: dict) -> dict:
    """
    Validate the result returned by an agent.
    """

    if not isinstance(result, dict):
        return {"valid": False, "message": "Agent returned an invalid result object."}

    response = result.get("response")

    validation = validate_output(response)

    if not validation["valid"]:
        return validation

    return {"valid": True, "message": "Agent result validation successful."}
