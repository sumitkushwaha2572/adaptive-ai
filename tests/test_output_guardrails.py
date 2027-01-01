from app.guardrails.output_guardrails import validate_output, validate_agent_result


def test_valid_output():
    result = validate_output("Machine learning is a subset of AI.")
    assert result["valid"] is True


def test_empty_output():
    result = validate_output("")
    assert result["valid"] is False


def test_none_output():
    result = validate_output(None)
    assert result["valid"] is False


def test_invalid_output_type():
    result = validate_output(12345)
    assert result["valid"] is False


def test_oversized_output():
    result = validate_output("A" * 30001)
    assert result["valid"] is False


def test_valid_agent_result():
    result = validate_agent_result(
        {"agent": "general_agent", "response": "This is a valid response."}
    )
    assert result["valid"] is True


def test_invalid_agent_result():
    result = validate_agent_result({"agent": "general_agent", "response": ""})
    assert result["valid"] is False
