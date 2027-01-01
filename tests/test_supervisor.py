
import pytest

from app.agents.supervisor import run_supervisor


@pytest.mark.integration
def test_supervisor_coding_request():

    result = run_supervisor(
        "Write Python code for binary search"
    )

    assert result["task"] == "coding"
    assert result["decision"]["selected_model"] == "qwen"
    assert result["result"]["actual_model"] == "qwen"
    assert result["result"]["response"]
