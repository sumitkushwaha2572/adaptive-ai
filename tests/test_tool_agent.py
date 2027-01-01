from types import SimpleNamespace

import app.agents.tool_agent as agent


def test_tool_agent_calculator(monkeypatch):

    fake_tool = SimpleNamespace(
        name="calculator",
        description="Calculate mathematical expressions.",
        inputSchema={
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    )

    monkeypatch.setattr(
        agent,
        "get_tools",
        lambda: [fake_tool],
    )

    class MockModel:

        def __init__(self):
            self.calls = 0

        def invoke(self, prompt):
            self.calls += 1

            if self.calls == 1:
                return SimpleNamespace(
                    content=(
                        '{"tool":"calculator",' '"arguments":{"expression":"25 * 15"}}'
                    )
                )

            return SimpleNamespace(content="The answer is 375.")

    mock_model = MockModel()

    monkeypatch.setattr(
        agent,
        "get_ollama_model",
        lambda: mock_model,
    )

    monkeypatch.setattr(
        agent,
        "execute_mcp_tool",
        lambda name, args: ["375"],
    )

    result = agent.tool_agent("Calculate 25 multiplied by 15.")

    assert result["agent"] == "tool_agent"
    assert result["tool"] == "calculator"
    assert result["tool_result"] == ["375"]
    assert result["response"] == "The answer is 375."
