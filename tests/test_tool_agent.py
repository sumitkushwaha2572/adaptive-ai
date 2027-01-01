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


def test_tool_agent_cloud_gemini_fenced_json(monkeypatch):

    fake_tool = SimpleNamespace(
        name="calculator",
        description="Calculate mathematical expressions.",
        inputSchema={
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    )

    monkeypatch.setenv("RENDER", "true")
    monkeypatch.delenv("USE_LOCAL_OLLAMA", raising=False)
    monkeypatch.setattr(agent, "get_tools", lambda: [fake_tool])
    monkeypatch.setattr(agent, "execute_mcp_tool", lambda name, args: ["42"])

    class MockGemini:
        def __init__(self):
            self.calls = 0

        def invoke(self, prompt):
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(
                    content=[
                        {"type": "thinking", "thinking": "use calculator"},
                        {
                            "type": "text",
                            "text": '```json\n{"tool": "calculator", "arguments": {"expression": "6 * 7"}}\n```',
                        },
                    ]
                )
            return SimpleNamespace(content=[{"type": "text", "text": "The result is 42."}])

    class FailingGroq:
        def invoke(self, prompt):
            raise ConnectionError("Groq unavailable")

    monkeypatch.setattr(agent, "get_groq_model", lambda: FailingGroq())
    monkeypatch.setattr(agent, "get_gemini_model", lambda: MockGemini())

    result = agent.tool_agent("Calculate 6 * 7")

    assert result["tool"] == "calculator"
    assert result["tool_result"] == ["42"]
    assert result["response"] == "The result is 42."
