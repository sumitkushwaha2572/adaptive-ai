
from types import SimpleNamespace

import app.agents.coding_agent as coding_module
from app.agents.coding_agent import stream_coding_agent


def test_coding_agent_stream(monkeypatch):
    class MockOllama:
        def stream(self, query):
            yield SimpleNamespace(content="def reverse_string(s):\n")
            yield SimpleNamespace(content="    return s[::-1]")

    monkeypatch.setenv("USE_LOCAL_OLLAMA", "true")
    monkeypatch.setattr(coding_module, "get_ollama_model", lambda: MockOllama())

    query = "Write a Python function to reverse a string."
    answer = "".join(stream_coding_agent(query))

    assert "reverse_string" in answer


def test_coding_agent_stream_cloud_gemini_blocks(monkeypatch):
    class FailingGroq:
        def stream(self, query):
            raise ConnectionError("Groq unavailable")

    class MockGemini:
        def stream(self, query):
            yield SimpleNamespace(content=[{"type": "thinking", "thinking": "plan"}])
            yield SimpleNamespace(content=[{"type": "text", "text": "print('ok')"}])

    monkeypatch.setenv("RENDER", "true")
    monkeypatch.delenv("USE_LOCAL_OLLAMA", raising=False)
    monkeypatch.setattr(coding_module, "get_groq_model", lambda: FailingGroq())
    monkeypatch.setattr(coding_module, "get_gemini_model", lambda: MockGemini())

    answer = "".join(stream_coding_agent("Write Python hello"))
    assert answer == "print('ok')"
