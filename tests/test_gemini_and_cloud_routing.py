from types import SimpleNamespace

import pytest

from app.models.provider_factory import (
    extract_text_content,
    is_local_ollama_enabled,
)
from app.router import executor
from app.router.model_router import select_model


def test_extract_text_content_handles_strings_and_gemini_blocks():
    assert extract_text_content("Hello") == "Hello"
    assert extract_text_content(None) == ""
    assert extract_text_content([]) == ""

    # Gemini 3+ structured blocks with thinking + text
    blocks = [
        {"type": "thinking", "thinking": "Internal chain of thought"},
        {"type": "text", "text": "Final "},
        {"type": "text", "text": "answer."},
    ]
    assert extract_text_content(blocks) == "Final answer."


def test_is_local_ollama_enabled_respects_cloud_env(monkeypatch):
    monkeypatch.delenv("USE_LOCAL_OLLAMA", raising=False)
    monkeypatch.delenv("RENDER", raising=False)
    assert is_local_ollama_enabled() is True

    monkeypatch.setenv("RENDER", "true")
    assert is_local_ollama_enabled() is False

    monkeypatch.setenv("USE_LOCAL_OLLAMA", "true")
    assert is_local_ollama_enabled() is True

    monkeypatch.setenv("USE_LOCAL_OLLAMA", "false")
    assert is_local_ollama_enabled() is False


def test_select_model_excludes_local_ollama_in_cloud(monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.delenv("USE_LOCAL_OLLAMA", raising=False)

    decision = select_model("Write Python code for binary search", use_benchmark=False)
    assert decision["selected_model"] == "groq"
    assert decision["prefer_local"] is False
    assert "qwen" not in decision["capable_models"]


def test_executor_stream_extracts_gemini_structured_chunks(monkeypatch):
    monkeypatch.setenv("RENDER", "true")

    class FakeGeminiStreamModel:
        def stream(self, query):
            yield SimpleNamespace(content=[{"type": "thinking", "thinking": "hmm"}])
            yield SimpleNamespace(content=[{"type": "text", "text": "Hello "}])
            yield SimpleNamespace(content=[{"type": "text", "text": "world"}])

    monkeypatch.setitem(
        executor.MODEL_FACTORIES,
        "gemini",
        lambda: FakeGeminiStreamModel(),
    )

    decision = {
        "task": "reasoning",
        "selected_model": "gemini",
        "allow_cloud": True,
        "prefer_local": False,
        "reason": "Test",
    }

    tokens = list(executor.stream_query("Hi", decision))
    assert tokens == ["Hello ", "world"]


def test_executor_empty_stream_does_not_fallback_to_ollama_in_cloud(monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.delenv("USE_LOCAL_OLLAMA", raising=False)

    class EmptyGeminiModel:
        def stream(self, query):
            yield SimpleNamespace(content=[])

    monkeypatch.setitem(
        executor.MODEL_FACTORIES,
        "gemini",
        lambda: EmptyGeminiModel(),
    )
    monkeypatch.setitem(
        executor.MODEL_FACTORIES,
        "qwen",
        lambda: pytest.fail("Local Ollama must not be called in cloud"),
    )

    decision = {
        "task": "reasoning",
        "selected_model": "gemini",
        "allow_cloud": True,
        "prefer_local": True,
        "reason": "Test",
    }

    with pytest.raises(RuntimeError, match="unavailable in cloud deployment"):
        list(executor.stream_query("Hi", decision))


def test_all_five_workflows_route_to_gemini_in_cloud_without_ollama(monkeypatch):
    from fastapi.testclient import TestClient
    import app.api as api_module
    import app.agents.coding_agent as coding_module
    import app.agents.document_agent as doc_module
    import app.agents.research_agent as research_module
    import app.agents.tool_agent as tool_module

    monkeypatch.setenv("RENDER", "true")
    monkeypatch.delenv("USE_LOCAL_OLLAMA", raising=False)

    # Fail immediately if any module attempts to instantiate local Ollama
    def forbid_ollama():
        raise AssertionError("Local Ollama must not be called in cloud mode")

    monkeypatch.setitem(executor.MODEL_FACTORIES, "qwen", forbid_ollama)
    monkeypatch.setattr(coding_module, "get_ollama_model", forbid_ollama)
    monkeypatch.setattr(doc_module, "get_ollama_model", forbid_ollama)
    monkeypatch.setattr(research_module, "get_ollama_model", forbid_ollama)
    monkeypatch.setattr(tool_module, "get_ollama_model", forbid_ollama)

    class FakeGroq:
        def __init__(self):
            self.calls = 0

        def stream(self, prompt):
            yield SimpleNamespace(content="Cloud OK")

        def invoke(self, prompt):
            self.calls += 1
            if "Available tools:" in prompt:
                return SimpleNamespace(
                    content='{"tool": "calculator", "arguments": {"expression": "2 + 2"}}'
                )
            return SimpleNamespace(content="2 + 2 = 4")

    fake_groq = FakeGroq()
    monkeypatch.setitem(executor.MODEL_FACTORIES, "groq", lambda: fake_groq)
    monkeypatch.setattr(coding_module, "get_groq_model", lambda: fake_groq)
    monkeypatch.setattr(doc_module, "get_groq_model", lambda: fake_groq)
    monkeypatch.setattr(research_module, "get_groq_model", lambda: fake_groq)
    monkeypatch.setattr(tool_module, "get_groq_model", lambda: fake_groq)

    monkeypatch.setattr(api_module, "load_manifest", lambda: [{"document_id": "doc-1"}])
    monkeypatch.setattr(doc_module, "query_document", lambda question, document_id: "Doc context")
    monkeypatch.setattr(
        api_module,
        "search_web",
        lambda query: [{"title": "T", "body": "B", "url": "https://example.com"}],
    )
    fake_tool = SimpleNamespace(
        name="calculator",
        description="Calc",
        inputSchema={"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
    )
    monkeypatch.setattr(tool_module, "get_tools", lambda: [fake_tool])
    monkeypatch.setattr(tool_module, "execute_mcp_tool", lambda name, args: ["4"])
    monkeypatch.setattr(api_module, "record_execution", lambda **kwargs: None)

    client = TestClient(api_module.app)

    payloads = [
        {"query": "Explain why caching helps performance"},
        {"query": "Write Python code to add two numbers"},
        {"query": "Research latest developments in AI"},
        {"query": "Summarize this PDF", "document_mode": True, "document_id": "doc-1"},
        {"query": "Calculate 2 + 2"},
    ]

    for payload in payloads:
        resp = client.post("/chat/stream", json=payload)
        assert resp.status_code == 200
        assert '"model": "groq"' in resp.text
        assert "event: done" in resp.text


def test_groq_primary_success(monkeypatch):
    monkeypatch.setenv("RENDER", "true")

    class FakeGroq:
        def invoke(self, query):
            return SimpleNamespace(content="Groq response")

        def stream(self, query):
            yield SimpleNamespace(content="Groq ")
            yield SimpleNamespace(content="stream")

    monkeypatch.setitem(executor.MODEL_FACTORIES, "groq", lambda: FakeGroq())
    monkeypatch.setitem(
        executor.MODEL_FACTORIES,
        "gemini",
        lambda: pytest.fail("Gemini fallback should not be called when Groq succeeds"),
    )

    decision = {
        "task": "reasoning",
        "selected_model": "groq",
        "allow_cloud": True,
        "prefer_local": False,
        "reason": "Test",
    }

    res = executor.execute_query("Hi", decision)
    assert res["actual_model"] == "groq"
    assert res["fallback_used"] is False
    assert res["response"] == "Groq response"

    assert list(executor.stream_query("Hi", decision)) == ["Groq ", "stream"]


def test_groq_to_gemini_fallback(monkeypatch):
    monkeypatch.setenv("RENDER", "true")

    class FailingGroq:
        def invoke(self, query):
            raise ConnectionError("Groq timeout")

        def stream(self, query):
            raise ConnectionError("Groq stream timeout")

    class FakeGemini:
        def invoke(self, query):
            return SimpleNamespace(content=[{"type": "text", "text": "Gemini fallback"}])

        def stream(self, query):
            yield SimpleNamespace(content=[{"type": "text", "text": "Gemini stream"}])

    monkeypatch.setitem(executor.MODEL_FACTORIES, "groq", lambda: FailingGroq())
    monkeypatch.setitem(executor.MODEL_FACTORIES, "gemini", lambda: FakeGemini())
    monkeypatch.setitem(
        executor.MODEL_FACTORIES,
        "qwen",
        lambda: pytest.fail("Local Ollama must not be called in cloud"),
    )

    decision = {
        "task": "reasoning",
        "selected_model": "groq",
        "allow_cloud": True,
        "prefer_local": False,
        "reason": "Test",
    }

    res = executor.execute_query("Hi", decision)
    assert res["actual_model"] == "gemini"
    assert res["fallback_used"] is True
    assert res["response"] == "Gemini fallback"

    assert list(executor.stream_query("Hi", decision)) == ["Gemini stream"]


def test_complete_provider_failure_cloud_vs_local(monkeypatch):
    class FailingModel:
        def invoke(self, query):
            raise ConnectionError("Provider down")

        def stream(self, query):
            raise ConnectionError("Provider down")

    monkeypatch.setitem(executor.MODEL_FACTORIES, "groq", lambda: FailingModel())
    monkeypatch.setitem(executor.MODEL_FACTORIES, "gemini", lambda: FailingModel())
    monkeypatch.setitem(executor.MODEL_FACTORIES, "qwen", lambda: FailingModel())

    # Cloud mode: both cloud providers fail, local Ollama is not attempted
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.delenv("USE_LOCAL_OLLAMA", raising=False)
    cloud_decision = {
        "task": "reasoning",
        "selected_model": "groq",
        "allow_cloud": True,
        "prefer_local": False,
        "reason": "Test",
    }

    with pytest.raises(RuntimeError, match="Both models failed"):
        executor.execute_query("Hi", cloud_decision)

    with pytest.raises(RuntimeError, match="All permitted streaming providers failed"):
        list(executor.stream_query("Hi", cloud_decision))

    # Local mode: groq -> gemini -> qwen all fail
    monkeypatch.delenv("RENDER", raising=False)
    local_decision = {
        "task": "reasoning",
        "selected_model": "groq",
        "allow_cloud": True,
        "prefer_local": True,
        "reason": "Test",
    }

    with pytest.raises(RuntimeError, match="Fallbacks: gemini=ConnectionError, qwen=ConnectionError"):
        executor.execute_query("Hi", local_decision)

    with pytest.raises(RuntimeError, match="groq, gemini, qwen"):
        list(executor.stream_query("Hi", local_decision))
