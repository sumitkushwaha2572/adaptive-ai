from types import SimpleNamespace

import app.agents.document_agent as doc_module
from app.agents.document_agent import stream_document_agent


def test_document_agent_stream(monkeypatch):
    document_id = "31c621f8-66a1-4c77-a5c4-d3bc61c464b3"
    query = "Summarize the important placement policies and eligibility criteria."

    class MockOllama:
        def stream(self, prompt):
            yield SimpleNamespace(content="Placement ")
            yield SimpleNamespace(content="eligibility summary.")

    monkeypatch.setenv("USE_LOCAL_OLLAMA", "true")
    monkeypatch.setattr(doc_module, "query_document", lambda question, document_id: "Eligible students...")
    monkeypatch.setattr(doc_module, "get_ollama_model", lambda: MockOllama())

    answer = "".join(stream_document_agent(query, document_id))
    assert answer == "Placement eligibility summary."


def test_document_agent_stream_cloud_gemini_blocks(monkeypatch):
    class FailingGroq:
        def stream(self, prompt):
            raise ConnectionError("Groq unavailable")

    class MockGemini:
        def stream(self, prompt):
            yield SimpleNamespace(content=[{"type": "thinking", "thinking": "check"}])
            yield SimpleNamespace(content=[{"type": "text", "text": "Cloud doc answer."}])

    monkeypatch.setenv("RENDER", "true")
    monkeypatch.delenv("USE_LOCAL_OLLAMA", raising=False)
    monkeypatch.setattr(doc_module, "query_document", lambda question, document_id: "Context")
    monkeypatch.setattr(doc_module, "get_groq_model", lambda: FailingGroq())
    monkeypatch.setattr(doc_module, "get_gemini_model", lambda: MockGemini())

    answer = "".join(stream_document_agent("Summarize", "doc-1"))
    assert answer == "Cloud doc answer."
