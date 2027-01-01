from types import SimpleNamespace

import app.agents.document_agent as doc_module
from app.rag.pipeline import query_document
from app.agents.document_agent import document_agent

# Existing indexed Placement Policy PDF
DOCUMENT_ID = "31c621f8-66a1-4c77-a5c4-d3bc61c464b3"


def test_document_retrieval():

    context = query_document(
        question="What is the main topic of this document?", document_id=DOCUMENT_ID
    )

    assert context
    assert len(context) > 0


def test_document_agent(monkeypatch):

    class MockModel:
        def invoke(self, prompt):
            return SimpleNamespace(content="The document covers placement policies.")

    monkeypatch.setenv("USE_LOCAL_OLLAMA", "true")
    monkeypatch.setattr(doc_module, "get_ollama_model", lambda: MockModel())

    result = document_agent(
        query="What is the main topic of this document?", document_id=DOCUMENT_ID
    )

    assert result["agent"] == "document_agent"
    assert result["response"] == "The document covers placement policies."
