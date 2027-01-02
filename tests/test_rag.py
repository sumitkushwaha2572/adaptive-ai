from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

import app.api as api_module
import app.agents.document_agent as doc_module
import app.rag.pipeline as pipeline_module
import app.rag.vector_store as vector_store_module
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


class _FakeEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 16 for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.1] * 16


def test_upload_and_list_documents_persists_across_reinit(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.delenv("DOCUMENT_DIR", raising=False)
    monkeypatch.delenv("CHROMA_DB_PATH", raising=False)
    monkeypatch.setattr(vector_store_module, "_embedding_model", _FakeEmbeddings())
    monkeypatch.setattr(
        pipeline_module,
        "load_pdf",
        lambda path: [Document(page_content="Adaptive AI persistent RAG test content.")],
    )

    client_1 = TestClient(api_module.app)

    # Initially empty manifest returns []
    initial_resp = client_1.get("/documents")
    assert initial_resp.status_code == 200
    assert initial_resp.json() == {"documents": []}

    # Upload a valid PDF
    upload_resp = client_1.post(
        "/upload",
        files={"file": ("policy.pdf", b"%PDF-1.4\n%test", "application/pdf")},
    )
    assert upload_resp.status_code == 200
    uploaded = upload_resp.json()
    assert uploaded["success"] is True
    assert uploaded["filename"] == "policy.pdf"
    doc_id = uploaded["document_id"]

    # GET /documents returns the uploaded document
    list_resp = client_1.get("/documents")
    assert list_resp.status_code == 200
    docs = list_resp.json()["documents"]
    assert len(docs) == 1
    assert docs[0]["document_id"] == doc_id

    # Simulate backend/storage reinitialization using the same DATA_DIR
    monkeypatch.setattr(vector_store_module, "_embedding_model", _FakeEmbeddings())
    client_2 = TestClient(api_module.app)

    reinit_list_resp = client_2.get("/documents")
    assert reinit_list_resp.status_code == 200
    reinit_docs = reinit_list_resp.json()["documents"]
    assert len(reinit_docs) == 1
    assert reinit_docs[0]["document_id"] == doc_id

    retrieved = query_document("persistent RAG", document_id=doc_id)
    assert "Adaptive AI persistent RAG test content." in retrieved


def test_cloud_embeddings_enabled_on_render(monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.delenv("USE_CLOUD_EMBEDDINGS", raising=False)
    monkeypatch.delenv("DEPLOYMENT_ENV", raising=False)
    assert vector_store_module._should_use_cloud_embeddings() is True

    monkeypatch.delenv("RENDER", raising=False)
    assert vector_store_module._should_use_cloud_embeddings() is False


def test_get_embedding_model_cloud_and_local_modes(monkeypatch):
    import langchain_google_genai
    import langchain_huggingface

    class FakeGoogleEmbeddings:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeHFEmbeddings:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(langchain_google_genai, "GoogleGenerativeAIEmbeddings", FakeGoogleEmbeddings)
    monkeypatch.setattr(langchain_huggingface, "HuggingFaceEmbeddings", FakeHFEmbeddings)

    # 1. Render + valid Google API key -> Google embeddings
    monkeypatch.setattr(vector_store_module, "_embedding_model", None)
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("GOOGLE_API_KEY", "valid-key")
    monkeypatch.delenv("USE_CLOUD_EMBEDDINGS", raising=False)
    monkeypatch.delenv("DEPLOYMENT_ENV", raising=False)
    model = vector_store_module.get_embedding_model()
    assert isinstance(model, FakeGoogleEmbeddings)
    assert model.kwargs["output_dimensionality"] == 384

    # 2. Render + missing Google API key -> clear error, no HuggingFace fallback
    monkeypatch.setattr(vector_store_module, "_embedding_model", None)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GOOGLE_API_KEY is required"):
        vector_store_module.get_embedding_model()

    # 3. Local environment -> HuggingFace embeddings
    monkeypatch.setattr(vector_store_module, "_embedding_model", None)
    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.delenv("DEPLOYMENT_ENV", raising=False)
    monkeypatch.delenv("USE_CLOUD_EMBEDDINGS", raising=False)
    local_model = vector_store_module.get_embedding_model()
    assert isinstance(local_model, FakeHFEmbeddings)

    # 4. Explicit cloud embeddings enabled + missing key -> clear error
    monkeypatch.setattr(vector_store_module, "_embedding_model", None)
    monkeypatch.setenv("USE_CLOUD_EMBEDDINGS", "true")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GOOGLE_API_KEY is required"):
        vector_store_module.get_embedding_model()

    monkeypatch.setattr(vector_store_module, "_embedding_model", None)
