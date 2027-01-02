
import os
from pathlib import Path

from langchain_chroma import Chroma

VECTOR_DB_PATH = "data/chroma_db"
COLLECTION_NAME = "adaptive_ai_documents"

_embedding_model = None


def get_vector_db_path() -> str:
    """Resolve ChromaDB persistence directory from environment or default."""
    explicit = os.getenv("CHROMA_DB_PATH")
    if explicit:
        return explicit

    data_dir = os.getenv("DATA_DIR")
    if data_dir:
        return str(Path(data_dir) / "chroma_db")

    return VECTOR_DB_PATH


def _should_use_cloud_embeddings() -> bool:
    """Use lightweight API embeddings in cloud deployments to avoid OOM."""
    explicit = os.getenv("USE_CLOUD_EMBEDDINGS")
    if explicit is not None:
        return explicit.strip().lower() in {"1", "true", "yes", "on"}

    return (
        os.getenv("RENDER", "").strip().lower() in {"1", "true", "yes"}
        or os.getenv("DEPLOYMENT_ENV", "").strip().lower() == "cloud"
    )


def get_embedding_model():
    global _embedding_model

    if _embedding_model is None:
        if _should_use_cloud_embeddings():
            api_key = (os.getenv("GOOGLE_API_KEY") or "").strip()
            if not api_key:
                raise ValueError(
                    "GOOGLE_API_KEY is required when cloud embeddings are enabled."
                )

            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            _embedding_model = GoogleGenerativeAIEmbeddings(
                model=os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001"),
                api_key=api_key,
                output_dimensionality=384,
            )
        else:
            from langchain_huggingface import HuggingFaceEmbeddings

            _embedding_model = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )

    return _embedding_model


def get_vector_store():
    db_path = get_vector_db_path()
    Path(db_path).mkdir(parents=True, exist_ok=True)

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embedding_model(),
        persist_directory=db_path,
    )


def create_vector_store(chunks, document_id: str):
    """
    Add chunks for a PDF to the shared collection.
    Each chunk is tagged with its document ID.
    """
    if not chunks:
        raise ValueError("No document chunks provided.")

    for chunk in chunks:
        chunk.metadata["document_id"] = document_id

    vector_store = get_vector_store()
    vector_store.add_documents(chunks)

    print(
        f"[RAG] Added {len(chunks)} chunks "
        f"for document ID: {document_id}"
    )

    return vector_store
