
from pathlib import Path

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

VECTOR_DB_PATH = "data/chroma_db"
COLLECTION_NAME = "adaptive_ai_documents"

_embedding_model = None


def get_embedding_model():
    global _embedding_model

    if _embedding_model is None:
        _embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )

    return _embedding_model


def get_vector_store():
    Path(VECTOR_DB_PATH).mkdir(parents=True, exist_ok=True)

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embedding_model(),
        persist_directory=VECTOR_DB_PATH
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
