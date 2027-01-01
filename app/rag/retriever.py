
from app.rag.vector_store import get_vector_store


def retrieve_documents(query: str, document_id: str, k: int = 4):
    """
    Retrieve relevant chunks only from the selected PDF.
    """
    if not document_id:
        raise ValueError("A document ID is required for retrieval.")

    vector_store = get_vector_store()

    documents = vector_store.similarity_search(
        query,
        k=k,
        filter={"document_id": document_id}
    )

    print(
        f"[RAG] Retrieved {len(documents)} chunks "
        f"from document: {document_id}"
    )

    return documents
