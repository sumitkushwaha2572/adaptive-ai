
from uuid import uuid4

from app.rag.document_loader import load_pdf
from app.rag.text_splitter import split_documents
from app.rag.vector_store import create_vector_store
from app.rag.retriever import retrieve_documents


def ingest_document(file_path: str):
    documents = load_pdf(file_path)
    chunks = split_documents(documents)

    # Generate a unique ID for this PDF
    document_id = str(uuid4())

    create_vector_store(
        chunks=chunks,
        document_id=document_id
    )

    return {
        "document_id": document_id,
        "file": file_path,
        "pages": len(documents),
        "chunks": len(chunks),
        "status": "success"
    }


def query_document(question: str, document_id: str):
    documents = retrieve_documents(
        query=question,
        document_id=document_id
    )

    if not documents:
        return ""

    return "\n\n".join(
        document.page_content for document in documents
    )
