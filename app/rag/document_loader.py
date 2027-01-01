
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader


def load_pdf(file_path: str):

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    loader = PyPDFLoader(str(path))
    documents = loader.load()

    if not documents:
        raise ValueError("No text could be extracted from the PDF.")

    print(f"[RAG] Loaded {len(documents)} PDF pages")

    return documents
