from app.models.provider_factory import get_ollama_model, get_gemini_model
from app.rag.pipeline import query_document


def build_document_prompt(query: str, context: str) -> str:
    return f"""
You are an expert document analysis assistant.

Answer the user's question using ONLY the supplied document context.

Rules:
1. Do not invent facts or use outside knowledge.
2. If the answer is unavailable, clearly say the document does not provide it.
3. Explain the answer clearly and organize it when appropriate.
4. Preserve important technical terms, numbers, and details.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{query}
"""


def document_agent(query: str, document_id: str):
    print("\n[Document Agent] Processing document question...")

    if not document_id:
        return {
            "agent": "document_agent",
            "provider": None,
            "response": "Please select a PDF before asking a document question.",
        }

    context = query_document(question=query, document_id=document_id)

    if not context:
        return {
            "agent": "document_agent",
            "provider": None,
            "response": "No relevant information was found in the selected PDF.",
        }

    prompt = build_document_prompt(query, context)

    try:
        model = get_ollama_model()
        response = model.invoke(prompt)
        provider = "ollama"

    except Exception as error:
        print(f"[Document Agent] Ollama failed: " f"{type(error).__name__}")
        model = get_gemini_model()
        response = model.invoke(prompt)
        provider = "google"

    return {
        "agent": "document_agent",
        "provider": provider,
        "actual_model": "qwen" if provider == "ollama" else "gemini",
        "response": response.content,
    }


def stream_document_agent(query: str, document_id: str):
    """
    Retrieve relevant PDF context and stream the generated answer.
    """

    print("\n[Document Agent] Starting document streaming...")

    if not document_id:
        yield "Please select a PDF before asking a document question."
        return

    try:
        context = query_document(question=query, document_id=document_id)

        if not context:
            yield "No relevant information was found in the selected PDF."
            return

        prompt = build_document_prompt(query, context)

        # Primary model: Local Qwen
        providers = [("qwen", get_ollama_model), ("gemini", get_gemini_model)]

        for model_name, model_factory in providers:
            print(f"[Document Agent] Streaming with {model_name}...")

            token_generated = False

            try:
                model = model_factory()

                for chunk in model.stream(prompt):
                    content = getattr(chunk, "content", "")

                    if isinstance(content, str) and content:
                        token_generated = True
                        yield content

                return

            except Exception as error:
                print(
                    f"[Document Agent] {model_name} failed: " f"{type(error).__name__}"
                )

                # Never mix two partial model responses.
                if token_generated:
                    raise

                if model_name == "gemini":
                    raise

                print("[Document Agent] Trying Gemini fallback...")

    except Exception as error:
        print(f"[Document Agent] Streaming error: " f"{type(error).__name__}")
        yield "\nDocument answer generation failed. Please try again."
