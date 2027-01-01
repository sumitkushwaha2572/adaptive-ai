from app.models.provider_factory import (
    extract_text_content,
    get_gemini_model,
    get_groq_model,
    get_ollama_model,
    is_local_ollama_enabled,
)
from app.rag.pipeline import query_document


def _get_document_providers(decision: dict | None = None):
    """Return ordered (model_name, factory) pairs respecting cloud/local policy."""
    local_enabled = is_local_ollama_enabled()
    allow_cloud = True if decision is None else decision.get("allow_cloud", True)
    prefer_local = local_enabled if decision is None else decision.get("prefer_local", local_enabled)

    factories = {
        "qwen": lambda: get_ollama_model(),
        "groq": lambda: get_groq_model(),
        "gemini": lambda: get_gemini_model(),
    }

    order = []
    if local_enabled and prefer_local:
        order.append("qwen")
    if allow_cloud:
        order.extend(["groq", "gemini"])

    preferred = decision.get("selected_model") if decision else None
    if preferred in order:
        order.remove(preferred)
        order.insert(0, preferred)

    if not order:
        raise RuntimeError("No eligible model available for document agent.")

    return [(name, factories[name]) for name in order]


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


def document_agent(query: str, document_id: str, decision: dict | None = None):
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
    providers = _get_document_providers(decision)
    last_error = None

    for model_name, model_factory in providers:
        try:
            model = model_factory()
            response = model.invoke(prompt)
            provider = "ollama" if model_name == "qwen" else ("groq" if model_name == "groq" else "google")
            response_text = extract_text_content(getattr(response, "content", response))

            return {
                "agent": "document_agent",
                "provider": provider,
                "actual_model": model_name,
                "response": response_text,
            }
        except Exception as error:
            last_error = error
            print(f"[Document Agent] {model_name} failed: {type(error).__name__}")

    raise RuntimeError("All permitted document models failed.") from last_error


def stream_document_agent(query: str, document_id: str, decision: dict | None = None):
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
        providers = _get_document_providers(decision)

        for index, (model_name, model_factory) in enumerate(providers):
            print(f"[Document Agent] Streaming with {model_name}...")

            token_generated = False

            try:
                model = model_factory()

                for chunk in model.stream(prompt):
                    content = extract_text_content(getattr(chunk, "content", ""))

                    if content:
                        token_generated = True
                        yield content

                if not token_generated:
                    raise RuntimeError(f"{model_name} returned an empty stream.")

                return

            except Exception as error:
                print(
                    f"[Document Agent] {model_name} failed: " f"{type(error).__name__}"
                )

                # Never mix two partial model responses.
                if token_generated:
                    raise

                if index == len(providers) - 1:
                    raise

                print(f"[Document Agent] Trying {providers[index + 1][0]} fallback...")

    except Exception as error:
        print(f"[Document Agent] Streaming error: " f"{type(error).__name__}")
        yield "\nDocument answer generation failed. Please try again."
