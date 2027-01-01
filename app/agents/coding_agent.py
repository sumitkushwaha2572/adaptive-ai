
import time
from app.models.provider_factory import get_ollama_model, get_gemini_model


def coding_agent(query: str):
    print("\n[Coding Agent] Processing request...")

    start = time.perf_counter()

    try:
        model = get_ollama_model()
        model_load_time = time.perf_counter()

        response = model.invoke(query)
        inference_end = time.perf_counter()

        provider = "ollama"

    except Exception as error:
        print(f"[Coding Agent] Ollama failed: {type(error).__name__}")

        model = get_gemini_model()
        model_load_time = time.perf_counter()

        response = model.invoke(query)
        inference_end = time.perf_counter()

        provider = "google"

    print(f"[Timing] Model initialization: {model_load_time - start:.2f}s")
    print(f"[Timing] Model inference: {inference_end - model_load_time:.2f}s")
    print(f"[Timing] Total coding agent: {inference_end - start:.2f}s")

    return {
        "agent": "coding_agent",
        "provider": provider,
        "actual_model": "qwen" if provider == "ollama" else "gemini",
        "response": response.content
    }

def stream_coding_agent(query: str):
    """
    Stream Coding Agent responses token by token.
    Uses Qwen first and Gemini as fallback.
    """

    from app.models.provider_factory import (
        get_ollama_model,
        get_gemini_model
    )

    providers = [
        ("qwen", get_ollama_model),
        ("gemini", get_gemini_model)
    ]

    for model_name, model_factory in providers:

        print(f"[Coding Agent] Streaming with {model_name}")

        try:
            model = model_factory()
            token_generated = False

            for chunk in model.stream(query):
                content = getattr(chunk, "content", "")

                if isinstance(content, str) and content:
                    token_generated = True
                    yield content

            return

        except Exception as error:

            print(
                f"[Coding Agent] {model_name} streaming failed: "
                f"{type(error).__name__}: {error}"
            )

            # Avoid mixing two model responses if the first
            # provider fails after already generating tokens.
            if token_generated:
                raise

            if model_name == "gemini":
                raise

            print("[Coding Agent] Trying Gemini fallback...")

