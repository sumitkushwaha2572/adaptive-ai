
import time
from app.models.provider_factory import (
    extract_text_content,
    get_gemini_model,
    get_groq_model,
    get_ollama_model,
    is_local_ollama_enabled,
)


def _get_coding_providers(decision: dict | None = None):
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
        raise RuntimeError("No eligible model available for coding agent.")

    return [(name, factories[name]) for name in order]


def coding_agent(query: str, decision: dict | None = None):
    print("\n[Coding Agent] Processing request...")

    start = time.perf_counter()
    providers = _get_coding_providers(decision)
    last_error = None

    for model_name, model_factory in providers:
        try:
            model = model_factory()
            model_load_time = time.perf_counter()

            response = model.invoke(query)
            inference_end = time.perf_counter()

            provider = "ollama" if model_name == "qwen" else ("groq" if model_name == "groq" else "google")
            response_text = extract_text_content(getattr(response, "content", response))

            print(f"[Timing] Model initialization: {model_load_time - start:.2f}s")
            print(f"[Timing] Model inference: {inference_end - model_load_time:.2f}s")
            print(f"[Timing] Total coding agent: {inference_end - start:.2f}s")

            return {
                "agent": "coding_agent",
                "provider": provider,
                "actual_model": model_name,
                "response": response_text,
            }
        except Exception as error:
            last_error = error
            print(f"[Coding Agent] {model_name} failed: {type(error).__name__}")

    raise RuntimeError("All permitted coding models failed.") from last_error


def stream_coding_agent(query: str, decision: dict | None = None):
    """
    Stream Coding Agent responses token by token.
    Uses Qwen first locally when available, and Gemini in cloud or as fallback.
    """
    providers = _get_coding_providers(decision)

    for index, (model_name, model_factory) in enumerate(providers):
        print(f"[Coding Agent] Streaming with {model_name}")
        token_generated = False

        try:
            model = model_factory()

            for chunk in model.stream(query):
                content = extract_text_content(getattr(chunk, "content", ""))

                if content:
                    token_generated = True
                    yield content

            if not token_generated:
                raise RuntimeError(f"{model_name} returned an empty stream.")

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

            if index == len(providers) - 1:
                raise

            print(f"[Coding Agent] Trying {providers[index + 1][0]} fallback...")

