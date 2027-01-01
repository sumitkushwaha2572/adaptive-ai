
import os
import time

from app.router.model_router import select_model
from app.models.provider_factory import (
    extract_text_content,
    get_gemini_model,
    get_groq_model,
    get_ollama_model,
    is_local_ollama_enabled,
)

MODEL_FACTORIES = {
    "groq": get_groq_model,
    "gemini": get_gemini_model,
    "qwen": get_ollama_model,
}


def is_cloud_environment():
    return bool(os.getenv("RENDER")) or os.getenv("DEPLOYMENT_ENV") == "cloud"


def get_allowed_fallbacks(selected_model, decision):
    """
    Return ordered fallback models permitted by routing policy and environment.
    """
    allow_cloud = decision.get("allow_cloud", True)
    prefer_local = decision.get("prefer_local")
    if prefer_local is None:
        prefer_local = is_local_ollama_enabled()

    local_available = prefer_local and is_local_ollama_enabled() and not is_cloud_environment()

    fallbacks = []
    if selected_model == "groq":
        if allow_cloud:
            fallbacks.append("gemini")
        if local_available:
            fallbacks.append("qwen")
    elif selected_model == "gemini":
        if local_available:
            fallbacks.append("qwen")
    elif selected_model == "qwen":
        if allow_cloud:
            fallbacks.extend(["groq", "gemini"])

    if not fallbacks:
        if selected_model == "qwen" and not allow_cloud:
            raise RuntimeError("Fallback blocked: cloud models are disabled.")
        if not prefer_local:
            raise RuntimeError("Fallback blocked: local models are excluded.")
        if not is_local_ollama_enabled() or is_cloud_environment():
            raise RuntimeError(
                "Fallback blocked: local Ollama is unavailable in cloud deployment."
            )
        raise RuntimeError("No fallback models are permitted by routing policy.")

    return fallbacks


def get_allowed_fallback(selected_model, decision):
    """Return the first allowed fallback model."""
    return get_allowed_fallbacks(selected_model, decision)[0]


def execute_query(query: str, decision=None):
    total_start = time.perf_counter()

    if decision is None:
        decision = select_model(query)

    selected_model = decision["selected_model"]

    print(f"\n[Adaptive AI] Task: {decision['task']}")
    print(f"[Adaptive AI] Selected model: {selected_model}")

    try:
        model = MODEL_FACTORIES[selected_model]()
        response = model.invoke(query)
        response_text = extract_text_content(getattr(response, "content", response))

        print(f"[Timing] Total executor: {time.perf_counter() - total_start:.2f}s")

        return {
            "task": decision["task"],
            "selected_model": selected_model,
            "actual_model": selected_model,
            "response": response_text,
            "fallback_used": False,
            "reason": decision["reason"],
        }

    except Exception as error:
        primary_error = error
        primary_error_name = type(error).__name__
        print(f"[Adaptive AI] {selected_model} failed: {primary_error_name}")

    fallback_models = get_allowed_fallbacks(selected_model, decision)
    fallback_errors = []

    for fallback_model in fallback_models:
        print(f"[Adaptive AI] Trying fallback: {fallback_model}")

        try:
            model = MODEL_FACTORIES[fallback_model]()
            response = model.invoke(query)
            response_text = extract_text_content(getattr(response, "content", response))

            return {
                "task": decision["task"],
                "selected_model": selected_model,
                "actual_model": fallback_model,
                "response": response_text,
                "fallback_used": True,
                "reason": decision["reason"],
            }

        except Exception as fallback_error:
            fallback_errors.append(f"{fallback_model}={type(fallback_error).__name__}")
            last_error = fallback_error

    if len(fallback_models) == 1:
        raise RuntimeError(
            f"Both models failed. Primary: {primary_error_name}; "
            f"Fallback: {fallback_errors[0]}"
        ) from last_error

    raise RuntimeError(
        f"All models failed. Primary: {primary_error_name}; "
        f"Fallbacks: {', '.join(fallback_errors)}"
    ) from last_error


def stream_query(query: str, decision=None):
    if decision is None:
        decision = select_model(query)

    selected_model = decision["selected_model"]

    print(f"\n[Adaptive AI] Streaming with: {selected_model}")

    emitted_tokens = False

    try:
        model = MODEL_FACTORIES[selected_model]()

        for chunk in model.stream(query):
            content = extract_text_content(getattr(chunk, "content", ""))

            if content:
                emitted_tokens = True
                yield content

        if not emitted_tokens:
            raise RuntimeError(f"{selected_model} returned an empty stream.")

        return

    except Exception as error:
        primary_error = error
        print(f"[Adaptive AI] Streaming failed: {type(error).__name__}")

        if emitted_tokens:
            raise RuntimeError(
                f"{selected_model} failed after streaming began. "
                "Fallback was not attempted."
            ) from error

    fallback_models = get_allowed_fallbacks(selected_model, decision)
    last_error = primary_error

    for fallback_model in fallback_models:
        print(f"[Adaptive AI] Streaming fallback: {fallback_model}")
        fallback_emitted = False

        try:
            model = MODEL_FACTORIES[fallback_model]()

            for chunk in model.stream(query):
                content = extract_text_content(getattr(chunk, "content", ""))

                if content:
                    fallback_emitted = True
                    yield content

            if not fallback_emitted:
                raise RuntimeError(f"{fallback_model} returned an empty stream.")

            return

        except Exception as fallback_error:
            last_error = fallback_error
            print(f"[Adaptive AI] Fallback {fallback_model} failed: {type(fallback_error).__name__}")

            if fallback_emitted:
                raise RuntimeError(
                    f"{fallback_model} failed after streaming began. "
                    "Fallback was not attempted."
                ) from fallback_error

    raise RuntimeError(
        f"All permitted streaming providers failed ({selected_model}, {', '.join(fallback_models)})."
    ) from last_error
