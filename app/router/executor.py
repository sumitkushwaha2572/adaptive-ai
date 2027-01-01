
import os
import time

from app.router.model_router import select_model
from app.models.provider_factory import (
    extract_text_content,
    get_gemini_model,
    get_ollama_model,
    is_local_ollama_enabled,
)

MODEL_FACTORIES = {
    "gemini": get_gemini_model,
    "qwen": get_ollama_model,
}


def is_cloud_environment():
    return bool(os.getenv("RENDER")) or os.getenv("DEPLOYMENT_ENV") == "cloud"


def get_allowed_fallback(selected_model, decision):
    allow_cloud = decision.get("allow_cloud", True)
    prefer_local = decision.get("prefer_local")
    if prefer_local is None:
        prefer_local = is_local_ollama_enabled()

    fallback_model = "qwen" if selected_model == "gemini" else "gemini"

    if fallback_model == "gemini" and not allow_cloud:
        raise RuntimeError("Fallback blocked: cloud models are disabled.")

    if fallback_model == "qwen":
        if not prefer_local:
            raise RuntimeError("Fallback blocked: local models are excluded.")
        if not is_local_ollama_enabled() or is_cloud_environment():
            raise RuntimeError(
                "Fallback blocked: local Ollama is unavailable in cloud deployment."
            )

    return fallback_model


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

    fallback_model = get_allowed_fallback(selected_model, decision)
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
        raise RuntimeError(
            f"Both models failed. Primary: {primary_error_name}; "
            f"Fallback: {type(fallback_error).__name__}"
        ) from fallback_error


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

    fallback_model = get_allowed_fallback(selected_model, decision)
    print(f"[Adaptive AI] Streaming fallback: {fallback_model}")

    model = MODEL_FACTORIES[fallback_model]()

    fallback_emitted = False
    for chunk in model.stream(query):
        content = extract_text_content(getattr(chunk, "content", ""))

        if content:
            fallback_emitted = True
            yield content

    if not fallback_emitted:
        raise RuntimeError(f"{fallback_model} returned an empty stream.")
