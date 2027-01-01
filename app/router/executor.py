import time

from app.router.model_router import select_model
from app.models.provider_factory import (
    get_gemini_model,
    get_ollama_model,
)

MODEL_FACTORIES = {
    "gemini": get_gemini_model,
    "qwen": get_ollama_model,
}


def get_allowed_fallback(selected_model, decision):
    """
    Return the fallback model only if routing policy allows it.
    """

    allow_cloud = decision.get("allow_cloud", True)
    prefer_local = decision.get("prefer_local", True)

    fallback_model = "qwen" if selected_model == "gemini" else "gemini"

    if fallback_model == "gemini" and not allow_cloud:
        raise RuntimeError("Fallback blocked: cloud models are disabled.")

    if fallback_model == "qwen" and not prefer_local:
        raise RuntimeError("Fallback blocked: local models are excluded.")

    return fallback_model


def execute_query(query: str, decision=None):

    total_start = time.perf_counter()

    if decision is None:
        decision = select_model(query)

    selected_model = decision["selected_model"]

    print(f"\n[Adaptive AI] Task: {decision['task']}")
    print(f"[Adaptive AI] Selected model: {selected_model}")

    try:
        init_start = time.perf_counter()

        model = MODEL_FACTORIES[selected_model]()

        init_end = time.perf_counter()

        response = model.invoke(query)

        inference_end = time.perf_counter()

        print(f"[Timing] Model initialization: " f"{init_end - init_start:.2f}s")
        print(f"[Timing] Model inference: " f"{inference_end - init_end:.2f}s")
        print(f"[Timing] Total executor: " f"{inference_end - total_start:.2f}s")

        return {
            "task": decision["task"],
            "selected_model": selected_model,
            "actual_model": selected_model,
            "response": response.content,
            "fallback_used": False,
            "reason": decision["reason"],
        }

    except Exception as error:
        primary_error = error
        primary_error_name = type(error).__name__

        print(f"[Adaptive AI] {selected_model} failed: " f"{primary_error_name}")

    # Check policy before attempting fallback.
    try:
        fallback_model = get_allowed_fallback(
            selected_model,
            decision,
        )
    except RuntimeError as policy_error:
        raise policy_error from primary_error

    print(f"[Adaptive AI] Trying fallback: {fallback_model}")

    try:
        fallback_start = time.perf_counter()

        model = MODEL_FACTORIES[fallback_model]()

        response = model.invoke(query)

        fallback_end = time.perf_counter()

        print(f"[Timing] Fallback execution: " f"{fallback_end - fallback_start:.2f}s")

        return {
            "task": decision["task"],
            "selected_model": selected_model,
            "actual_model": fallback_model,
            "response": response.content,
            "fallback_used": True,
            "reason": decision["reason"],
        }

    except Exception as fallback_error:
        fallback_error_name = type(fallback_error).__name__

        raise RuntimeError(
            f"Both models failed. "
            f"Primary: {primary_error_name}; "
            f"Fallback: {fallback_error_name}"
        ) from fallback_error


def stream_query(query: str, decision=None):
    """
    Stream from the selected model.

    Fallback is attempted only if:
    1. The primary model fails before producing output.
    2. Routing policy permits the fallback model.
    """

    if decision is None:
        decision = select_model(query)

    selected_model = decision["selected_model"]

    print(f"\n[Adaptive AI] Streaming with: {selected_model}")

    emitted_tokens = False

    try:
        model = MODEL_FACTORIES[selected_model]()

        for chunk in model.stream(query):
            content = getattr(chunk, "content", "")

            if isinstance(content, str) and content:
                emitted_tokens = True
                yield content

        return

    except Exception as error:
        primary_error = error

        print(f"[Adaptive AI] Streaming failed: " f"{type(error).__name__}")

        # Never mix partial primary and fallback responses.
        if emitted_tokens:
            raise RuntimeError(
                f"{selected_model} failed after streaming began. "
                "Fallback was not attempted."
            ) from error

    # Enforce policy before attempting fallback.
    try:
        fallback_model = get_allowed_fallback(
            selected_model,
            decision,
        )
    except RuntimeError as policy_error:
        raise policy_error from primary_error

    print(f"[Adaptive AI] Streaming fallback: {fallback_model}")

    model = MODEL_FACTORIES[fallback_model]()

    for chunk in model.stream(query):
        content = getattr(chunk, "content", "")

        if isinstance(content, str) and content:
            yield content
