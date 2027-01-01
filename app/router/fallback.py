
from app.models.provider_factory import (
    get_gemini_model,
    get_ollama_model
)


def generate_response(prompt: str):

    # Attempt cloud inference
    try:
        print("\n[Adaptive AI] Trying Gemini...")

        model = get_gemini_model()
        response = model.invoke(prompt)

        return {
            "response": response.content,
            "provider": "Gemini",
            "fallback_used": False
        }

    except Exception as error:
        # Temporary API failures, timeouts and other provider errors
        # should not prevent local inference from being attempted.
        print(f"\n[Adaptive AI] Gemini failed: {type(error).__name__}")
        print("[Adaptive AI] Switching to local Ollama...")

    # Local fallback is outside the try block so its own errors
    # are not accidentally hidden.
    model = get_ollama_model()
    response = model.invoke(prompt)

    return {
        "response": response.content,
        "provider": "Ollama",
        "fallback_used": True
    }
