MODEL_REGISTRY = {
    "groq": {
        "provider": "groq",
        "model_name": "openai/gpt-oss-120b",
        "deployment": "cloud",
        "modalities": ["text"],
        "strengths": [
            "coding",
            "reasoning",
            "general_qa",
            "summarization",
            "research",
        ],
        "cost_tier": "paid_api",
        "local": False,
    },
    "gemini": {
        "provider": "google",
        "model_name": "gemini-3.8-flash",
        "deployment": "cloud",
        "modalities": ["text", "image"],
        "strengths": [
            "coding",
            "reasoning",
            "general_qa",
            "summarization",
            "research",
            "multimodal",
        ],
        "cost_tier": "paid_api",
        "local": False,
    },
    "qwen": {
        "provider": "ollama",
        "model_name": "qwen2.5:3b",
        "deployment": "local",
        "modalities": ["text"],
        "strengths": [
            "coding",
            "general_qa",
            "summarization",
            "basic_reasoning",
            "reasoning",
            "research",
        ],
        "cost_tier": "local_compute",
        "local": True,
    },
}


def get_model_info(model_name: str):
    return MODEL_REGISTRY.get(model_name)


def get_available_models():
    return list(MODEL_REGISTRY.keys())


def get_models_for_task(task: str):
    """Return models whose declared strengths support a task."""

    return [name for name, info in MODEL_REGISTRY.items() if task in info["strengths"]]
