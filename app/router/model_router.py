from app.router.task_classifier import classify_task
from app.models.registry import get_model_info, get_models_for_task
from app.models.provider_factory import is_local_ollama_enabled
from app.router.performance_router import get_performance_recommendation

MODEL_PREFERENCES = {
    "coding": ["qwen", "groq", "gemini"],
    "summarization": ["qwen", "groq", "gemini"],
    "reasoning": ["groq", "gemini", "qwen"],
    "general_qa": ["qwen", "groq", "gemini"],
    "research": ["groq", "gemini", "qwen"],
}


def select_model(
    query: str,
    prefer_local: bool | None = None,
    allow_cloud: bool = True,
    use_benchmark: bool = True,
):
    if prefer_local is None:
        prefer_local = is_local_ollama_enabled()

    task = classify_task(query)

    capable_models = get_models_for_task(task)

    eligible_models = []

    for model_name in capable_models:

        model_info = get_model_info(model_name)

        if not model_info:
            continue

        is_local = model_info["local"]

        # Exclude cloud models when cloud is disabled.
        if not allow_cloud and not is_local:
            continue

        # Exclude local models when local preference is disabled.
        if not prefer_local and is_local:
            continue

        eligible_models.append(model_name)

    if not eligible_models:
        raise ValueError(
            f"No eligible model available for task: {task}. "
            f"prefer_local={prefer_local}, allow_cloud={allow_cloud}"
        )

    preferences = MODEL_PREFERENCES.get(task, eligible_models)

    # Rule-based model selection.
    selected_model = next(
        (name for name in preferences if name in eligible_models),
        eligible_models[0],
    )

    routing_method = "rule_based"
    reason = f"Selected {selected_model} using task preferences."

    # Adaptive performance-based selection.
    if use_benchmark:

        recommendation = get_performance_recommendation(
            task=task,
            eligible_models=eligible_models,
        )

        if recommendation:

            recommended_model = recommendation["model"]

            # Never select a model outside the eligible set.
            if recommended_model in eligible_models:

                selected_model = recommended_model
                routing_method = "performance_based"

                reason = (
                    f"Selected {selected_model} using adaptive performance data. "
                    f"Average latency: {recommendation['latency_ms']} ms; "
                    f"success rate: "
                    f"{recommendation['success_rate'] * 100:.1f}%; "
                    f"benchmark runs: {recommendation['total_runs']}; "
                    f"quality rating: "
                    f"{recommendation['quality_rating'] if recommendation['quality_used'] else 'insufficient feedback'}."
                )

    model_info = get_model_info(selected_model)

    return {
        "task": task,
        "selected_model": selected_model,
        "provider": model_info["provider"],
        "deployment": model_info["deployment"],
        "capable_models": eligible_models,
        "prefer_local": prefer_local,
        "allow_cloud": allow_cloud,
        "routing_method": routing_method,
        "reason": reason,
    }
