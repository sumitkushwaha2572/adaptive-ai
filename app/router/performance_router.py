from app.monitoring.benchmark import get_benchmark_summary
from app.monitoring.feedback import get_feedback_summary

MIN_BENCHMARK_RUNS = 3
MIN_FEEDBACK_RATINGS = 3


def get_performance_recommendation(task: str, eligible_models: list):

    try:
        benchmark_data = get_benchmark_summary()
        feedback_data = get_feedback_summary()

    except Exception as error:
        print(f"[Performance Router] Data unavailable: {error}")
        return None

    candidates = []

    for item in benchmark_data:

        model = item["model"]

        if model not in eligible_models:
            continue

        if item["task"] != task:
            continue

        total_runs = item["total_runs"]
        successful_runs = item["successful_runs"]

        if total_runs < MIN_BENCHMARK_RUNS:
            continue

        if successful_runs == 0:
            continue

        success_rate = successful_runs / total_runs
        latency = item["average_latency_ms"]

        # Find quality feedback for this model and task.
        feedback = next(
            (
                entry
                for entry in feedback_data
                if entry["model"] == model and entry["task"] == task
            ),
            None,
        )

        quality_rating = None
        quality_used = False

        if feedback and feedback["total_ratings"] >= MIN_FEEDBACK_RATINGS:
            quality_rating = feedback["average_rating"]
            quality_used = True

        # Normalize quality to a 0-1 factor.
        # If insufficient feedback exists, use neutral quality.
        quality_factor = quality_rating / 5 if quality_used else 1.0

        if quality_factor <= 0:
            continue

        # Lower score is better.
        score = latency / (success_rate * quality_factor)

        candidates.append(
            {
                "model": model,
                "score": score,
                "latency_ms": latency,
                "success_rate": success_rate,
                "total_runs": total_runs,
                "quality_rating": quality_rating,
                "quality_used": quality_used,
            }
        )

    if not candidates:
        return None

    candidates.sort(key=lambda item: item["score"])

    return candidates[0]


def get_performance_comparison(task: str, eligible_models: list):

    try:
        summary = get_benchmark_summary()
    except Exception:
        return []

    return [
        item
        for item in summary
        if item["task"] == task
        and item["model"] in eligible_models
        and item["total_runs"] >= MIN_BENCHMARK_RUNS
    ]
