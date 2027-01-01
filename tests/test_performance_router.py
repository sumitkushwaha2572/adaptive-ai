import app.router.performance_router as router


def test_performance_router_selects_faster_reliable_model(monkeypatch):

    benchmark_data = [
        {
            "model": "qwen",
            "task": "reasoning",
            "total_runs": 4,
            "successful_runs": 4,
            "average_latency_ms": 8000,
        },
        {
            "model": "gemini",
            "task": "reasoning",
            "total_runs": 4,
            "successful_runs": 2,
            "average_latency_ms": 12000,
        },
    ]

    monkeypatch.setattr(
        router,
        "get_benchmark_summary",
        lambda: benchmark_data,
    )

    monkeypatch.setattr(
        router,
        "get_feedback_summary",
        lambda: [],
    )

    result = router.get_performance_recommendation(
        "reasoning",
        ["qwen", "gemini"],
    )

    assert result["model"] == "qwen"
    assert result["success_rate"] == 1.0


def test_quality_feedback_changes_model_selection(monkeypatch):

    benchmark_data = [
        {
            "model": "qwen",
            "task": "reasoning",
            "total_runs": 4,
            "successful_runs": 4,
            "average_latency_ms": 8000,
        },
        {
            "model": "gemini",
            "task": "reasoning",
            "total_runs": 4,
            "successful_runs": 4,
            "average_latency_ms": 9000,
        },
    ]

    feedback_data = [
        {
            "model": "qwen",
            "task": "reasoning",
            "total_ratings": 5,
            "average_rating": 2.0,
        },
        {
            "model": "gemini",
            "task": "reasoning",
            "total_ratings": 5,
            "average_rating": 5.0,
        },
    ]

    monkeypatch.setattr(
        router,
        "get_benchmark_summary",
        lambda: benchmark_data,
    )

    monkeypatch.setattr(
        router,
        "get_feedback_summary",
        lambda: feedback_data,
    )

    result = router.get_performance_recommendation(
        "reasoning",
        ["qwen", "gemini"],
    )

    assert result["model"] == "gemini"
    assert result["quality_used"] is True


def test_insufficient_benchmark_data_returns_none(monkeypatch):

    monkeypatch.setattr(
        router,
        "get_benchmark_summary",
        lambda: [
            {
                "model": "qwen",
                "task": "reasoning",
                "total_runs": 2,
                "successful_runs": 2,
                "average_latency_ms": 8000,
            }
        ],
    )

    monkeypatch.setattr(
        router,
        "get_feedback_summary",
        lambda: [],
    )

    result = router.get_performance_recommendation(
        "reasoning",
        ["qwen"],
    )

    assert result is None
