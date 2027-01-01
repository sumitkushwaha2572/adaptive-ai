
from types import SimpleNamespace

import pytest

from app.router import executor


def fake_model(response_text):
    """Create a lightweight fake model."""
    return SimpleNamespace(
        invoke=lambda query: SimpleNamespace(
            content=response_text
        )
    )


def test_primary_model_success(monkeypatch):

    monkeypatch.setattr(
        executor,
        "select_model",
        lambda query: {
            "task": "reasoning",
            "selected_model": "gemini",
            "reason": "Selected gemini for reasoning"
        }
    )

    monkeypatch.setitem(
        executor.MODEL_FACTORIES,
        "gemini",
        lambda: fake_model("Gemini response")
    )

    result = executor.execute_query("Explain transformers")

    assert result["actual_model"] == "gemini"
    assert result["fallback_used"] is False
    assert result["response"] == "Gemini response"


def test_fallback_when_primary_fails(monkeypatch):

    monkeypatch.setattr(
        executor,
        "select_model",
        lambda query: {
            "task": "reasoning",
            "selected_model": "gemini",
            "reason": "Selected gemini for reasoning"
        }
    )

    def failing_model():
        raise RuntimeError("Gemini unavailable")

    monkeypatch.setitem(
        executor.MODEL_FACTORIES,
        "gemini",
        failing_model
    )

    monkeypatch.setitem(
        executor.MODEL_FACTORIES,
        "qwen",
        lambda: fake_model("Qwen fallback response")
    )

    result = executor.execute_query("Explain transformers")

    assert result["selected_model"] == "gemini"
    assert result["actual_model"] == "qwen"
    assert result["fallback_used"] is True
    assert result["response"] == "Qwen fallback response"


def test_both_models_fail(monkeypatch):

    monkeypatch.setattr(
        executor,
        "select_model",
        lambda query: {
            "task": "reasoning",
            "selected_model": "gemini",
            "reason": "Selected gemini for reasoning"
        }
    )

    def failing_model():
        raise RuntimeError("Model unavailable")

    monkeypatch.setitem(
        executor.MODEL_FACTORIES,
        "gemini",
        failing_model
    )

    monkeypatch.setitem(
        executor.MODEL_FACTORIES,
        "qwen",
        failing_model
    )

    with pytest.raises(RuntimeError, match="Both models failed"):
        executor.execute_query("Explain transformers")
