from types import SimpleNamespace

import pytest

from app.router import executor


class FakeModel:
    def __init__(self, should_fail=False):
        self.should_fail = should_fail

    def invoke(self, query):
        if self.should_fail:
            raise ConnectionError("Simulated model failure")

        return SimpleNamespace(content="Fake response")

    def stream(self, query):
        if self.should_fail:
            raise ConnectionError("Simulated model failure")

        yield SimpleNamespace(content="Fake response")


# TEST 1: Cloud fallback must be blocked in local-only mode.
def test_cloud_fallback_blocked_for_local_only(monkeypatch):
    monkeypatch.setitem(
        executor.MODEL_FACTORIES,
        "qwen",
        lambda: FakeModel(should_fail=True),
    )

    monkeypatch.setitem(
        executor.MODEL_FACTORIES,
        "gemini",
        lambda: pytest.fail("Gemini must never be called"),
    )

    decision = {
        "task": "reasoning",
        "selected_model": "qwen",
        "allow_cloud": False,
        "prefer_local": True,
        "reason": "Test",
    }

    with pytest.raises(RuntimeError, match="cloud models are disabled"):
        executor.execute_query("Test", decision)


# TEST 2: Streaming must also block cloud fallback.
def test_stream_cloud_fallback_blocked_for_local_only(monkeypatch):
    monkeypatch.setitem(
        executor.MODEL_FACTORIES,
        "qwen",
        lambda: FakeModel(should_fail=True),
    )

    monkeypatch.setitem(
        executor.MODEL_FACTORIES,
        "gemini",
        lambda: pytest.fail("Gemini must never be called"),
    )

    decision = {
        "task": "reasoning",
        "selected_model": "qwen",
        "allow_cloud": False,
        "prefer_local": True,
        "reason": "Test",
    }

    with pytest.raises(RuntimeError, match="cloud models are disabled"):
        list(executor.stream_query("Test", decision))


# TEST 3: Fallback should work when cloud usage is allowed.
def test_allowed_fallback_works(monkeypatch):
    monkeypatch.setitem(
        executor.MODEL_FACTORIES,
        "qwen",
        lambda: FakeModel(should_fail=True),
    )

    monkeypatch.setitem(
        executor.MODEL_FACTORIES,
        "gemini",
        lambda: FakeModel(),
    )

    decision = {
        "task": "reasoning",
        "selected_model": "qwen",
        "allow_cloud": True,
        "prefer_local": True,
        "reason": "Test",
    }

    result = executor.execute_query("Test", decision)

    assert result["actual_model"] == "gemini"
    assert result["fallback_used"] is True


# TEST 4: Local fallback must be blocked in cloud-only mode.
def test_local_fallback_blocked_for_cloud_only(monkeypatch):
    monkeypatch.setitem(
        executor.MODEL_FACTORIES,
        "gemini",
        lambda: FakeModel(should_fail=True),
    )

    monkeypatch.setitem(
        executor.MODEL_FACTORIES,
        "qwen",
        lambda: pytest.fail("Qwen must never be called"),
    )

    decision = {
        "task": "reasoning",
        "selected_model": "gemini",
        "allow_cloud": True,
        "prefer_local": False,
        "reason": "Test",
    }

    with pytest.raises(RuntimeError, match="local models are excluded"):
        executor.execute_query("Test", decision)


# TEST 5: Never switch models after partial streaming output.
def test_stream_does_not_fallback_after_partial_output(monkeypatch):

    class PartiallyFailingModel:
        def stream(self, query):
            yield SimpleNamespace(content="Partial response")

            raise ConnectionError("Connection lost")

    monkeypatch.setitem(
        executor.MODEL_FACTORIES,
        "qwen",
        lambda: PartiallyFailingModel(),
    )

    monkeypatch.setitem(
        executor.MODEL_FACTORIES,
        "gemini",
        lambda: pytest.fail("Fallback must not happen after partial output"),
    )

    decision = {
        "task": "reasoning",
        "selected_model": "qwen",
        "allow_cloud": True,
        "prefer_local": True,
        "reason": "Test",
    }

    with pytest.raises(
        RuntimeError,
        match="Fallback was not attempted",
    ):
        list(executor.stream_query("Test", decision))
