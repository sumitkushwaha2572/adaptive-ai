import pytest
from app.router.model_router import select_model


def test_coding_routes_to_qwen():
    result = select_model("Write Python code for binary search")
    assert result["selected_model"] == "qwen"


def test_reasoning_routes_to_gemini():
    result = select_model("Explain transformer architecture", use_benchmark=False)
    assert result["selected_model"] == "gemini"


def test_summarization_routes_to_qwen():
    result = select_model("Summarize this document")
    assert result["selected_model"] == "qwen"


def test_local_preference():
    result = select_model("Write Python code", prefer_local=True)

    assert result["selected_model"] == "qwen"


def test_cloud_disabled():
    result = select_model("Summarize machine learning", allow_cloud=False)

    assert result["selected_model"] == "qwen"
    assert result["deployment"] == "local"


def test_no_eligible_model():
    with pytest.raises(ValueError):
        select_model("Explain machine learning", allow_cloud=False, prefer_local=False)
