
from app.models.registry import (
    get_model_info,
    get_available_models
)


def test_available_models():
    models = get_available_models()

    assert "groq" in models
    assert "gemini" in models
    assert "qwen" in models


def test_groq_capabilities():
    info = get_model_info("groq")

    assert info["deployment"] == "cloud"
    assert info["local"] is False
    assert "text" in info["modalities"]


def test_gemini_capabilities():
    info = get_model_info("gemini")

    assert info["deployment"] == "cloud"
    assert "text" in info["modalities"]


def test_qwen_capabilities():
    info = get_model_info("qwen")

    assert info["deployment"] == "local"
    assert info["local"] is True
