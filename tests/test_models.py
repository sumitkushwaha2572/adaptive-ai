import pytest

from app.models.provider_factory import get_gemini_model, get_ollama_model


@pytest.mark.integration
def test_gemini():
    """Check real connectivity to the Gemini API."""

    model = get_gemini_model()

    response = model.invoke("Reply with only: Hello")

    assert response.content
    assert isinstance(response.content, str)


@pytest.mark.integration
def test_ollama():
    """Check real connectivity to the local Ollama model."""

    model = get_ollama_model()

    response = model.invoke("Reply with only: Hello")

    assert response.content
    assert isinstance(response.content, str)
