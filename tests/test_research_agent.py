
from types import SimpleNamespace

import app.agents.research_agent as research_module


def test_research_agent(monkeypatch):

    # Mock web search results
    mock_sources = [
        {
            "title": "AI Research Developments",
            "body": "Recent developments in artificial intelligence.",
            "url": "https://example.com/ai-research"
        },
        {
            "title": "Advances in Generative AI",
            "body": "New developments in generative AI systems.",
            "url": "https://example.com/genai"
        }
    ]

    # Mock search_web()
    monkeypatch.setattr(
        research_module,
        "search_web",
        lambda query: mock_sources
    )

    # Mock Ollama model
    class MockModel:

        def invoke(self, prompt):
            return SimpleNamespace(
                content="Here are the latest developments in AI research."
            )

    monkeypatch.setattr(
        research_module,
        "get_ollama_model",
        lambda: MockModel()
    )

    # Execute research agent
    result = research_module.research_agent(
        "Latest developments in artificial intelligence in 2026"
    )

    assert result["agent"] == "research_agent"
    assert result["response"]
    assert isinstance(result["sources"], list)
    assert len(result["sources"]) == 2
    assert result["actual_model"] == "qwen"
    assert result["provider"] == "ollama"


def test_research_agent_when_search_fails(monkeypatch):

    # Simulate DDGS returning no results
    monkeypatch.setattr(
        research_module,
        "search_web",
        lambda query: []
    )

    result = research_module.research_agent(
        "Latest developments in artificial intelligence"
    )

    assert result["agent"] == "research_agent"
    assert result["response"]
    assert result["sources"] == []
    assert result["provider"] is None
