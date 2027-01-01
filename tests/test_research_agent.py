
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


def test_stream_research_agent_cloud_gemini_blocks(monkeypatch):
    mock_sources = [
        {
            "title": "AI Update",
            "body": "Latest AI update.",
            "url": "https://example.com/ai",
        }
    ]

    class FailingGroq:
        def stream(self, prompt):
            raise ConnectionError("Groq unavailable")

    class MockGemini:
        def stream(self, prompt):
            yield SimpleNamespace(content=[{"type": "thinking", "thinking": "analyze"}])
            yield SimpleNamespace(content=[{"type": "text", "text": "Cloud research summary."}])

    monkeypatch.setenv("RENDER", "true")
    monkeypatch.delenv("USE_LOCAL_OLLAMA", raising=False)
    monkeypatch.setattr(research_module, "get_groq_model", lambda: FailingGroq())
    monkeypatch.setattr(research_module, "get_gemini_model", lambda: MockGemini())

    tokens = list(research_module.stream_research_agent("Research AI", search_results=mock_sources))
    assert tokens == ["Cloud research summary."]


def test_rewrite_long_research_prompt():
    prompt = (
        "Research the latest developments in Generative AI, "
        "AI agents, RAG and LLM deployment challenges."
    )
    queries = research_module.rewrite_research_queries(prompt)

    assert 3 <= len(queries) <= 5
    assert all(len(q.split()) <= 8 for q in queries)
    joined = " ".join(queries).lower()
    assert "generative ai" in joined
    assert "ai agents" in joined
    assert "rag" in joined
    assert "llm deployment challenges" in joined


def test_search_web_multiple_queries_partial_failure_and_url_dedup(monkeypatch):
    calls = []

    class FakeDDGS:
        def __init__(self, timeout=15):
            pass

        def text(self, query, max_results=5, backend="yahoo"):
            calls.append((query, backend))
            if "generative ai" in query.lower():
                if backend == "yahoo":
                    raise RuntimeError("Yahoo DDGSException: No Results Found")
                return [
                    {
                        "title": "GenAI 2026",
                        "body": "Latest GenAI news.",
                        "href": "https://www.example.com/genai/?utm_source=test#top",
                    }
                ]
            if "ai agents" in query.lower():
                return [
                    # Duplicate normalized URL should be removed
                    {
                        "title": "GenAI Duplicate",
                        "body": "Duplicate entry.",
                        "href": "https://example.com/genai",
                    },
                    {
                        "title": "AI Agents 2026",
                        "body": "Agent orchestration advances.",
                        "href": "https://example.com/agents",
                    },
                ]
            if "rag" in query.lower():
                # Simulate complete failure on one focused query
                raise ConnectionError("Simulated network error")
            return [
                {
                    "title": "LLM Deployment",
                    "body": "Latency and cost challenges.",
                    "href": "https://example.com/llm-deploy",
                }
            ]

    monkeypatch.setattr(research_module, "DDGS", FakeDDGS)

    results = research_module.search_web(
        "Research the latest developments in Generative AI, AI agents, RAG and LLM deployment challenges.",
        max_results=5,
    )

    urls = [item["url"] for item in results]
    assert len(calls) >= 4
    assert len(results) == 3
    assert "https://www.example.com/genai/?utm_source=test#top" in urls
    assert "https://example.com/agents" in urls
    assert "https://example.com/llm-deploy" in urls
    assert all(item["title"] and item["body"] and item["url"] for item in results)


def test_search_web_empty_and_all_failing_return_no_fabricated_results(monkeypatch):
    class EmptyDDGS:
        def __init__(self, timeout=15):
            pass

        def text(self, query, max_results=5, backend="yahoo"):
            return []

    monkeypatch.setattr(research_module, "DDGS", EmptyDDGS)
    assert research_module.search_web("Research quantum computing", max_results=5) == []

    class FailingDDGS:
        def __init__(self, timeout=15):
            pass

        def text(self, query, max_results=5, backend="yahoo"):
            raise RuntimeError("DDGSException: No Results Found")

    monkeypatch.setattr(research_module, "DDGS", FailingDDGS)
    assert research_module.search_web("Research quantum computing", max_results=5) == []

    # Verify research_agent returns user-friendly failure without fabricated sources
    result = research_module.research_agent("Research quantum computing")
    assert result["success"] is False
    assert result["sources"] == []
    assert result["provider"] is None
    assert "could not retrieve" in result["response"].lower()


def test_build_research_prompt_enforces_no_fabricated_citations():
    sources = [
        {
            "title": "Real Source",
            "body": "Verified fact.",
            "url": "https://example.com/real-source",
        }
    ]
    prompt = research_module.build_research_prompt("Explain X", sources)
    assert "https://example.com/real-source" in prompt
    assert "Retrieved Findings" in prompt
    assert "Analysis & Synthesis" in prompt
    assert "Never invent facts, statistics, source titles, or URLs" in prompt
