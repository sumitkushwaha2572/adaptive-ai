import importlib
import json
import sys
from types import SimpleNamespace


def _load_ui_module(monkeypatch):
    class _SessionState(dict):
        def __getattr__(self, name):
            try:
                return self[name]
            except KeyError as exc:
                raise AttributeError(name) from exc

        def __setattr__(self, name, value):
            self[name] = value

    class _DummySidebar:
        def title(self, *args, **kwargs):
            pass

        def button(self, *args, **kwargs):
            return False

        def file_uploader(self, *args, **kwargs):
            return None

        def divider(self, *args, **kwargs):
            pass

        def subheader(self, *args, **kwargs):
            pass

        def info(self, *args, **kwargs):
            pass

        def radio(self, *args, **kwargs):
            return "General AI / Research / Tools"

        def selectbox(self, label, options=None, *args, **kwargs):
            return options[0] if options else None

        def success(self, *args, **kwargs):
            pass

        def warning(self, *args, **kwargs):
            pass

    class _NoopCtx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    fake_st = SimpleNamespace(
        secrets={},
        session_state=_SessionState(documents=[]),
        sidebar=_DummySidebar(),
        set_page_config=lambda **kwargs: None,
        title=lambda *args, **kwargs: None,
        caption=lambda *args, **kwargs: None,
        columns=lambda n: [_NoopCtx() for _ in range(n)],
        metric=lambda *args, **kwargs: None,
        divider=lambda *args, **kwargs: None,
        subheader=lambda *args, **kwargs: None,
        info=lambda *args, **kwargs: None,
        chat_input=lambda *args, **kwargs: None,
        error=lambda *args, **kwargs: None,
        expander=lambda *args, **kwargs: _NoopCtx(),
        markdown=lambda *args, **kwargs: None,
    )

    # Pre-populate documents so top-level ui.py does not make an HTTP request on import
    fake_st.session_state["documents"] = [
        {"document_id": "d1", "filename": "doc.pdf", "pages": 1, "chunks": 1}
    ]
    monkeypatch.setitem(sys.modules, "streamlit", fake_st)
    sys.modules.pop("ui", None)
    return importlib.import_module("ui")


def test_normalize_and_format_research_sources(monkeypatch):
    ui = _load_ui_module(monkeypatch)

    raw_sources = [
        {"title": "", "url": "https://example.com/empty-title", "body": "Valid body"},
        {"title": "[2026] Python (Docs)", "href": "https://en.wikipedia.org/wiki/Python_(programming_language)", "snippet": "Wiki summary"},
        {"title": "", "url": "", "body": ""},
        "https://example.com/bare-url",
        {"title": "Duplicate", "url": "https://example.com/bare-url"},
    ]

    normalized = ui.normalize_research_sources(raw_sources)
    assert len(normalized) == 3

    assert normalized[0]["title"] == "https://example.com/empty-title"
    assert normalized[0]["url"] == "https://example.com/empty-title"

    assert normalized[1]["title"] == "[2026] Python (Docs)"
    assert normalized[1]["body"] == "Wiki summary"
    md = ui.format_source_markdown(2, normalized[1])
    assert md == (
        "2. [\\[2026\\] Python (Docs)]"
        "(https://en.wikipedia.org/wiki/Python_%28programming_language%29)"
    )

    assert normalized[2]["title"] == "https://example.com/bare-url"
    assert normalized[2]["url"] == "https://example.com/bare-url"


def test_stream_question_extracts_normalized_sources(monkeypatch):
    ui = _load_ui_module(monkeypatch)

    sse_lines = [
        "event: metadata",
        'data: {"task": "research", "agent": "research_agent", "model": "groq"}',
        "",
        "event: sources",
        "data: "
        + json.dumps(
            {
                "sources": [
                    {"title": "AI Report", "url": "https://example.com/report", "body": "Summary"},
                    {"title": "", "url": "https://example.com/no-title", "body": ""},
                    {"title": "", "url": "", "body": ""},
                ]
            }
        ),
        "",
        "event: token",
        'data: {"content": "Research answer"}',
        "",
        "event: done",
        "data: {}",
        "",
    ]

    class FakeResponse:
        def raise_for_status(self):
            pass

        def iter_lines(self, decode_unicode=True):
            return iter(sse_lines)

        def close(self):
            pass

    monkeypatch.setattr(ui.requests, "post", lambda *args, **kwargs: FakeResponse())

    placeholder = SimpleNamespace(markdown=lambda text: None)
    result = ui.stream_question("Research AI", placeholder)

    assert result["response"] == "Research answer"
    assert len(result["sources"]) == 2
    assert result["sources"][0]["title"] == "AI Report"
    assert result["sources"][0]["url"] == "https://example.com/report"
    assert result["sources"][1]["title"] == "https://example.com/no-title"
