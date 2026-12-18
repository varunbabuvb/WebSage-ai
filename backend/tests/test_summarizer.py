from types import SimpleNamespace

import pytest

from app.services.summarizer import PageSummary, stream_summarize_page, summarize_page


class FakeSummaryLLM:
    def with_structured_output(self, schema):
        assert schema is PageSummary
        return SimpleNamespace(
            invoke=lambda _msgs: PageSummary(
                title="",
                summary="WebSage AI extracts webpages and answers questions with citations.",
                key_points=["Extracts HTML into Markdown", "Supports hybrid retrieval"],
            )
        )

    def stream(self, _msgs):
        chunks = [
            "SUMMARY: WebSage AI extracts webpages and ",
            "answers questions with citations.\n",
            'KEY_POINTS_JSON: ["Extracts HTML into Markdown", "Supports hybrid retrieval"]',
        ]
        for text in chunks:
            yield SimpleNamespace(content=text)


def test_summarize_page_uses_fallback_title():
    summary = summarize_page(
        markdown_text="# WebSage\n\nExtracts HTML into Markdown and supports hybrid retrieval.",
        title="WebSage Docs",
        url="https://example.com/docs",
        llm=FakeSummaryLLM(),
    )
    assert summary.title == "WebSage Docs"
    assert "citations" in summary.summary
    assert len(summary.key_points) == 2


def test_summarize_page_rejects_empty_text():
    with pytest.raises(ValueError, match="empty"):
        summarize_page("   ", llm=FakeSummaryLLM())


def test_stream_summarize_page_emits_tokens_and_final_summary():
    events = list(
        stream_summarize_page(
            markdown_text="# WebSage\n\nExtracts HTML into Markdown.",
            title="WebSage Docs",
            url="https://example.com/docs",
            llm=FakeSummaryLLM(),
        )
    )
    tokens = "".join(e["content"] for e in events if e["event"] == "token")
    finals = [e for e in events if e["event"] == "final"]

    assert "WebSage AI extracts webpages and answers questions with citations." in tokens
    assert "KEY_POINTS_JSON" not in tokens
    assert len(finals) == 1
    assert finals[0]["summary"].title == "WebSage Docs"
    assert finals[0]["summary"].key_points == [
        "Extracts HTML into Markdown",
        "Supports hybrid retrieval",
    ]
