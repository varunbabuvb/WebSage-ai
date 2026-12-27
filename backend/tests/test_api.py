import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
import pytest

from app.agent.graph import build_graph
from app.agent.state import ContextualizedQuery, GroundedAnswer, RelevanceClass, CitedChunk
from app.api import create_app
from app.api.dependencies import (
    provide_embeddings_client,
    provide_fetcher,
    provide_graph,
    provide_session_store,
    provide_summarizer,
)
from app.services.fetcher import (
    EmptyContentError,
    FetchResult,
    ResponseTooLargeError,
    UnsupportedContentTypeError,
    WebpageFetchError,
)
from app.services.session_store import InMemorySessionStore
from app.services.summarizer import PageSummary
from app.services.url_security import SSRFBlockedError, URLValidationError


class FakeAPIFakeEmbeddings:
    def _vec(self, text: str) -> list[float]:
        lowered = text.lower()
        return [
            1.0 if ("price" in lowered or "17.93" in lowered) else 0.2,
            1.0 if ("stock" in lowered or "19" in lowered) else 0.2,
        ]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]


class FakeAPIGraphLLM:
    def with_structured_output(self, schema):
        if schema is ContextualizedQuery:
            return SimpleNamespace(
                invoke=lambda _msgs: ContextualizedQuery(
                    standalone_question="How many copies of The Coming Woman are in stock?"
                )
            )
        if schema is RelevanceClass:
            return SimpleNamespace(invoke=lambda _msgs: RelevanceClass(relevance="relevant"))
        if schema is GroundedAnswer:
            def _invoke(msgs):
                full_text = msgs[-1].content.lower()
                question_part = full_text.split("user question:")[-1]
                if "stock" in question_part:
                    return GroundedAnswer(
                        answerable=True,
                        answer="There are 19 copies in stock.",
                        citations=[CitedChunk(chunk_index=1, excerpt="In stock (19 available)")],
                    )
                return GroundedAnswer(
                    answerable=True,
                    answer="The book costs £17.93.",
                    citations=[CitedChunk(chunk_index=0, excerpt="Price is £17.93")],
                )

            return SimpleNamespace(invoke=_invoke)
        raise AssertionError(f"Unexpected schema: {schema}")

    def stream(self, _msgs):
        for piece in (
            "ANSWERABLE: true\n",
            "ANSWER: The book costs ",
            "£17.93.\n",
            'CITATIONS_JSON: [{"chunk_index": 0, "excerpt": "Price is £17.93"}]',
        ):
            yield SimpleNamespace(content=piece)


def _make_test_client(fetcher_override=None, summarizer_override=None):
    app = create_app()
    store = InMemorySessionStore(max_sessions=10, ttl_seconds=600)
    graph = build_graph(
        llm=FakeAPIGraphLLM(),
        embeddings_client=FakeAPIFakeEmbeddings(),
        checkpointer=InMemorySaver(),
    )

    async def default_fetcher(url: str, _use_pw: bool | None = None) -> FetchResult:
        return FetchResult(
            requested_url=url,
            final_url=url,
            title="The Coming Woman",
            html="<html><body><h1>The Coming Woman</h1></body></html>",
            markdown_text="Price is £17.93.\n\nIn stock (19 available).",
            chunks=[
                "The Coming Woman\n\nPrice is £17.93.",
                "The Coming Woman\n\nIn stock (19 available).",
            ],
            fetch_method="httpx",
            status_code=200,
            content_type="text/html",
        )

    def default_summarizer(_md: str, title: str = "", url: str = "") -> PageSummary:
        return PageSummary(
            title=title or "The Coming Woman",
            summary="A novel about Victoria Woodhull priced at £17.93.",
            key_points=["Price is £17.93", "19 copies in stock"],
        )

    app.dependency_overrides[provide_session_store] = lambda: store
    app.dependency_overrides[provide_graph] = lambda: graph
    app.dependency_overrides[provide_fetcher] = lambda: (fetcher_override or default_fetcher)
    app.dependency_overrides[provide_summarizer] = lambda: (summarizer_override or default_summarizer)
    app.dependency_overrides[provide_embeddings_client] = lambda: FakeAPIFakeEmbeddings()

    return TestClient(app), store


def _parse_sse_events(raw_body: str) -> list[dict]:
    events = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = None
        data_line = None
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_line = line.split(":", 1)[1].strip()
        if data_line is not None:
            events.append({"sse_event": event_name, "data": json.loads(data_line)})
    return events


def test_health_and_cors_headers():
    client, _ = _make_test_client()
    resp = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["active_sessions"] == 0
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_ingest_multiturn_ask_history_and_delete():
    client, _ = _make_test_client()

    ingest_resp = client.post("/ingest", json={"url": "https://example.com/book"})
    assert ingest_resp.status_code == 200
    ingest_data = ingest_resp.json()
    session_id = ingest_data["session_id"]
    assert ingest_data["title"] == "The Coming Woman"
    assert ingest_data["fetch_method"] == "httpx"
    assert ingest_data["chunk_count"] == 2
    assert len(ingest_data["key_points"]) == 2

    # Turn 1
    ask1 = client.post(
        "/ask",
        json={"session_id": session_id, "question": "What is the price?", "retrieval_mode": "lexical"},
    )
    assert ask1.status_code == 200
    data1 = ask1.json()
    assert data1["status"] == "answered"
    assert data1["session_id"] == session_id
    assert data1["citations"][0]["chunk_index"] == 0
    assert data1["citations"][0]["excerpt"] == "Price is £17.93"

    # Turn 2 follow-up via InMemorySaver
    ask2 = client.post(
        "/ask",
        json={"session_id": session_id, "question": "Is it in stock?", "retrieval_mode": "lexical"},
    )
    assert ask2.status_code == 200
    data2 = ask2.json()
    assert data2["status"] == "answered"
    assert "19" in data2["answer"]

    # Session detail includes 4 persisted turns
    sess_resp = client.get(f"/sessions/{session_id}")
    assert sess_resp.status_code == 200
    sess_data = sess_resp.json()
    assert len(sess_data["history"]) == 4
    assert [t["role"] for t in sess_data["history"]] == ["user", "assistant", "user", "assistant"]

    # Delete session
    del_resp = client.delete(f"/sessions/{session_id}")
    assert del_resp.status_code == 200
    assert client.get(f"/sessions/{session_id}").status_code == 404


def test_ask_streaming_sse_endpoints():
    client, _ = _make_test_client()
    session_id = client.post("/ingest", json={"url": "https://example.com/book"}).json()["session_id"]

    # Test both /ask with stream=True and dedicated /ask/stream
    for path in ("/ask", "/ask/stream"):
        resp = client.post(
            path,
            json={
                "session_id": session_id,
                "question": "What is the price?",
                "retrieval_mode": "lexical",
                "stream": True,
            },
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")

        parsed = _parse_sse_events(resp.text)
        tokens = "".join(e["data"]["content"] for e in parsed if e["sse_event"] == "token")
        finals = [e["data"] for e in parsed if e["sse_event"] == "final"]
        assert "The book costs £17.93." in tokens
        assert len(finals) == 1
        assert finals[0]["status"] == "answered"
        assert finals[0]["citations"][0]["chunk_index"] == 0


def test_ask_direct_endpoint():
    client, _ = _make_test_client()
    resp = client.post(
        "/ask/direct",
        json={
            "source_url": "https://example.com/book",
            "url_content": "Price is £17.93.",
            "question": "What is the price?",
            "retrieval_mode": "lexical",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "answered"
    assert body["citations"][0]["excerpt"] == "Price is £17.93"


def test_ask_returns_404_for_missing_session():
    client, _ = _make_test_client()
    resp = client.post(
        "/ask",
        json={"session_id": "nonexistent", "question": "Hello?"},
    )
    assert resp.status_code == 404


@pytest.mark.parametrize(
    ("exc", "expected_status"),
    [
        (SSRFBlockedError("Blocked local IP"), 403),
        (URLValidationError("Invalid URL"), 400),
        (UnsupportedContentTypeError("PDF not supported"), 415),
        (ResponseTooLargeError("Too large"), 413),
        (EmptyContentError("Empty page"), 422),
        (WebpageFetchError("Upstream timeout"), 502),
    ],
)
def test_ingest_maps_domain_errors_to_http_statuses(exc, expected_status):
    async def failing_fetcher(_url: str, _use_pw: bool | None = None):
        raise exc

    client, _ = _make_test_client(fetcher_override=failing_fetcher)
    resp = client.post("/ingest", json={"url": "https://example.com/test"})
    assert resp.status_code == expected_status
    assert str(exc) in resp.json()["detail"]


def test_ingest_maps_rate_limit_to_429():
    def rate_limited_summarizer(*_args, **_kwargs):
        raise RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded")

    client, _ = _make_test_client(summarizer_override=rate_limited_summarizer)
    resp = client.post("/ingest", json={"url": "https://example.com/test"})
    assert resp.status_code == 429


def test_ingest_forwards_force_playwright_flag():
    captured = {}

    async def recording_fetcher(url: str, use_pw: bool | None = None, force_playwright: bool = False):
        captured["url"] = url
        captured["use_pw"] = use_pw
        captured["force_playwright"] = force_playwright
        return FetchResult(
            requested_url=url,
            final_url=url,
            title="Browser Page",
            html="<html><body><main><p>JS content</p></main></body></html>",
            markdown_text="JS content",
            chunks=["JS content"],
            fetch_method="playwright",
            status_code=200,
            content_type="text/html",
        )

    client, _ = _make_test_client(fetcher_override=recording_fetcher)
    resp = client.post("/ingest", json={"url": "https://example.com/spa", "force_playwright": True})
    assert resp.status_code == 200
    assert resp.json()["fetch_method"] == "playwright"
    assert captured == {
        "url": "https://example.com/spa",
        "use_pw": None,
        "force_playwright": True,
    }
