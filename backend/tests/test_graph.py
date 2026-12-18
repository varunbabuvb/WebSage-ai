from typing import Any

from app.agent.graph import ask_page, build_graph
from app.agent.state import CitedChunk, GroundedAnswer, RelevanceClass
from app.schemas.requests import AskRequest, AskResponse, Citation, Status


class FakeEmbeddingsClient:
    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        return [
            1.0 if "summarizes" in lowered or "websage" in lowered else 0.2,
            1.0 if "react" in lowered or "python" in lowered else 0.2,
            1.0 if "isbn" in lowered else 0.2,
        ]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(text) for text in texts]


class _FakeStructuredRunnable:
    def __init__(self, handler):
        self._handler = handler

    def invoke(self, messages: Any):
        return self._handler(messages)


class FakeLLM:
    def __init__(self, relevance_result: RelevanceClass, answer_result: GroundedAnswer | None = None):
        self._relevance_result = relevance_result
        self._answer_result = answer_result

    def with_structured_output(self, schema):
        if schema is RelevanceClass:
            return _FakeStructuredRunnable(lambda _msgs: self._relevance_result)
        if schema is GroundedAnswer:
            return _FakeStructuredRunnable(lambda _msgs: self._answer_result)
        raise AssertionError(f"Unexpected schema: {schema}")


def test_graph_answered_with_verbatim_citation():
    llm = FakeLLM(
        relevance_result=RelevanceClass(relevance="relevant"),
        answer_result=GroundedAnswer(
            answerable=True,
            answer="WebSage AI summarizes webpages and answers follow-up questions.",
            citations=[
                CitedChunk(
                    chunk_index=0,
                    excerpt="summarizes webpages and answers",
                )
            ],
        ),
    )
    compiled = build_graph(llm=llm, embeddings_client=FakeEmbeddingsClient())

    result = ask_page(
        question="What does WebSage AI do?",
        page_text="WebSage AI summarizes webpages and answers follow-up questions.",
        page_url="https://example.com/websage",
        retrieval_mode="hybrid",
        compiled_graph=compiled,
    )

    assert result["status"] == "answered"
    assert result["answerable"] is True
    assert len(result["citations"]) == 1
    citation = result["citations"][0]
    assert citation["chunk_index"] == 0
    assert citation["chunk_id"] == "chunk-0"
    assert citation["source_url"] == "https://example.com/websage"
    assert citation["excerpt"] == "summarizes webpages and answers"

    response = AskResponse(
        answer=result["answer"],
        status=Status(result["status"]),
        citations=[
            Citation(
                source_url=c["source_url"],
                chunk_index=c["chunk_index"],
                excerpt=c["excerpt"],
                score=c["score"],
            )
            for c in result["citations"]
        ],
    )
    assert response.status == Status.answered


def test_graph_downgrades_hallucinated_citation_to_insufficient_evidence():
    llm = FakeLLM(
        relevance_result=RelevanceClass(relevance="relevant"),
        answer_result=GroundedAnswer(
            answerable=True,
            answer="Unsupported claim.",
            citations=[CitedChunk(chunk_index=99, excerpt="non-existent")],
        ),
    )
    compiled = build_graph(llm=llm, embeddings_client=FakeEmbeddingsClient())

    result = ask_page(
        question="What does WebSage AI do?",
        page_text="WebSage AI summarizes webpages.",
        page_url="https://example.com",
        retrieval_mode="lexical",
        compiled_graph=compiled,
    )

    assert result["status"] == "insufficient_evidence"
    assert result["answerable"] is False
    assert result["citations"] == []


def test_graph_handles_paraphrased_excerpt_with_real_chunk_fallback():
    llm = FakeLLM(
        relevance_result=RelevanceClass(relevance="relevant"),
        answer_result=GroundedAnswer(
            answerable=True,
            answer="Built with React and Python.",
            citations=[CitedChunk(chunk_index=0, excerpt="completely paraphrased quote")],
        ),
    )
    compiled = build_graph(llm=llm, embeddings_client=FakeEmbeddingsClient())

    result = ask_page(
        question="What stack does it use?",
        page_text="WebSage AI is built with React and Python.",
        page_url="https://example.com",
        retrieval_mode="lexical",
        compiled_graph=compiled,
    )

    assert result["status"] == "answered"
    assert result["citations"][0]["excerpt"] == "WebSage AI is built with React and Python."


def test_graph_out_of_scope_route():
    llm = FakeLLM(
        relevance_result=RelevanceClass(relevance="out_of_scope", reason="Unrelated sports question"),
    )
    compiled = build_graph(llm=llm, embeddings_client=FakeEmbeddingsClient())

    result = ask_page(
        question="Who won the 2022 World Cup?",
        page_text="WebSage AI summarizes webpages.",
        page_url="https://example.com",
        retrieval_mode="lexical",
        compiled_graph=compiled,
    )

    assert result["status"] == "out_of_scope"
    assert result["answerable"] is False
    assert result["citations"] == []


def test_graph_empty_content_short_circuits_to_insufficient_evidence():
    llm = FakeLLM(relevance_result=RelevanceClass(relevance="relevant"))
    compiled = build_graph(llm=llm, embeddings_client=FakeEmbeddingsClient())

    result = ask_page(
        question="What is this page about?",
        page_text="   ",
        page_url="https://example.com",
        retrieval_mode="lexical",
        compiled_graph=compiled,
    )

    assert result["status"] == "insufficient_evidence"
    assert result["answerable"] is False
    assert result["citations"] == []


def test_ask_request_schema_validates_retrieval_mode():
    req = AskRequest(
        source_url="https://example.com",
        url_content="Sample content",
        question="What is this?",
        retrieval_mode="dense",
    )
    assert req.retrieval_mode == "dense"


def test_in_memory_saver_persists_multiturn_followup_history():
    from types import SimpleNamespace
    from langgraph.checkpoint.memory import InMemorySaver
    from app.agent.graph import get_conversation_history
    from app.agent.state import ContextualizedQuery

    seen_queries: list[str] = []

    class MultiTurnFakeLLM:
        def with_structured_output(self, schema):
            if schema is ContextualizedQuery:
                return SimpleNamespace(
                    invoke=lambda _msgs: ContextualizedQuery(
                        standalone_question="What orchestration framework does WebSage AI use?"
                    )
                )
            if schema is RelevanceClass:
                return SimpleNamespace(invoke=lambda _msgs: RelevanceClass(relevance="relevant"))
            if schema is GroundedAnswer:
                def _answer(msgs):
                    text = msgs[-1].content
                    seen_queries.append(text)
                    if "orchestration" in text.lower():
                        return GroundedAnswer(
                            answerable=True,
                            answer="It uses LangGraph for orchestration.",
                            citations=[CitedChunk(chunk_index=1, excerpt="uses LangGraph for orchestration")],
                        )
                    return GroundedAnswer(
                        answerable=True,
                        answer="WebSage AI is a webpage assistant.",
                        citations=[CitedChunk(chunk_index=0, excerpt="WebSage AI is a webpage assistant")],
                    )

                return SimpleNamespace(invoke=_answer)
            raise AssertionError(f"Unexpected schema: {schema}")

    compiled = build_graph(
        llm=MultiTurnFakeLLM(),
        embeddings_client=FakeEmbeddingsClient(),
        checkpointer=InMemorySaver(),
    )

    chunks = [
        "WebSage AI is a webpage assistant built with React and Python.",
        "WebSage AI uses LangGraph for orchestration and Gemini for answers.",
    ]
    turn1 = ask_page(
        question="What is WebSage AI?",
        chunks=chunks,
        page_url="https://example.com",
        retrieval_mode="lexical",
        thread_id="session-42",
        compiled_graph=compiled,
    )
    assert turn1["status"] == "answered"

    # Turn 2 relies on InMemorySaver for both saved chunks and conversation history
    turn2 = ask_page(
        question="What does it use for orchestration?",
        retrieval_mode="lexical",
        thread_id="session-42",
        compiled_graph=compiled,
    )
    assert turn2["status"] == "answered"
    assert "LangGraph" in turn2["answer"]
    assert "Conversation history:" in seen_queries[-1]

    history = get_conversation_history("session-42", compiled_graph=compiled)
    assert [m["role"] for m in history] == ["user", "assistant", "user", "assistant"]


def test_stream_ask_page_emits_status_tokens_and_final_citations():
    from types import SimpleNamespace
    from langgraph.checkpoint.memory import InMemorySaver
    from app.agent.graph import get_conversation_history, stream_ask_page

    class StreamingFakeLLM:
        def with_structured_output(self, schema):
            if schema is RelevanceClass:
                return SimpleNamespace(invoke=lambda _msgs: RelevanceClass(relevance="relevant"))
            raise AssertionError(f"Unexpected schema: {schema}")

        def stream(self, _msgs):
            parts = [
                "ANSWERABLE: true\n",
                "ANS",
                "WER: WebSage AI ",
                "summarizes webpages cleanly.\n",
                'CITATIONS_JSON: [{"chunk_index": 0, "excerpt": "summarizes webpages"}]',
            ]
            for p in parts:
                yield SimpleNamespace(content=p)

    compiled = build_graph(
        llm=StreamingFakeLLM(),
        embeddings_client=FakeEmbeddingsClient(),
        checkpointer=InMemorySaver(),
    )

    events = list(
        stream_ask_page(
            question="What does WebSage AI do?",
            page_text="WebSage AI summarizes webpages and answers questions.",
            page_url="https://example.com/websage",
            retrieval_mode="lexical",
            thread_id="stream-sess-1",
            compiled_graph=compiled,
        )
    )

    statuses = [e["node"] for e in events if e["event"] == "status"]
    tokens = "".join(e["content"] for e in events if e["event"] == "token")
    finals = [e for e in events if e["event"] == "final"]

    assert "retrieve_evidence" in statuses
    assert "generate_answer" in statuses
    assert "WebSage AI summarizes webpages cleanly." in tokens
    assert "CITATIONS_JSON" not in tokens
    assert "ANSWERABLE" not in tokens
    assert len(finals) == 1
    assert finals[0]["status"] == "answered"
    assert finals[0]["citations"][0]["chunk_index"] == 0
    assert finals[0]["citations"][0]["excerpt"] == "summarizes webpages"

    history = get_conversation_history("stream-sess-1", compiled_graph=compiled)
    assert len(history) == 2

