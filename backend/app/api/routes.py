import asyncio
from collections.abc import Iterator
import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from app.agent.graph import ask_page, get_conversation_history, stream_ask_page
from app.api.dependencies import (
    FetcherCallable,
    SummarizerCallable,
    provide_embeddings_client,
    provide_fetcher,
    provide_graph,
    provide_session_store,
    provide_summarizer,
)
from app.core.config import get_settings
from app.schemas.requests import (
    AskRequest,
    AskResponse,
    Citation,
    ConversationTurn,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    SessionAskRequest,
    SessionDetailResponse,
    Status,
)
from app.services.fetcher import (
    EmptyContentError,
    ResponseTooLargeError,
    UnsupportedContentTypeError,
    WebpageFetchError,
)
from app.services.session_store import InMemorySessionStore, PageSession
from app.services.url_security import SSRFBlockedError, URLValidationError

router = APIRouter()


def _map_exception_to_http(exc: Exception) -> HTTPException:
    """Map domain, validation, fetch, and LLM exceptions to clean HTTP errors."""
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, SSRFBlockedError):
        return HTTPException(status_code=403, detail=str(exc))
    if isinstance(exc, URLValidationError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, UnsupportedContentTypeError):
        return HTTPException(status_code=415, detail=str(exc))
    if isinstance(exc, ResponseTooLargeError):
        return HTTPException(status_code=413, detail=str(exc))
    if isinstance(exc, EmptyContentError):
        return HTTPException(status_code=422, detail=str(exc))
    if isinstance(exc, WebpageFetchError):
        return HTTPException(status_code=502, detail=str(exc))

    message = str(exc)
    lowered = message.lower()
    if "missing gemini api key" in lowered:
        return HTTPException(status_code=503, detail=message)
    if "429" in message or "resource_exhausted" in lowered or "quota" in lowered:
        return HTTPException(
            status_code=429,
            detail="LLM or embedding rate limit exceeded. Please retry shortly.",
        )
    return HTTPException(status_code=502, detail=f"AI workflow error: {message}")


def _build_ask_response(
    result: dict[str, Any],
    session_id: str | None = None,
) -> AskResponse:
    citations = [
        Citation(
            source_url=item.get("source_url", ""),
            chunk_index=int(item["chunk_index"]),
            excerpt=item.get("excerpt", ""),
            score=item.get("score"),
        )
        for item in result.get("citations", [])
    ]
    return AskResponse(
        answer=result.get("answer", ""),
        status=Status(result.get("status", Status.insufficient_evidence.value)),
        citations=citations,
        session_id=session_id,
    )


def _require_session(store: InMemorySessionStore, session_id: str) -> PageSession:
    session = store.get_session(session_id)
    if session is None:
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' was not found or has expired. Please ingest the URL again.",
        )
    return session


def _format_sse(event_name: str, payload: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload)}\n\n"


def _create_sse_response(
    session: PageSession,
    payload: SessionAskRequest,
    compiled_graph: Any,
) -> StreamingResponse:
    def event_stream() -> Iterator[str]:
        try:
            for event in stream_ask_page(
                question=payload.question,
                page_url=session.url,
                retrieval_mode=payload.retrieval_mode,
                chunks=session.chunks,
                chunk_vectors=session.chunk_vectors,
                thread_id=session.session_id,
                compiled_graph=compiled_graph,
            ):
                event_type = str(event.get("event", "message"))
                if event_type == "final":
                    clean_final = {
                        "event": "final",
                        "session_id": session.session_id,
                        "thread_id": event.get("thread_id", session.session_id),
                        "answer": event.get("answer", ""),
                        "status": event.get("status", Status.insufficient_evidence.value),
                        "answerable": bool(event.get("answerable", False)),
                        "citations": event.get("citations", []),
                        "relevance": event.get("relevance", ""),
                    }
                    yield _format_sse("final", clean_final)
                else:
                    yield _format_sse(event_type, event)
        except Exception as exc:
            http_exc = _map_exception_to_http(exc)
            yield _format_sse(
                "error",
                {
                    "event": "error",
                    "status_code": http_exc.status_code,
                    "detail": http_exc.detail,
                },
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(
    store: InMemorySessionStore = Depends(provide_session_store),
) -> HealthResponse:
    """Return service health and active configuration metadata."""
    settings = get_settings()
    return HealthResponse(
        status="ok",
        model=settings.gemini_model,
        retrieval_mode=settings.retrieval_mode,
        active_sessions=len(store.list_sessions()),
    )


@router.post("/ingest", response_model=IngestResponse, tags=["Webpages"])
async def ingest_webpage(
    payload: IngestRequest,
    fetcher: FetcherCallable = Depends(provide_fetcher),
    summarizer: SummarizerCallable = Depends(provide_summarizer),
    store: InMemorySessionStore = Depends(provide_session_store),
    embeddings_client: Any | None = Depends(provide_embeddings_client),
) -> IngestResponse:
    """Fetch a public webpage, summarize it, cache chunk vectors, and open a Q&A session."""
    try:
        if payload.force_playwright:
            fetched = await fetcher(
                payload.url,
                payload.use_playwright_fallback,
                force_playwright=True,
            )
        else:
            fetched = await fetcher(payload.url, payload.use_playwright_fallback)
        summary_obj = await asyncio.to_thread(
            summarizer,
            fetched.markdown_text,
            title=fetched.title,
            url=fetched.final_url,
        )
        session = await asyncio.to_thread(
            store.create_session,
            url=fetched.final_url,
            title=summary_obj.title or fetched.title,
            fetch_method=fetched.fetch_method,
            markdown_text=fetched.markdown_text,
            chunks=fetched.chunks,
            summary=summary_obj,
            embeddings_client=embeddings_client,
        )
    except Exception as exc:
        raise _map_exception_to_http(exc) from exc

    return IngestResponse(
        session_id=session.session_id,
        url=session.url,
        title=session.title,
        fetch_method=session.fetch_method,
        summary=session.summary.summary,
        key_points=session.summary.key_points,
        chunk_count=len(session.chunks),
    )


@router.get("/sessions/{session_id}", response_model=SessionDetailResponse, tags=["Sessions"])
async def get_session_details(
    session_id: str,
    store: InMemorySessionStore = Depends(provide_session_store),
    compiled_graph: Any = Depends(provide_graph),
) -> SessionDetailResponse:
    """Retrieve cached webpage summary and persisted chat history for a session."""
    session = _require_session(store, session_id)
    raw_history = await asyncio.to_thread(
        get_conversation_history,
        session.session_id,
        compiled_graph=compiled_graph,
    )
    history = [
        ConversationTurn(
            role="user" if item["role"] == "user" else "assistant",
            content=item["content"],
        )
        for item in raw_history
    ]
    return SessionDetailResponse(
        session_id=session.session_id,
        url=session.url,
        title=session.title,
        fetch_method=session.fetch_method,
        summary=session.summary.summary,
        key_points=session.summary.key_points,
        chunk_count=len(session.chunks),
        history=history,
    )


@router.delete("/sessions/{session_id}", tags=["Sessions"])
def delete_session(
    session_id: str,
    store: InMemorySessionStore = Depends(provide_session_store),
) -> dict[str, Any]:
    """Delete an ingested webpage session from memory."""
    if not store.delete_session(session_id):
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' was not found.",
        )
    return {"deleted": True, "session_id": session_id}


@router.post("/ask", response_model=AskResponse, tags=["Q&A"])
async def ask_session(
    payload: SessionAskRequest,
    store: InMemorySessionStore = Depends(provide_session_store),
    compiled_graph: Any = Depends(provide_graph),
):
    """Answer a follow-up question against an ingested webpage session (JSON or SSE)."""
    session = _require_session(store, payload.session_id)

    if payload.stream:
        return _create_sse_response(session, payload, compiled_graph)

    try:
        result = await asyncio.to_thread(
            ask_page,
            question=payload.question,
            page_url=session.url,
            retrieval_mode=payload.retrieval_mode,
            chunks=session.chunks,
            chunk_vectors=session.chunk_vectors,
            thread_id=session.session_id,
            compiled_graph=compiled_graph,
        )
    except Exception as exc:
        raise _map_exception_to_http(exc) from exc

    return _build_ask_response(result, session_id=session.session_id)


@router.post("/ask/stream", tags=["Q&A"])
async def ask_session_stream(
    payload: SessionAskRequest,
    store: InMemorySessionStore = Depends(provide_session_store),
    compiled_graph: Any = Depends(provide_graph),
) -> StreamingResponse:
    """Stream status updates, live tokens, and final citations over SSE."""
    session = _require_session(store, payload.session_id)
    return _create_sse_response(session, payload, compiled_graph)


@router.post("/ask/direct", response_model=AskResponse, tags=["Q&A"])
async def ask_direct(
    payload: AskRequest,
    compiled_graph: Any = Depends(provide_graph),
) -> AskResponse:
    """Answer a single-turn question directly from caller-supplied webpage content."""
    try:
        result = await asyncio.to_thread(
            ask_page,
            question=payload.question,
            page_text=payload.url_content,
            page_url=payload.source_url,
            retrieval_mode=payload.retrieval_mode,
            compiled_graph=compiled_graph,
        )
    except Exception as exc:
        raise _map_exception_to_http(exc) from exc

    return _build_ask_response(result)
