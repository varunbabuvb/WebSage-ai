from collections.abc import Awaitable, Callable
from typing import Any

from app.agent.graph import get_graph
from app.services.fetcher import FetchResult, fetch_webpage_async
from app.services.session_store import InMemorySessionStore, get_session_store
from app.services.summarizer import PageSummary, summarize_page

FetcherCallable = Callable[[str, bool | None], Awaitable[FetchResult]]
SummarizerCallable = Callable[..., PageSummary]


def provide_session_store() -> InMemorySessionStore:
    """FastAPI dependency returning the in-memory webpage session store."""
    return get_session_store()


def provide_graph() -> Any:
    """FastAPI dependency returning the compiled LangGraph Q&A workflow."""
    return get_graph()


def provide_fetcher() -> FetcherCallable:
    """FastAPI dependency returning the async webpage fetcher."""
    return fetch_webpage_async


def provide_summarizer() -> SummarizerCallable:
    """FastAPI dependency returning the webpage summarization function."""
    return summarize_page


def provide_embeddings_client() -> Any | None:
    """FastAPI dependency returning an optional custom embeddings client (None uses default)."""
    return None
