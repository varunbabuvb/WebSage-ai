from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
import threading
import time
from typing import Any, Literal
import uuid

import numpy as np

from app.agent.retrieval import embed_chunks
from app.core.config import get_settings
from app.services.summarizer import PageSummary


@dataclass
class PageSession:
    """Cached webpage state and precomputed embeddings for follow-up Q&A."""

    session_id: str
    url: str
    title: str
    fetch_method: Literal["httpx", "playwright"]
    markdown_text: str
    chunks: list[str]
    summary: PageSummary
    chunk_vectors: np.ndarray | None = None
    created_at: float = field(default_factory=time.time)
    last_accessed_at: float = field(default_factory=time.time)


class InMemorySessionStore:
    """Thread-safe in-memory LRU/TTL cache of ingested webpage sessions."""

    def __init__(
        self,
        max_sessions: int = 100,
        ttl_seconds: int = 3600,
    ) -> None:
        self._max_sessions = max(1, max_sessions)
        self._ttl_seconds = max(1, ttl_seconds)
        self._sessions: OrderedDict[str, PageSession] = OrderedDict()
        self._lock = threading.RLock()

    def _purge_expired(self, now: float) -> None:
        expired_ids = [
            sid
            for sid, session in self._sessions.items()
            if (now - session.last_accessed_at) > self._ttl_seconds
        ]
        for sid in expired_ids:
            self._sessions.pop(sid, None)

    def create_session(
        self,
        url: str,
        title: str,
        fetch_method: Literal["httpx", "playwright"],
        markdown_text: str,
        chunks: list[str],
        summary: PageSummary,
        session_id: str | None = None,
        chunk_vectors: np.ndarray | None = None,
        precompute_embeddings: bool = True,
        embeddings_client: Any | None = None,
    ) -> PageSession:
        """Create and store a webpage session, optionally caching chunk embeddings."""
        settings = get_settings()
        vectors = chunk_vectors

        if (
            vectors is None
            and precompute_embeddings
            and chunks
            and (settings.max_dense_chunks <= 0 or len(chunks) <= settings.max_dense_chunks)
        ):
            try:
                vectors = embed_chunks(chunks, embeddings_client=embeddings_client)
            except Exception:
                # Keep session creation resilient if embedding API is temporarily rate-limited.
                vectors = None

        now = time.time()
        sid = session_id or uuid.uuid4().hex
        session = PageSession(
            session_id=sid,
            url=url,
            title=title,
            fetch_method=fetch_method,
            markdown_text=markdown_text,
            chunks=list(chunks),
            summary=summary,
            chunk_vectors=vectors,
            created_at=now,
            last_accessed_at=now,
        )

        with self._lock:
            self._purge_expired(now)
            self._sessions[sid] = session
            self._sessions.move_to_end(sid)
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)

        return session

    def get_session(self, session_id: str) -> PageSession | None:
        """Retrieve an active session and refresh its LRU/TTL timestamp."""
        now = time.time()
        with self._lock:
            self._purge_expired(now)
            session = self._sessions.get(session_id)
            if session is None:
                return None
            session.last_accessed_at = now
            self._sessions.move_to_end(session_id)
            return session

    def delete_session(self, session_id: str) -> bool:
        """Remove a session by ID; return True if it existed."""
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def list_sessions(self) -> list[PageSession]:
        """Return active non-expired sessions in access order."""
        now = time.time()
        with self._lock:
            self._purge_expired(now)
            return list(self._sessions.values())

    def clear(self) -> None:
        """Clear all stored sessions."""
        with self._lock:
            self._sessions.clear()


@lru_cache(maxsize=1)
def get_session_store() -> InMemorySessionStore:
    """Return the singleton in-memory session store configured from settings."""
    settings = get_settings()
    return InMemorySessionStore(
        max_sessions=settings.max_sessions,
        ttl_seconds=settings.session_ttl_seconds,
    )
