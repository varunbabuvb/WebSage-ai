from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

from app.core.config import RetrievalMode


class IngestRequest(BaseModel):
    """Input payload for fetching, extracting, and summarizing a webpage URL."""

    url: str = Field(
        description="Public HTTP/HTTPS webpage URL to fetch and analyze.",
        min_length=1,
        max_length=2048,
    )
    use_playwright_fallback: bool | None = Field(
        default=None,
        description="Optional override enabling or disabling Playwright fallback for this request.",
    )
    force_playwright: bool = Field(
        default=False,
        description="When true, skip HTTPX and render directly in headless Playwright.",
    )


class IngestResponse(BaseModel):
    """Summary and session metadata returned after webpage ingestion."""

    session_id: str
    url: str
    title: str
    fetch_method: Literal["httpx", "playwright"]
    summary: str
    key_points: list[str] = Field(default_factory=list)
    chunk_count: int = Field(ge=0)


class SessionAskRequest(BaseModel):
    """Input payload for follow-up Q&A against an ingested session."""

    session_id: str = Field(min_length=1, max_length=128)
    question: str = Field(min_length=1, max_length=1024)
    retrieval_mode: RetrievalMode = Field(default="hybrid")
    stream: bool = Field(default=False)


class AskRequest(BaseModel):
    """Direct stateless/raw-content input payload for grounded webpage question answering."""

    source_url: str = Field(
        description="The webpage URL provided by the user.",
        examples=["https://example.com/"],
        min_length=1,
        max_length=1024,
    )
    url_content: str = Field(
        description="Extracted or raw webpage content from source_url.",
        min_length=1,
        max_length=100000,
    )
    question: str = Field(
        description="The question asked by the user to be answered from the page content.",
        min_length=1,
        max_length=1024,
    )
    retrieval_mode: RetrievalMode = Field(
        default="hybrid",
        description="Retrieval strategy used to select evidence chunks.",
    )


class Status(str, Enum):
    """Outcome classification for a grounded question-answering turn."""

    answered = "answered"
    out_of_scope = "out_of_scope"
    insufficient_evidence = "insufficient_evidence"


class Citation(BaseModel):
    """Verifiable source reference linked to a retrieved chunk."""

    source_url: str = Field(description="The URL from which this chunk was retrieved.")
    chunk_index: int = Field(ge=0, description="0-based index of the supporting chunk.")
    excerpt: str = Field(description="Verbatim excerpt from the supporting chunk.")
    score: float | None = Field(default=None, description="Retrieval similarity/fusion score.")


class HealthResponse(BaseModel):
    """Health check metadata for the WebSage AI backend."""

    status: Literal["ok"] = "ok"
    model: str
    retrieval_mode: RetrievalMode
    active_sessions: int = Field(ge=0)


class ConversationTurn(BaseModel):
    """Single persisted conversation message in a page session."""

    role: Literal["user", "assistant"]
    content: str


class SessionDetailResponse(BaseModel):
    """Full metadata, summary, and persisted chat history for an active session."""

    session_id: str
    url: str
    title: str
    fetch_method: Literal["httpx", "playwright"]
    summary: str
    key_points: list[str] = Field(default_factory=list)
    chunk_count: int = Field(ge=0)
    history: list[ConversationTurn] = Field(default_factory=list)


class AskResponse(BaseModel):
    """Structured response returned by the question-answering workflow."""

    answer: str = Field(description="The answer produced by the agent.")
    status: Status
    citations: list[Citation] = Field(default_factory=list)
    session_id: str | None = Field(default=None, description="Session/thread ID when run against a session.")
