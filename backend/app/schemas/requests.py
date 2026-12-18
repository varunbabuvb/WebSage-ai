from enum import Enum
from pydantic import BaseModel, Field

from app.core.config import RetrievalMode


class AskRequest(BaseModel):
    """Input payload for grounded webpage question answering."""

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


class AskResponse(BaseModel):
    """Structured response returned by the question-answering workflow."""

    answer: str = Field(description="The answer produced by the agent.")
    status: Status
    citations: list[Citation] = Field(default_factory=list)
