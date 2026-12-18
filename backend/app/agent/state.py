from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from app.core.config import RetrievalMode


class RelevanceClass(BaseModel):
    """Structured classification determining if a question relates to the page."""

    relevance: Literal["relevant", "out_of_scope"] = Field(
        description="Classify as 'relevant' if the question relates to the webpage's topic, or 'out_of_scope' if unrelated."
    )
    reason: str = Field(
        default="",
        description="Brief explanation for the relevance classification.",
    )


class ContextualizedQuery(BaseModel):
    """Standalone retrieval query resolved from conversation history."""

    standalone_question: str = Field(
        description="Self-contained version of the user's follow-up question resolving pronouns using prior conversation."
    )


class CitedChunk(BaseModel):
    """Structured citation pointing to a specific retrieved chunk."""

    chunk_index: int = Field(
        ge=0,
        description="Exact 0-based chunk_index of the supporting evidence chunk.",
    )
    excerpt: str = Field(
        default="",
        description="Short verbatim excerpt copied from that chunk.",
    )


class GroundedAnswer(BaseModel):
    """Structured grounded response generated strictly from retrieved evidence."""

    answerable: bool = Field(
        description="True only if the provided evidence chunks contain enough information to answer the question."
    )
    answer: str = Field(
        description="Clear answer grounded strictly in the provided evidence, or a brief statement of what is missing if unanswerable."
    )
    citations: list[CitedChunk] = Field(
        default_factory=list,
        description="Supporting chunks and excerpts used to construct the answer.",
    )


class AgentState(TypedDict, total=False):
    """State passed across LangGraph nodes for grounded webpage Q&A."""

    question: str
    retrieval_query: str
    source_url: str
    url_content: str
    chunks: list[str]
    chunk_vectors: Any
    retrieval_mode: RetrievalMode
    top_k: int
    stream_answer: bool
    messages: Annotated[list[AnyMessage], add_messages]
    evidence: list[dict[str, Any]]
    relevance: Literal["relevant", "out_of_scope"]
    answer: str
    status: Literal["answered", "out_of_scope", "insufficient_evidence"]
    citations: list[dict[str, Any]]
