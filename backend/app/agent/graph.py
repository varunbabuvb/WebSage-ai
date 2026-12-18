from functools import lru_cache
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph

from app.agent.retrieval import retrieve_relevant_chunks
from app.agent.state import AgentState, CitedChunk, GroundedAnswer, RelevanceClass
from app.agent.text_processing import prepare_chunks
from app.core.config import RetrievalMode, get_settings

_OUT_OF_SCOPE_MESSAGE = (
    "This question is outside the scope of the current webpage. "
    "Please ask a question relevant to the website's content."
)
_INSUFFICIENT_EVIDENCE_MESSAGE = (
    "There is not enough evidence in the webpage content to answer this question."
)


@lru_cache(maxsize=1)
def get_llm() -> ChatGoogleGenerativeAI:
    """Lazily initialize the Gemini chat model from application settings."""
    settings = get_settings()
    api_key = settings.require_api_key()
    return ChatGoogleGenerativeAI(
        google_api_key=api_key,
        model=settings.gemini_model,
        temperature=0,
    )


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _fallback_excerpt(chunk_text: str, max_chars: int = 240) -> str:
    """Return a clean verbatim leading snippet from a chunk."""
    cleaned = _normalize_ws(chunk_text)
    if len(cleaned) <= max_chars:
        return cleaned
    truncated = cleaned[:max_chars].rsplit(" ", 1)[0].strip()
    return f"{truncated}..." if truncated else cleaned[:max_chars]


def _extract_verbatim_excerpt(proposed_excerpt: str, chunk_text: str) -> str:
    """
    Verify that a proposed excerpt matches text in the real chunk.
    Falls back to a verbatim chunk snippet if paraphrased or empty.
    """
    candidate = _normalize_ws(proposed_excerpt)
    normalized_chunk = _normalize_ws(chunk_text)
    if not candidate:
        return _fallback_excerpt(chunk_text)

    match_pos = normalized_chunk.lower().find(candidate.lower())
    if match_pos != -1:
        return normalized_chunk[match_pos : match_pos + len(candidate)]

    return _fallback_excerpt(chunk_text)


def validate_citations(
    proposed_citations: list[CitedChunk],
    evidence: list[dict[str, Any]],
    source_url: str,
) -> list[dict[str, Any]]:
    """
    Validate LLM-proposed citations against retrieved evidence chunks.
    Drops unknown chunk indices and resolves excerpts to real chunk text.
    """
    evidence_by_index = {item["chunk_index"]: item for item in evidence}
    seen_indices: set[int] = set()
    validated: list[dict[str, Any]] = []

    for item in proposed_citations:
        idx = item.chunk_index
        if idx not in evidence_by_index or idx in seen_indices:
            continue
        seen_indices.add(idx)

        chunk_record = evidence_by_index[idx]
        excerpt = _extract_verbatim_excerpt(item.excerpt, chunk_record["chunk"])
        validated.append({
            "source_url": source_url,
            "chunk_index": idx,
            "chunk_id": f"chunk-{idx}",
            "excerpt": excerpt,
            "score": chunk_record.get("score"),
        })

    return validated


def _format_evidence_block(evidence: list[dict[str, Any]]) -> str:
    """Render retrieved chunks with explicit chunk_index labels for prompting."""
    blocks = []
    for item in evidence:
        blocks.append(f"[chunk_index={item['chunk_index']}]\n{item['chunk']}")
    return "\n\n---\n\n".join(blocks)


def _coerce_relevance(result: Any) -> str:
    if isinstance(result, RelevanceClass):
        return result.relevance
    if isinstance(result, dict) and result.get("relevance") in ("relevant", "out_of_scope"):
        return result["relevance"]
    return "relevant"


def _coerce_grounded_answer(result: Any) -> GroundedAnswer:
    if isinstance(result, GroundedAnswer):
        return result
    if isinstance(result, dict):
        return GroundedAnswer.model_validate(result)
    raise TypeError(f"Unexpected structured output type: {type(result)!r}")


def build_graph(
    llm: Any | None = None,
    embeddings_client: Any | None = None,
):
    """Build and compile the LangGraph workflow for grounded webpage Q&A."""

    def _active_llm():
        return llm if llm is not None else get_llm()

    def prepare_chunks_node(state: AgentState) -> dict[str, Any]:
        existing_chunks = state.get("chunks")
        if existing_chunks:
            return {"chunks": list(existing_chunks)}

        settings = get_settings()
        chunks, _ = prepare_chunks(
            state.get("url_content", ""),
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        return {"chunks": chunks}

    def route_after_prepare(state: AgentState) -> str:
        question = state.get("question", "").strip()
        chunks = state.get("chunks") or []
        if not question or not any(chunk.strip() for chunk in chunks):
            return "insufficient_evidence"
        return "retrieve_evidence"

    def retrieve_evidence_node(state: AgentState) -> dict[str, Any]:
        settings = get_settings()
        evidence = retrieve_relevant_chunks(
            question=state["question"],
            chunks=state.get("chunks") or [],
            top_k=state.get("top_k", settings.top_k),
            mode=state.get("retrieval_mode"),
            chunk_vectors=state.get("chunk_vectors"),
            embeddings_client=embeddings_client,
        )
        return {"evidence": evidence}

    def route_after_retrieve(state: AgentState) -> str:
        if not state.get("evidence"):
            return "insufficient_evidence"
        return "check_relevance"

    def check_relevance_node(state: AgentState) -> dict[str, Any]:
        chunks = state.get("chunks") or []
        evidence = state.get("evidence") or []
        intro_preview = _fallback_excerpt(chunks[0], max_chars=800) if chunks else ""
        evidence_block = _format_evidence_block(evidence)

        prompt = (
            "Classify whether the user's question is related to the topic or contents "
            "of the webpage.\n"
            "- Choose 'relevant' if the question asks about anything on the webpage "
            "or a closely related detail from it (even if the exact answer might be missing).\n"
            "- Choose 'out_of_scope' ONLY if the question is completely unrelated to the webpage's subject."
        )
        messages = [
            SystemMessage(content=prompt),
            HumanMessage(
                content=(
                    f"Page opening:\n{intro_preview}\n\n"
                    f"Top retrieved passages:\n{evidence_block}\n\n"
                    f"User question: {state['question']}"
                )
            ),
        ]
        structured_llm = _active_llm().with_structured_output(RelevanceClass)
        result = structured_llm.invoke(messages)
        return {"relevance": _coerce_relevance(result)}

    def route_after_relevance(state: AgentState) -> str:
        if state.get("relevance") == "out_of_scope":
            return "out_of_scope"
        return "generate_answer"

    def out_of_scope_node(state: AgentState) -> dict[str, Any]:
        return {
            "answer": _OUT_OF_SCOPE_MESSAGE,
            "status": "out_of_scope",
            "citations": [],
        }

    def insufficient_evidence_node(state: AgentState) -> dict[str, Any]:
        return {
            "answer": _INSUFFICIENT_EVIDENCE_MESSAGE,
            "status": "insufficient_evidence",
            "citations": [],
        }

    def generate_answer_node(state: AgentState) -> dict[str, Any]:
        evidence = state.get("evidence") or []
        if not evidence:
            return insufficient_evidence_node(state)

        evidence_block = _format_evidence_block(evidence)
        prompt = (
            "Answer the user's question using ONLY the supplied webpage evidence chunks.\n"
            "Rules:\n"
            "1. Never use outside or general knowledge to fill gaps.\n"
            "2. If the evidence chunks do not contain enough information to answer reliably, "
            "set answerable=false, explain briefly what is missing, and return citations=[].\n"
            "3. When answerable=true, cite the exact chunk_index integer(s) from the evidence "
            "and copy a short verbatim excerpt from each cited chunk."
        )
        messages = [
            SystemMessage(content=prompt),
            HumanMessage(
                content=(
                    f"Evidence chunks:\n{evidence_block}\n\n"
                    f"User question: {state['question']}"
                )
            ),
        ]
        structured_llm = _active_llm().with_structured_output(GroundedAnswer)
        parsed = _coerce_grounded_answer(structured_llm.invoke(messages))

        if not parsed.answerable:
            return {
                "answer": parsed.answer.strip() or _INSUFFICIENT_EVIDENCE_MESSAGE,
                "status": "insufficient_evidence",
                "citations": [],
            }

        validated_citations = validate_citations(
            proposed_citations=parsed.citations,
            evidence=evidence,
            source_url=state.get("source_url", ""),
        )
        if not validated_citations:
            return {
                "answer": _INSUFFICIENT_EVIDENCE_MESSAGE,
                "status": "insufficient_evidence",
                "citations": [],
            }

        return {
            "answer": parsed.answer.strip(),
            "status": "answered",
            "citations": validated_citations,
        }

    builder = StateGraph(AgentState)
    builder.add_node("prepare_chunks", prepare_chunks_node)
    builder.add_node("retrieve_evidence", retrieve_evidence_node)
    builder.add_node("check_relevance", check_relevance_node)
    builder.add_node("generate_answer", generate_answer_node)
    builder.add_node("out_of_scope", out_of_scope_node)
    builder.add_node("insufficient_evidence", insufficient_evidence_node)

    builder.add_edge(START, "prepare_chunks")
    builder.add_conditional_edges(
        "prepare_chunks",
        route_after_prepare,
        {
            "retrieve_evidence": "retrieve_evidence",
            "insufficient_evidence": "insufficient_evidence",
        },
    )
    builder.add_conditional_edges(
        "retrieve_evidence",
        route_after_retrieve,
        {
            "check_relevance": "check_relevance",
            "insufficient_evidence": "insufficient_evidence",
        },
    )
    builder.add_conditional_edges(
        "check_relevance",
        route_after_relevance,
        {
            "generate_answer": "generate_answer",
            "out_of_scope": "out_of_scope",
        },
    )
    builder.add_edge("generate_answer", END)
    builder.add_edge("out_of_scope", END)
    builder.add_edge("insufficient_evidence", END)

    return builder.compile()


@lru_cache(maxsize=1)
def get_graph():
    """Return the lazily compiled default LangGraph workflow."""
    return build_graph()


def ask_page(
    question: str,
    page_text: str,
    page_url: str,
    retrieval_mode: RetrievalMode | None = None,
    chunks: list[str] | None = None,
    chunk_vectors: Any | None = None,
    top_k: int = 3,
    compiled_graph: Any | None = None,
) -> dict[str, Any]:
    """Run the grounded Q&A workflow against webpage content and return a structured result."""
    settings = get_settings()
    active_graph = compiled_graph or get_graph()
    input_state: AgentState = {
        "question": question,
        "url_content": page_text,
        "source_url": page_url,
        "retrieval_mode": retrieval_mode or settings.retrieval_mode,
        "top_k": top_k,
    }
    if chunks is not None:
        input_state["chunks"] = chunks
    if chunk_vectors is not None:
        input_state["chunk_vectors"] = chunk_vectors

    result = active_graph.invoke(input_state)
    status = result.get("status", "insufficient_evidence")
    return {
        "answer": result.get("answer", _INSUFFICIENT_EVIDENCE_MESSAGE),
        "status": status,
        "answerable": status == "answered",
        "citations": result.get("citations", []),
        "evidence": result.get("evidence", []),
        "relevance": result.get("relevance", ""),
    }
