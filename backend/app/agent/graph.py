from collections.abc import Iterator
from functools import lru_cache
import json
import re
from typing import Any
import uuid

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from app.agent.retrieval import retrieve_relevant_chunks
from app.agent.state import (
    AgentState,
    CitedChunk,
    ContextualizedQuery,
    GroundedAnswer,
    RelevanceClass,
)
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


def _safe_stream_writer():
    try:
        return get_stream_writer()
    except Exception:
        return lambda _payload: None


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


def _format_history(messages: list[AnyMessage], max_messages: int = 6) -> str:
    """Format prior conversation turns (excluding the current question message)."""
    prior = messages[:-1] if len(messages) > 1 else []
    if not prior:
        return ""
    lines: list[str] = []
    for msg in prior[-max_messages:]:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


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


def _extract_stream_text(chunk: Any) -> str:
    content = getattr(chunk, "content", chunk)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return ""


def _parse_streamed_grounded_answer(raw_text: str) -> GroundedAnswer:
    """Parse streamed ANSWERABLE / ANSWER / CITATIONS_JSON output into GroundedAnswer."""
    answerable_match = re.search(r"ANSWERABLE:\s*(true|false)", raw_text, re.IGNORECASE)
    answerable = True
    if answerable_match:
        answerable = answerable_match.group(1).lower() == "true"

    cit_marker = "CITATIONS_JSON:"
    ans_marker_match = re.search(r"ANSWER:\s*", raw_text, re.IGNORECASE)
    ans_start = ans_marker_match.end() if ans_marker_match else 0
    cit_idx = raw_text.find(cit_marker, ans_start)

    if cit_idx != -1:
        answer_text = raw_text[ans_start:cit_idx].strip()
        cit_raw = raw_text[cit_idx + len(cit_marker) :].strip()
    else:
        answer_text = raw_text[ans_start:].strip()
        cit_raw = "[]"

    parsed_citations: list[CitedChunk] = []
    json_match = re.search(r"\[.*\]", cit_raw, re.DOTALL)
    if json_match:
        try:
            items = json.loads(json_match.group(0))
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict) and "chunk_index" in item:
                        parsed_citations.append(
                            CitedChunk(
                                chunk_index=int(item["chunk_index"]),
                                excerpt=str(item.get("excerpt", "")),
                            )
                        )
        except (json.JSONDecodeError, ValueError, TypeError):
            parsed_citations = []

    return GroundedAnswer(
        answerable=answerable,
        answer=answer_text,
        citations=parsed_citations,
    )


def _stream_grounded_answer(
    active_llm: Any,
    evidence_block: str,
    question: str,
    history_text: str,
) -> GroundedAnswer:
    """Stream answer prose tokens via LangGraph custom writer and return GroundedAnswer."""
    writer = _safe_stream_writer()

    if not hasattr(active_llm, "stream"):
        # Fallback for mock/non-streaming LLMs
        structured_llm = active_llm.with_structured_output(GroundedAnswer)
        history_section = f"Conversation history:\n{history_text}\n\n" if history_text else ""
        prompt = (
            "Answer the user's question using ONLY the supplied webpage evidence chunks.\n"
            "Rules:\n"
            "1. Never use outside or general knowledge to fill gaps.\n"
            "2. If the evidence chunks do not contain enough information to answer reliably, "
            "set answerable=false, explain briefly what is missing, and return citations=[].\n"
            "3. When answerable=true, cite the exact chunk_index integer(s) from the evidence "
            "and copy a short verbatim excerpt from each cited chunk."
        )
        parsed = _coerce_grounded_answer(
            structured_llm.invoke([
                SystemMessage(content=prompt),
                HumanMessage(
                    content=(
                        f"{history_section}"
                        f"Evidence chunks:\n{evidence_block}\n\n"
                        f"User question: {question}"
                    )
                ),
            ])
        )
        if parsed.answer.strip():
            writer({"event": "token", "content": parsed.answer.strip()})
        return parsed

    history_section = f"Conversation history:\n{history_text}\n\n" if history_text else ""
    stream_prompt = (
        "Answer the user's question using ONLY the supplied webpage evidence chunks.\n"
        "Rules:\n"
        "1. Never use outside or general knowledge to fill gaps.\n"
        "2. If the evidence does not contain enough information, set ANSWERABLE: false, explain briefly what is missing under ANSWER:, and set CITATIONS_JSON: [].\n"
        "3. When ANSWERABLE: true, cite exact chunk_index integer(s) and short verbatim excerpts under CITATIONS_JSON.\n"
        "Output format (exact labels):\n"
        "ANSWERABLE: true\n"
        "ANSWER: <concise grounded answer>\n"
        "CITATIONS_JSON: [{\"chunk_index\": 0, \"excerpt\": \"verbatim quote\"}]"
    )
    messages = [
        SystemMessage(content=stream_prompt),
        HumanMessage(
            content=(
                f"{history_section}"
                f"Evidence chunks:\n{evidence_block}\n\n"
                f"User question: {question}"
            )
        ),
    ]

    cit_marker = "CITATIONS_JSON:"
    ans_pattern = re.compile(r"ANSWER:\s*", re.IGNORECASE)
    raw_buffer = ""
    body_buffer = ""
    in_body = False
    stopped = False
    emitted_len = 0

    for chunk in active_llm.stream(messages):
        token = _extract_stream_text(chunk)
        if not token:
            continue
        raw_buffer += token
        if stopped:
            continue

        if not in_body:
            ans_match = ans_pattern.search(raw_buffer)
            if ans_match:
                in_body = True
                body_buffer = raw_buffer[ans_match.end() :]
            else:
                continue
        else:
            body_buffer += token

        cit_idx = body_buffer.find(cit_marker)
        if cit_idx != -1:
            if cit_idx > emitted_len:
                delta = body_buffer[emitted_len:cit_idx].rstrip()
                if delta:
                    writer({"event": "token", "content": delta})
            stopped = True
            continue

        safe_end = max(emitted_len, len(body_buffer) - len(cit_marker))
        if safe_end > emitted_len:
            writer({"event": "token", "content": body_buffer[emitted_len:safe_end]})
            emitted_len = safe_end

    if in_body and not stopped and len(body_buffer) > emitted_len:
        tail = body_buffer[emitted_len:]
        if tail.strip():
            writer({"event": "token", "content": tail})
    elif not in_body and raw_buffer.strip():
        fallback = re.sub(r"^ANSWERABLE:\s*(true|false)\s*", "", raw_buffer, flags=re.IGNORECASE)
        fallback = fallback.split(cit_marker, 1)[0].strip()
        if fallback:
            writer({"event": "token", "content": fallback})

    return _parse_streamed_grounded_answer(raw_buffer)


def build_graph(
    llm: Any | None = None,
    embeddings_client: Any | None = None,
    checkpointer: Any | None = None,
):
    """
    Build and compile the LangGraph workflow for grounded webpage Q&A
    with InMemorySaver conversation persistence and streaming support.
    """

    def _active_llm():
        return llm if llm is not None else get_llm()

    def prepare_chunks_node(state: AgentState) -> dict[str, Any]:
        question = state.get("question", "").strip()
        existing_chunks = state.get("chunks")
        if existing_chunks:
            chunks = list(existing_chunks)
        else:
            settings = get_settings()
            chunks, _ = prepare_chunks(
                state.get("url_content", ""),
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )

        updates: dict[str, Any] = {
            "chunks": chunks,
            "retrieval_query": question,
            "evidence": [],
            "citations": [],
        }
        if question:
            updates["messages"] = [HumanMessage(content=question)]
        return updates

    def route_after_prepare(state: AgentState) -> str:
        question = state.get("question", "").strip()
        chunks = state.get("chunks") or []
        if not question or not any(chunk.strip() for chunk in chunks):
            return "insufficient_evidence"
        return "contextualize_query"

    def contextualize_query_node(state: AgentState) -> dict[str, Any]:
        question = state.get("question", "").strip()
        messages = state.get("messages") or []
        history_text = _format_history(messages)
        if not history_text:
            return {"retrieval_query": question}

        prompt = (
            "Rewrite the latest user question into a standalone search query "
            "using the conversation history so pronouns or omitted subjects are explicit. "
            "Do not answer the question."
        )
        try:
            structured_llm = _active_llm().with_structured_output(ContextualizedQuery)
            result = structured_llm.invoke([
                SystemMessage(content=prompt),
                HumanMessage(
                    content=f"Conversation history:\n{history_text}\n\nLatest question: {question}"
                ),
            ])
            standalone = (
                result.standalone_question
                if isinstance(result, ContextualizedQuery)
                else str(result.get("standalone_question", ""))
            ).strip()
            return {"retrieval_query": standalone or question}
        except Exception:
            return {"retrieval_query": question}

    def retrieve_evidence_node(state: AgentState) -> dict[str, Any]:
        settings = get_settings()
        query = state.get("retrieval_query") or state.get("question", "")
        evidence = retrieve_relevant_chunks(
            question=query,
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
        history_text = _format_history(state.get("messages") or [])
        history_section = f"Conversation history:\n{history_text}\n\n" if history_text else ""

        prompt = (
            "Classify whether the user's question is related to the topic or contents "
            "of the webpage.\n"
            "- Choose 'relevant' if the question asks about anything on the webpage "
            "or a follow-up related to it (even if the exact answer might be missing).\n"
            "- Choose 'out_of_scope' ONLY if the question is completely unrelated to the webpage's subject."
        )
        messages = [
            SystemMessage(content=prompt),
            HumanMessage(
                content=(
                    f"{history_section}"
                    f"Page opening:\n{intro_preview}\n\n"
                    f"Top retrieved passages:\n{evidence_block}\n\n"
                    f"User question: {state.get('retrieval_query') or state['question']}"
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
        if state.get("stream_answer"):
            _safe_stream_writer()({"event": "token", "content": _OUT_OF_SCOPE_MESSAGE})
        return {
            "answer": _OUT_OF_SCOPE_MESSAGE,
            "status": "out_of_scope",
            "citations": [],
            "messages": [AIMessage(content=_OUT_OF_SCOPE_MESSAGE)],
        }

    def insufficient_evidence_node(state: AgentState) -> dict[str, Any]:
        if state.get("stream_answer"):
            _safe_stream_writer()({"event": "token", "content": _INSUFFICIENT_EVIDENCE_MESSAGE})
        return {
            "answer": _INSUFFICIENT_EVIDENCE_MESSAGE,
            "status": "insufficient_evidence",
            "citations": [],
            "messages": [AIMessage(content=_INSUFFICIENT_EVIDENCE_MESSAGE)],
        }

    def generate_answer_node(state: AgentState) -> dict[str, Any]:
        evidence = state.get("evidence") or []
        if not evidence:
            return insufficient_evidence_node(state)

        evidence_block = _format_evidence_block(evidence)
        history_text = _format_history(state.get("messages") or [])
        question = state.get("retrieval_query") or state["question"]

        if state.get("stream_answer"):
            parsed = _stream_grounded_answer(
                active_llm=_active_llm(),
                evidence_block=evidence_block,
                question=question,
                history_text=history_text,
            )
        else:
            history_section = f"Conversation history:\n{history_text}\n\n" if history_text else ""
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
                        f"{history_section}"
                        f"Evidence chunks:\n{evidence_block}\n\n"
                        f"User question: {question}"
                    )
                ),
            ]
            structured_llm = _active_llm().with_structured_output(GroundedAnswer)
            parsed = _coerce_grounded_answer(structured_llm.invoke(messages))

        if not parsed.answerable:
            final_msg = parsed.answer.strip() or _INSUFFICIENT_EVIDENCE_MESSAGE
            return {
                "answer": final_msg,
                "status": "insufficient_evidence",
                "citations": [],
                "messages": [AIMessage(content=final_msg)],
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
                "messages": [AIMessage(content=_INSUFFICIENT_EVIDENCE_MESSAGE)],
            }

        final_answer = parsed.answer.strip()
        return {
            "answer": final_answer,
            "status": "answered",
            "citations": validated_citations,
            "messages": [AIMessage(content=final_answer)],
        }

    builder = StateGraph(AgentState)
    builder.add_node("prepare_chunks", prepare_chunks_node)
    builder.add_node("contextualize_query", contextualize_query_node)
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
            "contextualize_query": "contextualize_query",
            "insufficient_evidence": "insufficient_evidence",
        },
    )
    builder.add_edge("contextualize_query", "retrieve_evidence")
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

    active_checkpointer = checkpointer if checkpointer is not None else InMemorySaver()
    return builder.compile(checkpointer=active_checkpointer)


@lru_cache(maxsize=1)
def get_checkpointer() -> InMemorySaver:
    """Return the shared singleton InMemorySaver checkpointer."""
    return InMemorySaver()


@lru_cache(maxsize=1)
def get_graph():
    """Return the lazily compiled default LangGraph workflow with InMemorySaver."""
    return build_graph(checkpointer=get_checkpointer())


def _build_invoke_payload(
    question: str,
    page_text: str,
    page_url: str,
    retrieval_mode: RetrievalMode | None,
    chunks: list[str] | None,
    chunk_vectors: Any | None,
    top_k: int,
    stream_answer: bool,
) -> AgentState:
    settings = get_settings()
    payload: AgentState = {
        "question": question,
        "retrieval_mode": retrieval_mode or settings.retrieval_mode,
        "top_k": top_k,
        "stream_answer": stream_answer,
    }
    if page_text:
        payload["url_content"] = page_text
    if page_url:
        payload["source_url"] = page_url
    if chunks is not None:
        payload["chunks"] = chunks
    if chunk_vectors is not None:
        payload["chunk_vectors"] = chunk_vectors
    return payload


def ask_page(
    question: str,
    page_text: str = "",
    page_url: str = "",
    retrieval_mode: RetrievalMode | None = None,
    chunks: list[str] | None = None,
    chunk_vectors: Any | None = None,
    top_k: int = 3,
    thread_id: str | None = None,
    compiled_graph: Any | None = None,
) -> dict[str, Any]:
    """Run the grounded Q&A workflow against webpage content and return a structured result."""
    active_graph = compiled_graph or get_graph()
    resolved_thread_id = thread_id or uuid.uuid4().hex
    config = {"configurable": {"thread_id": resolved_thread_id}}
    input_state = _build_invoke_payload(
        question=question,
        page_text=page_text,
        page_url=page_url,
        retrieval_mode=retrieval_mode,
        chunks=chunks,
        chunk_vectors=chunk_vectors,
        top_k=top_k,
        stream_answer=False,
    )

    result = active_graph.invoke(input_state, config=config)
    status = result.get("status", "insufficient_evidence")
    return {
        "thread_id": resolved_thread_id,
        "answer": result.get("answer", _INSUFFICIENT_EVIDENCE_MESSAGE),
        "status": status,
        "answerable": status == "answered",
        "citations": result.get("citations", []),
        "evidence": result.get("evidence", []),
        "relevance": result.get("relevance", ""),
    }


def stream_ask_page(
    question: str,
    page_text: str = "",
    page_url: str = "",
    retrieval_mode: RetrievalMode | None = None,
    chunks: list[str] | None = None,
    chunk_vectors: Any | None = None,
    top_k: int = 3,
    thread_id: str | None = None,
    compiled_graph: Any | None = None,
) -> Iterator[dict[str, Any]]:
    """
    Stream node status updates, live answer tokens, and the final grounded result
    while persisting conversation state in InMemorySaver.
    """
    active_graph = compiled_graph or get_graph()
    resolved_thread_id = thread_id or uuid.uuid4().hex
    config = {"configurable": {"thread_id": resolved_thread_id}}
    input_state = _build_invoke_payload(
        question=question,
        page_text=page_text,
        page_url=page_url,
        retrieval_mode=retrieval_mode,
        chunks=chunks,
        chunk_vectors=chunk_vectors,
        top_k=top_k,
        stream_answer=True,
    )

    final_state: dict[str, Any] = {}
    for mode_name, payload in active_graph.stream(
        input_state,
        config=config,
        stream_mode=["updates", "custom"],
    ):
        if mode_name == "custom" and isinstance(payload, dict):
            yield payload
        elif mode_name == "updates" and isinstance(payload, dict):
            for node_name, node_output in payload.items():
                if isinstance(node_output, dict):
                    final_state.update(node_output)
                yield {"event": "status", "node": node_name}

    status = final_state.get("status", "insufficient_evidence")
    yield {
        "event": "final",
        "thread_id": resolved_thread_id,
        "answer": final_state.get("answer", _INSUFFICIENT_EVIDENCE_MESSAGE),
        "status": status,
        "answerable": status == "answered",
        "citations": final_state.get("citations", []),
        "evidence": final_state.get("evidence", []),
        "relevance": final_state.get("relevance", ""),
    }


def get_conversation_history(
    thread_id: str,
    compiled_graph: Any | None = None,
) -> list[dict[str, str]]:
    """Read persisted conversation turns from InMemorySaver for a session/thread."""
    active_graph = compiled_graph or get_graph()
    snapshot = active_graph.get_state({"configurable": {"thread_id": thread_id}})
    messages = (snapshot.values or {}).get("messages", []) if snapshot else []
    history: list[dict[str, str]] = []
    for msg in messages:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        history.append({"role": role, "content": content})
    return history
