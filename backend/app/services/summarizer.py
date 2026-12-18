from collections.abc import Iterator
import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.agent.graph import get_llm


class PageSummary(BaseModel):
    """Structured webpage summary grounded in extracted page content."""

    title: str = Field(description="Clean title of the webpage.")
    summary: str = Field(
        description="Concise 2-4 sentence overview grounded strictly in the webpage content."
    )
    key_points: list[str] = Field(
        default_factory=list,
        description="3 to 6 concise, factual key takeaways from the webpage.",
    )


def _prepare_summary_context(markdown_text: str, max_chars: int = 24000) -> str:
    cleaned = markdown_text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    head_len = int(max_chars * 0.65)
    tail_len = max_chars - head_len
    return f"{cleaned[:head_len].rstrip()}\n\n[... middle content omitted ...]\n\n{cleaned[-tail_len:].lstrip()}"


def _coerce_summary(result: Any, fallback_title: str) -> PageSummary:
    if isinstance(result, PageSummary):
        summary_obj = result
    elif isinstance(result, dict):
        summary_obj = PageSummary.model_validate(result)
    else:
        raise TypeError(f"Unexpected summary output type: {type(result)!r}")

    title = summary_obj.title.strip() or fallback_title or "Untitled Webpage"
    cleaned_points = [pt.strip() for pt in summary_obj.key_points if pt and pt.strip()]
    return PageSummary(
        title=title,
        summary=summary_obj.summary.strip(),
        key_points=cleaned_points,
    )


def summarize_page(
    markdown_text: str,
    title: str = "",
    url: str = "",
    llm: Any | None = None,
) -> PageSummary:
    """Generate a structured summary and key points grounded strictly in webpage text."""
    if not markdown_text or not markdown_text.strip():
        raise ValueError("Cannot summarize empty webpage content.")

    active_llm = llm if llm is not None else get_llm()
    context_text = _prepare_summary_context(markdown_text)

    system_prompt = (
        "You summarize webpages accurately using ONLY the supplied webpage content.\n"
        "Rules:\n"
        "1. Do not add outside knowledge or assumptions.\n"
        "2. Write a concise 2-4 sentence summary covering the page's core subject.\n"
        "3. Provide 3 to 6 concise, factual key points supported by the text."
    )
    user_prompt = (
        f"Page URL: {url or 'unknown'}\n"
        f"Page Title: {title or 'unknown'}\n\n"
        f"Webpage Content:\n{context_text}"
    )
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    structured_llm = active_llm.with_structured_output(PageSummary)
    result = structured_llm.invoke(messages)
    return _coerce_summary(result, fallback_title=title)


def _extract_chunk_text(chunk: Any) -> str:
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


def _parse_streamed_summary(raw_text: str, fallback_title: str) -> PageSummary:
    marker = "KEY_POINTS_JSON:"
    if marker in raw_text:
        summary_part, json_part = raw_text.split(marker, 1)
    else:
        summary_part, json_part = raw_text, "[]"

    summary_text = re.sub(r"^SUMMARY:\s*", "", summary_part.strip(), flags=re.IGNORECASE).strip()
    key_points: list[str] = []
    match = re.search(r"\[.*\]", json_part, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                key_points = [str(item).strip() for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            pass

    return PageSummary(
        title=fallback_title or "Untitled Webpage",
        summary=summary_text,
        key_points=key_points,
    )


def stream_summarize_page(
    markdown_text: str,
    title: str = "",
    url: str = "",
    llm: Any | None = None,
) -> Iterator[dict[str, Any]]:
    """
    Stream webpage summary tokens followed by a final structured PageSummary event.
    Falls back to structured non-streaming invocation when the LLM lacks .stream().
    """
    if not markdown_text or not markdown_text.strip():
        raise ValueError("Cannot summarize empty webpage content.")

    active_llm = llm if llm is not None else get_llm()
    if not hasattr(active_llm, "stream"):
        summary_obj = summarize_page(markdown_text=markdown_text, title=title, url=url, llm=active_llm)
        if summary_obj.summary:
            yield {"event": "token", "content": summary_obj.summary}
        yield {"event": "final", "summary": summary_obj}
        return

    context_text = _prepare_summary_context(markdown_text)
    system_prompt = (
        "Summarize the webpage using ONLY the supplied content.\n"
        "Output format (strict):\n"
        "SUMMARY: <2-4 concise sentences>\n"
        "KEY_POINTS_JSON: [\"point 1\", \"point 2\", \"point 3\"]"
    )
    user_prompt = (
        f"Page URL: {url or 'unknown'}\n"
        f"Page Title: {title or 'unknown'}\n\n"
        f"Webpage Content:\n{context_text}"
    )
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]

    marker = "KEY_POINTS_JSON:"
    prefix_regex = re.compile(r"^\s*SUMMARY:\s*", re.IGNORECASE)
    full_buffer = ""
    emitted_len = 0
    prefix_stripped = False
    stopped_emitting = False

    for chunk in active_llm.stream(messages):
        token = _extract_chunk_text(chunk)
        if not token:
            continue
        full_buffer += token
        if stopped_emitting:
            continue

        if not prefix_stripped:
            cleaned = prefix_regex.sub("", full_buffer, count=1)
            if len(full_buffer) >= 9 or (len(cleaned) < len(full_buffer)):
                prefix_stripped = True
                full_buffer = cleaned
            else:
                continue

        marker_idx = full_buffer.find(marker)
        if marker_idx != -1:
            if marker_idx > emitted_len:
                delta = full_buffer[emitted_len:marker_idx].rstrip()
                if delta:
                    yield {"event": "token", "content": delta}
            stopped_emitting = True
            continue

        # Hold back up to len(marker) - 1 trailing chars to avoid leaking partial marker text.
        safe_end = max(emitted_len, len(full_buffer) - (len(marker) - 1))
        if safe_end > emitted_len:
            yield {"event": "token", "content": full_buffer[emitted_len:safe_end]}
            emitted_len = safe_end

    if not stopped_emitting and len(full_buffer) > emitted_len:
        tail = prefix_regex.sub("", full_buffer, count=1)[emitted_len:]
        if tail.strip():
            yield {"event": "token", "content": tail}

    summary_obj = _parse_streamed_summary(full_buffer, fallback_title=title)
    yield {"event": "final", "summary": summary_obj}
