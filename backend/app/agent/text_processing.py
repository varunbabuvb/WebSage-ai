import re

from bs4 import BeautifulSoup
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from markdownify import markdownify

_HTML_TAG_PATTERN = re.compile(
    r"<(?:html|head|body|main|article|section|div|p|h[1-6]|ul|ol|li|table|span|a)\b[^>]*>",
    re.IGNORECASE,
)
_ALNUM_PATTERN = re.compile(r"[a-zA-Z0-9]")

_NOISE_SELECTORS = (
    "script, style, nav, footer, header, aside, iframe, noscript, svg, "
    "sup.reference, .mw-editsection, .mw-references-wrap, .reflist, .refbegin, "
    ".navbox, .vertical-navbox, .sidebar, .toc, #toc, .mw-jump-link, "
    ".sistersitebox, [role='navigation']"
)


def _split_markdown(
    markdown_text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[str]:
    """Split Markdown text by heading hierarchy and character budget."""
    cleaned = markdown_text.strip()
    if not cleaned:
        return []

    headers_to_split_on = [
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
    ]
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=True,
    )
    sections = markdown_splitter.split_text(cleaned)

    chunks: list[str] = []
    for section in sections:
        section_text = section.page_content.strip()
        if not section_text or not _ALNUM_PATTERN.search(section_text):
            continue

        heading_context = " > ".join(section.metadata.values()).strip()
        heading_prefix = f"{heading_context}\n\n" if heading_context else ""

        # Split section body before attaching the heading prefix so the heading
        # is never orphaned into its own tiny chunk and stays on every sub-chunk.
        effective_chunk_size = max(200, chunk_size - len(heading_prefix))
        effective_overlap = min(chunk_overlap, effective_chunk_size // 3)
        recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=effective_chunk_size,
            chunk_overlap=effective_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

        section_chunks = [
            sub.strip()
            for sub in recursive_splitter.split_text(section_text)
            if sub.strip() and _ALNUM_PATTERN.search(sub)
        ]

        for sub_chunk in section_chunks:
            chunks.append(f"{heading_prefix}{sub_chunk}" if heading_prefix else sub_chunk)

    return chunks


def process_webpage(
    html: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> tuple[list[str], str]:
    """
    Convert webpage HTML into Markdown and split it into
    semantically organized chunks.

    Returns:
        chunks: List of text chunks for embedding and retrieval.
        markdown_text: Cleaned Markdown before chunking.
    """
    if not html or not html.strip():
        return [], ""

    # 1. Parse the HTML
    soup = BeautifulSoup(html, "html.parser")

    # 2. Remove non-content, navigation, citation, and boilerplate elements
    for element in soup.select(_NOISE_SELECTORS):
        element.decompose()

    # 3. Prefer the main content area when available
    main_content = (
        soup.find("main")
        or soup.find("article")
        or soup.body
        or soup
    )

    # 4. Convert HTML into Markdown (keep visible anchor text, drop raw link URLs/images)
    markdown_text = markdownify(
        str(main_content),
        heading_style="ATX",
        strip=["img", "a"],
    ).strip()

    if not markdown_text:
        return [], ""

    chunks = _split_markdown(
        markdown_text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return chunks, markdown_text


def prepare_chunks(
    content: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> tuple[list[str], str]:
    """
    Convert either raw HTML or plain/Markdown text into normalized chunks
    and cleaned text.
    """
    if not content or not content.strip():
        return [], ""

    if _HTML_TAG_PATTERN.search(content):
        return process_webpage(
            content,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    cleaned = content.strip()
    chunks = _split_markdown(
        cleaned,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return chunks, cleaned
