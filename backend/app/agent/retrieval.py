from collections import Counter
from functools import lru_cache
import math
import re
from typing import Any

import numpy as np
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.core.config import RetrievalMode, get_settings

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


@lru_cache(maxsize=1)
def get_embeddings_model() -> GoogleGenerativeAIEmbeddings:
    """Lazily initialize the Gemini embeddings client from application settings."""
    settings = get_settings()
    api_key = settings.require_api_key()
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=api_key,
    )


def _tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms for lexical scoring."""
    return _TOKEN_PATTERN.findall(text.lower())


def _prepare_valid_chunks(chunks: list[str]) -> list[tuple[int, str]]:
    """Filter non-empty chunks while retaining their original 0-based indices."""
    return [
        (index, chunk)
        for index, chunk in enumerate(chunks)
        if chunk and chunk.strip()
    ]


def _min_max_normalize(scores: np.ndarray) -> np.ndarray:
    """Normalize a 1D score array into [0, 1] per query."""
    if scores.size == 0:
        return scores

    min_val = float(np.min(scores))
    max_val = float(np.max(scores))
    if max_val - min_val <= 1e-12:
        return (
            np.ones_like(scores, dtype=np.float64)
            if max_val > 0.0
            else np.zeros_like(scores, dtype=np.float64)
        )

    return (scores - min_val) / (max_val - min_val)


def compute_bm25_scores(
    question: str,
    valid_chunks: list[tuple[int, str]],
    k1: float = 1.5,
    b: float = 0.75,
) -> np.ndarray:
    """Compute Okapi BM25 lexical relevance scores for valid chunks."""
    num_docs = len(valid_chunks)
    if num_docs == 0:
        return np.array([], dtype=np.float64)

    query_tokens = _tokenize(question)
    if not query_tokens:
        return np.zeros(num_docs, dtype=np.float64)

    doc_tokens_list = [_tokenize(chunk) for _, chunk in valid_chunks]
    doc_lengths = [len(tokens) for tokens in doc_tokens_list]
    avg_dl = sum(doc_lengths) / num_docs
    if avg_dl == 0:
        return np.zeros(num_docs, dtype=np.float64)

    doc_term_freqs = [Counter(tokens) for tokens in doc_tokens_list]
    doc_freqs: Counter[str] = Counter()
    for tf_map in doc_term_freqs:
        for term in tf_map:
            doc_freqs[term] += 1

    scores = np.zeros(num_docs, dtype=np.float64)
    for doc_idx, (tf_map, doc_len) in enumerate(zip(doc_term_freqs, doc_lengths)):
        score = 0.0
        length_norm = 1.0 - b + b * (doc_len / avg_dl)
        for term in query_tokens:
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            df = doc_freqs.get(term, 0)
            # Add +1 inside log so IDF remains non-negative on small pages.
            idf = math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)
            numerator = tf * (k1 + 1.0)
            denominator = tf + k1 * length_norm
            score += idf * (numerator / denominator)
        scores[doc_idx] = score

    return scores


def _select_candidate_positions(
    question: str,
    valid_chunks: list[tuple[int, str]],
    max_dense_chunks: int,
    lexical_scores: np.ndarray | None = None,
) -> tuple[list[int], np.ndarray]:
    """
    Select top candidate positions using BM25 when a page exceeds max_dense_chunks,
    keeping embedding calls within free-tier API rate limits.
    """
    bm25_scores = (
        lexical_scores
        if lexical_scores is not None
        else compute_bm25_scores(question, valid_chunks)
    )
    if max_dense_chunks <= 0 or len(valid_chunks) <= max_dense_chunks:
        return list(range(len(valid_chunks))), bm25_scores

    ranked_positions = sorted(
        range(len(valid_chunks)),
        key=lambda pos: (-float(bm25_scores[pos]), pos),
    )[:max_dense_chunks]
    return ranked_positions, bm25_scores


def embed_chunks(
    chunks: list[str],
    embeddings_client: Any | None = None,
) -> np.ndarray:
    """Compute and return embedding vectors for valid chunks."""
    valid_chunks = _prepare_valid_chunks(chunks)
    if not valid_chunks:
        return np.empty((0, 0), dtype=np.float64)

    client = embeddings_client or get_embeddings_model()
    chunk_texts = [chunk for _, chunk in valid_chunks]
    vectors = np.asarray(client.embed_documents(chunk_texts), dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[0] != len(valid_chunks):
        raise ValueError("Invalid embedding matrix shape returned by embeddings client.")
    return vectors


def compute_dense_scores(
    question: str,
    valid_chunks: list[tuple[int, str]],
    chunk_vectors: np.ndarray | None = None,
    embeddings_client: Any | None = None,
) -> np.ndarray:
    """Compute cosine similarity scores between the question and valid chunks."""
    if not valid_chunks:
        return np.array([], dtype=np.float64)

    client = embeddings_client or get_embeddings_model()
    question_vector = np.asarray(client.embed_query(question), dtype=np.float64)

    if chunk_vectors is None:
        chunk_texts = [chunk for _, chunk in valid_chunks]
        vectors = np.asarray(client.embed_documents(chunk_texts), dtype=np.float64)
    else:
        vectors = np.asarray(chunk_vectors, dtype=np.float64)
        if vectors.ndim != 2 or vectors.shape[0] != len(valid_chunks):
            raise ValueError(
                f"chunk_vectors row count ({vectors.shape[0] if vectors.ndim == 2 else 'invalid'}) "
                f"does not match valid_chunks count ({len(valid_chunks)})."
            )

    question_norm = float(np.linalg.norm(question_vector))
    chunk_norms = np.linalg.norm(vectors, axis=1)
    if question_norm == 0.0 or np.any(chunk_norms == 0.0):
        raise ValueError("An embedding has zero magnitude.")

    return (vectors @ question_vector) / (chunk_norms * question_norm)


def _format_ranked_results(
    valid_chunks: list[tuple[int, str]],
    scores: np.ndarray,
    top_k: int,
    mode: RetrievalMode,
    dense_scores: np.ndarray | None = None,
    lexical_scores: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Format top-k ranked chunks with consistent metadata."""
    limit = min(max(1, top_k), len(valid_chunks))
    ranked_indices = np.argsort(scores)[::-1][:limit]

    results: list[dict[str, Any]] = []
    for idx in ranked_indices:
        original_index, chunk = valid_chunks[idx]
        dense_val = (
            float(dense_scores[idx])
            if dense_scores is not None and not np.isnan(dense_scores[idx])
            else None
        )
        results.append({
            "chunk_index": original_index,
            "chunk": chunk,
            "score": float(scores[idx]),
            "dense_score": dense_val,
            "lexical_score": float(lexical_scores[idx]) if lexical_scores is not None else None,
            "mode": mode,
        })
    return results


def retrieve_lexical_chunks(
    question: str,
    chunks: list[str],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Retrieve the top-k chunks using Okapi BM25 lexical matching."""
    if not question.strip() or not chunks:
        return []
    valid_chunks = _prepare_valid_chunks(chunks)
    if not valid_chunks:
        return []

    lexical_scores = compute_bm25_scores(question, valid_chunks)
    return _format_ranked_results(
        valid_chunks=valid_chunks,
        scores=lexical_scores,
        top_k=top_k,
        mode="lexical",
        lexical_scores=lexical_scores,
    )


def retrieve_dense_chunks(
    question: str,
    chunks: list[str],
    top_k: int = 3,
    chunk_vectors: np.ndarray | None = None,
    embeddings_client: Any | None = None,
    max_dense_chunks: int | None = None,
) -> list[dict[str, Any]]:
    """Retrieve the top-k chunks using dense embedding cosine similarity."""
    if not question.strip() or not chunks:
        return []
    valid_chunks = _prepare_valid_chunks(chunks)
    if not valid_chunks:
        return []

    if chunk_vectors is not None:
        dense_scores = compute_dense_scores(
            question=question,
            valid_chunks=valid_chunks,
            chunk_vectors=chunk_vectors,
            embeddings_client=embeddings_client,
        )
        return _format_ranked_results(
            valid_chunks=valid_chunks,
            scores=dense_scores,
            top_k=top_k,
            mode="dense",
            dense_scores=dense_scores,
        )

    cap = get_settings().max_dense_chunks if max_dense_chunks is None else max_dense_chunks
    candidate_positions, _ = _select_candidate_positions(question, valid_chunks, cap)
    candidate_chunks = [valid_chunks[pos] for pos in candidate_positions]
    candidate_dense_scores = compute_dense_scores(
        question=question,
        valid_chunks=candidate_chunks,
        embeddings_client=embeddings_client,
    )
    return _format_ranked_results(
        valid_chunks=candidate_chunks,
        scores=candidate_dense_scores,
        top_k=top_k,
        mode="dense",
        dense_scores=candidate_dense_scores,
    )


def retrieve_hybrid_chunks(
    question: str,
    chunks: list[str],
    top_k: int = 3,
    alpha: float | None = None,
    chunk_vectors: np.ndarray | None = None,
    embeddings_client: Any | None = None,
    max_dense_chunks: int | None = None,
) -> list[dict[str, Any]]:
    """
    Retrieve top-k chunks by fusing normalized dense cosine similarity
    and normalized BM25 lexical scores: alpha * dense + (1 - alpha) * lexical.
    """
    if not question.strip() or not chunks:
        return []
    valid_chunks = _prepare_valid_chunks(chunks)
    if not valid_chunks:
        return []

    settings = get_settings()
    resolved_alpha = settings.hybrid_alpha if alpha is None else alpha
    if not 0.0 <= resolved_alpha <= 1.0:
        raise ValueError("alpha must be between 0.0 and 1.0.")

    lexical_scores = compute_bm25_scores(question, valid_chunks)
    norm_lexical = _min_max_normalize(lexical_scores)

    if chunk_vectors is not None:
        dense_scores = compute_dense_scores(
            question=question,
            valid_chunks=valid_chunks,
            chunk_vectors=chunk_vectors,
            embeddings_client=embeddings_client,
        )
        norm_dense = _min_max_normalize(dense_scores)
        hybrid_scores = resolved_alpha * norm_dense + (1.0 - resolved_alpha) * norm_lexical
        return _format_ranked_results(
            valid_chunks=valid_chunks,
            scores=hybrid_scores,
            top_k=top_k,
            mode="hybrid",
            dense_scores=dense_scores,
            lexical_scores=lexical_scores,
        )

    cap = settings.max_dense_chunks if max_dense_chunks is None else max_dense_chunks
    candidate_positions, _ = _select_candidate_positions(
        question, valid_chunks, cap, lexical_scores=lexical_scores
    )
    candidate_chunks = [valid_chunks[pos] for pos in candidate_positions]
    candidate_dense = compute_dense_scores(
        question=question,
        valid_chunks=candidate_chunks,
        embeddings_client=embeddings_client,
    )
    norm_candidate_dense = _min_max_normalize(candidate_dense)

    full_dense_scores = np.full(len(valid_chunks), np.nan, dtype=np.float64)
    full_norm_dense = np.zeros(len(valid_chunks), dtype=np.float64)
    for idx, pos in enumerate(candidate_positions):
        full_dense_scores[pos] = candidate_dense[idx]
        full_norm_dense[pos] = norm_candidate_dense[idx]

    hybrid_scores = resolved_alpha * full_norm_dense + (1.0 - resolved_alpha) * norm_lexical
    return _format_ranked_results(
        valid_chunks=valid_chunks,
        scores=hybrid_scores,
        top_k=top_k,
        mode="hybrid",
        dense_scores=full_dense_scores,
        lexical_scores=lexical_scores,
    )


def retrieve_relevant_chunks(
    question: str,
    chunks: list[str],
    top_k: int = 3,
    mode: RetrievalMode | None = None,
    alpha: float | None = None,
    chunk_vectors: np.ndarray | None = None,
    embeddings_client: Any | None = None,
    max_dense_chunks: int | None = None,
) -> list[dict[str, Any]]:
    """
    Retrieve the most relevant webpage chunks for a question using the
    selected strategy ('dense', 'lexical', or 'hybrid').
    """
    resolved_mode = mode or get_settings().retrieval_mode

    if resolved_mode == "lexical":
        return retrieve_lexical_chunks(
            question=question,
            chunks=chunks,
            top_k=top_k,
        )
    if resolved_mode == "dense":
        return retrieve_dense_chunks(
            question=question,
            chunks=chunks,
            top_k=top_k,
            chunk_vectors=chunk_vectors,
            embeddings_client=embeddings_client,
            max_dense_chunks=max_dense_chunks,
        )
    if resolved_mode == "hybrid":
        return retrieve_hybrid_chunks(
            question=question,
            chunks=chunks,
            top_k=top_k,
            alpha=alpha,
            chunk_vectors=chunk_vectors,
            embeddings_client=embeddings_client,
            max_dense_chunks=max_dense_chunks,
        )

    raise ValueError(f"Unsupported retrieval mode: {resolved_mode}")
