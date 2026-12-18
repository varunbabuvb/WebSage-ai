import numpy as np
import pytest

from app.agent.retrieval import embed_chunks, retrieve_relevant_chunks


class FakeEmbeddingsClient:
    """Deterministic unit-test embeddings client mapping keywords to axes."""

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        return [
            1.0 if ("price" in lowered or "cost" in lowered or "£" in lowered) else 0.1,
            1.0 if ("stock" in lowered or "available" in lowered) else 0.1,
            1.0 if ("president" in lowered or "woodhull" in lowered) else 0.1,
        ]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(text) for text in texts]


def test_lexical_retrieval_preserves_indices_and_skips_blank_chunks():
    chunks = [
        "   ",
        "The book is available in stock.",
        "The book price is £17.93.",
        "Victoria Woodhull ran for US President.",
    ]

    results = retrieve_relevant_chunks(
        question="What is the price of the book?",
        chunks=chunks,
        top_k=2,
        mode="lexical",
    )

    assert len(results) == 2
    assert results[0]["chunk_index"] == 2
    assert results[0]["mode"] == "lexical"
    assert results[0]["lexical_score"] > results[1]["lexical_score"]
    assert results[0]["dense_score"] is None


def test_dense_retrieval_and_precomputed_vectors():
    chunks = [
        "The book is available in stock.",
        "The book costs £17.93.",
        "Victoria Woodhull ran for US President.",
    ]
    fake_client = FakeEmbeddingsClient()
    vectors = embed_chunks(chunks, embeddings_client=fake_client)

    results = retrieve_relevant_chunks(
        question="What is the price?",
        chunks=chunks,
        top_k=2,
        mode="dense",
        chunk_vectors=vectors,
        embeddings_client=fake_client,
    )

    assert len(results) == 2
    assert results[0]["chunk_index"] == 1
    assert results[0]["mode"] == "dense"
    assert results[0]["dense_score"] is not None


def test_dense_retrieval_rejects_mismatched_chunk_vectors():
    chunks = ["Chunk A", "Chunk B"]
    bad_vectors = np.ones((1, 3), dtype=np.float64)

    with pytest.raises(ValueError, match="does not match"):
        retrieve_relevant_chunks(
            question="Chunk A",
            chunks=chunks,
            mode="dense",
            chunk_vectors=bad_vectors,
            embeddings_client=FakeEmbeddingsClient(),
        )


def test_hybrid_retrieval_fuses_dense_and_lexical_scores():
    chunks = [
        "The book is available in stock.",
        "The book costs £17.93.",
        "Victoria Woodhull ran for US President.",
    ]
    fake_client = FakeEmbeddingsClient()

    results = retrieve_relevant_chunks(
        question="What is the cost of the book?",
        chunks=chunks,
        top_k=3,
        mode="hybrid",
        alpha=0.6,
        embeddings_client=fake_client,
    )

    assert len(results) == 3
    assert results[0]["chunk_index"] == 1
    assert results[0]["mode"] == "hybrid"
    assert results[0]["dense_score"] is not None
    assert results[0]["lexical_score"] is not None
    assert 0.0 <= results[0]["score"] <= 1.0


def test_retrieval_handles_empty_inputs():
    assert retrieve_relevant_chunks("", ["some text"], mode="lexical") == []
    assert retrieve_relevant_chunks("question", [], mode="lexical") == []
    assert retrieve_relevant_chunks("question", ["   ", "\n"], mode="lexical") == []


def test_max_dense_chunks_caps_embed_documents_and_keeps_original_index():
    embedded_batches: list[int] = []

    class CountingEmbeddingsClient(FakeEmbeddingsClient):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            embedded_batches.append(len(texts))
            return super().embed_documents(texts)

    chunks = [
        "General biography sentence one.",
        "General biography sentence two.",
        "General biography sentence three.",
        "The book price is £17.93.",
        "General biography sentence four.",
    ]

    dense_results = retrieve_relevant_chunks(
        question="What is the book price?",
        chunks=chunks,
        top_k=2,
        mode="dense",
        max_dense_chunks=2,
        embeddings_client=CountingEmbeddingsClient(),
    )
    hybrid_results = retrieve_relevant_chunks(
        question="What is the book price?",
        chunks=chunks,
        top_k=2,
        mode="hybrid",
        max_dense_chunks=2,
        embeddings_client=CountingEmbeddingsClient(),
    )

    assert embedded_batches == [2, 2]
    assert dense_results[0]["chunk_index"] == 3
    assert hybrid_results[0]["chunk_index"] == 3

