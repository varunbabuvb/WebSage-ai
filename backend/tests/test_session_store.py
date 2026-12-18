import time

from app.services.session_store import InMemorySessionStore
from app.services.summarizer import PageSummary


class FakeEmbeddings:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(t)), 1.0] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text)), 1.0]


def test_session_store_precomputes_vectors_and_evicts_lru():
    store = InMemorySessionStore(max_sessions=2, ttl_seconds=60)
    summary = PageSummary(title="Page", summary="Summary", key_points=["Point 1"])

    s1 = store.create_session(
        session_id="s1",
        url="https://example.com/1",
        title="Page 1",
        fetch_method="httpx",
        markdown_text="Chunk one",
        chunks=["Chunk one"],
        summary=summary,
        embeddings_client=FakeEmbeddings(),
    )
    assert s1.chunk_vectors is not None
    assert s1.chunk_vectors.shape == (1, 2)

    store.create_session(
        session_id="s2",
        url="https://example.com/2",
        title="Page 2",
        fetch_method="httpx",
        markdown_text="Chunk two",
        chunks=["Chunk two"],
        summary=summary,
        precompute_embeddings=False,
    )
    # Refresh s1 so s2 becomes least recently used
    assert store.get_session("s1") is not None

    store.create_session(
        session_id="s3",
        url="https://example.com/3",
        title="Page 3",
        fetch_method="playwright",
        markdown_text="Chunk three",
        chunks=["Chunk three"],
        summary=summary,
        precompute_embeddings=False,
    )

    assert store.get_session("s2") is None
    assert store.get_session("s1") is not None
    assert store.get_session("s3") is not None


def test_session_store_expires_ttl(monkeypatch):
    current_time = 1000.0
    monkeypatch.setattr(time, "time", lambda: current_time)

    store = InMemorySessionStore(max_sessions=5, ttl_seconds=10)
    summary = PageSummary(title="Page", summary="Summary", key_points=[])
    store.create_session(
        session_id="exp-1",
        url="https://example.com",
        title="Page",
        fetch_method="httpx",
        markdown_text="Content",
        chunks=["Content"],
        summary=summary,
        precompute_embeddings=False,
    )
    assert store.get_session("exp-1") is not None

    current_time = 1015.0
    assert store.get_session("exp-1") is None
