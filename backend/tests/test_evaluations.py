from types import SimpleNamespace

from langgraph.checkpoint.memory import InMemorySaver

from app.agent.graph import build_graph
from app.agent.state import CitedChunk, GroundedAnswer, RelevanceClass
from evaluations.run_eval import (
    _normalize,
    evaluate_e2e,
    evaluate_retrieval,
    format_markdown_report,
    load_dataset,
    prepare_page_artifacts,
    score_retrieval_case,
)


class FakeEvalEmbeddings:
    """Fake embeddings strong on semantic paraphrases, weak on exact SKUs/codes."""

    def _vec(self, text: str) -> list[float]:
        lowered = text.lower()
        return [
            1.0 if ("clergyman" in lowered or "henry ward beecher" in lowered or "affair" in lowered) else 0.1,
            1.0 if ("worth" in lowered or "man of value" in lowered or "integrity" in lowered) else 0.1,
            1.0 if ("trolley" in lowered or "fiscal restructuring" in lowered or "concessions" in lowered) else 0.1,
            1.0 if ("petrol" in lowered or "greenhouse gases" in lowered or "one-fifth" in lowered) else 0.1,
            1.0 if ("quota" in lowered or "100 requests per minute" in lowered) else 0.1,
        ]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]


def test_dataset_fixtures_and_ground_truth_substrings_are_valid():
    dataset = load_dataset()
    artifacts = prepare_page_artifacts(dataset, precompute_embeddings=False)

    assert len(dataset["pages"]) >= 8
    assert len(dataset["cases"]) >= 50

    for page_id, page_data in artifacts.items():
        assert len(page_data["chunks"]) >= 1, f"{page_id} produced 0 chunks"

    for case in dataset["cases"]:
        if case["expected_status"] == "answered":
            joined = _normalize("\n".join(artifacts[case["page_id"]]["chunks"]))
            for sub in case["expected_substrings"]:
                assert _normalize(sub) in joined, (
                    f"Ground-truth substring {sub!r} not found in {case['page_id']} chunks"
                )


def test_score_retrieval_case_computes_mrr_and_recall():
    retrieved = [
        {"chunk_index": 0, "chunk": "Unrelated intro text."},
        {"chunk_index": 1, "chunk": "The price is £17.93."},
        {"chunk_index": 2, "chunk": "In stock (19 available)."},
    ]
    scores = score_retrieval_case(retrieved, ["£17.93", "19 available"])
    assert scores["substring_recall"] == 1.0
    assert scores["full_hit"] == 1.0
    assert scores["any_hit"] == 1.0
    assert scores["mrr"] == 0.5


def test_evaluate_retrieval_compares_lexical_dense_and_hybrid():
    dataset = load_dataset()
    fake_emb = FakeEvalEmbeddings()
    artifacts = prepare_page_artifacts(dataset, precompute_embeddings=True, embeddings_client=fake_emb)

    results = evaluate_retrieval(
        dataset=dataset,
        modes=("lexical", "dense", "hybrid"),
        top_k=3,
        embeddings_client=fake_emb,
        page_artifacts=artifacts,
    )

    assert results["case_count"] >= 35
    for mode in ("lexical", "dense", "hybrid"):
        overall = results["modes"][mode]["overall"]
        assert overall["count"] == results["case_count"]
        assert 0.0 <= overall["substring_recall"] <= 1.0
        assert 0.0 <= overall["mrr"] <= 1.0
        assert set(results["modes"][mode]["by_category"].keys()) == {
            "exact_lexical",
            "multi_fact",
            "semantic_paraphrase",
        }

    # On semantic_paraphrase cases covered by FakeEvalEmbeddings, hybrid outperforms lexical-only
    hybrid_sem = results["modes"]["hybrid"]["by_category"]["semantic_paraphrase"]["substring_recall"]
    lexical_sem = results["modes"]["lexical"]["by_category"]["semantic_paraphrase"]["substring_recall"]
    assert hybrid_sem >= lexical_sem

    report = format_markdown_report(retrieval_results=results)
    assert "Retrieval Benchmark" in report
    assert "`hybrid`" in report


def test_evaluate_e2e_computes_status_refusal_and_citation_metrics():
    dataset = load_dataset()
    fake_emb = FakeEvalEmbeddings()
    artifacts = prepare_page_artifacts(dataset, precompute_embeddings=True, embeddings_client=fake_emb)

    class FakeEvalLLM:
        def with_structured_output(self, schema):
            if schema is RelevanceClass:
                def _rel(msgs):
                    q = msgs[-1].content.lower()
                    if "tokyo" in q or "sourdough" in q or "world cup" in q:
                        return RelevanceClass(relevance="out_of_scope")
                    return RelevanceClass(relevance="relevant")

                return SimpleNamespace(invoke=_rel)

            if schema is GroundedAnswer:
                def _ans(msgs):
                    text = msgs[-1].content
                    q = text.split("User question:")[-1].lower()
                    if "isbn" in q or "born" in q or "postgresql" in q:
                        return GroundedAnswer(
                            answerable=False,
                            answer="Not mentioned on the page.",
                            citations=[],
                        )
                    # Extract first chunk_index from evidence block
                    first_idx = 0
                    for line in text.splitlines():
                        if line.startswith("[chunk_index="):
                            first_idx = int(line.split("=")[1].rstrip("]"))
                            break
                    return GroundedAnswer(
                        answerable=True,
                        answer="e72a5dfc7e9267b2 17.93 19",
                        citations=[CitedChunk(chunk_index=first_idx, excerpt="")],
                    )

                return SimpleNamespace(invoke=_ans)
            raise AssertionError(f"Unexpected schema: {schema}")

    graph = build_graph(
        llm=FakeEvalLLM(),
        embeddings_client=fake_emb,
        checkpointer=InMemorySaver(),
    )

    e2e = evaluate_e2e(
        dataset=dataset,
        modes=("dense", "hybrid"),
        top_k=3,
        embeddings_client=fake_emb,
        compiled_graph=graph,
        page_artifacts=artifacts,
        limit=5,
    )

    assert e2e["case_count"] == 5
    assert e2e["modes"]["hybrid"]["overall"]["status_accuracy"] == 1.0
    assert e2e["modes"]["hybrid"]["overall"]["refusal_accuracy"] == 1.0
    assert e2e["modes"]["hybrid"]["overall"]["false_answer_rate"] == 0.0
    assert e2e["modes"]["hybrid"]["overall"]["citation_validity_rate"] == 1.0
