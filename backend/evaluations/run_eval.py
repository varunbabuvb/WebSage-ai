import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent.graph import ask_page, build_graph
from app.agent.retrieval import embed_chunks, retrieve_relevant_chunks
from app.agent.text_processing import process_webpage
from app.core.config import RetrievalMode, get_settings

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = EVAL_DIR / "dataset.json"
DEFAULT_RESULTS_PATH = EVAL_DIR / "results.json"
DEFAULT_REPORT_PATH = EVAL_DIR / "REPORT.md"


def _normalize(text: str) -> str:
    unescaped = re.sub(r"\\([_*`\[\]])", r"\1", text)
    return re.sub(r"\s+", " ", unescaped).strip().lower()


def load_dataset(dataset_path: Path = DEFAULT_DATASET_PATH) -> dict[str, Any]:
    """Load the evaluation dataset JSON and resolve fixture HTML paths."""
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    base_dir = dataset_path.parent
    for page_meta in raw["pages"].values():
        fixture_path = base_dir / page_meta["fixture"]
        if not fixture_path.exists():
            raise FileNotFoundError(f"Missing evaluation fixture: {fixture_path}")
        page_meta["resolved_path"] = str(fixture_path)
    return raw


def prepare_page_artifacts(
    dataset: dict[str, Any],
    precompute_embeddings: bool = True,
    embeddings_client: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """Parse fixture HTML pages into chunks and optionally precompute embeddings once per page."""
    settings = get_settings()
    artifacts: dict[str, dict[str, Any]] = {}

    for page_id, meta in dataset["pages"].items():
        html = Path(meta["resolved_path"]).read_text(encoding="utf-8")
        chunks, markdown_text = process_webpage(
            html,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        chunk_vectors = None
        if precompute_embeddings and chunks:
            chunk_vectors = embed_chunks(chunks, embeddings_client=embeddings_client)

        artifacts[page_id] = {
            "source_url": meta["source_url"],
            "page_type": meta["page_type"],
            "chunks": chunks,
            "markdown_text": markdown_text,
            "chunk_vectors": chunk_vectors,
        }

    return artifacts


def score_retrieval_case(
    retrieved: list[dict[str, Any]],
    expected_substrings: list[str],
) -> dict[str, float]:
    """Compute substring recall, full hit@k, any hit@k, and MRR for one case."""
    if not expected_substrings:
        return {"substring_recall": 1.0, "full_hit": 1.0, "any_hit": 1.0, "mrr": 1.0}

    norm_expected = [_normalize(sub) for sub in expected_substrings]
    norm_chunks = [_normalize(item["chunk"]) for item in retrieved]
    joined_top = "\n".join(norm_chunks)

    matched_count = sum(1 for sub in norm_expected if sub in joined_top)
    substring_recall = matched_count / len(norm_expected)
    full_hit = 1.0 if matched_count == len(norm_expected) else 0.0
    any_hit = 1.0 if matched_count > 0 else 0.0

    mrr = 0.0
    for rank, chunk_text in enumerate(norm_chunks, start=1):
        if any(sub in chunk_text for sub in norm_expected):
            mrr = 1.0 / rank
            break

    return {
        "substring_recall": substring_recall,
        "full_hit": full_hit,
        "any_hit": any_hit,
        "mrr": mrr,
    }


def _aggregate_retrieval_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "count": 0,
            "substring_recall": 0.0,
            "full_hit_at_k": 0.0,
            "any_hit_at_k": 0.0,
            "mrr": 0.0,
            "mean_latency_ms": 0.0,
        }
    n = len(rows)
    return {
        "count": n,
        "substring_recall": sum(r["substring_recall"] for r in rows) / n,
        "full_hit_at_k": sum(r["full_hit"] for r in rows) / n,
        "any_hit_at_k": sum(r["any_hit"] for r in rows) / n,
        "mrr": sum(r["mrr"] for r in rows) / n,
        "mean_latency_ms": sum(r["latency_ms"] for r in rows) / n,
    }


def evaluate_retrieval(
    dataset: dict[str, Any],
    modes: tuple[RetrievalMode, ...] = ("lexical", "dense", "hybrid"),
    top_k: int = 3,
    embeddings_client: Any | None = None,
    page_artifacts: dict[str, dict[str, Any]] | None = None,
    delay_seconds: float = 0.0,
    limit: int | None = None,
    case_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Benchmark retrieval strategies on all answerable cases with expected substrings."""
    need_dense = any(m in ("dense", "hybrid") for m in modes)
    artifacts = page_artifacts or prepare_page_artifacts(
        dataset,
        precompute_embeddings=need_dense,
        embeddings_client=embeddings_client,
    )

    answerable_cases = [
        c for c in dataset["cases"]
        if c["expected_status"] == "answered"
        and c.get("expected_substrings")
        and (case_ids is None or c["id"] in case_ids)
    ]
    if limit is not None:
        answerable_cases = answerable_cases[:limit]

    per_mode_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for case in answerable_cases:
        page = artifacts[case["page_id"]]
        for mode in modes:
            t0 = time.perf_counter()
            retrieved = None
            for attempt in range(4):
                try:
                    retrieved = retrieve_relevant_chunks(
                        question=case["question"],
                        chunks=page["chunks"],
                        top_k=top_k,
                        mode=mode,
                        chunk_vectors=page["chunk_vectors"] if mode in ("dense", "hybrid") else None,
                        embeddings_client=embeddings_client,
                    )
                    break
                except Exception as exc:
                    if ("429" in str(exc) or "resource_exhausted" in str(exc).lower()) and attempt < 3:
                        time.sleep(15.0 * (attempt + 1))
                        continue
                    raise
            assert retrieved is not None
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            metrics = score_retrieval_case(retrieved, case["expected_substrings"])
            per_mode_rows[mode].append({
                "id": case["id"],
                "page_id": case["page_id"],
                "page_type": page["page_type"],
                "category": case["category"],
                "question": case["question"],
                "retrieved_indices": [item["chunk_index"] for item in retrieved],
                "latency_ms": elapsed_ms,
                **metrics,
            })
            if delay_seconds > 0 and mode in ("dense", "hybrid"):
                time.sleep(delay_seconds)

    summary: dict[str, Any] = {}
    for mode in modes:
        rows = per_mode_rows[mode]
        by_category: dict[str, Any] = {}
        for cat in sorted({r["category"] for r in rows}):
            by_category[cat] = _aggregate_retrieval_metrics(
                [r for r in rows if r["category"] == cat]
            )
        by_page_type: dict[str, Any] = {}
        for ptype in sorted({r["page_type"] for r in rows}):
            by_page_type[ptype] = _aggregate_retrieval_metrics(
                [r for r in rows if r["page_type"] == ptype]
            )
        summary[mode] = {
            "overall": _aggregate_retrieval_metrics(rows),
            "by_category": by_category,
            "by_page_type": by_page_type,
            "cases": rows,
        }

    return {
        "top_k": top_k,
        "case_count": len(answerable_cases),
        "modes": summary,
    }


def _verify_citations_against_evidence(
    citations: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
) -> bool:
    """Verify every citation maps to a retrieved evidence chunk with matching text."""
    evidence_map = {item["chunk_index"]: _normalize(item["chunk"]) for item in evidence}
    for cit in citations:
        idx = cit.get("chunk_index")
        if idx not in evidence_map:
            return False
        excerpt = _normalize(cit.get("excerpt", ""))
        if not excerpt:
            return False
        # Account for trailing '...' on fallback excerpts
        clean_excerpt = excerpt[:-3].strip() if excerpt.endswith("...") else excerpt
        if clean_excerpt and clean_excerpt not in evidence_map[idx]:
            return False
    return True


def evaluate_e2e(
    dataset: dict[str, Any],
    modes: tuple[RetrievalMode, ...] = ("dense", "hybrid"),
    top_k: int = 3,
    embeddings_client: Any | None = None,
    compiled_graph: Any | None = None,
    page_artifacts: dict[str, dict[str, Any]] | None = None,
    delay_seconds: float = 0.0,
    limit: int | None = None,
    case_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Benchmark full LangGraph Q&A pipeline across answerable, unanswerable, and OOS cases."""
    artifacts = page_artifacts or prepare_page_artifacts(
        dataset,
        precompute_embeddings=True,
        embeddings_client=embeddings_client,
    )
    active_graph = compiled_graph or build_graph(embeddings_client=embeddings_client)

    cases = [
        c for c in dataset["cases"]
        if case_ids is None or c["id"] in case_ids
    ]
    if limit is not None:
        cases = cases[:limit]

    per_mode_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for case in cases:
        page = artifacts[case["page_id"]]
        for mode in modes:
            t0 = time.perf_counter()
            result = None
            for attempt in range(4):
                try:
                    result = ask_page(
                        question=case["question"],
                        page_url=page["source_url"],
                        chunks=page["chunks"],
                        chunk_vectors=page["chunk_vectors"],
                        retrieval_mode=mode,
                        top_k=top_k,
                        compiled_graph=active_graph,
                    )
                    break
                except Exception as exc:
                    if ("429" in str(exc) or "resource_exhausted" in str(exc).lower()) and attempt < 3:
                        time.sleep(15.0 * (attempt + 1))
                        continue
                    raise
            assert result is not None
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            status_match = result["status"] == case["expected_status"]
            citations_valid = _verify_citations_against_evidence(
                result.get("citations", []),
                result.get("evidence", []),
            )
            if result["status"] == "answered" and not result.get("citations"):
                citations_valid = False

            must_include = case.get("answer_must_include") or []
            if case["expected_status"] == "answered" and must_include:
                norm_ans = _normalize(result.get("answer", ""))
                if result["status"] == "answered":
                    factuality = sum(
                        1 for token in must_include if _normalize(token) in norm_ans
                    ) / len(must_include)
                else:
                    factuality = 0.0
            else:
                factuality = None

            retrieval_scores = (
                score_retrieval_case(result.get("evidence", []), case.get("expected_substrings", []))
                if case["expected_status"] == "answered"
                else None
            )

            per_mode_rows[mode].append({
                "id": case["id"],
                "page_id": case["page_id"],
                "category": case["category"],
                "expected_status": case["expected_status"],
                "actual_status": result["status"],
                "status_match": status_match,
                "citations_valid": citations_valid,
                "citation_count": len(result.get("citations", [])),
                "factuality": factuality,
                "retrieval_recall": retrieval_scores["substring_recall"] if retrieval_scores else None,
                "answer_preview": result.get("answer", "")[:180],
                "latency_ms": elapsed_ms,
            })

            if delay_seconds > 0:
                time.sleep(delay_seconds)

    summary: dict[str, Any] = {}
    for mode in modes:
        rows = per_mode_rows[mode]
        total = len(rows)
        refusal_rows = [
            r for r in rows if r["expected_status"] in ("insufficient_evidence", "out_of_scope")
        ]
        answerable_rows = [r for r in rows if r["expected_status"] == "answered"]
        fact_rows = [r for r in answerable_rows if r["factuality"] is not None]

        summary[mode] = {
            "overall": {
                "count": total,
                "status_accuracy": sum(1 for r in rows if r["status_match"]) / total if total else 0.0,
                "answerable_accuracy": (
                    sum(1 for r in answerable_rows if r["status_match"]) / len(answerable_rows)
                    if answerable_rows
                    else 0.0
                ),
                "refusal_accuracy": (
                    sum(1 for r in refusal_rows if r["status_match"]) / len(refusal_rows)
                    if refusal_rows
                    else 0.0
                ),
                "false_answer_rate": (
                    sum(1 for r in refusal_rows if r["actual_status"] == "answered")
                    / len(refusal_rows)
                    if refusal_rows
                    else 0.0
                ),
                "citation_validity_rate": (
                    sum(1 for r in rows if r["citations_valid"]) / total if total else 0.0
                ),
                "mean_factuality": (
                    sum(float(r["factuality"]) for r in fact_rows) / len(fact_rows)
                    if fact_rows
                    else 0.0
                ),
                "mean_latency_ms": sum(r["latency_ms"] for r in rows) / total if total else 0.0,
            },
            "cases": rows,
        }

    return {
        "top_k": top_k,
        "case_count": len(cases),
        "modes": summary,
    }


def format_markdown_report(
    retrieval_results: dict[str, Any] | None = None,
    e2e_results: dict[str, Any] | None = None,
) -> str:
    """Render a structured Markdown evaluation report comparing retrieval modes."""
    lines = ["# WebSage AI — Retrieval & Grounded Q&A Evaluation Report", ""]

    if retrieval_results:
        lines.extend([
            f"## 1. Retrieval Benchmark (`top_k={retrieval_results['top_k']}`, {retrieval_results['case_count']} answerable cases)",
            "",
            "| Mode | Substring Recall@K | Full Hit@K | Any Hit@K | MRR | Mean Latency (ms) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for mode, payload in retrieval_results["modes"].items():
            ov = payload["overall"]
            lines.append(
                f"| `{mode}` | {ov['substring_recall']:.1%} | {ov['full_hit_at_k']:.1%} | "
                f"{ov['any_hit_at_k']:.1%} | {ov['mrr']:.3f} | {ov['mean_latency_ms']:.1f} |"
            )

        lines.extend(["", "### Retrieval Breakdown by Question Category", ""])
        lines.append("| Mode | Category | Cases | Substring Recall@K | MRR |")
        lines.append("| :--- | :--- | :---: | :---: | :---: |")
        for mode, payload in retrieval_results["modes"].items():
            for cat, stats in payload["by_category"].items():
                lines.append(
                    f"| `{mode}` | `{cat}` | {stats['count']} | "
                    f"{stats['substring_recall']:.1%} | {stats['mrr']:.3f} |"
                )

        if any(payload.get("by_page_type") for payload in retrieval_results["modes"].values()):
            lines.extend(["", "### Retrieval Breakdown by Page Type", ""])
            lines.append("| Mode | Page Type | Cases | Substring Recall@K | MRR |")
            lines.append("| :--- | :--- | :---: | :---: | :---: |")
            for mode, payload in retrieval_results["modes"].items():
                for ptype, stats in payload.get("by_page_type", {}).items():
                    lines.append(
                        f"| `{mode}` | `{ptype}` | {stats['count']} | "
                        f"{stats['substring_recall']:.1%} | {stats['mrr']:.3f} |"
                    )
        lines.append("")

    if e2e_results:
        lines.extend([
            f"## 2. End-to-End LangGraph Pipeline (`top_k={e2e_results['top_k']}`, {e2e_results['case_count']} total cases)",
            "",
            "| Mode | Status Accuracy | Answerable Acc. | Refusal Acc. | False Answer Rate | Citation Validity | Factuality | Mean Latency (ms) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for mode, payload in e2e_results["modes"].items():
            ov = payload["overall"]
            lines.append(
                f"| `{mode}` | {ov['status_accuracy']:.1%} | {ov['answerable_accuracy']:.1%} | "
                f"{ov['refusal_accuracy']:.1%} | {ov['false_answer_rate']:.1%} | "
                f"{ov['citation_validity_rate']:.1%} | {ov['mean_factuality']:.1%} | "
                f"{ov['mean_latency_ms']:.1f} |"
            )

        failures = []
        for mode, payload in e2e_results["modes"].items():
            for case in payload["cases"]:
                if not case["status_match"] or not case["citations_valid"]:
                    failures.append((mode, case))

        lines.extend(["", "### Recorded E2E Mismatches & Failures", ""])
        if not failures:
            lines.append("No status mismatches or invalid citations recorded.")
        else:
            for mode, case in failures:
                lines.append(
                    f"- **`{mode}` / `{case['id']}`** (`{case['category']}`): "
                    f"expected `{case['expected_status']}`, got `{case['actual_status']}`, "
                    f"citations_valid={case['citations_valid']} — {case['answer_preview']}"
                )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WebSage AI Dense vs. Hybrid evaluation.")
    parser.add_argument(
        "--eval-type",
        choices=["retrieval", "e2e", "both"],
        default="both",
        help="Which evaluation benchmark to execute.",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve per query.")
    parser.add_argument("--delay", type=float, default=0.5, help="Optional delay (seconds) between E2E LLM calls.")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of cases.")
    parser.add_argument("--case-ids", type=str, default=None, help="Comma-separated case IDs to run.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="Path to dataset JSON.")
    parser.add_argument("--save-report", action="store_true", help="Write results.json and REPORT.md.")
    args = parser.parse_args()

    case_id_set = (
        {cid.strip() for cid in args.case_ids.split(",") if cid.strip()}
        if args.case_ids
        else None
    )
    dataset = load_dataset(args.dataset)
    artifacts = prepare_page_artifacts(dataset, precompute_embeddings=True)

    retrieval_results = None
    e2e_results = None

    if args.eval_type in ("retrieval", "both"):
        retrieval_results = evaluate_retrieval(
            dataset=dataset,
            modes=("lexical", "dense", "hybrid"),
            top_k=args.top_k,
            page_artifacts=artifacts,
            delay_seconds=args.delay,
            limit=args.limit,
            case_ids=case_id_set,
        )

    if args.eval_type in ("e2e", "both"):
        e2e_results = evaluate_e2e(
            dataset=dataset,
            modes=("dense", "hybrid"),
            top_k=args.top_k,
            page_artifacts=artifacts,
            delay_seconds=args.delay,
            limit=args.limit,
            case_ids=case_id_set,
        )

    markdown = format_markdown_report(retrieval_results, e2e_results)
    print(markdown)

    if args.save_report:
        DEFAULT_RESULTS_PATH.write_text(
            json.dumps(
                {"retrieval": retrieval_results, "e2e": e2e_results},
                indent=2,
            ),
            encoding="utf-8",
        )
        DEFAULT_REPORT_PATH.write_text(markdown, encoding="utf-8")
        print(f"\nSaved JSON results to {DEFAULT_RESULTS_PATH}")
        print(f"Saved Markdown report to {DEFAULT_REPORT_PATH}")


if __name__ == "__main__":
    main()
