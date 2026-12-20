# WebSage AI — Retrieval & Grounded Q&A Evaluation Report

## 1. Retrieval Benchmark (`top_k=3`, 38 answerable cases)

| Mode | Substring Recall@K | Full Hit@K | Any Hit@K | MRR | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `lexical` | 94.7% | 94.7% | 94.7% | 0.904 | 0.8 |
| `dense` | 98.7% | 97.4% | 100.0% | 1.000 | 466.2 |
| `hybrid` | 100.0% | 100.0% | 100.0% | 1.000 | 477.3 |

### Retrieval Breakdown by Question Category

| Mode | Category | Cases | Substring Recall@K | MRR |
| :--- | :--- | :---: | :---: | :---: |
| `lexical` | `exact_lexical` | 16 | 100.0% | 0.938 |
| `lexical` | `multi_fact` | 9 | 100.0% | 1.000 |
| `lexical` | `semantic_paraphrase` | 13 | 84.6% | 0.795 |
| `dense` | `exact_lexical` | 16 | 100.0% | 1.000 |
| `dense` | `multi_fact` | 9 | 94.4% | 1.000 |
| `dense` | `semantic_paraphrase` | 13 | 100.0% | 1.000 |
| `hybrid` | `exact_lexical` | 16 | 100.0% | 1.000 |
| `hybrid` | `multi_fact` | 9 | 100.0% | 1.000 |
| `hybrid` | `semantic_paraphrase` | 13 | 100.0% | 1.000 |

### Retrieval Breakdown by Page Type

| Mode | Page Type | Cases | Substring Recall@K | MRR |
| :--- | :--- | :---: | :---: | :---: |
| `lexical` | `js_rendered_html` | 20 | 95.0% | 0.892 |
| `lexical` | `multi_section_article` | 5 | 80.0% | 0.800 |
| `lexical` | `static_html` | 9 | 100.0% | 0.944 |
| `lexical` | `technical_docs` | 4 | 100.0% | 1.000 |
| `dense` | `js_rendered_html` | 20 | 100.0% | 1.000 |
| `dense` | `multi_section_article` | 5 | 100.0% | 1.000 |
| `dense` | `static_html` | 9 | 94.4% | 1.000 |
| `dense` | `technical_docs` | 4 | 100.0% | 1.000 |
| `hybrid` | `js_rendered_html` | 20 | 100.0% | 1.000 |
| `hybrid` | `multi_section_article` | 5 | 100.0% | 1.000 |
| `hybrid` | `static_html` | 9 | 100.0% | 1.000 |
| `hybrid` | `technical_docs` | 4 | 100.0% | 1.000 |
