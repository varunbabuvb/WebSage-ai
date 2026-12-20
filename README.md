# WebSage AI

**WebSage AI** is a full-stack, citation-grounded webpage analysis and Q&A application. Submit any public URL—static HTML or JavaScript-rendered SPA—to extract clean Markdown, generate a concise summary with key takeaways, and run multi-turn follow-up Q&A backed by verifiable chunk citations.

---

## Preview

### Landing & URL Ingestion
![WebSage AI Landing View](docs/images/landing-desktop.png)

### Active Research Workspace (Desktop & Mobile)
![WebSage AI Workspace Desktop](docs/images/workspace-desktop.png)

<details>
<summary>Mobile responsive view (390×844)</summary>

![WebSage AI Mobile Workspace](docs/images/workspace-mobile.png)

</details>

---

## Key Capabilities

- **Dual-Path Webpage Extraction:** Fetches static pages via `httpx` and automatically falls back to headless Chromium (`Playwright`) for client-rendered SPAs or client-side blocks.
- **Heading-Aware Chunking:** Strips boilerplate (`nav`, `footer`, `script`, `sup.reference`, `.navbox`, `.mw-references-wrap`), converts HTML to ATX Markdown (`markdownify`), and attaches `h1 > h2 > h3` hierarchy to every sub-chunk.
- **Hybrid Retrieval (`Lexical + Dense`):** Combines Okapi BM25 lexical scoring with normalized `models/gemini-embedding-001` cosine similarity, precomputing chunk vectors per ingested session.
- **Stateful Multi-Turn LangGraph Workflow:** Uses `InMemorySaver` keyed by `session_id` to persist conversation history, contextualize follow-up pronouns, stream live answer tokens over SSE, and enforce `answered` / `insufficient_evidence` / `out_of_scope` classification with verbatim citation validation.
- **React + TypeScript Workspace:** Features an interactive landing preview, collapsible mobile summary drawer, `Stream On/Off` toggle, Markdown rendering (`react-markdown` + `remark-gfm`), smart chat auto-scroll, and a live Source Preview inspector.

---

## Architecture

```mermaid
flowchart LR
    UI["React 19 + TypeScript UI"] -->|"POST /ingest"| API["FastAPI Backend"]
    UI -->|"POST /ask or /ask/stream (SSE)"| API

    API --> Fetch["SSRF-Safe Fetcher<br/>(HTTPX -> Playwright Fallback)"]
    Fetch --> Parse["HTML Cleaner & Chunker<br/>(BeautifulSoup + Markdownify)"]
    Parse --> Sum["Summarizer<br/>(Gemini 2.5 Flash)"]
    Parse --> Store["InMemorySessionStore<br/>(Chunks + Cached Vectors)"]

    API --> Graph["LangGraph Agent<br/>(InMemorySaver Checkpointer)"]
    Graph --> Contextualize["Contextualize Follow-up"]
    Contextualize --> Retrieve["Hybrid Retriever<br/>(Okapi BM25 + Gemini Embeddings)"]
    Retrieve --> Relevance["Scope Check<br/>(relevant vs out_of_scope)"]
    Relevance -->|"relevant"| Answer["Grounded Answer +<br/>Citation Validator"]
    Relevance -->|"out_of_scope"| Refuse["Refusal Response"]
```

---

## Security & Fetching Guardrails

All outbound URL ingestion passes through deterministic validation in `backend/app/services/url_security.py` and `backend/app/services/fetcher.py`:

- **Scheme & Credential Validation:** Restricts requests strictly to `http://` and `https://` and rejects URLs containing embedded credentials (`user:pass@host`).
- **DNS & IP SSRF Protection:** Resolves hostnames via `socket.getaddrinfo` and blocks private, loopback, link-local, multicast, reserved, unspecified, and IPv4-mapped non-public IP addresses, as well as internal/metadata hostnames (`localhost`, `*.local`, `*.internal`, `metadata.google.internal`).
- **Per-Hop Redirect Checks:** Disables automatic `httpx` redirects and re-runs `validate_public_url()` on every redirect `Location` target (capped at `MAX_REDIRECTS=5`).
- **Playwright Network Guard:** Intercepts browser sub-requests and navigations via `page.route("**/*", ...)` to block private IP / non-HTTP(S) navigation during JS rendering.
- **Resource Caps:** Enforces `FETCH_TIMEOUT_SECONDS=15.0`, `MAX_RESPONSE_BYTES=5242880` (`5 MiB`) via streaming byte counting, and an allowlist of `text/html`, `application/xhtml+xml`, and `text/plain` content types.

---

## Evaluation Results (`Dense` vs. `Hybrid` vs. `Lexical`)

Evaluated using `backend/evaluations/run_eval.py` over a **52-case** dataset (`backend/evaluations/dataset.json`) spanning 8 HTML/JS-rendered fixtures (`29` JS-SPA cases, `23` static HTML/docs/article cases; `38` `answered`, `8` `insufficient_evidence`, `6` `out_of_scope`).

### Retrieval Benchmark (`top_k=3`, 38 Answerable Cases)

| Mode | Substring Recall@3 | Full Hit@3 | Any Hit@3 | MRR | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `hybrid` | **100.0%** | **100.0%** | **100.0%** | **1.000** | 477.3 |
| `dense` | 98.7% | 97.4% | 100.0% | 1.000 | 466.2 |
| `lexical` (BM25) | 94.7% | 94.7% | 94.7% | 0.904 | 0.8 |

### Targeted End-to-End LangGraph Check (`top_k=3`, 8 New JS & Failure-Probe Cases)

| Mode | Status Accuracy | Answerable Acc. | Refusal Acc. | False Answer Rate | Citation Validity | Factuality |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | 87.5% | 100.0% | 80.0% | **0.0%** | **100.0%** | **100.0%** |
| `hybrid` | 87.5% | 100.0% | 80.0% | **0.0%** | **100.0%** | **100.0%** |

Full breakdowns by question category and page type are saved in [`backend/evaluations/REPORT.md`](backend/evaluations/REPORT.md).

---

## API Reference

Interactive Swagger documentation is available at `http://127.0.0.1:8000/docs` when the backend is running.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, active Gemini model, default retrieval mode, and active session count. |
| `POST` | `/ingest` | Validates and fetches a URL (`httpx` + Playwright fallback), summarizes content, caches chunk embeddings, and returns `session_id`, `summary`, `key_points`, and `chunk_count`. |
| `GET` | `/sessions/{session_id}` | Returns cached page summary and persisted `InMemorySaver` conversation history. |
| `DELETE` | `/sessions/{session_id}` | Evicts a webpage session from memory. |
| `POST` | `/ask` | Answers a follow-up question for a `session_id` (returns JSON `AskResponse`, or SSE if `stream: true`). |
| `POST` | `/ask/stream` | Streams SSE events (`status`, `token`, `final`, `error`) in real time. |
| `POST` | `/ask/direct` | Stateless single-turn Q&A on caller-provided `url_content`. |

---

## Local Setup & Quickstart

### Prerequisites
- Python `3.13`
- Node.js `20+` and `npm`
- A Google Gemini API key

### 1. Backend (`backend/`)

```powershell
cd backend
pip install -r requirements.txt
playwright install chromium
```
*(If `playwright install chromium` is skipped on Windows, the fetcher automatically falls back to local Chrome or Edge if installed.)*

Copy `backend/.env.example` to `backend/.env` and configure your key:
```env
GOOGLE_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001
RETRIEVAL_MODE=hybrid
```

Start the FastAPI server (`http://127.0.0.1:8000`):
```powershell
python main.py
```

### 2. Frontend (`frontend/`)

```powershell
cd frontend
npm install
npm run dev
```
*(Optional: copy `frontend/.env.example` to `frontend/.env` to override `VITE_API_BASE_URL=http://127.0.0.1:8000`.)*

Open `http://localhost:5173` in your browser.

---

## Tests & Evaluation Commands

### Backend Unit & API Tests (`59` tests)
```powershell
cd backend
pytest -p no:cacheprovider -v
```

### Frontend Lint & Production Build
```powershell
cd frontend
npm run lint
npm run build
```

### Retrieval & E2E Benchmark
```powershell
cd backend
python evaluations/run_eval.py --eval-type retrieval --delay 0.8 --save-report
python evaluations/run_eval.py --eval-type both --delay 2.0 --save-report
```

---

## Known Limitations

- **Ephemeral In-Memory Storage:** Both `InMemorySessionStore` and LangGraph `InMemorySaver` reset when the backend process restarts.
- **Auth-Gated & Anti-Bot Sites:** Pages requiring login credentials, CAPTCHAs, or aggressive bot challenges cannot be ingested.
- **Large-Page Free Tier Cap:** On pages exceeding `MAX_DENSE_CHUNKS` (`45` by default), Okapi BM25 pre-selects the top 45 candidate chunks before computing dense embeddings to stay within Gemini Free Tier's 100 requests/minute embedding limit.
- **Single-Page Scope:** Each session analyzes one webpage at a time; cross-site research is out of scope.

---

## License

Released under the [MIT License](LICENSE).
