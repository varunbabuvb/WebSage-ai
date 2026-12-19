# WebSage AI

WebSage AI is a local full-stack AI assistant that ingests public webpages (including JavaScript-rendered SPAs), generates a grounded summary with key points, and supports multi-turn follow-up Q&A backed by verifiable chunk citations.

## Architecture

- **Frontend (`frontend/`)**: React 19, Vite, and TypeScript workspace featuring a URL bar, Summary & Key Points panel, Follow-up Chat with a live SSE `Stream On/Off` toggle, and expandable chunk-linked citations.
- **API Layer (`backend/app/api/`)**: FastAPI server with CORS, `/health`, `/ingest`, `/ask` (JSON), `/ask/stream` (SSE), `/ask/direct`, and `/sessions/{session_id}` endpoints.
- **Web Fetching & Caching (`backend/app/services/`)**:
  - `url_security.py`: Scheme, credential, hostname, and DNS/IP SSRF protections across hops.
  - `fetcher.py`: `httpx` primary fetcher with automatic Playwright headless browser fallback for JS-rendered SPAs and client blocks.
  - `summarizer.py`: Grounded summary and key-point generation (`gemini-2.5-flash`).
  - `session_store.py`: Thread-safe `InMemorySessionStore` caching chunks and precomputed embeddings (`models/gemini-embedding-001`).
- **Agent & Retrieval (`backend/app/agent/`)**:
  - `text_processing.py`: HTML cleaning via `BeautifulSoup` + `markdownify` and heading-aware chunking.
  - `retrieval.py`: Dense cosine similarity, Okapi BM25 lexical scoring, and min-max normalized hybrid fusion (with BM25 candidate pre-filtering on large pages).
  - `graph.py`: LangGraph workflow compiled with `InMemorySaver` (`thread_id` conversation memory), follow-up query contextualization, structured relevance/grounding checks, token streaming (`get_stream_writer`), and citation validation.

---

## Local Setup

### 1. Backend (`backend/`)

1. Install Python dependencies (using Python 3.13):
   ```powershell
   cd backend
   pip install -r requirements.txt
   playwright install chromium
   ```
   *(If `playwright install chromium` is skipped, the fetcher automatically checks for local Chrome or Edge as a fallback.)*

2. Configure environment variables by copying `backend/.env.example` to `backend/.env` and setting your Gemini API key:
   ```env
   GOOGLE_API_KEY=your_gemini_api_key
   GEMINI_MODEL=gemini-2.5-flash
   GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001
   RETRIEVAL_MODE=hybrid
   ```

3. Start the FastAPI server (`http://127.0.0.1:8000`, Swagger UI at `/docs`):
   ```powershell
   python main.py
   ```

### 2. Frontend (`frontend/`)

1. Install dependencies and start the Vite dev server (`http://localhost:5173`):
   ```powershell
   cd frontend
   npm install
   npm run dev
   ```
   Optional: copy `frontend/.env.example` to `frontend/.env` if your backend runs on a non-default URL (`VITE_API_BASE_URL=http://127.0.0.1:8000`).

---

## Running Tests

From `backend/`:
```powershell
pytest -p no:cacheprovider -v
```

From `frontend/`:
```powershell
npm run lint
npm run build
```

---

## Running Evaluations (Dense vs. Hybrid)

From `backend/`:
```powershell
python evaluations/run_eval.py --eval-type retrieval --delay 0.8 --save-report
```
Or run full retrieval + E2E (or target specific case IDs with `--case-ids`):
```powershell
python evaluations/run_eval.py --eval-type both --delay 2.0 --save-report
```
This runs the **52-case** benchmark across 8 fixtures (4 JS-rendered SPAs, static product/research HTML, technical docs, and multi-section articles), saving structured metrics to `backend/evaluations/results.json` and `backend/evaluations/REPORT.md`.

### Latest Benchmark Summary (`top_k=3`)
- **Retrieval across all 38 answerable cases (20 JS SPA + 18 static/docs/article):**
  - `hybrid`: **100.0%** Substring Recall@3 · **100.0%** Full Hit@3 · **1.000** MRR
  - `dense`: **98.7%** Substring Recall@3 · **97.4%** Full Hit@3 · **1.000** MRR
  - `lexical` (BM25): **94.7%** Substring Recall@3 · **94.7%** Full Hit@3 · **0.904** MRR
- **Targeted End-to-End LangGraph Pipeline (8 new JS & refusal-probe cases):**
  - Both `dense` and `hybrid` achieved **0.0%** False Answer Rate, **100.0%** Answerable Accuracy, **100.0%** Citation Validity, **100.0%** Factuality, and **87.5%** Status Accuracy.

---

## Status

- **Completed:** All 5 MVP milestones — Backend Core & Retrieval (`lexical`, `dense`, `hybrid`), HTTPX + Playwright Fetcher with SSRF Guards, Summarizer & Session Cache, LangGraph `InMemorySaver` + SSE Streaming, FastAPI Layer, Dense vs. Hybrid Evaluation Harness, and React v2 Frontend.
