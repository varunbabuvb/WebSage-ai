from functools import lru_cache
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

BACKEND_DIR = Path(__file__).resolve().parents[2]
ROOT_DIR = BACKEND_DIR.parent

RetrievalMode = Literal["dense", "lexical", "hybrid"]


def _load_env_files() -> None:
    """Load environment variables from backend/.env and repo-root .env if present."""
    for env_path in (ROOT_DIR / ".env", BACKEND_DIR / ".env"):
        if env_path.exists():
            load_dotenv(dotenv_path=env_path, override=False)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


class Settings(BaseModel):
    """Application configuration loaded from environment variables."""

    google_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-2.5-flash")
    embedding_model: str = Field(default="models/gemini-embedding-001")
    retrieval_mode: RetrievalMode = Field(default="hybrid")
    top_k: int = Field(default=3, ge=1, le=20)
    hybrid_alpha: float = Field(default=0.6, ge=0.0, le=1.0)
    max_dense_chunks: int = Field(default=45, ge=0, le=500)
    chunk_size: int = Field(default=1000, ge=100, le=8000)
    chunk_overlap: int = Field(default=150, ge=0, le=2000)

    # Milestone 2: Webpage fetching & session caching
    fetch_timeout_seconds: float = Field(default=15.0, ge=1.0, le=120.0)
    max_response_bytes: int = Field(default=5 * 1024 * 1024, ge=1024, le=50 * 1024 * 1024)
    max_redirects: int = Field(default=5, ge=0, le=20)
    playwright_timeout_ms: int = Field(default=20000, ge=1000, le=120000)
    playwright_networkidle_ms: int = Field(default=6000, ge=500, le=30000)
    playwright_settle_ms: int = Field(default=8000, ge=500, le=30000)
    playwright_stable_window_ms: int = Field(default=1200, ge=300, le=5000)
    playwright_auto_scroll: bool = Field(default=True)
    playwright_min_text_chars: int = Field(default=350, ge=0, le=10000)
    enable_playwright_fallback: bool = Field(default=True)
    session_ttl_seconds: int = Field(default=3600, ge=60, le=86400)
    max_sessions: int = Field(default=100, ge=1, le=5000)
    user_agent: str = Field(
        default="WebSageAI/0.2 (https://example.com/websage; local@localhost)"
    )
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )

    def require_api_key(self) -> str:
        """Return the configured Gemini API key or raise a descriptive error."""
        if not self.google_api_key:
            raise ValueError(
                "Missing Gemini API key. Set GOOGLE_API_KEY (or GEMINI_API_KEY) "
                "in backend/.env or the environment."
            )
        return self.google_api_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings resolved from environment files."""
    _load_env_files()

    api_key = (
        os.getenv("GOOGLE_API_KEY", "").strip()
        or os.getenv("GEMINI_API_KEY", "").strip()
    )
    raw_mode = os.getenv("RETRIEVAL_MODE", "hybrid").strip().lower()
    retrieval_mode: RetrievalMode = (
        raw_mode if raw_mode in ("dense", "lexical", "hybrid") else "hybrid"
    )

    return Settings(
        google_api_key=api_key,
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
        embedding_model=(
            os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001").strip()
            or "models/gemini-embedding-001"
        ),
        retrieval_mode=retrieval_mode,
        top_k=int(os.getenv("RETRIEVAL_TOP_K", "3")),
        hybrid_alpha=float(os.getenv("HYBRID_ALPHA", "0.6")),
        max_dense_chunks=int(os.getenv("MAX_DENSE_CHUNKS", "45")),
        chunk_size=int(os.getenv("CHUNK_SIZE", "1000")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
        fetch_timeout_seconds=float(os.getenv("FETCH_TIMEOUT_SECONDS", "15.0")),
        max_response_bytes=int(os.getenv("MAX_RESPONSE_BYTES", str(5 * 1024 * 1024))),
        max_redirects=int(os.getenv("MAX_REDIRECTS", "5")),
        playwright_timeout_ms=int(os.getenv("PLAYWRIGHT_TIMEOUT_MS", "20000")),
        playwright_networkidle_ms=int(os.getenv("PLAYWRIGHT_NETWORKIDLE_MS", "6000")),
        playwright_settle_ms=int(os.getenv("PLAYWRIGHT_SETTLE_MS", "8000")),
        playwright_stable_window_ms=int(os.getenv("PLAYWRIGHT_STABLE_WINDOW_MS", "1200")),
        playwright_auto_scroll=_env_bool("PLAYWRIGHT_AUTO_SCROLL", True),
        playwright_min_text_chars=int(os.getenv("PLAYWRIGHT_MIN_TEXT_CHARS", "350")),
        enable_playwright_fallback=_env_bool("ENABLE_PLAYWRIGHT_FALLBACK", True),
        session_ttl_seconds=int(os.getenv("SESSION_TTL_SECONDS", "3600")),
        max_sessions=int(os.getenv("MAX_SESSIONS", "100")),
        user_agent=os.getenv(
            "WEBSAGE_USER_AGENT",
            "WebSageAI/0.2 (https://example.com/websage; local@localhost)",
        ).strip()
        or "WebSageAI/0.2 (https://example.com/websage; local@localhost)",
        cors_origins=[
            origin.strip()
            for origin in os.getenv(
                "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
            ).split(",")
            if origin.strip()
        ],
    )
