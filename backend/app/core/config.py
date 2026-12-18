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
    )
