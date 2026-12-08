"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

FALLBACK_DATA_DIR = Path("/tmp/kb-delta-sync-data")


@dataclass(frozen=True)
class Settings:
    """Application settings resolved from environment variables."""

    api_key: str
    gemini_model: str
    gemini_store_name: str | None
    gemini_store_display_name: str
    kb_base_url: str
    kb_locale: str
    article_limit: int
    chunk_max_words: int
    chunk_overlap_words: int
    data_dir: Path
    enable_local_chat: bool
    upload_poll_timeout_seconds: int = 120
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_collection: str = "kb_articles"
    embedding_provider: str = "gemini"
    embedding_model: str | None = None
    openrouter_api_key: str | None = None
    groq_api_key: str | None = None
    groq_model: str = "openai/gpt-oss-120b"


def resolve_writable_data_dir(preferred: Path) -> Path:
    """Ensure preferred data directory is writable; fall back to /tmp if not."""
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        probe = preferred / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return preferred
    except OSError as exc:
        print(
            f"[WARN] DATA_DIR '{preferred}' is not writable ({exc}); "
            f"falling back to '{FALLBACK_DATA_DIR}'.",
            file=sys.stderr,
        )
        FALLBACK_DATA_DIR.mkdir(parents=True, exist_ok=True)
        return FALLBACK_DATA_DIR


def load_settings(
    *,
    require_api_key: bool = True,
    require_writable_data_dir: bool = True,
) -> Settings:
    """Load settings from .env and process environment."""
    load_dotenv()

    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("API_KEY") or "").strip()
    if require_api_key and not api_key:
        raise ValueError(
            "Missing Google Gemini API key. Set GEMINI_API_KEY or API_KEY in the environment."
        )

    article_limit = max(1, int(os.getenv("ARTICLE_LIMIT", "50")))
    chunk_max_words = int(os.getenv("CHUNK_MAX_WORDS", "300"))
    chunk_overlap_words = int(os.getenv("CHUNK_OVERLAP_WORDS", "50"))
    if not (1 <= chunk_max_words <= 512):
        raise ValueError("CHUNK_MAX_WORDS must be between 1 and 512 (Gemini white_space_config limit).")
    if not (0 <= chunk_overlap_words < chunk_max_words):
        raise ValueError("CHUNK_OVERLAP_WORDS must be >= 0 and < CHUNK_MAX_WORDS.")

    raw_data_dir = Path(os.getenv("DATA_DIR", "./data"))
    data_dir = (
        resolve_writable_data_dir(raw_data_dir) if require_writable_data_dir else raw_data_dir
    )
    store_name = (os.getenv("GEMINI_STORE_NAME") or "").strip() or None
    enable_local_chat = os.getenv("ENABLE_LOCAL_CHAT", "false").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    embedding_provider = os.getenv("EMBEDDING_PROVIDER", "gemini").strip().lower()
    if embedding_provider == "openrouter":
        embedding_model = (
            os.getenv("OPENROUTER_EMBEDDING_MODEL") or os.getenv("EMBEDDING_MODEL") or ""
        ).strip() or None
    else:
        embedding_model = (os.getenv("EMBEDDING_MODEL") or "").strip() or None

    return Settings(
        api_key=api_key,
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        gemini_store_name=store_name,
        gemini_store_display_name=os.getenv(
            "GEMINI_STORE_DISPLAY_NAME", "kb-delta-sync-store"
        ).strip(),
        kb_base_url=os.getenv("KB_BASE_URL", "https://support.optisigns.com").rstrip("/"),
        kb_locale=os.getenv("KB_LOCALE", "en-us").strip(),
        article_limit=article_limit,
        chunk_max_words=chunk_max_words,
        chunk_overlap_words=chunk_overlap_words,
        data_dir=data_dir,
        enable_local_chat=enable_local_chat,
        qdrant_url=(os.getenv("QDRANT_URL") or "").strip() or None,
        qdrant_api_key=(os.getenv("QDRANT_API_KEY") or "").strip() or None,
        qdrant_collection=os.getenv("QDRANT_COLLECTION", "kb_articles").strip(),
        embedding_provider=embedding_provider,
        embedding_model=embedding_model,
        openrouter_api_key=(os.getenv("OPENROUTER_API_KEY") or "").strip() or None,
        groq_api_key=(os.getenv("GROQ_API_KEY") or "").strip() or None,
        groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip(),
    )
