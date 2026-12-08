"""Domain models for scraping, cleaning, delta planning, and sync reporting."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RawArticle:
    """Raw Help Center article payload fetched from the Zendesk API."""

    article_id: str
    title: str
    html_url: str
    body_html: str
    updated_at: str
    edited_at: str
    slug: str


@dataclass(frozen=True)
class CleanedArticle:
    """Normalized Markdown article with deterministic content-only SHA-256 hash."""

    article_id: str
    slug: str
    title: str
    html_url: str
    markdown: str
    content_hash: str
    estimated_chunks: int
    word_count: int
    updated_at: str
    edited_at: str


@dataclass(frozen=True)
class RemoteDocument:
    """Remote document indexed inside a Gemini File Search Store."""

    resource_name: str
    display_name: str
    article_id: str
    content_hash: str
    article_url: str
    state: str
    size_bytes: int = 0

    @property
    def is_active(self) -> bool:
        upper = self.state.upper()
        return upper == "STATE_ACTIVE" or upper == "ACTIVE" or upper.endswith(".STATE_ACTIVE")


@dataclass(frozen=True)
class DeltaPlan:
    """Stateless delta classification comparing freshly scraped articles vs remote store."""

    to_add: list[CleanedArticle] = field(default_factory=list)
    to_update: list[tuple[CleanedArticle, list[RemoteDocument]]] = field(default_factory=list)
    skipped: list[CleanedArticle] = field(default_factory=list)
    duplicates_to_delete: list[RemoteDocument] = field(default_factory=list)


@dataclass
class SyncResult:
    """Structured summary emitted to stdout and persisted to runs.jsonl."""

    run_id: str
    started_at: str
    finished_at: str
    duration_seconds: float
    status: str
    store_name: str
    store_display_name: str
    articles_scraped: int
    articles_cleaned: int
    added: int
    updated: int
    skipped: int
    failed: int
    duplicates_removed: int
    files_uploaded: int
    estimated_chunks_embedded: int
    store_active_documents: int | None
    store_size_bytes: int | None
    errors: list[str] = field(default_factory=list)
    qdrant: dict[str, object] | None = None

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_seconds": round(self.duration_seconds, 2),
            "status": self.status,
            "store_name": self.store_name,
            "store_display_name": self.store_display_name,
            "articles_scraped": self.articles_scraped,
            "articles_cleaned": self.articles_cleaned,
            "added": self.added,
            "updated": self.updated,
            "skipped": self.skipped,
            "failed": self.failed,
            "duplicates_removed": self.duplicates_removed,
            "files_uploaded": self.files_uploaded,
            "estimated_chunks_embedded": self.estimated_chunks_embedded,
            "store_active_documents": self.store_active_documents,
            "store_size_bytes": self.store_size_bytes,
            "errors": self.errors,
        }
        if self.qdrant is not None:
            payload["qdrant"] = self.qdrant
        return payload
