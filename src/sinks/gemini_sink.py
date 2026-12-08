"""Google Gemini File Search Store adapter with stateless metadata and atomic updates."""

from __future__ import annotations

import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from src.models import CleanedArticle, RemoteDocument
from src.prompts import SYSTEM_PROMPT
from src.sinks.custom_rag import URL_EXTRACT_RE, enforce_reply_constraints

PAGE_SIZE = 20  # Gemini API maximum pageSize for File Search list endpoints


@dataclass(frozen=True)
class AskResult:
    """Grounded assistant reply with store and grounding metadata."""

    question: str
    answer: str
    model: str
    store_name: str
    grounding_chunks: list[dict[str, str]]


@dataclass(frozen=True)
class StoreStats:
    """Remote store counters returned by file_search_stores.get()."""

    active_documents: int | None
    pending_documents: int | None
    failed_documents: int | None
    size_bytes: int | None


def _extract_metadata(doc: Any) -> tuple[str, str, str]:
    """Read (article_id, content_hash, article_url) from custom_metadata with display_name fallback."""
    meta_map: dict[str, str] = {}
    for entry in getattr(doc, "custom_metadata", None) or []:
        key = getattr(entry, "key", None)
        if not key and isinstance(entry, dict):
            key = entry.get("key")
        val = getattr(entry, "string_value", None)
        if val is None and isinstance(entry, dict):
            val = entry.get("string_value")
        if key and val is not None:
            meta_map[str(key)] = str(val)

    article_id = meta_map.get("article_id", "")
    content_hash = meta_map.get("content_hash", "")
    article_url = meta_map.get("article_url", "")

    if not article_id or not content_hash:
        display_name = str(getattr(doc, "display_name", "") or "")
        parts = display_name.split("__")
        if len(parts) >= 2:
            article_id = article_id or parts[0]
            content_hash = content_hash or parts[1]

    return article_id, content_hash, article_url


def _coerce_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _iter_all_pages(pager: Any) -> list[Any]:
    """Consume all pages of a google-genai Pager (or plain iterable in unit tests)."""
    return list(pager)


class GeminiFileSearchSink:
    """Programmatic uploader, delta updater, and grounded query client for Gemini File Search."""

    def __init__(
        self,
        *,
        api_key: str,
        store_display_name: str,
        store_name: str | None = None,
        model: str = "gemini-3.5-flash-lite",
        chunk_max_words: int = 300,
        chunk_overlap_words: int = 50,
        poll_timeout_seconds: int = 120,
        poll_interval_seconds: float = 2.0,
        request_timeout_ms: int = 35_000,
        client: Any | None = None,
    ) -> None:
        self.client = client or genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=request_timeout_ms,
                retry_options=types.HttpRetryOptions(attempts=2),
            ),
        )
        self.store_display_name = store_display_name
        self.configured_store_name = store_name
        self.model = model
        self.chunk_max_words = chunk_max_words
        self.chunk_overlap_words = chunk_overlap_words
        self.poll_timeout_seconds = poll_timeout_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self._resolved_store_name: str | None = store_name

    def ensure_store(self) -> str:
        """Resolve an existing store by name/display_name or create one if absent."""
        if self._resolved_store_name:
            return self._resolved_store_name

        stores = _iter_all_pages(
            self.client.file_search_stores.list(config={"page_size": PAGE_SIZE})
        )
        for store in stores:
            if getattr(store, "display_name", None) == self.store_display_name:
                self._resolved_store_name = str(store.name)
                return self._resolved_store_name

        created = self.client.file_search_stores.create(
            config={"display_name": self.store_display_name}
        )
        self._resolved_store_name = str(created.name)
        return self._resolved_store_name

    def list_documents(self, store_name: str | None = None) -> list[RemoteDocument]:
        """Paginate ALL documents in the File Search Store (page_size=20)."""
        target = store_name or self.ensure_store()
        raw_docs = _iter_all_pages(
            self.client.file_search_stores.documents.list(
                parent=target,
                config={"page_size": PAGE_SIZE},
            )
        )
        results: list[RemoteDocument] = []
        for doc in raw_docs:
            article_id, content_hash, article_url = _extract_metadata(doc)
            state_obj = getattr(doc, "state", "")
            state_str = getattr(state_obj, "value", None) or str(state_obj)
            results.append(
                RemoteDocument(
                    resource_name=str(getattr(doc, "name", "")),
                    display_name=str(getattr(doc, "display_name", "") or ""),
                    article_id=article_id,
                    content_hash=content_hash,
                    article_url=article_url,
                    state=state_str,
                    size_bytes=_coerce_int(getattr(doc, "size_bytes", 0)) or 0,
                )
            )
        return results

    def upload_article(
        self,
        article: CleanedArticle,
        *,
        file_path: Path | None = None,
        store_name: str | None = None,
    ) -> None:
        """Upload a cleaned Markdown article to Gemini File Search with white_space_config."""
        target = store_name or self.ensure_store()
        display_name = f"{article.article_id}__{article.content_hash[:16]}__{article.slug[:48]}"
        config = {
            "display_name": display_name,
            "mime_type": "text/markdown",
            "chunking_config": {
                "white_space_config": {
                    "max_tokens_per_chunk": self.chunk_max_words,
                    "max_overlap_tokens": self.chunk_overlap_words,
                }
            },
            "custom_metadata": [
                {"key": "article_id", "string_value": str(article.article_id)},
                {"key": "content_hash", "string_value": article.content_hash},
                {"key": "article_url", "string_value": article.html_url},
            ],
        }

        if file_path is not None and file_path.exists():
            self._upload_file_and_wait(target, file_path, config)
            return

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_file = Path(tmp_dir) / f"{article.slug}.md"
            tmp_file.write_text(article.markdown, encoding="utf-8")
            self._upload_file_and_wait(target, tmp_file, config)

    @staticmethod
    def _is_mime_rejection(exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(
            token in msg
            for token in ("mime", "unsupported", "invalid_argument", "400", "text/markdown")
        )

    @staticmethod
    def _is_transient_poll_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(token in msg for token in ("429", "500", "502", "503", "504", "unavailable", "timeout"))

    def _upload_file_and_wait(
        self,
        store_name: str,
        file_path: Path,
        config: dict[str, Any],
    ) -> None:
        try:
            op = self.client.file_search_stores.upload_to_file_search_store(
                file=str(file_path),
                file_search_store_name=store_name,
                config=config,
            )
        except Exception as exc:
            if config.get("mime_type") == "text/markdown" and self._is_mime_rejection(exc):
                print(
                    f"[WARN] Upload with text/markdown failed for {file_path.name} ({exc}); "
                    "retrying with text/plain.",
                    file=sys.stderr,
                )
                fallback_cfg = {**config, "mime_type": "text/plain"}
                op = self.client.file_search_stores.upload_to_file_search_store(
                    file=str(file_path),
                    file_search_store_name=store_name,
                    config=fallback_cfg,
                )
            else:
                raise

        deadline = time.monotonic() + self.poll_timeout_seconds
        while not getattr(op, "done", False):
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Timed out after {self.poll_timeout_seconds}s waiting for upload of {file_path.name}"
                )
            time.sleep(self.poll_interval_seconds)
            try:
                op = self.client.operations.get(op)
            except Exception as exc:
                if self._is_transient_poll_error(exc) and time.monotonic() < deadline:
                    continue
                raise

        op_error = getattr(op, "error", None)
        if op_error:
            raise RuntimeError(f"Gemini upload operation failed for {file_path.name}: {op_error}")

    def delete_document(self, resource_name: str) -> None:
        """Force-delete a document and its indexed chunks from the store."""
        self.client.file_search_stores.documents.delete(
            name=resource_name,
            config={"force": True},
        )

    def replace_article(
        self,
        article: CleanedArticle,
        old_docs: list[RemoteDocument],
        *,
        file_path: Path | None = None,
        store_name: str | None = None,
    ) -> int:
        """Upload-then-delete atomic update: new doc must succeed before deleting old ones."""
        target = store_name or self.ensure_store()
        self.upload_article(article, file_path=file_path, store_name=target)

        deleted = 0
        for old_doc in old_docs:
            self.delete_document(old_doc.resource_name)
            deleted += 1
        return deleted

    def get_store_stats(self, store_name: str | None = None) -> StoreStats:
        """Read remote store active/pending/failed counts and total bytes."""
        target = store_name or self.ensure_store()
        info = self.client.file_search_stores.get(name=target)
        return StoreStats(
            active_documents=_coerce_int(getattr(info, "active_documents_count", None)),
            pending_documents=_coerce_int(getattr(info, "pending_documents_count", None)),
            failed_documents=_coerce_int(getattr(info, "failed_documents_count", None)),
            size_bytes=_coerce_int(getattr(info, "size_bytes", None)),
        )

    def ask(self, question: str, *, store_name: str | None = None) -> AskResult:
        """Query Gemini grounded strictly on the API-populated File Search Store."""
        target = store_name or self.ensure_store()
        response = self.client.models.generate_content(
            model=self.model,
            contents=question,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=[
                    types.Tool(
                        file_search=types.FileSearch(file_search_store_names=[target])
                    )
                ],
                temperature=0.1,
            ),
        )

        chunks: list[dict[str, str]] = []
        fallback_urls: list[str] = []
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            gm = getattr(candidates[0], "grounding_metadata", None)
            for chunk in getattr(gm, "grounding_chunks", None) or []:
                ctx = getattr(chunk, "retrieved_context", None)
                if ctx is not None:
                    raw_text = str(getattr(ctx, "text", "") or "")
                    uri = str(getattr(ctx, "uri", "") or "")
                    for m_url in URL_EXTRACT_RE.findall(raw_text):
                        if "/hc/" in m_url and "/articles/" in m_url:
                            fallback_urls.append(m_url)
                    if uri and "/hc/" in uri and "/articles/" in uri:
                        fallback_urls.append(uri)
                    chunks.append(
                        {
                            "title": str(getattr(ctx, "title", "") or ""),
                            "uri": uri,
                            "text": raw_text[:240],
                        }
                    )

        raw_answer = (getattr(response, "text", None) or "").strip()
        answer = enforce_reply_constraints(raw_answer, fallback_urls)

        return AskResult(
            question=question,
            answer=answer,
            model=self.model,
            store_name=target,
            grounding_chunks=chunks,
        )
