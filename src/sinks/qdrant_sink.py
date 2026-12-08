"""Optional Milestone 2 Extra Credit: Self-hosted Qdrant sink with atomic delta upserts.

Uses Qdrant's official REST API via httpx (zero heavy gRPC deps) and batched embeddings
(Gemini `gemini-embedding-001` by default, or optional OpenRouter `text-embedding-3-small`).
"""

from __future__ import annotations

import re
import sys
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import httpx
from google import genai
from google.genai import types

from src.chunker import chunk_markdown_by_headings
from src.models import CleanedArticle

POINT_UUID_NAMESPACE = uuid.UUID("7f3c8c2a-6d2f-4c9a-9f88-2b5c34a2f101")
DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_GEMINI_EMBEDDING_DIM = 768
DEFAULT_OPENROUTER_EMBEDDING_MODEL = "openai/text-embedding-3-small"
DEFAULT_OPENROUTER_EMBEDDING_DIM = 1536


@dataclass(frozen=True)
class QdrantSyncStats:
    """Exact delta and chunk embedding counters for self-hosted Qdrant sync."""

    collection: str
    embedding_provider: str
    embedding_model: str
    added: int
    updated: int
    skipped: int
    failed: int
    chunks_embedded: int
    points_count: int | None
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "collection": self.collection,
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model,
            "added": self.added,
            "updated": self.updated,
            "skipped": self.skipped,
            "failed": self.failed,
            "chunks_embedded": self.chunks_embedded,
            "points_count": self.points_count,
            "errors": self.errors,
        }


@dataclass(frozen=True)
class QdrantSearchHit:
    """Single semantic search hit returned from Qdrant."""

    score: float
    article_id: str
    title: str
    heading_path: str
    article_url: str
    text: str
    chunk_index: int = 0


RETRY_IN_RE = re.compile(r"retry in\s+(\d+(?:\.\d+)?)s", re.IGNORECASE)
RETRY_DELAY_RE = re.compile(r"retryDelay['\"]?\s*:\s*['\"]?(\d+)s", re.IGNORECASE)


def _extract_retry_seconds(exc: Exception, attempt: int) -> float:
    text = str(exc)
    for pattern in (RETRY_IN_RE, RETRY_DELAY_RE):
        match = pattern.search(text)
        if match:
            return max(1.0, min(float(match.group(1)) + 1.5, 65.0))
    return float(min(5 * (2**attempt), 65))


def _is_rate_limit_error(exc: Exception) -> bool:
    text = str(exc)
    return "429" in text or "RESOURCE_EXHAUSTED" in text or "rate limit" in text.lower()


def deterministic_point_id(article_id: str, content_hash: str, chunk_index: int) -> str:
    """Generate a deterministic UUIDv5 point ID for idempotent Qdrant upserts."""
    key = f"{article_id}:{content_hash}:{chunk_index}"
    return str(uuid.uuid5(POINT_UUID_NAMESPACE, key))


class BatchEmbedder:
    """Batched embedding client supporting Gemini (default) and OpenRouter."""

    def __init__(
        self,
        *,
        provider: str = "gemini",
        gemini_api_key: str = "",
        openrouter_api_key: str = "",
        model: str | None = None,
        vector_size: int | None = None,
        batch_size: int = 32,
        gemini_client: Any | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.provider = provider.strip().lower()
        if self.provider not in {"gemini", "openrouter"}:
            raise ValueError(f"Unsupported embedding provider '{provider}'. Use 'gemini' or 'openrouter'.")

        self.batch_size = max(1, batch_size)
        self._owned_http = False
        if self.provider == "gemini":
            if gemini_client is None and not gemini_api_key.strip():
                raise ValueError("GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini.")
            self.model = model or DEFAULT_GEMINI_EMBEDDING_MODEL
            self.vector_size = vector_size or DEFAULT_GEMINI_EMBEDDING_DIM
            self._gemini_client = gemini_client or genai.Client(
                api_key=gemini_api_key,
                http_options=types.HttpOptions(timeout=30_000),
            )
            self._openrouter_api_key = ""
        else:
            if not openrouter_api_key.strip():
                raise ValueError("OPENROUTER_API_KEY is required when EMBEDDING_PROVIDER=openrouter.")
            self.model = model or DEFAULT_OPENROUTER_EMBEDDING_MODEL
            self.vector_size = vector_size or DEFAULT_OPENROUTER_EMBEDDING_DIM
            self._gemini_client = None
            self._openrouter_api_key = openrouter_api_key.strip()
        self._http_client = http_client

    def close(self) -> None:
        if self._owned_http and self._http_client is not None:
            self._http_client.close()
            self._http_client = None
            self._owned_http = False

    def embed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        if not texts:
            return []
        if self.provider == "gemini":
            return self._embed_gemini(texts, is_query=is_query)
        return self._embed_openrouter(texts)

    def _embed_gemini(self, texts: list[str], *, is_query: bool) -> list[list[float]]:
        assert self._gemini_client is not None
        task_type = "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT"
        vectors: list[list[float]] = []
        max_retries = 4
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            resp = None
            for attempt in range(max_retries + 1):
                try:
                    resp = self._gemini_client.models.embed_content(
                        model=self.model,
                        contents=batch,
                        config=types.EmbedContentConfig(
                            output_dimensionality=self.vector_size,
                            task_type=task_type,
                        ),
                    )
                    break
                except Exception as exc:  # noqa: BLE001
                    if _is_rate_limit_error(exc) and attempt < max_retries:
                        wait_s = _extract_retry_seconds(exc, attempt)
                        print(
                            f"[INFO] Gemini embed rate-limited (429); retrying in {wait_s:.1f}s...",
                            file=sys.stderr,
                        )
                        time.sleep(wait_s)
                        continue
                    raise
            assert resp is not None
            for emb in resp.embeddings:
                vectors.append(list(emb.values))
        return vectors

    def _embed_openrouter(self, texts: list[str]) -> list[list[float]]:
        if self._http_client is None:
            self._http_client = httpx.Client(timeout=httpx.Timeout(45.0, connect=10.0))
            self._owned_http = True
        client = self._http_client
        headers = {
            "Authorization": f"Bearer {self._openrouter_api_key}",
            "Content-Type": "application/json",
        }
        vectors: list[list[float]] = []
        max_retries = 3
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            body: dict[str, Any] | None = None
            for attempt in range(max_retries + 1):
                try:
                    resp = client.post(
                        "https://openrouter.ai/api/v1/embeddings",
                        headers=headers,
                        json={"model": self.model, "input": batch},
                    )
                    if (resp.status_code == 429 or 500 <= resp.status_code < 600) and attempt < max_retries:
                        time.sleep(float(min(2**attempt, 8)))
                        continue
                    resp.raise_for_status()
                    body = resp.json()
                    if isinstance(body, dict) and body.get("error"):
                        raise RuntimeError(f"OpenRouter embedding error: {body['error']}")
                    break
                except (httpx.TransportError, httpx.HTTPStatusError):
                    if attempt < max_retries:
                        time.sleep(float(min(2**attempt, 8)))
                        continue
                    raise
            assert body is not None
            data = body.get("data", [])
            ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
            for item in ordered:
                vectors.append(list(item["embedding"]))
        return vectors


class QdrantSink:
    """Self-hosted Qdrant REST adapter with dimension validation, scroll pagination, and atomic updates."""

    def __init__(
        self,
        *,
        qdrant_url: str,
        collection: str = "kb_articles",
        api_key: str | None = None,
        embedder: BatchEmbedder,
        chunk_max_words: int = 350,
        chunk_overlap_words: int = 50,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = qdrant_url.rstrip("/")
        self.collection = collection
        self.api_key = (api_key or "").strip() or None
        self.embedder = embedder
        self.chunk_max_words = chunk_max_words
        self.chunk_overlap_words = chunk_overlap_words
        self._owned_client = http_client is None
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["api-key"] = self.api_key
        self.client = http_client or httpx.Client(
            timeout=httpx.Timeout(30.0, connect=10.0),
            headers=headers,
        )

    def close(self) -> None:
        self.embedder.close()
        if self._owned_client:
            self.client.close()

    def ensure_collection(self) -> None:
        """Verify existing collection vector dim or create collection + keyword payload indexes."""
        url = f"{self.base_url}/collections/{self.collection}"
        resp = self.client.get(url)
        if resp.status_code == 200:
            body = resp.json()
            vectors_cfg = (
                body.get("result", {})
                .get("config", {})
                .get("params", {})
                .get("vectors", {})
            )
            existing_size = vectors_cfg.get("size") if isinstance(vectors_cfg, dict) else None
            if existing_size is not None and int(existing_size) != self.embedder.vector_size:
                raise ValueError(
                    f"Qdrant collection '{self.collection}' has vector size {existing_size}, "
                    f"expected {self.embedder.vector_size} for {self.embedder.model}."
                )
            return

        if resp.status_code != 404:
            resp.raise_for_status()

        create_resp = self.client.put(
            url,
            json={
                "vectors": {
                    "size": self.embedder.vector_size,
                    "distance": "Cosine",
                }
            },
        )
        create_resp.raise_for_status()

        # Create keyword payload indexes for fast stateless article_id / content_hash filtering
        for field_name in ("article_id", "content_hash"):
            idx_resp = self.client.put(
                f"{url}/index?wait=true",
                json={"field_name": field_name, "field_schema": "keyword"},
            )
            idx_resp.raise_for_status()

    def list_article_hashes(self) -> dict[str, set[str]]:
        """Cursor-paginate ALL Qdrant points via scroll() to collect remote article_id -> hashes."""
        hashes_by_article: dict[str, set[str]] = defaultdict(set)
        offset: Any = None
        seen_offsets: set[str] = set()
        url = f"{self.base_url}/collections/{self.collection}/points/scroll"

        while True:
            payload: dict[str, Any] = {
                "limit": 256,
                "with_payload": ["article_id", "content_hash"],
                "with_vector": False,
            }
            if offset is not None:
                payload["offset"] = offset

            resp = self.client.post(url, json=payload)
            resp.raise_for_status()
            result = resp.json().get("result", {})
            for point in result.get("points", []):
                p = point.get("payload") or {}
                aid = str(p.get("article_id") or "")
                chash = str(p.get("content_hash") or "")
                if aid and chash:
                    hashes_by_article[aid].add(chash)

            offset = result.get("next_page_offset")
            if offset is None or str(offset) in seen_offsets:
                break
            seen_offsets.add(str(offset))

        return dict(hashes_by_article)

    def _upsert_article(self, article: CleanedArticle) -> int:
        """Embed -> Upsert UUIDv5 points -> Delete stale hashes (atomic update order)."""
        chunks = chunk_markdown_by_headings(
            article.markdown,
            max_words=self.chunk_max_words,
            overlap_words=self.chunk_overlap_words,
        )
        if not chunks:
            return 0

        vectors = self.embedder.embed([c.text for c in chunks], is_query=False)
        if len(vectors) != len(chunks):
            raise RuntimeError(
                f"Embedding count mismatch for article {article.article_id}: "
                f"got {len(vectors)}, expected {len(chunks)}"
            )

        points = [
            {
                "id": deterministic_point_id(
                    article.article_id, article.content_hash, chunk.chunk_index
                ),
                "vector": vector,
                "payload": {
                    "article_id": str(article.article_id),
                    "slug": article.slug,
                    "title": article.title,
                    "article_url": article.html_url,
                    "content_hash": article.content_hash,
                    "heading_path": chunk.heading_path,
                    "chunk_index": chunk.chunk_index,
                    "word_count": chunk.word_count,
                    "text": chunk.text,
                },
            }
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]

        # Step A: Upsert new points FIRST (wait=true guarantees durability before cleanup)
        upsert_resp = self.client.put(
            f"{self.base_url}/collections/{self.collection}/points?wait=true",
            json={"points": points},
        )
        upsert_resp.raise_for_status()

        # Step B: Delete any stale hash points for this article_id ONLY AFTER upsert succeeded
        delete_resp = self.client.post(
            f"{self.base_url}/collections/{self.collection}/points/delete?wait=true",
            json={
                "filter": {
                    "must": [{"key": "article_id", "match": {"value": str(article.article_id)}}],
                    "must_not": [
                        {"key": "content_hash", "match": {"value": article.content_hash}}
                    ],
                }
            },
        )
        delete_resp.raise_for_status()
        return len(chunks)

    def get_points_count(self) -> int | None:
        resp = self.client.get(f"{self.base_url}/collections/{self.collection}")
        if resp.status_code != 200:
            return None
        val = resp.json().get("result", {}).get("points_count")
        return int(val) if val is not None else None

    def sync_articles(
        self,
        articles: list[CleanedArticle],
        *,
        dry_run: bool = False,
    ) -> QdrantSyncStats:
        """Execute stateless hash-only delta sync against self-hosted Qdrant."""
        self.ensure_collection()
        remote_hashes = self.list_article_hashes()

        added = 0
        updated = 0
        skipped = 0
        failed = 0
        chunks_embedded = 0
        errors: list[str] = []

        for article in articles:
            existing_hashes = remote_hashes.get(article.article_id)
            if existing_hashes == {article.content_hash}:
                skipped += 1
                continue

            is_update = bool(existing_hashes)
            if dry_run:
                if is_update:
                    updated += 1
                else:
                    added += 1
                continue

            try:
                embedded = self._upsert_article(article)
                chunks_embedded += embedded
                if is_update:
                    updated += 1
                else:
                    added += 1
            except Exception as exc:  # noqa: BLE001
                failed += 1
                msg = f"qdrant article_id={article.article_id} ({article.slug}): {exc}"
                errors.append(msg)
                print(f"[ERROR] {msg}", file=sys.stderr)

        points_count: int | None = None
        try:
            points_count = self.get_points_count()
        except Exception as exc:  # noqa: BLE001
            errors.append(f"qdrant_points_count: {exc}")

        return QdrantSyncStats(
            collection=self.collection,
            embedding_provider=self.embedder.provider,
            embedding_model=self.embedder.model,
            added=added,
            updated=updated,
            skipped=skipped,
            failed=failed,
            chunks_embedded=chunks_embedded,
            points_count=points_count,
            errors=errors,
        )

    def search(self, query: str, *, top_k: int = 5) -> list[QdrantSearchHit]:
        """Run semantic cosine search against the self-hosted Qdrant collection."""
        vectors = self.embedder.embed([query], is_query=True)
        if not vectors:
            return []
        resp = self.client.post(
            f"{self.base_url}/collections/{self.collection}/points/query",
            json={
                "query": vectors[0],
                "limit": max(1, top_k),
                "with_payload": True,
            },
        )
        resp.raise_for_status()
        result = resp.json().get("result", {})
        points = result.get("points", result) if isinstance(result, dict) else result
        hits: list[QdrantSearchHit] = []
        for item in points or []:
            payload = item.get("payload") or {}
            hits.append(
                QdrantSearchHit(
                    score=float(item.get("score", 0.0)),
                    article_id=str(payload.get("article_id", "")),
                    title=str(payload.get("title", "")),
                    heading_path=str(payload.get("heading_path", "")),
                    article_url=str(payload.get("article_url", "")),
                    text=str(payload.get("text", "")),
                    chunk_index=int(payload.get("chunk_index", 0) or 0),
                )
            )
        return hits
