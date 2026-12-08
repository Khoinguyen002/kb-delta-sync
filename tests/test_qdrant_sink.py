"""Tests for heading-aware Markdown chunking and atomic self-hosted Qdrant sink."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from src.chunker import chunk_markdown_by_headings
from src.models import CleanedArticle
from src.sinks.qdrant_sink import BatchEmbedder, QdrantSink, deterministic_point_id


class _StubEmbedder(BatchEmbedder):
    def __init__(self, *, vector_size: int = 4, fail_on_substring: str | None = None) -> None:
        self.provider = "gemini"
        self.model = "gemini-embedding-001"
        self.vector_size = vector_size
        self.batch_size = 32
        self._fail_on_substring = fail_on_substring
        self.calls: list[tuple[list[str], bool]] = []

    def embed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        self.calls.append((list(texts), is_query))
        if self._fail_on_substring and any(self._fail_on_substring in t for t in texts):
            raise RuntimeError("simulated embedding failure")
        return [[0.25] * self.vector_size for _ in texts]


def _make_article(article_id: str, content_hash: str, markdown: str) -> CleanedArticle:
    return CleanedArticle(
        article_id=article_id,
        slug=f"article-{article_id}",
        title=f"Guide {article_id}",
        html_url=f"https://support.optisigns.com/hc/en-us/articles/{article_id}",
        markdown=markdown,
        content_hash=content_hash,
        estimated_chunks=1,
        word_count=len(markdown.split()),
        updated_at="2026-12-08T00:00:00Z",
        edited_at="2026-12-08T00:00:00Z",
    )


def test_heading_chunker_preserves_nested_paths_urls_and_fenced_code_blocks() -> None:
    md = (
        "# YouTube Guide\n\n"
        "Article URL: https://support.optisigns.com/hc/en-us/articles/360051014713\n\n"
        "## Setup\n\n"
        "Open Files/Assets and click Apps.\n\n"
        "### API Example\n\n"
        "```bash\n"
        "## This is a bash comment, NOT a markdown heading\n"
        "curl -s https://example.com/test\n"
        "```\n\n"
        "## Troubleshooting\n\n"
        "Ensure the video is public or unlisted.\n"
    )
    chunks = chunk_markdown_by_headings(md, max_words=200, overlap_words=20)

    assert len(chunks) == 3
    assert chunks[0].heading_path == "YouTube Guide > Setup"
    assert chunks[1].heading_path == "YouTube Guide > Setup > API Example"
    assert chunks[2].heading_path == "YouTube Guide > Troubleshooting"
    assert all("Article URL: https://support.optisigns.com/hc/en-us/articles/360051014713" in c.text for c in chunks)
    # Verify bash comment inside fence was NOT split into a fake heading chunk
    assert "## This is a bash comment" in chunks[1].text
    assert "```bash" in chunks[1].text
    assert chunks[1].text.count("```") == 2


def test_deterministic_point_id_is_stable() -> None:
    p1 = deterministic_point_id("360051014713", "abc123", 0)
    p2 = deterministic_point_id("360051014713", "abc123", 0)
    p3 = deterministic_point_id("360051014713", "abc123", 1)
    assert p1 == p2
    assert p1 != p3


def test_qdrant_sink_dimension_mismatch_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/collections/kb_articles":
            return httpx.Response(
                200,
                json={"result": {"config": {"params": {"vectors": {"size": 1536}}}}},
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        sink = QdrantSink(
            qdrant_url="http://qdrant:6333",
            collection="kb_articles",
            embedder=_StubEmbedder(vector_size=768),
            http_client=client,
        )
        with pytest.raises(ValueError, match="vector size 1536"):
            sink.ensure_collection()


def test_qdrant_sink_scroll_pagination_atomic_upsert_then_delete_and_search() -> None:
    events: list[tuple[str, str]] = []
    collection_created = {"exists": False}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        method = request.method
        body = json.loads(request.content.decode()) if request.content else {}

        if method == "GET" and path == "/collections/kb_articles":
            if not collection_created["exists"]:
                return httpx.Response(404)
            return httpx.Response(
                200,
                json={
                    "result": {
                        "points_count": 4,
                        "config": {"params": {"vectors": {"size": 4}}},
                    }
                },
            )

        if method == "PUT" and path == "/collections/kb_articles":
            collection_created["exists"] = True
            events.append(("create_collection", str(body["vectors"]["size"])))
            return httpx.Response(200, json={"result": True})

        if method == "PUT" and path == "/collections/kb_articles/index":
            events.append(("create_index", body["field_name"]))
            return httpx.Response(200, json={"result": {"status": "completed"}})

        if method == "POST" and path == "/collections/kb_articles/points/scroll":
            if body.get("offset") is None:
                return httpx.Response(
                    200,
                    json={
                        "result": {
                            "points": [
                                {"id": "p1", "payload": {"article_id": "101", "content_hash": "hash_same"}},
                            ],
                            "next_page_offset": "cursor-2",
                        }
                    },
                )
            return httpx.Response(
                200,
                json={
                    "result": {
                        "points": [
                            {"id": "p2", "payload": {"article_id": "102", "content_hash": "hash_old"}},
                        ],
                        "next_page_offset": None,
                    }
                },
            )

        if method == "PUT" and path == "/collections/kb_articles/points":
            aids = {p["payload"]["article_id"] for p in body["points"]}
            events.append(("upsert", ",".join(sorted(aids))))
            return httpx.Response(200, json={"result": {"status": "completed"}})

        if method == "POST" and path == "/collections/kb_articles/points/delete":
            aid = body["filter"]["must"][0]["match"]["value"]
            events.append(("delete_stale", aid))
            return httpx.Response(200, json={"result": {"status": "completed"}})

        if method == "POST" and path == "/collections/kb_articles/points/query":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "points": [
                            {
                                "score": 0.9123,
                                "payload": {
                                    "article_id": "103",
                                    "title": "Guide 103",
                                    "heading_path": "Guide 103 > Setup",
                                    "article_url": "https://support.optisigns.com/hc/en-us/articles/103",
                                    "text": "Sample matched chunk",
                                },
                            }
                        ]
                    }
                },
            )

        return httpx.Response(404)

    articles = [
        _make_article("101", "hash_same", "# Guide 101\n\nArticle URL: https://x/101\n\nUnchanged.\n"),
        _make_article("102", "hash_new", "# Guide 102\n\nArticle URL: https://x/102\n\n## Updated\n\nNew content.\n"),
        _make_article("103", "hash_103", "# Guide 103\n\nArticle URL: https://x/103\n\n## Setup\n\nBrand new.\n"),
        _make_article("104", "hash_fail", "# Guide 104\n\nArticle URL: https://x/104\n\nTRIGGER_FAIL\n"),
    ]

    embedder = _StubEmbedder(vector_size=4, fail_on_substring="TRIGGER_FAIL")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        sink = QdrantSink(
            qdrant_url="http://qdrant:6333",
            collection="kb_articles",
            embedder=embedder,
            http_client=client,
        )
        stats = sink.sync_articles(articles)
        hits = sink.search("How do I add a YouTube video?", top_k=3)

    assert stats.skipped == 1
    assert stats.updated == 1
    assert stats.added == 1
    assert stats.failed == 1
    assert stats.chunks_embedded == 2
    assert stats.points_count == 4

    # Verify create collection + keyword indexes + upsert ALWAYS precedes delete_stale, and failed 104 never deletes
    assert ("create_collection", "4") in events
    assert ("create_index", "article_id") in events
    assert ("create_index", "content_hash") in events
    assert events.index(("upsert", "102")) < events.index(("delete_stale", "102"))
    assert ("delete_stale", "104") not in events

    assert len(hits) == 1
    assert hits[0].score == pytest.approx(0.9123)
    assert hits[0].article_url == "https://support.optisigns.com/hc/en-us/articles/103"
    assert embedder.calls[-1][1] is True  # query used is_query=True


def test_batch_embedder_retries_on_gemini_429_respecting_retry_delay() -> None:
    attempts = {"count": 0}

    def fake_embed_content(*, model: str, contents: list[str], config: object):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: Please retry in 2.5s.")
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2]) for _ in contents])

    fake_client = SimpleNamespace(models=SimpleNamespace(embed_content=fake_embed_content))
    embedder = BatchEmbedder(provider="gemini", vector_size=2, gemini_client=fake_client)

    with patch("src.sinks.qdrant_sink.time.sleep") as mock_sleep:
        vecs = embedder.embed(["chunk a", "chunk b"])

    assert attempts["count"] == 2
    assert len(vecs) == 2
    mock_sleep.assert_called_once()
    assert mock_sleep.call_args[0][0] == pytest.approx(4.0)
