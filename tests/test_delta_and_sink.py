"""Tests for stateless delta classification, pagination, upload-then-delete atomicity, and sync resilience."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.config import Settings
from src.delta import compute_delta_plan
from src.models import CleanedArticle, RemoteDocument
from src.sinks.gemini_sink import GeminiFileSearchSink
from src.sync import run_sync


def _article(article_id: str, content_hash: str, slug: str = "sample") -> CleanedArticle:
    return CleanedArticle(
        article_id=article_id,
        slug=slug,
        title=f"Title {article_id}",
        html_url=f"https://support.optisigns.com/hc/en-us/articles/{article_id}",
        markdown=f"# Title {article_id}\n\nArticle URL: https://example.com/{article_id}\n\nBody.\n",
        content_hash=content_hash,
        estimated_chunks=2,
        word_count=320,
        updated_at="2026-12-08T00:00:00Z",
        edited_at="2026-12-08T00:00:00Z",
    )


def _remote(
    resource_name: str,
    article_id: str,
    content_hash: str,
    *,
    state: str = "STATE_ACTIVE",
) -> RemoteDocument:
    return RemoteDocument(
        resource_name=resource_name,
        display_name=f"{article_id}__{content_hash[:16]}",
        article_id=article_id,
        content_hash=content_hash,
        article_url=f"https://support.optisigns.com/hc/en-us/articles/{article_id}",
        state=state,
        size_bytes=512,
    )


def test_delta_plan_classifies_add_update_skip_failed_and_duplicates() -> None:
    articles = [
        _article("101", "hash_new", "a-101"),  # added
        _article("102", "hash_v2", "a-102"),  # updated (hash changed)
        _article("103", "hash_same", "a-103"),  # skipped (matches active) + 1 duplicate removed
        _article("104", "hash_104", "a-104"),  # updated (remote is STATE_FAILED)
    ]
    remotes = [
        _remote("stores/s/documents/d1", "102", "hash_v1"),
        _remote("stores/s/documents/d2", "103", "hash_same"),
        _remote("stores/s/documents/d3", "103", "hash_old_dup"),
        _remote("stores/s/documents/d4", "104", "hash_104", state="STATE_FAILED"),
        _remote("stores/s/documents/d5", "999", "hash_older_slice"),  # retained (additive policy)
    ]

    plan = compute_delta_plan(articles, remotes)

    assert [a.article_id for a in plan.to_add] == ["101"]
    assert [a.article_id for a, _ in plan.to_update] == ["102", "104"]
    assert [a.article_id for a in plan.skipped] == ["103"]
    assert [d.resource_name for d in plan.duplicates_to_delete] == ["stores/s/documents/d3"]


class _FakeGeminiClient:
    """In-memory mock matching google-genai File Search Store methods."""

    def __init__(
        self,
        *,
        initial_docs: list[Any] | None = None,
        fail_markdown_mime: bool = False,
        fail_article_ids: set[str] | None = None,
    ) -> None:
        self.events: list[tuple[str, Any]] = []
        self.docs: list[Any] = list(initial_docs or [])
        self.fail_markdown_mime = fail_markdown_mime
        self.fail_article_ids = set(fail_article_ids or set())
        self.upload_configs: list[dict[str, Any]] = []
        self.list_configs: list[dict[str, Any]] = []

        self.file_search_stores = SimpleNamespace(
            list=self._list_stores,
            create=self._create_store,
            get=self._get_store,
            upload_to_file_search_store=self._upload,
            documents=SimpleNamespace(
                list=self._list_docs,
                delete=self._delete_doc,
            ),
        )
        self.operations = SimpleNamespace(get=lambda op: op)

    def _list_stores(self, *, config: dict[str, Any]):
        return [SimpleNamespace(name="fileSearchStores/test-store", display_name="kb-test")]

    def _create_store(self, *, config: dict[str, Any]):
        return SimpleNamespace(name="fileSearchStores/created", display_name=config["display_name"])

    def _get_store(self, *, name: str):
        return SimpleNamespace(
            active_documents_count=len(self.docs),
            pending_documents_count=0,
            failed_documents_count=0,
            size_bytes=len(self.docs) * 1000,
        )

    def _list_docs(self, *, parent: str, config: dict[str, Any]):
        self.list_configs.append(config)
        # Simulate multi-page iterable yielding >20 items cleanly
        yield from self.docs

    def _upload(self, *, file: str, file_search_store_name: str, config: dict[str, Any]):
        self.upload_configs.append(config)
        if self.fail_markdown_mime and config.get("mime_type") == "text/markdown":
            raise RuntimeError("unsupported mime text/markdown")

        meta = {m["key"]: m["string_value"] for m in config.get("custom_metadata", [])}
        article_id = meta.get("article_id", "")
        self.events.append(("upload", article_id))
        if article_id in self.fail_article_ids:
            return SimpleNamespace(done=True, error={"message": "simulated indexing failure"})

        new_doc = SimpleNamespace(
            name=f"{file_search_store_name}/documents/doc-{len(self.docs) + 1}",
            display_name=config["display_name"],
            state="STATE_ACTIVE",
            size_bytes=1024,
            custom_metadata=[
                SimpleNamespace(key=k, string_value=v) for k, v in meta.items()
            ],
        )
        self.docs.append(new_doc)
        return SimpleNamespace(done=True, error=None)

    def _delete_doc(self, *, name: str, config: dict[str, Any]):
        self.events.append(("delete", name, config))
        self.docs = [d for d in self.docs if d.name != name]


def test_list_documents_handles_over_20_items_with_page_size_20() -> None:
    docs = [
        SimpleNamespace(
            name=f"fileSearchStores/test-store/documents/d-{i}",
            display_name=f"5835385583{i:04d}__hash{i}",
            state="STATE_ACTIVE",
            size_bytes=500,
            custom_metadata=[
                SimpleNamespace(key="article_id", string_value=f"5835385583{i:04d}"),
                SimpleNamespace(key="content_hash", string_value=f"hash{i}"),
                SimpleNamespace(key="article_url", string_value=f"https://example.com/{i}"),
            ],
        )
        for i in range(45)
    ]
    fake = _FakeGeminiClient(initial_docs=docs)
    sink = GeminiFileSearchSink(api_key="test", store_display_name="kb-test", client=fake)

    listed = sink.list_documents()
    assert len(listed) == 45
    assert fake.list_configs[0]["page_size"] == 20
    assert listed[0].article_id == "58353855830000"


def test_replace_article_uploads_before_force_delete_and_preserves_old_on_error() -> None:
    old = _remote("fileSearchStores/test-store/documents/old-1", "58353855836307", "hash_old")
    art_new = _article("58353855836307", "hash_new", "long-id-article")

    # Success path: upload MUST occur before force=True delete
    fake_ok = _FakeGeminiClient()
    sink_ok = GeminiFileSearchSink(api_key="test", store_display_name="kb-test", client=fake_ok)
    deleted = sink_ok.replace_article(art_new, [old])
    assert deleted == 1
    assert fake_ok.events[0] == ("upload", "58353855836307")
    assert fake_ok.events[1] == (
        "delete",
        "fileSearchStores/test-store/documents/old-1",
        {"force": True},
    )
    # Verify 14-digit article_id stored as string_value
    meta = fake_ok.upload_configs[0]["custom_metadata"]
    assert {"key": "article_id", "string_value": "58353855836307"} in meta

    # Failure path: upload error MUST abort before deleting old document
    fake_fail = _FakeGeminiClient(fail_article_ids={"58353855836307"})
    sink_fail = GeminiFileSearchSink(api_key="test", store_display_name="kb-test", client=fake_fail)
    with pytest.raises(RuntimeError, match="simulated indexing failure"):
        sink_fail.replace_article(art_new, [old])
    assert all(ev[0] != "delete" for ev in fake_fail.events)


def test_mime_fallback_to_text_plain_when_markdown_rejected() -> None:
    fake = _FakeGeminiClient(fail_markdown_mime=True)
    sink = GeminiFileSearchSink(api_key="test", store_display_name="kb-test", client=fake)
    sink.upload_article(_article("200", "hash200", "fallback-doc"))

    mimes = [cfg["mime_type"] for cfg in fake.upload_configs]
    assert mimes == ["text/markdown", "text/plain"]


def test_run_sync_partial_failure_continues_remaining_articles(tmp_path: Path) -> None:
    fake = _FakeGeminiClient(fail_article_ids={"202"})
    sink = GeminiFileSearchSink(api_key="test", store_display_name="kb-test", client=fake)
    settings = Settings(
        api_key="test",
        gemini_model="gemini-3.5-flash-lite",
        gemini_store_name=None,
        gemini_store_display_name="kb-test",
        kb_base_url="https://support.optisigns.com",
        kb_locale="en-us",
        article_limit=50,
        chunk_max_words=300,
        chunk_overlap_words=50,
        data_dir=tmp_path,
        enable_local_chat=False,
    )
    articles = [
        _article("201", "h201", "ok-article"),
        _article("202", "h202", "bad-article"),
        _article("203", "h203", "ok-article-2"),
    ]

    result = run_sync(settings, sink=sink, articles_override=articles)
    assert result.status == "partial_failure"
    assert result.added == 2
    assert result.failed == 1
    assert result.files_uploaded == 2
    assert result.estimated_chunks_embedded == 4
    assert (tmp_path / "runs.jsonl").exists()
    assert (tmp_path / "articles" / "ok-article.md").exists()


def test_delta_plan_matches_16_char_display_name_hash_prefix() -> None:
    full_hash = "a1b2c3d4e5f6071899990000111122223333444455556666777788889999aaaa"
    art = _article("300", full_hash, "prefix-match")
    remote = [
        RemoteDocument(
            resource_name="fileSearchStores/s1/documents/d300",
            display_name=f"300__{full_hash[:16]}__prefix-match.md",
            article_id="300",
            content_hash=full_hash[:16],
            article_url="https://support.optisigns.com/hc/en-us/articles/300",
            state="STATE_ACTIVE",
        )
    ]
    plan = compute_delta_plan([art], remote)
    assert [a.article_id for a in plan.skipped] == ["300"]
    assert plan.to_add == []
    assert plan.to_update == []


def test_gemini_sink_ask_passes_verbatim_system_prompt_and_filters_urls() -> None:
    from src.prompts import SYSTEM_PROMPT

    captured: dict[str, object] = {}

    class _FakeModels:
        def generate_content(self, *, model: str, contents: str, config: object) -> SimpleNamespace:
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            chunk = SimpleNamespace(
                retrieved_context=SimpleNamespace(
                    title="YouTube Guide",
                    uri="https://internal.googleapis.com/opaque/123",
                    text="Article URL: https://support.optisigns.com/hc/en-us/articles/360051014713",
                )
            )
            return SimpleNamespace(
                text="- Open Files/Assets -> Apps -> YouTube.",
                candidates=[SimpleNamespace(grounding_metadata=SimpleNamespace(grounding_chunks=[chunk]))],
            )

    fake_client = SimpleNamespace(
        models=_FakeModels(),
        file_search_stores=SimpleNamespace(list=lambda: []),
    )
    sink = GeminiFileSearchSink(
        api_key="test",
        store_display_name="kb-test",
        store_name="fileSearchStores/demo-123",
        client=fake_client,
    )
    res = sink.ask("How do I add a YouTube video?")

    assert captured["config"].system_instruction == SYSTEM_PROMPT
    assert "internal.googleapis.com" not in res.answer
    assert "Article URL: https://support.optisigns.com/hc/en-us/articles/360051014713" in res.answer


def test_run_sync_persists_failed_log_on_fatal_setup_error(tmp_path: Path) -> None:
    class _ExplodingSink:
        def ensure_store(self) -> str:
            raise RuntimeError("simulated 403 key error")

    settings = Settings(
        api_key="test",
        gemini_model="gemini-3.5-flash-lite",
        gemini_store_name=None,
        gemini_store_display_name="kb-test",
        kb_base_url="https://support.optisigns.com",
        kb_locale="en-us",
        article_limit=10,
        chunk_max_words=300,
        chunk_overlap_words=50,
        data_dir=tmp_path,
        enable_local_chat=False,
    )
    result = run_sync(
        settings,
        sink=_ExplodingSink(),  # type: ignore[arg-type]
        articles_override=[_article("401", "h401", "fatal-test")],
    )
    assert result.status == "failed"
    assert any("simulated 403 key error" in err for err in result.errors)
    assert (tmp_path / "runs.jsonl").exists()
