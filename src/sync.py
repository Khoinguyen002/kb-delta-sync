"""End-to-end orchestration for scraping, Markdown normalization, and delta syncing."""

from __future__ import annotations

import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from src.cleaner import clean_article
from src.config import Settings
from src.delta import compute_delta_plan
from src.logger import append_run_log, print_run_summary
from src.models import CleanedArticle, SyncResult
from src.scraper import scrape_articles
from src.sinks.gemini_sink import GeminiFileSearchSink
from src.sinks.qdrant_sink import BatchEmbedder, QdrantSink


def write_markdown_files(articles: list[CleanedArticle], articles_dir: Path) -> dict[str, Path]:
    """Write normalized <slug>.md files to disk and return article_id -> path map."""
    articles_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for article in articles:
        out_path = articles_dir / f"{article.slug}.md"
        out_path.write_text(article.markdown, encoding="utf-8")
        paths[article.article_id] = out_path
    return paths


def run_sync(
    settings: Settings,
    *,
    sink: GeminiFileSearchSink | None = None,
    qdrant_sink: QdrantSink | None = None,
    dry_run: bool = False,
    articles_override: list[CleanedArticle] | None = None,
) -> SyncResult:
    """Execute one idempotent scrape -> clean -> delta upload cycle."""
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    started_at = datetime.now(UTC).isoformat()
    t0 = time.monotonic()

    def _persist_and_print(res: SyncResult) -> SyncResult:
        log_path: Path | None = None
        if not dry_run:
            try:
                log_path = append_run_log(settings.data_dir, res)
            except OSError as exc:
                print(f"[WARN] Could not persist runs.jsonl ({exc})", file=sys.stderr)
        print_run_summary(res, log_path=log_path)
        return res

    raw_count = 0
    cleaned_articles: list[CleanedArticle] = []
    store_name = settings.gemini_store_name or settings.gemini_store_display_name

    try:
        if articles_override is not None:
            raw_count = len(articles_override)
            cleaned_articles = articles_override
        else:
            raw_articles = scrape_articles(
                base_url=settings.kb_base_url,
                locale=settings.kb_locale,
                limit=settings.article_limit,
            )
            raw_count = len(raw_articles)
            if raw_count == 0:
                raise RuntimeError("Scraper returned 0 articles; aborting sync.")
            cleaned_articles = [
                clean_article(
                    raw,
                    chunk_max_words=settings.chunk_max_words,
                    chunk_overlap_words=settings.chunk_overlap_words,
                )
                for raw in raw_articles
            ]

        articles_dir = settings.data_dir / "articles"
        article_paths = write_markdown_files(cleaned_articles, articles_dir)

        active_sink = sink or GeminiFileSearchSink(
            api_key=settings.api_key,
            store_display_name=settings.gemini_store_display_name,
            store_name=settings.gemini_store_name,
            model=settings.gemini_model,
            chunk_max_words=settings.chunk_max_words,
            chunk_overlap_words=settings.chunk_overlap_words,
            poll_timeout_seconds=settings.upload_poll_timeout_seconds,
        )

        store_name = active_sink.ensure_store()
        remote_docs = active_sink.list_documents(store_name)
    except Exception as exc:  # noqa: BLE001
        err_msg = f"fatal_sync_setup: {exc}"
        print(f"[ERROR] {err_msg}", file=sys.stderr)
        failed_result = SyncResult(
            run_id=run_id,
            started_at=started_at,
            finished_at=datetime.now(UTC).isoformat(),
            duration_seconds=time.monotonic() - t0,
            status="failed",
            store_name=store_name,
            store_display_name=settings.gemini_store_display_name,
            articles_scraped=raw_count,
            articles_cleaned=len(cleaned_articles),
            added=0,
            updated=0,
            skipped=0,
            failed=max(1, len(cleaned_articles)),
            duplicates_removed=0,
            files_uploaded=0,
            estimated_chunks_embedded=0,
            store_active_documents=None,
            store_size_bytes=None,
            errors=[err_msg],
            qdrant=None,
        )
        return _persist_and_print(failed_result)

    plan = compute_delta_plan(cleaned_articles, remote_docs)

    added = 0
    updated = 0
    failed = 0
    duplicates_removed = 0
    files_uploaded = 0
    estimated_chunks_embedded = 0
    errors: list[str] = []

    if dry_run:
        added = len(plan.to_add)
        updated = len(plan.to_update)
        duplicates_removed = len(plan.duplicates_to_delete)
    else:
        for article in plan.to_add:
            try:
                active_sink.upload_article(
                    article,
                    file_path=article_paths.get(article.article_id),
                    store_name=store_name,
                )
                added += 1
                files_uploaded += 1
                estimated_chunks_embedded += article.estimated_chunks
            except Exception as exc:  # noqa: BLE001
                failed += 1
                msg = f"add article_id={article.article_id} ({article.slug}): {exc}"
                errors.append(msg)
                print(f"[ERROR] {msg}", file=sys.stderr)

        for article, old_docs in plan.to_update:
            try:
                active_sink.replace_article(
                    article,
                    old_docs,
                    file_path=article_paths.get(article.article_id),
                    store_name=store_name,
                )
                updated += 1
                files_uploaded += 1
                estimated_chunks_embedded += article.estimated_chunks
            except Exception as exc:  # noqa: BLE001
                failed += 1
                msg = f"update article_id={article.article_id} ({article.slug}): {exc}"
                errors.append(msg)
                print(f"[ERROR] {msg}", file=sys.stderr)

        for extra_doc in plan.duplicates_to_delete:
            try:
                active_sink.delete_document(extra_doc.resource_name)
                duplicates_removed += 1
            except Exception as exc:  # noqa: BLE001
                msg = f"dedupe {extra_doc.resource_name}: {exc}"
                errors.append(msg)
                print(f"[WARN] {msg}", file=sys.stderr)

    active_count: int | None = None
    size_bytes: int | None = None
    try:
        stats = active_sink.get_store_stats(store_name)
        active_count = stats.active_documents
        size_bytes = stats.size_bytes
    except Exception as exc:  # noqa: BLE001
        errors.append(f"store_stats: {exc}")

    # Optional Milestone 2 Extra Credit: dual-sync into self-hosted Qdrant when configured
    qdrant_summary: dict[str, object] | None = None
    qdrant_failed = 0
    active_qdrant = qdrant_sink
    created_qdrant = False
    if active_qdrant is not None or settings.qdrant_url:
        try:
            if active_qdrant is None and settings.qdrant_url:
                embedder = BatchEmbedder(
                    provider=settings.embedding_provider,
                    gemini_api_key=settings.api_key,
                    openrouter_api_key=settings.openrouter_api_key or "",
                    model=settings.embedding_model,
                )
                active_qdrant = QdrantSink(
                    qdrant_url=settings.qdrant_url,
                    collection=settings.qdrant_collection,
                    api_key=settings.qdrant_api_key,
                    embedder=embedder,
                )
                created_qdrant = True
            assert active_qdrant is not None
            q_stats = active_qdrant.sync_articles(cleaned_articles, dry_run=dry_run)
            qdrant_summary = q_stats.to_dict()
            qdrant_failed = q_stats.failed
            errors.extend(q_stats.errors)
        except Exception as exc:  # noqa: BLE001
            qdrant_failed += 1
            msg = f"qdrant_sync: {exc}"
            errors.append(msg)
            print(f"[ERROR] {msg}", file=sys.stderr)
        finally:
            if created_qdrant and active_qdrant is not None:
                active_qdrant.close()

    duration = time.monotonic() - t0
    finished_at = datetime.now(UTC).isoformat()

    if dry_run:
        status = "dry_run"
    elif failed == 0 and qdrant_failed == 0:
        status = "success"
    elif (added + updated + len(plan.skipped)) > 0:
        status = "partial_failure"
    else:
        status = "failed"

    result = SyncResult(
        run_id=run_id,
        started_at=started_at,
        finished_at=finished_at,
        duration_seconds=duration,
        status=status,
        store_name=store_name,
        store_display_name=settings.gemini_store_display_name,
        articles_scraped=raw_count,
        articles_cleaned=len(cleaned_articles),
        added=added,
        updated=updated,
        skipped=len(plan.skipped),
        failed=failed,
        duplicates_removed=duplicates_removed,
        files_uploaded=files_uploaded,
        estimated_chunks_embedded=estimated_chunks_embedded,
        store_active_documents=active_count,
        store_size_bytes=size_bytes,
        errors=errors,
        qdrant=qdrant_summary,
    )

    return _persist_and_print(result)
