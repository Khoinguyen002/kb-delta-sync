"""Pure, stateless hash-only delta classifier with duplicate/failed-doc reconciliation."""

from __future__ import annotations

from collections import defaultdict

from src.models import CleanedArticle, DeltaPlan, RemoteDocument


def _hash_matches(remote_hash: str, expected_hash: str) -> bool:
    """Match full SHA-256 or 16-char display_name fallback prefix."""
    if not remote_hash:
        return False
    return remote_hash == expected_hash or (
        len(remote_hash) == 16 and expected_hash.startswith(remote_hash)
    )


def compute_delta_plan(
    articles: list[CleanedArticle],
    remote_docs: list[RemoteDocument],
) -> DeltaPlan:
    """Compare freshly cleaned articles against remote File Search Store documents.

    Rules (stateless, additive store policy):
    - Matching solely by `article_id` and deterministic `content_hash` (NEVER `updated_at`).
    - Unseen `article_id` -> `to_add`.
    - Existing `article_id` with at least one ACTIVE doc matching `content_hash` -> `skipped`,
      while any extra/stale/failed docs for that `article_id` go to `duplicates_to_delete`.
    - Existing `article_id` with changed `content_hash` or only non-active/failed docs -> `to_update`
      (upload new doc first, then delete all old remote docs for that `article_id`).
    - Remote docs outside the current fetch slice are retained (additive policy).
    """
    docs_by_article_id: dict[str, list[RemoteDocument]] = defaultdict(list)
    for doc in remote_docs:
        if doc.article_id:
            docs_by_article_id[doc.article_id].append(doc)

    to_add: list[CleanedArticle] = []
    to_update: list[tuple[CleanedArticle, list[RemoteDocument]]] = []
    skipped: list[CleanedArticle] = []
    duplicates_to_delete: list[RemoteDocument] = []

    for article in articles:
        existing = docs_by_article_id.get(article.article_id, [])
        if not existing:
            to_add.append(article)
            continue

        matching_active = [
            doc
            for doc in existing
            if doc.is_active and _hash_matches(doc.content_hash, article.content_hash)
        ]
        if matching_active:
            keeper = matching_active[0]
            skipped.append(article)
            extras = [doc for doc in existing if doc.resource_name != keeper.resource_name]
            duplicates_to_delete.extend(extras)
        else:
            to_update.append((article, existing))

    return DeltaPlan(
        to_add=to_add,
        to_update=to_update,
        skipped=skipped,
        duplicates_to_delete=duplicates_to_delete,
    )
