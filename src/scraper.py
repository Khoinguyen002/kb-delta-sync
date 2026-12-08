"""Zendesk Help Center API scraper with retries, YouTube pinning, and pagination."""

from __future__ import annotations

import re
import sys
import time
from typing import Any
from urllib.parse import urlparse

import httpx

from src.models import RawArticle

PINNED_YOUTUBE_ARTICLE_ID = "360051014713"
DEFAULT_USER_AGENT = "kb-delta-sync/0.1 (+https://github.com/kb-delta-sync)"


def slugify_article(article_id: str, html_url: str, title: str) -> str:
    """Derive a clean filesystem-safe slug for <slug>.md output."""
    path_segment = urlparse(html_url).path.rstrip("/").split("/")[-1] if html_url else ""
    candidate = re.sub(rf"^{re.escape(article_id)}[-_]*", "", path_segment)
    if not candidate:
        candidate = title
    slug = re.sub(r"[^a-z0-9]+", "-", candidate.lower()).strip("-")[:120].strip("-")
    return slug or f"article-{article_id}"


def _parse_article(payload: dict[str, Any]) -> RawArticle | None:
    if payload.get("draft"):
        return None
    if payload.get("id") is None:
        return None
    body_html = (payload.get("body") or "").strip()
    if not body_html:
        return None
    article_id = str(payload["id"])
    title = str(payload.get("title") or "").strip() or f"Article {article_id}"
    html_url = str(payload.get("html_url") or "").strip()
    updated_at = str(payload.get("updated_at") or "")
    edited_at = str(payload.get("edited_at") or updated_at)
    slug = slugify_article(article_id, html_url, title)
    return RawArticle(
        article_id=article_id,
        title=title,
        html_url=html_url,
        body_html=body_html,
        updated_at=updated_at,
        edited_at=edited_at,
        slug=slug,
    )


def _retry_delay(resp: httpx.Response | None, attempt: int) -> float:
    if resp is not None:
        retry_after = resp.headers.get("Retry-After")
        if retry_after:
            try:
                return max(0.5, min(float(retry_after), 30.0))
            except ValueError:
                pass
    return float(min(2**attempt, 16))


def _get_json_with_retry(
    client: httpx.Client,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    max_retries: int = 3,
) -> dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.get(url, params=params)
            if (resp.status_code == 429 or 500 <= resp.status_code < 600) and attempt < max_retries:
                time.sleep(_retry_delay(resp, attempt))
                continue
            resp.raise_for_status()
            return resp.json()
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            last_exc = exc
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500 and exc.response.status_code != 429:
                raise
            if attempt < max_retries:
                time.sleep(_retry_delay(None, attempt))
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _dedupe_slugs(articles: list[RawArticle]) -> list[RawArticle]:
    seen_slugs: set[str] = set()
    resolved: list[RawArticle] = []
    for article in articles:
        slug = article.slug
        if slug in seen_slugs:
            slug = f"{slug}-{article.article_id}"
        seen_slugs.add(slug)
        if slug != article.slug:
            resolved.append(
                RawArticle(
                    article_id=article.article_id,
                    title=article.title,
                    html_url=article.html_url,
                    body_html=article.body_html,
                    updated_at=article.updated_at,
                    edited_at=article.edited_at,
                    slug=slug,
                )
            )
        else:
            resolved.append(article)
    return resolved


def scrape_articles(
    *,
    base_url: str = "https://support.optisigns.com",
    locale: str = "en-us",
    limit: int = 50,
    pinned_article_id: str | None = PINNED_YOUTUBE_ARTICLE_ID,
    http_client: httpx.Client | None = None,
) -> list[RawArticle]:
    """Fetch up to `limit` unique published Help Center articles.

    Selection policy:
    1. Pin the canonical YouTube guide (`360051014713`) so YouTube queries always succeed.
    2. Include top 3 YouTube search hits for rich YouTube coverage.
    3. Fill remaining slots up to `limit` from `articles.json?sort_by=updated_at&sort_order=desc`,
       paginating via `next_page` when `limit > 100`.
    """
    base = base_url.rstrip("/")
    owned_client = http_client is None
    client = http_client or httpx.Client(
        timeout=httpx.Timeout(30.0, connect=10.0),
        headers={"User-Agent": DEFAULT_USER_AGENT},
        follow_redirects=True,
    )

    articles_by_id: dict[str, RawArticle] = {}

    def _add(payload: dict[str, Any]) -> None:
        if len(articles_by_id) >= limit:
            return
        parsed = _parse_article(payload)
        if parsed and parsed.article_id not in articles_by_id:
            articles_by_id[parsed.article_id] = parsed

    try:
        # 1. Pinned canonical YouTube article
        if pinned_article_id and len(articles_by_id) < limit:
            pinned_url = f"{base}/api/v2/help_center/{locale}/articles/{pinned_article_id}.json"
            try:
                data = _get_json_with_retry(client, pinned_url)
                if "article" in data:
                    _add(data["article"])
            except (httpx.HTTPError, ValueError) as exc:
                print(
                    f"[WARN] Could not fetch pinned article {pinned_article_id}: {exc}",
                    file=sys.stderr,
                )

        # 2. Top 3 YouTube search results
        if len(articles_by_id) < limit:
            search_url = f"{base}/api/v2/help_center/articles/search.json"
            try:
                search_data = _get_json_with_retry(
                    client,
                    search_url,
                    params={"query": "YouTube", "locale": locale, "per_page": 3},
                )
                for item in search_data.get("results", []):
                    _add(item)
            except (httpx.HTTPError, ValueError) as exc:
                print(f"[WARN] YouTube search enrichment failed: {exc}", file=sys.stderr)

        # 3. Fill remaining slots from recently updated articles (paginated)
        base_parsed = urlparse(base)
        seen_pages: set[str] = set()
        max_pages = 50
        pages_fetched = 0
        next_url: str | None = f"{base}/api/v2/help_center/{locale}/articles.json"
        next_params: dict[str, Any] | None = {
            "sort_by": "updated_at",
            "sort_order": "desc",
            "per_page": min(100, max(limit, 30)),
        }
        while next_url and len(articles_by_id) < limit and pages_fetched < max_pages:
            next_parsed = urlparse(next_url)
            if (next_parsed.scheme, next_parsed.netloc) != (
                base_parsed.scheme,
                base_parsed.netloc,
            ):
                print(
                    f"[WARN] Stopping pagination: next_page host '{next_parsed.netloc}' does not match '{base_parsed.netloc}'.",
                    file=sys.stderr,
                )
                break
            if next_url in seen_pages:
                break
            seen_pages.add(next_url)
            pages_fetched += 1
            page_data = _get_json_with_retry(client, next_url, params=next_params)
            for item in page_data.get("articles", []):
                _add(item)
                if len(articles_by_id) >= limit:
                    break
            next_url = page_data.get("next_page")
            next_params = None  # next_page already includes query string
    finally:
        if owned_client:
            client.close()

    return _dedupe_slugs(list(articles_by_id.values()))
