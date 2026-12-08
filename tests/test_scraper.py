"""Tests for Zendesk scraper pinning, pagination, draft filtering, and retry handling."""

from __future__ import annotations

import httpx

from src.scraper import PINNED_YOUTUBE_ARTICLE_ID, scrape_articles


def test_scrape_articles_pins_youtube_paginates_skips_drafts_and_retries_429() -> None:
    attempts = {"list_page_1": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        query = dict(request.url.params)

        if path.endswith(f"/articles/{PINNED_YOUTUBE_ARTICLE_ID}.json"):
            return httpx.Response(
                200,
                json={
                    "article": {
                        "id": int(PINNED_YOUTUBE_ARTICLE_ID),
                        "title": "How to Use YouTube with OptiSigns",
                        "html_url": f"https://support.optisigns.com/hc/en-us/articles/{PINNED_YOUTUBE_ARTICLE_ID}-How-to-Use-YouTube",
                        "body": "<p>YouTube instructions</p>",
                        "draft": False,
                        "updated_at": "2026-12-01T00:00:00Z",
                        "edited_at": "2026-11-01T00:00:00Z",
                    }
                },
            )

        if path.endswith("/articles/search.json"):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": int(PINNED_YOUTUBE_ARTICLE_ID),  # duplicate of pinned
                            "title": "How to Use YouTube with OptiSigns",
                            "html_url": f"https://support.optisigns.com/hc/en-us/articles/{PINNED_YOUTUBE_ARTICLE_ID}-How-to-Use-YouTube",
                            "body": "<p>YouTube instructions</p>",
                            "draft": False,
                        },
                        {
                            "id": 9001,
                            "title": "YouTube Live Streams",
                            "html_url": "https://support.optisigns.com/hc/en-us/articles/9001-YouTube-Live",
                            "body": "<p>Live stream guide</p>",
                            "draft": False,
                        },
                    ]
                },
            )

        if path.endswith("/articles.json") and query.get("page") != "2":
            attempts["list_page_1"] += 1
            if attempts["list_page_1"] == 1:
                return httpx.Response(429, headers={"Retry-After": "0"})
            return httpx.Response(
                200,
                json={
                    "articles": [
                        {
                            "id": 1001,
                            "title": "Draft Article",
                            "html_url": "https://support.optisigns.com/hc/en-us/articles/1001-Draft",
                            "body": "<p>Ignore me</p>",
                            "draft": True,
                        },
                        {
                            "id": 1002,
                            "title": "Empty Body Article",
                            "html_url": "https://support.optisigns.com/hc/en-us/articles/1002-Empty",
                            "body": "   ",
                            "draft": False,
                        },
                        {
                            "id": 1003,
                            "title": "Duplicate Slug",
                            "html_url": "https://support.optisigns.com/hc/en-us/articles/1003-Same-Slug",
                            "body": "<p>Valid 1</p>",
                            "draft": False,
                        },
                    ],
                    "next_page": "https://support.optisigns.com/api/v2/help_center/en-us/articles.json?page=2",
                },
            )

        if path.endswith("/articles.json") and query.get("page") == "2":
            return httpx.Response(
                200,
                json={
                    "articles": [
                        {
                            "id": 1004,
                            "title": "Duplicate Slug",
                            "html_url": "https://support.optisigns.com/hc/en-us/articles/1004-Same-Slug",
                            "body": "<p>Valid 2</p>",
                            "draft": False,
                        }
                    ],
                    "next_page": None,
                },
            )

        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        articles = scrape_articles(limit=4, http_client=client)

    assert attempts["list_page_1"] == 2
    assert [a.article_id for a in articles] == [PINNED_YOUTUBE_ARTICLE_ID, "9001", "1003", "1004"]
    # Duplicate slug resolved cleanly without clobbering
    assert articles[2].slug == "same-slug"
    assert articles[3].slug == "same-slug-1004"
