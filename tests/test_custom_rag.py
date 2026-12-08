"""Tests for Self-Hosted RAG engine (Qdrant retrieval + Groq synthesis + reply guardrail)."""

from __future__ import annotations

import json

import httpx

from src.prompts import SYSTEM_PROMPT
from src.sinks.custom_rag import CustomRagEngine, enforce_reply_constraints
from src.sinks.qdrant_sink import QdrantSearchHit


class _StubQdrantSink:
    collection = "kb_articles"

    def __init__(self, hits: list[QdrantSearchHit]) -> None:
        self._hits = hits

    def search(self, query: str, *, top_k: int = 5) -> list[QdrantSearchHit]:
        return self._hits[:top_k]


def test_custom_rag_engine_injects_verbatim_prompt_and_returns_scores() -> None:
    captured: dict[str, object] = {}

    def groq_handler(request: httpx.Request) -> httpx.Response:
        captured["auth"] = request.headers.get("Authorization")
        captured["payload"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                "- Go to Files/Assets and click Apps.\n"
                                "- Select YouTube and paste your link.\n\n"
                                "Article URL: https://support.optisigns.com/hc/en-us/articles/360051014713"
                            )
                        }
                    }
                ]
            },
        )

    hits = [
        QdrantSearchHit(
            score=0.7345,
            article_id="360051014713",
            title="How to Use YouTube with OptiSigns",
            heading_path="How to Use YouTube with OptiSigns > Creating a YouTube App",
            article_url="https://support.optisigns.com/hc/en-us/articles/360051014713",
            text="From the OptiSigns portal, go to Files/Assets and select Apps.",
        )
    ]

    with httpx.Client(transport=httpx.MockTransport(groq_handler)) as client:
        engine = CustomRagEngine(
            qdrant_sink=_StubQdrantSink(hits),  # type: ignore[arg-type]
            groq_api_key="test-groq-key",
            groq_model="openai/gpt-oss-120b",
            http_client=client,
        )
        res = engine.ask("How do I add a YouTube video?")

    assert captured["auth"] == "Bearer test-groq-key"
    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert payload["model"] == "openai/gpt-oss-120b"
    assert payload["max_completion_tokens"] == 1024
    assert payload["reasoning_effort"] == "low"
    assert payload["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert "360051014713" in payload["messages"][1]["content"]

    assert res.store_name == "qdrant://kb_articles"
    assert "Article URL:" in res.answer
    assert len(res.grounding_chunks) == 1
    assert res.grounding_chunks[0]["score"] == 0.7345
    assert res.latency_ms >= 0


def test_custom_rag_engine_handles_empty_retrieval_without_calling_groq() -> None:
    called = {"groq": False}

    def groq_handler(request: httpx.Request) -> httpx.Response:
        called["groq"] = True
        return httpx.Response(500)

    with httpx.Client(transport=httpx.MockTransport(groq_handler)) as client:
        engine = CustomRagEngine(
            qdrant_sink=_StubQdrantSink([]),  # type: ignore[arg-type]
            groq_api_key="test-groq-key",
            http_client=client,
        )
        res = engine.ask("Unrelated unknown query")

    assert called["groq"] is False
    assert res.grounding_chunks == []
    assert "couldn't find" in res.answer.lower()


def test_enforce_reply_constraints_caps_bullets_and_deduplicates_citations() -> None:
    messy = (
        "- Step 1: Go to Files/Assets.\n"
        "- Step 2: Fill in:\n"
        "  - Name – optional label.\n"
        "  - URL – paste YouTube link.\n"
        "- Step 3: Preview orientation.\n"
        "- Step 4: Click Save.\n"
        "- Step 5: Assign to screen.\n"
        "- Step 6: Extra bullet that should be trimmed.\n\n"
        "**Article URLs:**\n"
        "- https://support.optisigns.com/hc/en-us/articles/360051014713\n"
        "- https://support.optisigns.com/hc/en-us/articles/360051014713 (Deploying)\n"
    )
    cleaned = enforce_reply_constraints(messy, [])
    bullets = [line for line in cleaned.splitlines() if line.startswith("- ")]
    cites = [line for line in cleaned.splitlines() if line.startswith("Article URL: ")]

    assert len(bullets) == 5
    assert "Step 6" not in cleaned
    assert "Name – optional label; URL – paste YouTube link." in bullets[1]
    assert ".; " not in bullets[1]
    assert cites == ["Article URL: https://support.optisigns.com/hc/en-us/articles/360051014713"]


def test_enforce_reply_constraints_adds_fallback_when_body_empty() -> None:
    cleaned = enforce_reply_constraints(
        "",
        ["https://support.optisigns.com/hc/en-us/articles/360051014713"],
    )
    assert cleaned.startswith("Here are the most relevant Help Center articles")
    assert "Article URL: https://support.optisigns.com/hc/en-us/articles/360051014713" in cleaned
