"""Tests for Tool-Calling Self-Hosted RAG engine (Groq `search_kb` + Qdrant + guardrail)."""

from __future__ import annotations

import json

import httpx

from src.prompts import SYSTEM_PROMPT
from src.sinks.custom_rag import CustomRagEngine, _dedupe_hits, enforce_reply_constraints
from src.sinks.qdrant_sink import QdrantSearchHit


class _StubQdrantSink:
    collection = "kb_articles"

    def __init__(self, hits: list[QdrantSearchHit]) -> None:
        self._hits = hits
        self.queries: list[str] = []

    def search(self, query: str, *, top_k: int = 5) -> list[QdrantSearchHit]:
        self.queries.append(query)
        return self._hits[:top_k]


def test_custom_rag_engine_tool_calling_rewrites_query_and_synthesizes() -> None:
    calls: list[dict[str, object]] = []

    def groq_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode())
        calls.append({"auth": request.headers.get("Authorization"), "payload": payload})
        if len(calls) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_abc",
                                        "type": "function",
                                        "function": {
                                            "name": "search_kb",
                                            "arguments": json.dumps(
                                                {"query": "add YouTube video OptiSigns"}
                                            ),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": (
                                "- Go to Files/Assets and click Apps【1†L1-L2】.\n"
                                "- Select YouTube and paste your link.\n\n"
                                "Article URL: https://support.optisigns.com/hc/en-us/articles/360051014713"
                            ),
                        }
                    }
                ]
            },
        )

    hits = [
        QdrantSearchHit(
            score=0.7732,
            article_id="360051014713",
            title="How to Use YouTube with OptiSigns",
            heading_path="How to Use YouTube with OptiSigns > Creating a YouTube App",
            article_url="https://support.optisigns.com/hc/en-us/articles/360051014713",
            text="From the OptiSigns portal, go to Files/Assets and select Apps.",
        )
    ]
    qdrant = _StubQdrantSink(hits)

    with httpx.Client(transport=httpx.MockTransport(groq_handler)) as client:
        engine = CustomRagEngine(
            qdrant_sink=qdrant,  # type: ignore[arg-type]
            groq_api_key="test-groq-key",
            groq_model="openai/gpt-oss-120b",
            http_client=client,
        )
        res = engine.ask("How do I add a YouTube video?")

    assert len(calls) == 2
    assert calls[0]["auth"] == "Bearer test-groq-key"

    p1 = calls[0]["payload"]
    assert isinstance(p1, dict)
    assert p1["model"] == "openai/gpt-oss-120b"
    assert p1["reasoning_effort"] == "low"
    assert p1["tool_choice"] == "required"
    assert p1["tools"][0]["function"]["name"] == "search_kb"
    assert p1["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "How do I add a YouTube video?"},
    ]

    # Qdrant must receive the LLM-rewritten query, not raw user input
    assert qdrant.queries == ["add YouTube video OptiSigns"]

    p2 = calls[1]["payload"]
    assert isinstance(p2, dict)
    assert "tools" not in p2
    assert p2["max_completion_tokens"] == 1024
    assert p2["messages"][-1]["role"] == "tool"
    assert p2["messages"][-1]["tool_call_id"] == "call_abc"
    assert "360051014713" in p2["messages"][-1]["content"]

    assert res.store_name == "qdrant://kb_articles"
    assert res.search_queries == ["add YouTube video OptiSigns"]
    assert "【" not in res.answer
    assert "Article URL: https://support.optisigns.com/hc/en-us/articles/360051014713" in res.answer
    assert len(res.grounding_chunks) == 1
    assert res.grounding_chunks[0]["score"] == 0.7732
    assert res.latency_ms >= 0


def test_custom_rag_engine_skips_turn2_when_search_kb_returns_no_hits() -> None:
    call_count = {"n": 0}

    def groq_handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_empty",
                                    "type": "function",
                                    "function": {
                                        "name": "search_kb",
                                        "arguments": '{"query": "unrelated unknown topic"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(groq_handler)) as client:
        engine = CustomRagEngine(
            qdrant_sink=_StubQdrantSink([]),  # type: ignore[arg-type]
            groq_api_key="test-groq-key",
            http_client=client,
        )
        res = engine.ask("Unrelated unknown query")

    assert call_count["n"] == 1
    assert res.grounding_chunks == []
    assert res.search_queries == ["unrelated unknown topic"]
    assert "couldn't find" in res.answer.lower()


def test_custom_rag_engine_falls_back_to_direct_search_when_no_tool_calls() -> None:
    call_count = {"n": 0}

    def groq_handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        if call_count["n"] == 1:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "ignored"}}]},
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": (
                                "- Open Files/Assets and add YouTube.\n\n"
                                "Article URL: https://support.optisigns.com/hc/en-us/articles/360051014713"
                            ),
                        }
                    }
                ]
            },
        )

    hits = [
        QdrantSearchHit(
            score=0.71,
            article_id="360051014713",
            title="YouTube",
            heading_path="YouTube",
            article_url="https://support.optisigns.com/hc/en-us/articles/360051014713",
            text="Open Files/Assets.",
        )
    ]
    qdrant = _StubQdrantSink(hits)

    with httpx.Client(transport=httpx.MockTransport(groq_handler)) as client:
        engine = CustomRagEngine(
            qdrant_sink=qdrant,  # type: ignore[arg-type]
            groq_api_key="test-groq-key",
            http_client=client,
        )
        res = engine.ask("How do I add YouTube?")

    assert call_count["n"] == 2
    assert qdrant.queries == ["How do I add YouTube?"]
    assert "Open Files/Assets" in res.answer


def test_enforce_reply_constraints_caps_bullets_strips_markers_and_deduplicates_citations() -> None:
    messy = (
        "- Step 1: Go to Files/Assets【1†L1-L4】.\n"
        "- Step 2: Fill in:\n"
        "  - Name – optional label.\n"
        "  - URL – paste YouTube link.\n"
        "- Step 3: Preview orientation.\n"
        "- Step 4: Click Save.\n"
        "- Step 5: Assign to screen.\n"
        "- Step 6: Extra bullet that should be trimmed.\n\n"
        "**Key points**\n\n"
        "**Docs**\n\n"
        "*Article URLs:*\n"
        "- https://support.optisigns.com/hc/en-us/articles/360051014713\n"
        "- https://support.optisigns.com/hc/en-us/articles/360051014713 (Deploying)\n"
    )
    cleaned = enforce_reply_constraints(messy, [])
    bullets = [line for line in cleaned.splitlines() if line.startswith("- ")]
    cites = [line for line in cleaned.splitlines() if line.startswith("Article URL: ")]

    assert len(bullets) == 5
    assert "Step 6" not in cleaned
    assert "【" not in cleaned
    assert "**Key points**" not in cleaned
    assert "**Docs**" not in cleaned
    assert "*Article URLs:*" not in cleaned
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


def test_dedupe_hits_preserves_multiple_chunks_in_same_section() -> None:
    shared_prefix = (
        "[How to Use YouTube with OptiSigns > Setup]\n"
        "Article URL: https://support.optisigns.com/hc/en-us/articles/360051014713\n\n"
    )
    hits = [
        QdrantSearchHit(
            score=0.82,
            article_id="360051014713",
            title="YouTube",
            heading_path="How to Use YouTube with OptiSigns > Setup",
            article_url="https://support.optisigns.com/hc/en-us/articles/360051014713",
            text=shared_prefix + "First chunk body content.",
            chunk_index=0,
        ),
        QdrantSearchHit(
            score=0.79,
            article_id="360051014713",
            title="YouTube",
            heading_path="How to Use YouTube with OptiSigns > Setup",
            article_url="https://support.optisigns.com/hc/en-us/articles/360051014713",
            text=shared_prefix + "Second chunk body content.",
            chunk_index=1,
        ),
    ]
    deduped = _dedupe_hits(hits, limit=5)
    assert len(deduped) == 2
    assert [h.chunk_index for h in deduped] == [0, 1]


def test_enforce_reply_constraints_skips_forced_urls_on_refusal_and_strips_backticks() -> None:
    refusal = enforce_reply_constraints(
        "I couldn't find information about that topic in the uploaded docs.",
        ["https://support.optisigns.com/hc/en-us/articles/360051014713"],
    )
    assert "Article URL:" not in refusal

    with_backticks = enforce_reply_constraints(
        "- Open YouTube app.\n\n`Article URL: https://support.optisigns.com/hc/en-us/articles/360051014713`",
        [],
    )
    assert (
        "Article URL: https://support.optisigns.com/hc/en-us/articles/360051014713"
        in with_backticks
    )
    assert "`" not in with_backticks
