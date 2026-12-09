"""Tests for FastAPI read-only logs server and gated Managed/Self-Hosted demo endpoints."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.logs_server import create_app
from src.sinks.custom_rag import CustomAskResult
from src.sinks.gemini_sink import AskResult


class _StubSink:
    def ask(self, question: str) -> AskResult:
        return AskResult(
            question=question,
            answer="- Go to Files/Assets.\nArticle URL: https://support.optisigns.com/hc/en-us/articles/360051014713",
            model="gemini-3.5-flash-lite",
            store_name="fileSearchStores/demo-123",
            grounding_chunks=[{"title": "360051014713", "uri": "", "text": "Go to Files/Assets"}],
        )


class _StubCustomRagEngine:
    def ask(self, question: str) -> CustomAskResult:
        return CustomAskResult(
            question=question,
            answer="- Open Files/Assets -> Apps -> YouTube.\nArticle URL: https://support.optisigns.com/hc/en-us/articles/360051014713",
            model="openai/gpt-oss-120b",
            store_name="qdrant://kb_articles",
            grounding_chunks=[
                {
                    "title": "How to Use YouTube with OptiSigns > Creating a YouTube App",
                    "uri": "https://support.optisigns.com/hc/en-us/articles/360051014713",
                    "score": 0.74,
                    "text": "Open Files/Assets...",
                }
            ],
            retrieval_ms=110,
            generation_ms=320,
            latency_ms=430,
            search_queries=["add YouTube video OptiSigns"],
        )


def test_logs_server_handles_missing_and_corrupt_jsonl_and_blocks_chat_by_default(
    tmp_path: Path,
) -> None:
    app = create_app(data_dir=tmp_path, enable_local_chat=False)
    client = TestClient(app)

    assert client.get("/health").json() == {
        "status": "ok",
        "local_chat_enabled": False,
        "self_hosted_enabled": False,
    }
    assert client.get("/api/logs").json() == {"count": 0, "runs": []}
    assert client.get("/logs").status_code == 200
    assert client.get("/demo").status_code == 404
    assert client.post("/api/ask", json={"question": "How do I add a YouTube video?"}).status_code == 403

    # Write one valid line + one corrupted line
    valid_run = {
        "run_id": "20261208T020000Z-abc123",
        "started_at": "2026-12-08T02:00:00+00:00",
        "status": "success",
        "store_name": "fileSearchStores/demo-123",
        "added": 50,
        "updated": 0,
        "skipped": 0,
        "failed": 0,
        "files_uploaded": 50,
        "estimated_chunks_embedded": 140,
        "store_active_documents": 50,
        "store_size_bytes": 250000,
        "duration_seconds": 18.4,
        "qdrant": {
            "collection": "kb_articles",
            "chunks_embedded": 21,
            "points_count": 657,
        },
    }
    (tmp_path / "runs.jsonl").write_text(
        "{corrupt json line\n" + json.dumps(valid_run) + "\n\n",
        encoding="utf-8",
    )

    api_res = client.get("/api/logs")
    assert api_res.status_code == 200
    assert api_res.json()["count"] == 1
    assert api_res.json()["runs"][0]["added"] == 50

    html_res = client.get("/logs")
    assert html_res.status_code == 200
    assert "--accent-primary" in html_res.text
    assert "fileSearchStores/demo-123" in html_res.text
    assert "Qdrant Chunks†" in html_res.text
    assert "+21" in html_res.text
    assert "/ 657" in html_res.text


def test_local_demo_supports_managed_and_self_hosted_modes(tmp_path: Path) -> None:
    app = create_app(
        data_dir=tmp_path,
        enable_local_chat=True,
        sink=_StubSink(),  # type: ignore[arg-type]
        custom_rag_engine=_StubCustomRagEngine(),  # type: ignore[arg-type]
    )
    client = TestClient(app)

    assert client.get("/health").json()["self_hosted_enabled"] is True

    demo_res = client.get("/demo")
    assert demo_res.status_code == 200
    assert "OptiBot" in demo_res.text
    assert "mode-self-hosted" in demo_res.text
    assert "Self-Hosted" in demo_res.text

    ask_managed = client.post(
        "/api/ask", json={"question": "How do I add a YouTube video?", "mode": "managed"}
    )
    assert ask_managed.status_code == 200
    body_m = ask_managed.json()
    assert body_m["mode"] == "managed"
    assert body_m["store_name"] == "fileSearchStores/demo-123"
    assert "Article URL:" in body_m["answer"]

    ask_sh = client.post(
        "/api/ask", json={"question": "How do I add a YouTube video?", "mode": "self_hosted"}
    )
    assert ask_sh.status_code == 200
    body_s = ask_sh.json()
    assert body_s["mode"] == "self_hosted"
    assert body_s["store_name"] == "qdrant://kb_articles"
    assert body_s["model"] == "openai/gpt-oss-120b"
    assert body_s["latency_ms"] == 430
    assert body_s["grounding_chunks"][0]["score"] == 0.74
    assert body_s["search_queries"] == ["add YouTube video OptiSigns"]


def test_self_hosted_mode_returns_503_when_unconfigured(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QDRANT_URL", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("API_KEY", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    app = create_app(
        data_dir=tmp_path,
        enable_local_chat=True,
        sink=_StubSink(),  # type: ignore[arg-type]
    )
    client = TestClient(app)
    assert client.get("/health").json()["self_hosted_enabled"] is False
    res = client.post(
        "/api/ask", json={"question": "How do I add a YouTube video?", "mode": "self_hosted"}
    )
    assert res.status_code == 503


def test_logs_page_escapes_duration_handles_nulls_and_rejects_blank_question(
    tmp_path: Path,
) -> None:
    malformed_fields_run = {
        "run_id": "20261208T000000Z-nulls",
        "started_at": "2026-12-08T00:00:00+00:00",
        "status": "failed",
        "store_name": "fileSearchStores/demo-123",
        "added": None,
        "updated": None,
        "skipped": None,
        "failed": 1,
        "files_uploaded": None,
        "estimated_chunks_embedded": None,
        "store_active_documents": None,
        "store_size_bytes": None,
        "duration_seconds": "<script>alert(1)</script>",
    }
    (tmp_path / "runs.jsonl").write_text(json.dumps(malformed_fields_run) + "\n", encoding="utf-8")

    app = create_app(data_dir=tmp_path, enable_local_chat=True, sink=_StubSink())  # type: ignore[arg-type]
    client = TestClient(app)

    html_res = client.get("/logs")
    assert html_res.status_code == 200
    assert "<script>alert(1)</script>" not in html_res.text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_res.text
    assert ">None<" not in html_res.text

    blank_res = client.post("/api/ask", json={"question": "   ", "mode": "managed"})
    assert blank_res.status_code == 422


def test_local_demo_rate_limit_enforced(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ASK_RATE_LIMIT_PER_MIN", "2")
    app = create_app(data_dir=tmp_path, enable_local_chat=True, sink=_StubSink())  # type: ignore[arg-type]
    client = TestClient(app)

    assert client.post("/api/ask", json={"question": "First question?"}).status_code == 200
    assert client.post("/api/ask", json={"question": "Second question?"}).status_code == 200
    assert client.post("/api/ask", json={"question": "Third question?"}).status_code == 429
