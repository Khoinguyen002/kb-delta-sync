"""Tests for FastAPI read-only logs server and gated Gemini/Boost demo endpoints."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.logs_server import create_app
from src.sinks.boost_rag import BoostAskResult
from src.sinks.gemini_sink import AskResult


class _StubSink:
    def ask(self, question: str) -> AskResult:
        return AskResult(
            question=question,
            answer="- Go to Files/Assets.\nArticle URL: https://support.optisigns.com/hc/en-us/articles/360051014713",
            model="gemini-3.5-flash",
            store_name="fileSearchStores/demo-123",
            grounding_chunks=[{"title": "360051014713", "uri": "", "text": "Go to Files/Assets"}],
        )


class _StubBoostEngine:
    def ask(self, question: str) -> BoostAskResult:
        return BoostAskResult(
            question=question,
            answer="- Open Files/Assets -> Apps -> YouTube.\nArticle URL: https://support.optisigns.com/hc/en-us/articles/360051014713",
            model="llama-3.3-70b-versatile",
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
        )


def test_logs_server_handles_missing_and_corrupt_jsonl_and_blocks_chat_by_default(
    tmp_path: Path,
) -> None:
    app = create_app(data_dir=tmp_path, enable_local_chat=False)
    client = TestClient(app)

    assert client.get("/health").json() == {
        "status": "ok",
        "local_chat_enabled": False,
        "boost_enabled": False,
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


def test_local_demo_supports_gemini_and_boost_modes(tmp_path: Path) -> None:
    app = create_app(
        data_dir=tmp_path,
        enable_local_chat=True,
        sink=_StubSink(),  # type: ignore[arg-type]
        boost_engine=_StubBoostEngine(),  # type: ignore[arg-type]
    )
    client = TestClient(app)

    assert client.get("/health").json()["boost_enabled"] is True

    demo_res = client.get("/demo")
    assert demo_res.status_code == 200
    assert "OptiBot" in demo_res.text
    assert "mode-boost" in demo_res.text
    assert "File Search Connected" not in demo_res.text

    ask_gemini = client.post(
        "/api/ask", json={"question": "How do I add a YouTube video?", "mode": "gemini"}
    )
    assert ask_gemini.status_code == 200
    body_g = ask_gemini.json()
    assert body_g["mode"] == "gemini"
    assert body_g["store_name"] == "fileSearchStores/demo-123"
    assert "Article URL:" in body_g["answer"]

    ask_boost = client.post(
        "/api/ask", json={"question": "How do I add a YouTube video?", "mode": "boost"}
    )
    assert ask_boost.status_code == 200
    body_b = ask_boost.json()
    assert body_b["mode"] == "boost"
    assert body_b["store_name"] == "qdrant://kb_articles"
    assert body_b["model"] == "llama-3.3-70b-versatile"
    assert body_b["latency_ms"] == 430
    assert body_b["grounding_chunks"][0]["score"] == 0.74


def test_boost_mode_returns_503_when_unconfigured(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    app = create_app(
        data_dir=tmp_path,
        enable_local_chat=True,
        sink=_StubSink(),  # type: ignore[arg-type]
    )
    client = TestClient(app)
    res = client.post(
        "/api/ask", json={"question": "How do I add a YouTube video?", "mode": "boost"}
    )
    assert res.status_code == 503


def test_local_demo_rate_limit_enforced(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ASK_RATE_LIMIT_PER_MIN", "2")
    app = create_app(data_dir=tmp_path, enable_local_chat=True, sink=_StubSink())  # type: ignore[arg-type]
    client = TestClient(app)

    assert client.post("/api/ask", json={"question": "First question?"}).status_code == 200
    assert client.post("/api/ask", json={"question": "Second question?"}).status_code == 200
    assert client.post("/api/ask", json={"question": "Third question?"}).status_code == 429
