"""Milestone 2 Extra Credit: Low-latency Boost RAG engine (Self-Hosted Qdrant + Groq)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx

from src.prompts import SYSTEM_PROMPT
from src.sinks.qdrant_sink import QdrantSearchHit, QdrantSink

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


@dataclass(frozen=True)
class BoostAskResult:
    """Grounded reply generated via self-hosted Qdrant retrieval + Groq inference."""

    question: str
    answer: str
    model: str
    store_name: str
    grounding_chunks: list[dict[str, object]]
    retrieval_ms: int
    generation_ms: int
    latency_ms: int


def _format_context(hits: list[QdrantSearchHit]) -> str:
    blocks: list[str] = []
    for idx, hit in enumerate(hits, start=1):
        blocks.append(
            f"[Source {idx} | score={hit.score:.3f} | {hit.heading_path}]\n"
            f"Article URL: {hit.article_url}\n"
            f"{hit.text}"
        )
    return "\n\n---\n\n".join(blocks)


class BoostRagEngine:
    """Retrieve heading-aware chunks from Qdrant and generate fast replies via Groq."""

    def __init__(
        self,
        *,
        qdrant_sink: QdrantSink,
        groq_api_key: str,
        groq_model: str = DEFAULT_GROQ_MODEL,
        top_k: int = 5,
        http_client: httpx.Client | None = None,
    ) -> None:
        if not groq_api_key.strip():
            raise ValueError("GROQ_API_KEY is required for Boost (Qdrant + Groq) mode.")
        self.qdrant_sink = qdrant_sink
        self.groq_api_key = groq_api_key.strip()
        self.groq_model = groq_model.strip() or DEFAULT_GROQ_MODEL
        self.top_k = max(1, top_k)
        self._http_client = http_client

    def ask(self, question: str) -> BoostAskResult:
        t_start = time.monotonic()

        t_ret0 = time.monotonic()
        hits = self.qdrant_sink.search(question, top_k=self.top_k)
        retrieval_ms = int((time.monotonic() - t_ret0) * 1000)

        if not hits:
            return BoostAskResult(
                question=question,
                answer="I couldn't find relevant information in the uploaded Help Center docs for that question.",
                model=self.groq_model,
                store_name=f"qdrant://{self.qdrant_sink.collection}",
                grounding_chunks=[],
                retrieval_ms=retrieval_ms,
                generation_ms=0,
                latency_ms=int((time.monotonic() - t_start) * 1000),
            )

        context_str = _format_context(hits)
        user_content = (
            "Answer the user question using ONLY the retrieved Help Center documentation below. "
            "Follow all system instructions strictly, including the exact `Article URL:` citation format.\n\n"
            f"Retrieved Documentation:\n{context_str}\n\n"
            f"User Question: {question}"
        )

        t_gen0 = time.monotonic()
        owned = self._http_client is None
        client = self._http_client or httpx.Client(timeout=httpx.Timeout(25.0, connect=10.0))
        try:
            resp = client.post(
                GROQ_CHAT_URL,
                headers={
                    "Authorization": f"Bearer {self.groq_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.groq_model,
                    "temperature": 0.1,
                    "max_tokens": 512,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                    ],
                },
            )
            resp.raise_for_status()
            data = resp.json()
        finally:
            if owned:
                client.close()

        generation_ms = int((time.monotonic() - t_gen0) * 1000)
        choices = data.get("choices") or []
        answer_text = ""
        if choices:
            answer_text = str(choices[0].get("message", {}).get("content") or "").strip()

        chunks_payload: list[dict[str, object]] = [
            {
                "title": hit.heading_path or hit.title,
                "uri": hit.article_url,
                "score": round(hit.score, 4),
                "text": hit.text[:240],
            }
            for hit in hits
        ]

        return BoostAskResult(
            question=question,
            answer=answer_text,
            model=self.groq_model,
            store_name=f"qdrant://{self.qdrant_sink.collection}",
            grounding_chunks=chunks_payload,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            latency_ms=int((time.monotonic() - t_start) * 1000),
        )
