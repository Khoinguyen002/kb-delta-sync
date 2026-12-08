"""Milestone 2 Extra Credit: Self-hosted RAG pipeline (Qdrant retrieval + Groq inference).

Demonstrates an equivalent self-hosted alternative to Google's managed FileSearchStore:
custom heading-aware chunking -> OpenRouter/Gemini embeddings -> Qdrant cosine retrieval
-> Groq LLM synthesis under the exact verbatim OptiBot system prompt.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

import httpx

from src.prompts import SYSTEM_PROMPT
from src.sinks.qdrant_sink import QdrantSearchHit, QdrantSink

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

URL_EXTRACT_RE = re.compile(r"https?://[^\s)<>]+")
BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d+\.)\s+(.*)$")


@dataclass(frozen=True)
class CustomAskResult:
    """Grounded reply generated via self-hosted Qdrant retrieval + Groq inference."""

    question: str
    answer: str
    model: str
    store_name: str
    grounding_chunks: list[dict[str, object]]
    retrieval_ms: int
    generation_ms: int
    latency_ms: int


def enforce_reply_constraints(answer: str, retrieved_urls: list[str]) -> str:
    """Enforce verbatim OptiBot constraints (<= 5 flat bullets, 1-3 unique `Article URL:` lines)."""
    raw_lines = answer.replace("\r\n", "\n").splitlines()
    body_lines: list[str] = []
    cited_urls: list[str] = []
    in_citation_block = False

    def _record_url(url: str) -> None:
        clean = url.rstrip(".,;!?)]")
        if clean and clean not in cited_urls and len(cited_urls) < 3:
            cited_urls.append(clean)

    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            if not in_citation_block and body_lines and body_lines[-1] != "":
                body_lines.append("")
            continue

        if re.match(r"^(?:\*\*)?Article URLs?:(?:\*\*)?", stripped, re.IGNORECASE):
            in_citation_block = True
            for u in URL_EXTRACT_RE.findall(stripped):
                _record_url(u)
            continue

        if in_citation_block:
            urls = URL_EXTRACT_RE.findall(stripped)
            if urls:
                for u in urls:
                    _record_url(u)
                continue
            in_citation_block = False

        # Merge indented sub-bullets into their parent bullet so flat bullet count stays <= 5
        is_indented_sub = (line.startswith("  ") or line.startswith("\t")) and bool(
            BULLET_LINE_RE.match(line)
        )
        if is_indented_sub and body_lines and body_lines[-1].startswith("- "):
            sub_match = BULLET_LINE_RE.match(line)
            assert sub_match is not None
            body_lines[-1] = body_lines[-1].rstrip(":.") + "; " + sub_match.group(1).strip()
            continue

        b_match = BULLET_LINE_RE.match(line)
        if b_match:
            body_lines.append(f"- {b_match.group(1).strip()}")
        else:
            body_lines.append(stripped)

    # Cap total bullet lines at 5
    capped: list[str] = []
    bullet_count = 0
    for item in body_lines:
        if item.startswith("- "):
            if bullet_count >= 5:
                continue
            bullet_count += 1
        capped.append(item)

    if not cited_urls:
        for url in retrieved_urls:
            _record_url(url)
            if len(cited_urls) >= 3:
                break

    text_body = "\n".join(capped).strip()
    if not text_body and cited_urls:
        text_body = "Here are the most relevant Help Center articles for your question:"
    if cited_urls:
        cite_block = "\n".join(f"Article URL: {u}" for u in cited_urls)
        return f"{text_body}\n\n{cite_block}".strip()
    return text_body


def _format_context(hits: list[QdrantSearchHit]) -> str:
    blocks: list[str] = []
    for idx, hit in enumerate(hits, start=1):
        blocks.append(
            f"[Source {idx} | score={hit.score:.3f} | {hit.heading_path}]\n"
            f"Article URL: {hit.article_url}\n"
            f"{hit.text}"
        )
    return "\n\n---\n\n".join(blocks)


class CustomRagEngine:
    """Retrieve heading-aware chunks from self-hosted Qdrant and synthesize replies via Groq."""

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
            raise ValueError("GROQ_API_KEY is required for Self-Hosted RAG (Qdrant + Groq) mode.")
        self.qdrant_sink = qdrant_sink
        self.groq_api_key = groq_api_key.strip()
        self.groq_model = groq_model.strip() or DEFAULT_GROQ_MODEL
        self.top_k = max(1, top_k)
        self._http_client = http_client

    def ask(self, question: str) -> CustomAskResult:
        t_start = time.monotonic()

        t_ret0 = time.monotonic()
        hits = self.qdrant_sink.search(question, top_k=self.top_k)
        retrieval_ms = int((time.monotonic() - t_ret0) * 1000)

        if not hits:
            return CustomAskResult(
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
            "Follow all system instructions strictly: use at most 5 flat bullet points (no nested sub-bullets), "
            "and end with 1 to 3 unique lines formatted strictly as `Article URL: <url>` (no duplicate URLs).\n\n"
            f"Retrieved Documentation:\n{context_str}\n\n"
            f"User Question: {question}"
        )

        t_gen0 = time.monotonic()
        owned = self._http_client is None
        client = self._http_client or httpx.Client(timeout=httpx.Timeout(25.0, connect=10.0))
        groq_payload: dict[str, object] = {
            "model": self.groq_model,
            "temperature": 0.1,
            "max_completion_tokens": 1024,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        }
        if "gpt-oss" in self.groq_model.lower():
            groq_payload["reasoning_effort"] = "low"
        try:
            resp = client.post(
                GROQ_CHAT_URL,
                headers={
                    "Authorization": f"Bearer {self.groq_api_key}",
                    "Content-Type": "application/json",
                },
                json=groq_payload,
            )
            resp.raise_for_status()
            data = resp.json()
        finally:
            if owned:
                client.close()

        generation_ms = int((time.monotonic() - t_gen0) * 1000)
        choices = data.get("choices") or []
        raw_answer = ""
        if choices:
            raw_answer = str(choices[0].get("message", {}).get("content") or "").strip()
        answer_text = enforce_reply_constraints(
            raw_answer,
            [hit.article_url for hit in hits if hit.article_url],
        )

        chunks_payload: list[dict[str, object]] = [
            {
                "title": hit.heading_path or hit.title,
                "uri": hit.article_url,
                "score": round(hit.score, 4),
                "text": hit.text[:240],
            }
            for hit in hits
        ]

        return CustomAskResult(
            question=question,
            answer=answer_text,
            model=self.groq_model,
            store_name=f"qdrant://{self.qdrant_sink.collection}",
            grounding_chunks=chunks_payload,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            latency_ms=int((time.monotonic() - t_start) * 1000),
        )
