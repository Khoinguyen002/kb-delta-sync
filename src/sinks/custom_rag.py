"""Milestone 2 Extra Credit: Tool-calling Self-Hosted RAG pipeline (Qdrant + Groq).

Demonstrates an equivalent self-hosted implementation of what Google's managed
FileSearchStore performs under the hood:
  1. Turn 1 (Query Planning): Groq LLM receives the verbatim OptiBot system prompt
     and invokes `search_kb(query)` with a rewritten, domain-focused search query.
  2. Retrieval: OpenRouter/Gemini query embedding -> self-hosted Qdrant cosine search
     over heading-aware Markdown chunks.
  3. Turn 2 (Synthesis): Groq LLM synthesizes a grounded answer from tool results
     under deterministic post-processing constraints (<= 5 flat bullets, 1-3 URLs).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

import httpx

from src.prompts import SYSTEM_PROMPT
from src.sinks.qdrant_sink import QdrantSearchHit, QdrantSink

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

URL_EXTRACT_RE = re.compile(r"https?://[^\s)<>`\"'*]+")
BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d+\.)\s+(.*)$")
OPENAI_CITE_RE = re.compile(r"\s*【[^】]*】")
ARTICLE_HEADER_RE = re.compile(
    r"^(?:[-*•]\s+)?(?:#{1,6}\s+)?(?:\*{1,2}|_{1,2}|`)?Article URLs?:?(?:\*{1,2}|_{1,2}|`)?(?:\s|$)",
    re.IGNORECASE,
)
HEADING_ONLY_RE = re.compile(r"^(?:#{1,6}\s+.+|\*\*[^*]+\*\*:?|\*[^*]+\*:?)$")
REFUSAL_RE = re.compile(
    r"\b(couldn't find|cannot find|can't find|not covered|not mentioned|"
    r"no relevant|don't have information|outside the uploaded|not in the uploaded)\b",
    re.IGNORECASE,
)

SEARCH_KB_TOOL: dict[str, object] = {
    "type": "function",
    "function": {
        "name": "search_kb",
        "description": (
            "Search the uploaded OptiSigns Help Center documentation. "
            "Formulate a concise, keyword-rich OptiSigns search query describing the topic, "
            "feature, or setup step needed to answer the user's question (for broad questions "
            "about what OptiBot or OptiSigns can help with, search for OptiSigns overview, "
            "getting started, features, and supported files)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Focused OptiSigns Help Center search query with domain keywords.",
                }
            },
            "required": ["query"],
        },
    },
}


@dataclass(frozen=True)
class CustomAskResult:
    """Grounded reply generated via tool-calling Qdrant retrieval + Groq inference."""

    question: str
    answer: str
    model: str
    store_name: str
    grounding_chunks: list[dict[str, object]]
    retrieval_ms: int
    generation_ms: int
    latency_ms: int
    search_queries: list[str] = field(default_factory=list)


def enforce_reply_constraints(answer: str, retrieved_urls: list[str]) -> str:
    """Enforce verbatim OptiBot constraints (<= 5 flat bullets, 1-3 unique `Article URL:` lines)."""
    raw_lines = answer.replace("\r\n", "\n").splitlines()
    body_lines: list[str] = []
    cited_urls: list[str] = []
    in_citation_block = False

    def _record_url(url: str) -> None:
        clean = url.rstrip(".,;!?)]`\"'*_")
        if clean and clean not in cited_urls and len(cited_urls) < 3:
            cited_urls.append(clean)

    for raw_line in raw_lines:
        line = OPENAI_CITE_RE.sub("", raw_line)
        stripped = line.strip()
        if not stripped:
            in_citation_block = False
            if body_lines and body_lines[-1] != "":
                body_lines.append("")
            continue

        if ARTICLE_HEADER_RE.match(stripped):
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

    # Trim dangling short empty section headings left after capping bullets or stripping citations
    def _is_dangling_heading(text: str) -> bool:
        if text == "":
            return True
        plain = text.strip("#* ")
        return bool(HEADING_ONLY_RE.match(text)) and len(plain) <= 60 and not plain.endswith(".")

    while capped and _is_dangling_heading(capped[-1]):
        capped.pop()

    text_body = "\n".join(capped).strip()
    is_refusal = bool(text_body and REFUSAL_RE.search(text_body))
    if not cited_urls and not is_refusal:
        for url in retrieved_urls:
            _record_url(url)
            if len(cited_urls) >= 3:
                break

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


def _dedupe_hits(hits: list[QdrantSearchHit], *, limit: int) -> list[QdrantSearchHit]:
    best_by_key: dict[tuple[str, int, str], QdrantSearchHit] = {}
    for hit in hits:
        key = (hit.article_id, hit.chunk_index, hit.heading_path)
        existing = best_by_key.get(key)
        if existing is None or hit.score > existing.score:
            best_by_key[key] = hit
    ranked = sorted(best_by_key.values(), key=lambda item: item.score, reverse=True)
    return ranked[:limit]


class CustomRagEngine:
    """Tool-calling Self-Hosted RAG: Groq calls `search_kb` -> Qdrant -> Groq synthesizes."""

    def __init__(
        self,
        *,
        qdrant_sink: QdrantSink,
        groq_api_key: str,
        groq_model: str = DEFAULT_GROQ_MODEL,
        top_k: int = 5,
        max_tool_calls: int = 2,
        http_client: httpx.Client | None = None,
    ) -> None:
        if not groq_api_key.strip():
            raise ValueError("GROQ_API_KEY is required for Self-Hosted RAG (Qdrant + Groq) mode.")
        self.qdrant_sink = qdrant_sink
        self.groq_api_key = groq_api_key.strip()
        self.groq_model = groq_model.strip() or DEFAULT_GROQ_MODEL
        self.top_k = max(1, top_k)
        self.max_tool_calls = max(1, max_tool_calls)
        self._http_client = http_client

    def _call_groq(
        self,
        client: httpx.Client,
        messages: list[dict[str, object]],
        *,
        max_completion_tokens: int,
        with_tools: bool,
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": self.groq_model,
            "temperature": 0.1,
            "max_completion_tokens": max_completion_tokens,
            "messages": messages,
        }
        if "gpt-oss" in self.groq_model.lower():
            payload["reasoning_effort"] = "low"
        if with_tools:
            payload["tools"] = [SEARCH_KB_TOOL]
            payload["tool_choice"] = "required"

        max_retries = 2
        for attempt in range(max_retries + 1):
            try:
                resp = client.post(
                    GROQ_CHAT_URL,
                    headers={
                        "Authorization": f"Bearer {self.groq_api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
                if (resp.status_code == 429 or 500 <= resp.status_code < 600) and attempt < max_retries:
                    time.sleep(float(min(2**attempt, 4)))
                    continue
                resp.raise_for_status()
                return dict(resp.json())
            except httpx.TransportError:
                if attempt < max_retries:
                    time.sleep(float(min(2**attempt, 4)))
                    continue
                raise
        raise RuntimeError("Groq chat completion failed after retries.")

    def ask(self, question: str) -> CustomAskResult:
        t_start = time.monotonic()
        retrieval_ms = 0
        generation_ms = 0
        search_queries: list[str] = []
        all_hits: list[QdrantSearchHit] = []

        messages: list[dict[str, object]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]

        owned = self._http_client is None
        client = self._http_client or httpx.Client(timeout=httpx.Timeout(25.0, connect=10.0))
        try:
            # Turn 1: Ask the model to formulate search_kb(query) tool call(s)
            t_gen1 = time.monotonic()
            tool_calls: list[dict[str, object]] = []
            msg1: dict[str, object] = {}
            try:
                turn1 = self._call_groq(
                    client,
                    messages,
                    max_completion_tokens=512,
                    with_tools=True,
                )
                generation_ms += int((time.monotonic() - t_gen1) * 1000)
                choices1 = turn1.get("choices") or []
                msg1 = (choices1[0].get("message") or {}) if choices1 else {}
                tool_calls = list(msg1.get("tool_calls") or [])
            except httpx.HTTPStatusError as exc:
                generation_ms += int((time.monotonic() - t_gen1) * 1000)
                if exc.response.status_code != 400:
                    raise
                # Graceful fallback when Groq returns 400 tool_use_failed on Turn 1
                tool_calls = []

            if tool_calls:
                messages.append(
                    {
                        "role": "assistant",
                        "content": str(msg1.get("content") or ""),
                        "tool_calls": tool_calls,
                    }
                )
                for idx, tc in enumerate(tool_calls):
                    tc_id = str(tc.get("id") or f"call_{idx}")
                    if idx >= self.max_tool_calls:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc_id,
                                "content": "Skipped: maximum search_kb calls per turn reached.",
                            }
                        )
                        continue

                    fn = tc.get("function") or {}
                    raw_args = fn.get("arguments")
                    parsed_args: dict[str, object] = {}
                    if isinstance(raw_args, dict):
                        parsed_args = raw_args
                    elif isinstance(raw_args, str):
                        try:
                            loaded = json.loads(raw_args)
                            if isinstance(loaded, dict):
                                parsed_args = loaded
                        except json.JSONDecodeError:
                            parsed_args = {}
                    query = str(parsed_args.get("query") or "").strip() or question
                    search_queries.append(query)

                    t_ret = time.monotonic()
                    hits = self.qdrant_sink.search(query, top_k=self.top_k)
                    retrieval_ms += int((time.monotonic() - t_ret) * 1000)
                    all_hits.extend(hits)

                    if hits:
                        tool_text = (
                            "Help Center search results for OptiBot (reply in character as the "
                            "OptiSigns customer-support bot — guide and answer using only these "
                            "docs, never claim you perform product actions yourself; use at most "
                            "5 flat bullet points without bracket citation markers, and end with "
                            "1 to 3 unique Article URL: <url> lines):\n\n"
                            f"{_format_context(hits)}"
                        )
                    else:
                        tool_text = "No matching Help Center documentation found for this query."

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "content": tool_text,
                        }
                    )
            else:
                # Defensive fallback if a model ignores tool_choice="required" or fails tool_use
                search_queries.append(question)
                t_ret = time.monotonic()
                all_hits = self.qdrant_sink.search(question, top_k=self.top_k)
                retrieval_ms += int((time.monotonic() - t_ret) * 1000)
                if all_hits:
                    messages[-1] = {
                        "role": "user",
                        "content": (
                            f"User Question: {question}\n\n"
                            "Reply in character as OptiBot using ONLY these Help Center excerpts "
                            "(max 5 flat bullet points, end with 1 to 3 Article URL: <url> lines):\n\n"
                            f"{_format_context(all_hits)}"
                        ),
                    }

            deduped_hits = _dedupe_hits(all_hits, limit=self.top_k)
            if not deduped_hits:
                return CustomAskResult(
                    question=question,
                    answer=(
                        "I couldn't find relevant information in the uploaded Help Center docs "
                        "for that question."
                    ),
                    model=self.groq_model,
                    store_name=f"qdrant://{self.qdrant_sink.collection}",
                    grounding_chunks=[],
                    retrieval_ms=retrieval_ms,
                    generation_ms=generation_ms,
                    latency_ms=int((time.monotonic() - t_start) * 1000),
                    search_queries=search_queries,
                )

            # Turn 2: Synthesize grounded reply from tool outputs (tools omitted -> no loop)
            t_gen2 = time.monotonic()
            turn2 = self._call_groq(
                client,
                messages,
                max_completion_tokens=1024,
                with_tools=False,
            )
            generation_ms += int((time.monotonic() - t_gen2) * 1000)
        finally:
            if owned:
                client.close()

        choices2 = turn2.get("choices") or []
        raw_answer = ""
        if choices2:
            msg2 = choices2[0].get("message") or {}
            raw_answer = str(msg2.get("content") or "").strip()

        answer_text = enforce_reply_constraints(
            raw_answer,
            [hit.article_url for hit in deduped_hits if hit.article_url],
        )

        chunks_payload: list[dict[str, object]] = [
            {
                "title": hit.heading_path or hit.title,
                "uri": hit.article_url,
                "score": round(hit.score, 4),
                "text": hit.text[:240],
            }
            for hit in deduped_hits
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
            search_queries=search_queries,
        )
