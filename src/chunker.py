"""Chunk estimation (Gemini white_space_config) and heading-aware Markdown chunking (Qdrant)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

HEADING_RE = re.compile(r"^(#{2,6})\s+(.+?)\s*$")
TITLE_RE = re.compile(r"^#\s+(.+?)\s*$")
URL_RE = re.compile(r"^Article URL:\s*(\S+)\s*$")


@dataclass(frozen=True)
class MarkdownChunk:
    """Structure-aware chunk produced for self-hosted vector indexing (Qdrant)."""

    chunk_index: int
    heading_path: str
    text: str
    word_count: int


def count_words(text: str) -> int:
    """Count whitespace-delimited tokens matching Gemini white_space_config."""
    return len(text.split())


def estimate_chunks(text: str, max_words: int = 300, overlap_words: int = 50) -> int:
    """Estimate chunk count produced by Gemini white_space_config(max_words, overlap_words).

    Gemini's File Search API does not expose a server-side chunkCount field, so we
    compute the exact sliding-window estimate on the uploaded Markdown text and
    explicitly label it as estimated in logs and documentation.
    """
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words must satisfy 0 <= overlap_words < max_words")

    total_words = count_words(text)
    if total_words == 0:
        return 0
    if total_words <= max_words:
        return 1

    step = max_words - overlap_words
    return 1 + math.ceil((total_words - max_words) / step)


def _split_blocks_preserving_fences(section_text: str) -> list[str]:
    """Split Markdown section into paragraph/code blocks without ever breaking fenced code."""
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False

    for line in section_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            current.append(line)
            continue
        if not in_fence and stripped == "":
            if current:
                block = "\n".join(current).strip()
                if block:
                    blocks.append(block)
                current = []
            continue
        current.append(line)

    if current:
        block = "\n".join(current).strip()
        if block:
            blocks.append(block)
    return blocks


def _split_oversized_text(text: str, max_words: int, overlap_words: int) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    step = max(1, max_words - overlap_words)
    pieces: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + max_words)
        pieces.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += step
    return pieces


def chunk_markdown_by_headings(
    markdown: str,
    *,
    max_words: int = 350,
    overlap_words: int = 50,
) -> list[MarkdownChunk]:
    """Split canonical Markdown along ##/### headings while keeping fenced code blocks intact.

    Each chunk is prefixed with its article title, section heading path, and `Article URL:`
    so self-hosted retrieval retains full document & citation context.
    """
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words must satisfy 0 <= overlap_words < max_words")

    lines = markdown.replace("\r\n", "\n").splitlines()
    title = ""
    article_url = ""
    body_start = 0

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not title:
            m_title = TITLE_RE.match(stripped)
            if m_title:
                title = m_title.group(1).strip()
                body_start = idx + 1
                continue
        if not article_url:
            m_url = URL_RE.match(stripped)
            if m_url:
                article_url = m_url.group(1).strip()
                body_start = idx + 1
                continue
        if stripped:
            break

    # Partition body into (heading_path, raw_section_text) while respecting fenced code blocks
    sections: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    buf: list[str] = []
    in_fence = False

    def _current_path() -> str:
        parts = [title] if title else []
        parts.extend(h for _, h in heading_stack)
        return " > ".join(parts) if parts else "Overview"

    for line in lines[body_start:]:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            buf.append(line)
            continue

        if not in_fence:
            m_head = HEADING_RE.match(stripped)
            if m_head:
                content = "\n".join(buf).strip()
                if content:
                    sections.append((_current_path(), content))
                buf = []
                level = len(m_head.group(1))
                text = m_head.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, text))
                continue

        buf.append(line)

    tail = "\n".join(buf).strip()
    if tail:
        sections.append((_current_path(), tail))

    if not sections and markdown.strip():
        sections.append((title or "Overview", markdown.strip()))

    chunks: list[MarkdownChunk] = []
    for heading_path, section_text in sections:
        header_lines = [f"[{heading_path}]"]
        if article_url:
            header_lines.append(f"Article URL: {article_url}")
        prefix = "\n".join(header_lines) + "\n\n"
        prefix_words = count_words(prefix)
        body_budget = max(40, max_words - prefix_words)

        blocks = _split_blocks_preserving_fences(section_text)
        grouped: list[str] = []
        current_blocks: list[str] = []
        current_words = 0

        for block in blocks:
            b_words = count_words(block)
            if b_words > body_budget:
                if current_blocks:
                    grouped.append("\n\n".join(current_blocks))
                    current_blocks = []
                    current_words = 0
                if block.startswith("```"):
                    # Keep fenced code blocks atomic even if long
                    grouped.append(block)
                else:
                    grouped.extend(_split_oversized_text(block, body_budget, overlap_words))
                continue

            if current_words + b_words > body_budget and current_blocks:
                grouped.append("\n\n".join(current_blocks))
                # Carry trailing word overlap from previous block (skip code fences)
                overlap_seed = ""
                if overlap_words > 0 and not current_blocks[-1].startswith("```"):
                    prev_words = current_blocks[-1].split()
                    overlap_seed = " ".join(prev_words[-overlap_words:])
                current_blocks = [overlap_seed, block] if overlap_seed else [block]
                current_words = count_words("\n\n".join(current_blocks))
            else:
                current_blocks.append(block)
                current_words += b_words

        if current_blocks:
            grouped.append("\n\n".join(current_blocks))

        for body_piece in grouped:
            full_text = prefix + body_piece.strip()
            chunks.append(
                MarkdownChunk(
                    chunk_index=len(chunks),
                    heading_path=heading_path,
                    text=full_text,
                    word_count=count_words(full_text),
                )
            )

    return chunks
