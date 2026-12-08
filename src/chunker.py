"""Client-side chunk count estimator matching Gemini white_space_config."""

from __future__ import annotations

import math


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
