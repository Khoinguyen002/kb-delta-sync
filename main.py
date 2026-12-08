"""CLI entrypoint for one-shot delta sync and grounded sanity queries.

Compatible with all Docker invocation forms:
  docker run --rm -e API_KEY=... <image>
  docker run --rm -e API_KEY=... <image> main.py
  docker run --rm -e API_KEY=... <image> python main.py
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from src.config import Settings, load_settings
from src.sinks.gemini_sink import GeminiFileSearchSink
from src.sync import run_sync

LEADING_ENTRYPOINT_TOKENS = frozenset({"python", "python3", "main.py", "./main.py", "/app/main.py"})


def normalize_cli_args(argv: Sequence[str]) -> list[str]:
    """Strip redundant leading interpreter/script tokens passed via Docker CMD."""
    args = list(argv)
    while args and args[0] in LEADING_ENTRYPOINT_TOKENS:
        args.pop(0)
    return args


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Scrape Help Center articles, convert to clean Markdown, and delta-sync to Gemini File Search.",
    )
    parser.add_argument(
        "--ask",
        type=str,
        default=None,
        help='Run a grounded sanity query against the File Search Store (e.g. "How do I add a YouTube video?").',
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scrape, clean, and classify delta without uploading or mutating remote documents.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Override ARTICLE_LIMIT for this run.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else argv
    parser = build_parser()
    parsed = parser.parse_args(normalize_cli_args(raw_argv))

    try:
        settings = load_settings(require_api_key=True)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    if parsed.limit is not None:
        settings = Settings(
            api_key=settings.api_key,
            gemini_model=settings.gemini_model,
            gemini_store_name=settings.gemini_store_name,
            gemini_store_display_name=settings.gemini_store_display_name,
            kb_base_url=settings.kb_base_url,
            kb_locale=settings.kb_locale,
            article_limit=max(1, parsed.limit),
            chunk_max_words=settings.chunk_max_words,
            chunk_overlap_words=settings.chunk_overlap_words,
            data_dir=settings.data_dir,
            enable_local_chat=settings.enable_local_chat,
            upload_poll_timeout_seconds=settings.upload_poll_timeout_seconds,
        )

    if parsed.ask:
        sink = GeminiFileSearchSink(
            api_key=settings.api_key,
            store_display_name=settings.gemini_store_display_name,
            store_name=settings.gemini_store_name,
            model=settings.gemini_model,
            chunk_max_words=settings.chunk_max_words,
            chunk_overlap_words=settings.chunk_overlap_words,
        )
        res = sink.ask(parsed.ask)
        print("=== GROUNDED ASSISTANT REPLY ===")
        print(f"store:    {res.store_name}")
        print(f"model:    {res.model}")
        print(f"question: {res.question}\n")
        print(res.answer)
        if res.grounding_chunks:
            print(f"\n--- Grounding Chunks Returned: {len(res.grounding_chunks)} ---")
            for idx, chunk in enumerate(res.grounding_chunks[:5], start=1):
                print(f"  [{idx}] {chunk.get('title') or '(chunk)'}")
        return 0

    result = run_sync(settings, dry_run=parsed.dry_run)
    return 0 if result.status in {"success", "dry_run"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
