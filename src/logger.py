"""Structured stdout reporting and flock-safe JSONL run history persistence."""

from __future__ import annotations

import fcntl
import json
import sys
from pathlib import Path
from typing import Any

from src.models import SyncResult


def append_run_log(data_dir: Path, result: SyncResult) -> Path:
    """Append a single SyncResult as JSONL using an exclusive file lock."""
    data_dir.mkdir(parents=True, exist_ok=True)
    log_path = data_dir / "runs.jsonl"
    payload = json.dumps(result.to_dict(), ensure_ascii=False)
    with log_path.open("a", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.write(payload + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    return log_path


def read_run_logs(data_dir: Path, *, limit: int = 100) -> list[dict[str, Any]]:
    """Read recent run records (newest first), skipping blank or malformed lines."""
    log_path = data_dir / "runs.jsonl"
    if not log_path.exists():
        return []

    records: list[dict[str, Any]] = []
    with log_path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
                if isinstance(parsed, dict):
                    records.append(parsed)
            except json.JSONDecodeError:
                continue

    records.reverse()
    return records[:limit]


def print_run_summary(result: SyncResult, *, log_path: Path | None = None) -> None:
    """Always emit human-readable + machine-parseable summary to stdout for `docker logs`."""
    print("=== KB DELTA SYNC RUN SUMMARY ===")
    print(f"run_id:                    {result.run_id}")
    print(f"status:                    {result.status}")
    print(f"store_name:                {result.store_name} ({result.store_display_name})")
    print(f"duration_seconds:          {result.duration_seconds:.2f}s")
    print(
        f"articles:                  scraped={result.articles_scraped}, cleaned={result.articles_cleaned}"
    )
    print(
        f"delta:                     added={result.added}, updated={result.updated}, "
        f"skipped={result.skipped}, failed={result.failed}, duplicates_removed={result.duplicates_removed}"
    )
    print(
        f"uploads:                   files_uploaded={result.files_uploaded}, "
        f"estimated_chunks_embedded={result.estimated_chunks_embedded}"
    )
    print(
        f"remote_store_stats:        active_documents={result.store_active_documents}, "
        f"size_bytes={result.store_size_bytes}"
    )
    if result.qdrant is not None:
        q = result.qdrant
        print(
            f"qdrant_extra_credit:       collection={q.get('collection')}, "
            f"added={q.get('added')}, updated={q.get('updated')}, skipped={q.get('skipped')}, "
            f"failed={q.get('failed')}, chunks_embedded={q.get('chunks_embedded')}, "
            f"points_count={q.get('points_count')}"
        )
    if log_path is not None:
        print(f"log_file:                  {log_path}")
    if result.errors:
        print(f"errors ({len(result.errors)}):", file=sys.stderr)
        for err in result.errors[:10]:
            print(f"  - {err}", file=sys.stderr)
    print(json.dumps(result.to_dict(), ensure_ascii=False))
