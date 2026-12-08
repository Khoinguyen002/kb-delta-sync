"""Tests for verbatim system prompt, CLI arg normalization, and DATA_DIR fallback."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from main import normalize_cli_args
from src.config import FALLBACK_DATA_DIR, resolve_writable_data_dir
from src.prompts import SYSTEM_PROMPT


def test_system_prompt_matches_brief_verbatim() -> None:
    expected = (
        "You are OptiBot, the customer-support bot for OptiSigns.com.\n"
        "• Tone: helpful, factual, concise.\n"
        "• Only answer using the uploaded docs.\n"
        "• Max 5 bullet points; else link to the doc.\n"
        '• Cite up to 3 "Article URL:" lines per reply.'
    )
    assert expected == SYSTEM_PROMPT


def test_normalize_cli_args_handles_all_docker_forms() -> None:
    assert normalize_cli_args([]) == []
    assert normalize_cli_args(["main.py"]) == []
    assert normalize_cli_args(["python", "main.py"]) == []
    assert normalize_cli_args(["python3", "/app/main.py", "--dry-run"]) == ["--dry-run"]
    assert normalize_cli_args(["./main.py", "--ask", "How do I add a YouTube video?"]) == [
        "--ask",
        "How do I add a YouTube video?",
    ]


def test_resolve_writable_data_dir_falls_back_to_tmp(tmp_path: Path) -> None:
    unwritable = tmp_path / "readonly"
    with patch.object(Path, "write_text", side_effect=PermissionError("read-only")):
        resolved = resolve_writable_data_dir(unwritable)
    assert resolved == FALLBACK_DATA_DIR
