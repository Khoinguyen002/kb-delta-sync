"""Read-only daily job logs server and auth-gated assistant demo (Managed vs Self-Hosted RAG).

Public deployments keep ENABLE_LOCAL_CHAT=false by default unless explicitly opted in
behind authentication (e.g. Nginx HTTP Basic Auth) with per-minute rate limiting.
"""

from __future__ import annotations

import html
import json
import logging
import os
import threading
import time
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from app.design_tokens import DESIGN_TOKENS_CSS, GOOGLE_FONTS_LINK
from src.config import load_settings
from src.logger import read_run_logs
from src.prompts import SYSTEM_PROMPT
from src.sinks.custom_rag import DEFAULT_GROQ_MODEL, CustomRagEngine
from src.sinks.gemini_sink import GeminiFileSearchSink
from src.sinks.qdrant_sink import BatchEmbedder, QdrantSink

logger = logging.getLogger(__name__)

# Bespoke geometric Delta-Sync brand mark (layered prism + directional sync pulse)
BRAND_LOGO_SVG = (
    '<svg width="30" height="30" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<defs><linearGradient id="kbBrandGrad" x1="4" y1="4" x2="28" y2="28" gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#22D39B"/><stop offset="100%" stop-color="#11996F"/></linearGradient></defs>'
    '<rect x="1.5" y="1.5" width="29" height="29" rx="9" fill="#182220" stroke="#23483D" stroke-width="1.25"/>'
    '<path d="M16 7.5L23.8 21.5H8.2L16 7.5Z" stroke="url(#kbBrandGrad)" stroke-width="2" stroke-linejoin="round"/>'
    '<path d="M12.6 17.8L16 12.2L19.4 17.8H12.6Z" fill="url(#kbBrandGrad)"/>'
    '<circle cx="23.5" cy="9.5" r="2" fill="#22D39B"/>'
    "</svg>"
)

# Bespoke geometric OptiBot assistant mark (rounded display screen + live signal core)
OPTIBOT_MARK_SVG = (
    '<svg width="30" height="30" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<defs><linearGradient id="obGrad" x1="3" y1="3" x2="29" y2="29" gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#22D39B"/><stop offset="100%" stop-color="#14A375"/></linearGradient></defs>'
    '<rect width="32" height="32" rx="11" fill="url(#obGrad)"/>'
    '<rect x="7" y="9" width="18" height="12.5" rx="3.5" stroke="#0F1715" stroke-width="2" fill="#FFFFFF" fill-opacity="0.94"/>'
    '<path d="M12.5 24.5H19.5" stroke="#0F1715" stroke-width="2" stroke-linecap="round"/>'
    '<circle cx="13.2" cy="15.2" r="1.4" fill="#11996F"/>'
    '<circle cx="18.8" cy="15.2" r="1.4" fill="#11996F"/>'
    "</svg>"
)

# Clean geometric stack icon representing self-hosted vector pipeline
STACK_SVG = (
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<polygon points="12 2 2 7 12 12 22 7 12 2"/>'
    '<polyline points="2 12 12 17 22 12"/>'
    '<polyline points="2 17 12 22 22 17"/></svg>'
)

FAVICON_DATA_URI = "data:image/svg+xml," + quote(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" fill="none">'
    '<rect width="32" height="32" rx="9" fill="#14A375"/>'
    '<path d="M16 7.5L24 22H8L16 7.5Z" stroke="#FFFFFF" stroke-width="2.2" stroke-linejoin="round"/>'
    '<path d="M13 18.2L16 13L19 18.2H13Z" fill="#FFFFFF"/>'
    "</svg>"
)


class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(..., min_length=2, max_length=500)
    mode: Literal["managed", "self_hosted"] = "managed"


def _js_str(value: str) -> str:
    """Safely encode a string as a JavaScript literal inside <script>."""
    return json.dumps(value).replace("</", "<\\/")


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _format_nullable_count(value: Any) -> str:
    if value is None:
        return "—"
    return html.escape(str(value))


def _format_duration(value: Any) -> str:
    if value is None or value == "":
        return "—"
    try:
        return f"{float(value):.2f}s"
    except (TypeError, ValueError):
        return html.escape(str(value))


def _format_qdrant_chunks(qdrant: Any) -> str:
    """Format self-hosted Qdrant chunk stats as '+embedded / total' (or '—' when disabled)."""
    if not isinstance(qdrant, dict):
        return '<span class="muted">—</span>'
    embedded = _safe_int(qdrant.get("chunks_embedded"))
    pts = qdrant.get("points_count")
    emb_cls = "accent" if embedded > 0 else "muted"
    if pts is None:
        return f'<span class="{emb_cls}">+{embedded}</span>'
    return f'<span class="{emb_cls}">+{embedded}</span> <span class="muted">/ {html.escape(str(pts))}</span>'


def _format_bytes(num_bytes: Any) -> str:
    if num_bytes is None:
        return "—"
    try:
        val = int(num_bytes)
    except (TypeError, ValueError):
        return "—"
    if val < 1024:
        return f"{val} B"
    if val < 1024 * 1024:
        return f"{val / 1024:.1f} KB"
    return f"{val / (1024 * 1024):.2f} MB"


def _status_indicator(status: str) -> str:
    safe = html.escape(status or "unknown")
    lower = safe.lower()
    if lower == "success":
        dot_cls = "status-dot"
        label = "Success"
    elif lower in {"partial_failure", "dry_run", "no runs yet"}:
        dot_cls = "status-dot warn"
        label = "No runs yet" if lower == "no runs yet" else safe.replace("_", " ").title()
    else:
        dot_cls = "status-dot error"
        label = safe.replace("_", " ").title()
    return f'<span class="status-meta"><span class="{dot_cls}"></span><span>{label}</span></span>'


def _render_logs_html(runs: list[dict[str, Any]], *, local_chat_enabled: bool) -> str:
    latest = runs[0] if runs else None
    total_runs = len(runs)
    latest_status = str(latest.get("status", "—")) if latest else "No runs yet"
    active_docs = (
        str(latest.get("store_active_documents"))
        if latest and latest.get("store_active_documents") is not None
        else "—"
    )
    latest_delta = (
        f"+{_safe_int(latest.get('added'))} / ~{_safe_int(latest.get('updated'))} / ={_safe_int(latest.get('skipped'))}"
        if latest
        else "—"
    )
    latest_store = html.escape(str(latest.get("store_name", "—"))) if latest else "—"

    rows_html: list[str] = []
    for run in runs:
        ts = html.escape(str(run.get("started_at", "—"))[:19].replace("T", " ") + " UTC")
        failed_val = _safe_int(run.get("failed"))
        rows_html.append(
            "<tr>"
            f'<td class="mono">{ts}</td>'
            f"<td>{_status_indicator(str(run.get('status', 'unknown')))}</td>"
            f'<td class="num accent">+{_safe_int(run.get("added"))}</td>'
            f'<td class="num warn">{_safe_int(run.get("updated"))}</td>'
            f'<td class="num muted">{_safe_int(run.get("skipped"))}</td>'
            f'<td class="num {"err" if failed_val else "muted"}">{failed_val}</td>'
            f'<td class="num">{_safe_int(run.get("files_uploaded"))}</td>'
            f'<td class="num">{_safe_int(run.get("estimated_chunks_embedded"))}</td>'
            f'<td class="num">{_format_qdrant_chunks(run.get("qdrant"))}</td>'
            f'<td class="num">{_format_nullable_count(run.get("store_active_documents"))}</td>'
            f'<td class="num muted">{_format_bytes(run.get("store_size_bytes"))}</td>'
            f'<td class="num muted">{_format_duration(run.get("duration_seconds"))}</td>'
            "</tr>"
        )

    table_body = (
        "\n".join(rows_html)
        if rows_html
        else '<tr><td colspan="12" class="empty">No sync runs logged yet. Run <code>python main.py</code> to execute the first sync.</td></tr>'
    )

    demo_nav = (
        '<a class="nav-link" href="/demo">Assistant Demo</a>' if local_chat_enabled else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>KB Delta Sync — Job Logs</title>
  <link rel="icon" href="{FAVICON_DATA_URI}" />
  {GOOGLE_FONTS_LINK}
  <style>
    {DESIGN_TOKENS_CSS}
    .container {{
      max-width: 1240px;
      margin: 0 auto;
      padding: 28px 24px 48px;
    }}
    .page-head {{
      display: flex;
      flex-wrap: wrap;
      align-items: flex-end;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 22px;
    }}
    .page-title {{
      margin: 0 0 6px;
      font-size: 22px;
      font-weight: 600;
      letter-spacing: -0.02em;
    }}
    .page-sub {{
      margin: 0;
      color: var(--text-secondary);
      font-size: 13.5px;
    }}
    .store-ref {{
      color: var(--text-secondary);
      font-size: 12.5px;
      padding: 7px 12px;
      border-radius: var(--radius-md);
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px;
      margin-bottom: 22px;
    }}
    .kpi-card {{
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-lg);
      padding: 18px 20px;
      box-shadow: var(--shadow-card);
    }}
    .kpi-label {{
      font-size: 11.5px;
      font-weight: 500;
      color: var(--text-secondary);
      margin-bottom: 8px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }}
    .kpi-value {{
      font-size: 23px;
      font-weight: 600;
      color: var(--text-primary);
      letter-spacing: -0.02em;
    }}
    .kpi-meta {{
      margin-top: 6px;
      font-size: 12px;
      color: var(--text-muted);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }}
    .panel {{
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-xl);
      box-shadow: var(--shadow-card);
      overflow: hidden;
    }}
    .panel-header {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 15px 20px;
      border-bottom: 1px solid var(--border-subtle);
      background: var(--bg-header);
    }}
    .panel-title {{
      font-weight: 600;
      font-size: 14px;
    }}
    .table-wrap {{
      overflow-x: auto;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      text-align: left;
    }}
    th {{
      padding: 11px 11px;
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.045em;
      color: var(--text-secondary);
      border-bottom: 1px solid var(--border-subtle);
      background: var(--bg-surface);
      white-space: nowrap;
    }}
    td {{
      padding: 13px 11px;
      border-bottom: 1px solid rgba(45, 52, 64, 0.65);
      color: var(--text-body);
      white-space: nowrap;
    }}
    tbody tr:hover {{
      background: var(--bg-surface-elevated);
    }}
    tbody tr:last-child td {{
      border-bottom: none;
    }}
    .num {{
      text-align: right;
      font-variant-numeric: tabular-nums;
      font-family: var(--font-mono);
      font-size: 12.5px;
    }}
    .accent {{ color: var(--accent-link); font-weight: 600; }}
    .warn {{ color: var(--status-warn); }}
    .err {{ color: var(--status-error); font-weight: 600; }}
    .muted {{ color: var(--text-secondary); }}
    .empty {{
      text-align: center;
      padding: 36px 16px;
      color: var(--text-secondary);
      white-space: normal;
    }}
    .footnote {{
      margin-top: 14px;
      font-size: 12px;
      color: var(--text-muted);
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 10px;
    }}
  </style>
</head>
<body>
  <header class="topbar">
    <div style="display:flex; align-items:center; gap:28px;">
      <div class="brand">
        <span class="brand-mark">{BRAND_LOGO_SVG}</span>
        <span>KB Delta Sync</span>
      </div>
      <nav class="nav-links">
        <a class="nav-link active" href="/logs">Daily Job Logs</a>
        {demo_nav}
      </nav>
    </div>
  </header>

  <main class="container">
    <div class="page-head">
      <div>
        <h1 class="page-title">Daily Knowledge Base Delta Sync Logs</h1>
        <p class="page-sub">Stateless hash-based incremental indexing into Google Gemini File Search Store.</p>
      </div>
      <div class="store-ref mono">Store: {latest_store}</div>
    </div>

    <section class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Total Logged Runs</div>
        <div class="kpi-value">{total_runs}</div>
        <div class="kpi-meta">Daily schedule (02:00 UTC)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Latest Run Status</div>
        <div class="kpi-value" style="font-size:16px; padding-top:5px;">{_status_indicator(latest_status)}</div>
        <div class="kpi-meta">Hash-based deduplication enabled</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Latest Delta (+ / ~ / =)</div>
        <div class="kpi-value mono" style="font-size:19px;">{html.escape(latest_delta)}</div>
        <div class="kpi-meta">Added / Updated / Skipped</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Active Store Docs</div>
        <div class="kpi-value">{html.escape(active_docs)}</div>
        <div class="kpi-meta">Gemini white_space_config (300/50 words)</div>
      </div>
    </section>

    <section class="panel">
      <div class="panel-header">
        <span class="panel-title">Run History (Newest First)</span>
        <a class="mono" href="/api/logs" style="font-size:12px;">GET /api/logs</a>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Started (UTC)</th>
              <th>Status</th>
              <th class="num">Added</th>
              <th class="num">Updated</th>
              <th class="num">Skipped</th>
              <th class="num">Failed</th>
              <th class="num">Uploaded</th>
              <th class="num">Est. Chunks*</th>
              <th class="num">Qdrant Chunks†</th>
              <th class="num">Store Active</th>
              <th class="num">Store Size</th>
              <th class="num">Duration</th>
            </tr>
          </thead>
          <tbody>
            {table_body}
          </tbody>
        </table>
      </div>
    </section>

    <div class="footnote">
      <span>* Est. Chunks (Gemini) is estimated client-side (300/50 whitespace words) because Gemini API does not expose server chunkCount. † Qdrant Chunks shows +embedded / total points from self-hosted heading-aware chunking (350/50 words).</span>
      <span>Endpoint: <a href="/health">/health</a></span>
    </div>
  </main>
</body>
</html>"""


def _render_demo_html(
    store_display_name: str,
    gemini_model: str,
    *,
    self_hosted_enabled: bool,
    groq_model: str,
    qdrant_collection: str,
    self_hosted_embedder_label: str,
) -> str:
    safe_store = html.escape(store_display_name)
    safe_gemini_model = html.escape(gemini_model)
    safe_prompt = html.escape(SYSTEM_PROMPT)
    js_bot_avatar = _js_str(OPTIBOT_MARK_SVG)
    js_store = _js_str(store_display_name)
    js_gemini_model = _js_str(gemini_model)
    js_groq_model = _js_str(groq_model)
    js_qdrant_collection = _js_str(f"qdrant://{qdrant_collection}")
    js_embedder = _js_str(self_hosted_embedder_label)
    sh_disabled_attr = (
        ""
        if self_hosted_enabled
        else ' disabled title="Configure QDRANT_URL, GROQ_API_KEY, and embedding credentials to enable Self-Hosted RAG mode"'
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>OptiBot — Managed vs Self-Hosted RAG Demo</title>
  <link rel="icon" href="{FAVICON_DATA_URI}" />
  {GOOGLE_FONTS_LINK}
  <style>
    {DESIGN_TOKENS_CSS}
    .banner {{
      background: var(--bg-banner);
      border-bottom: 1px solid rgba(25, 184, 133, 0.22);
      padding: 8px 24px;
      font-size: 12.5px;
      color: var(--text-primary);
      display: flex;
      align-items: center;
      justify-content: center;
      text-align: center;
    }}
    .layout {{
      max-width: 1140px;
      margin: 0 auto;
      padding: 28px 24px 48px;
      display: grid;
      grid-template-columns: minmax(290px, 365px) minmax(0, 1fr);
      gap: 24px;
      align-items: start;
    }}
    @media (max-width: 860px) {{
      .layout {{ grid-template-columns: 1fr; }}
    }}
    .info-card {{
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-xl);
      padding: 22px;
      box-shadow: var(--shadow-card);
    }}
    .info-title {{
      margin: 0 0 8px;
      font-size: 16px;
      font-weight: 600;
      letter-spacing: -0.015em;
    }}
    .info-copy {{
      margin: 0 0 16px;
      font-size: 13px;
      color: var(--text-secondary);
      line-height: 1.55;
    }}
    .meta-row {{
      display: flex;
      justify-content: space-between;
      gap: 12px;
      padding: 9px 0;
      border-top: 1px solid var(--border-subtle);
      font-size: 12.5px;
    }}
    .meta-label {{ color: var(--text-secondary); flex-shrink: 0; }}
    .meta-val {{ color: var(--text-primary); text-align: right; overflow-wrap: anywhere; word-break: normal; }}
    .prompt-box {{
      margin-top: 10px;
      padding: 13px 14px;
      border-radius: var(--radius-md);
      background: var(--bg-canvas);
      border: 1px solid var(--border-subtle);
      font-family: var(--font-mono);
      font-size: 11.5px;
      color: var(--text-secondary);
      white-space: pre-wrap;
      line-height: 1.55;
    }}
    .chat-panel {{
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-xl);
      box-shadow: var(--shadow-panel);
      display: flex;
      flex-direction: column;
      min-height: 550px;
      max-height: 84vh;
      overflow: hidden;
    }}
    .chat-header {{
      background: var(--bg-header);
      border-bottom: 1px solid var(--border-subtle);
      padding: 14px 20px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 12px;
    }}
    .chat-title-group {{
      display: flex;
      align-items: center;
      gap: 11px;
    }}
    .bot-avatar {{
      width: 30px;
      height: 30px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
    }}
    .chat-name {{
      font-weight: 600;
      font-size: 15px;
      color: var(--text-primary);
      letter-spacing: -0.01em;
    }}
    .chat-sub {{
      font-size: 12px;
      color: var(--text-secondary);
    }}
    /* Token Studio pill segmented mode toggle */
    .mode-switch {{
      display: inline-flex;
      align-items: center;
      background: var(--bg-canvas);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-pill);
      padding: 3px;
      gap: 2px;
    }}
    .mode-btn {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      border: none;
      background: transparent;
      color: var(--text-secondary);
      font-family: var(--font-sans);
      font-size: 12.5px;
      font-weight: 500;
      padding: 6px 13px;
      border-radius: var(--radius-pill);
      cursor: pointer;
      transition: background 0.16s ease, color 0.16s ease;
    }}
    .mode-btn:hover:not(:disabled):not(.active) {{
      color: var(--text-primary);
    }}
    .mode-btn.active {{
      background: var(--bg-surface-elevated);
      color: var(--text-primary);
      font-weight: 600;
    }}
    .mode-btn.self-hosted.active {{
      background: var(--accent-primary);
      color: var(--text-on-accent);
    }}
    .mode-btn:disabled {{
      opacity: 0.4;
      cursor: not-allowed;
    }}
    .messages {{
      flex: 1;
      overflow-y: auto;
      padding: 20px;
      display: flex;
      flex-direction: column;
      gap: 18px;
    }}
    .msg-user-wrap {{
      display: flex;
      flex-direction: column;
      align-items: flex-end;
      gap: 5px;
    }}
    .msg-user {{
      background: var(--accent-primary);
      color: var(--text-on-accent);
      padding: 11px 18px;
      border-radius: 20px 20px 6px 20px;
      max-width: 82%;
      font-size: 14px;
      font-weight: 500;
      line-height: 1.45;
      box-shadow: 0 4px 14px rgba(25, 184, 133, 0.22);
    }}
    .msg-bot-wrap {{
      display: flex;
      align-items: flex-start;
      gap: 12px;
      max-width: 94%;
    }}
    .msg-bot-body {{
      flex: 1;
      min-width: 0;
    }}
    .msg-bot-bubble {{
      background: var(--bg-surface-elevated);
      border: 1px solid var(--border-subtle);
      border-radius: 20px 20px 20px 6px;
      padding: 15px 18px;
      color: var(--text-body);
      font-size: 13.75px;
      line-height: 1.62;
    }}
    .msg-bot-bubble p {{
      margin: 0 0 8px;
    }}
    .msg-bot-bubble p:last-child {{
      margin-bottom: 0;
    }}
    .msg-bot-bubble ul {{
      margin: 6px 0 10px;
      padding-left: 18px;
    }}
    .msg-bot-bubble li {{
      margin-bottom: 6px;
    }}
    .citation-row {{
      margin-top: 10px;
      padding: 10px 13px;
      border-radius: 12px;
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      font-size: 12.5px;
      word-break: break-word;
    }}
    .msg-meta-line {{
      margin-top: 6px;
      padding-left: 4px;
      font-size: 11.5px;
      color: var(--text-muted);
      display: flex;
      align-items: center;
      flex-wrap: wrap;
      gap: 6px;
    }}
    /* Bot-side shimmer loading skeleton */
    @keyframes shimmerSweep {{
      0% {{ background-position: -220% 0; }}
      100% {{ background-position: 220% 0; }}
    }}
    .shimmer-bubble {{
      background: var(--bg-surface-elevated);
      border: 1px solid var(--border-subtle);
      border-radius: 20px 20px 20px 6px;
      padding: 16px 18px;
      display: flex;
      flex-direction: column;
      gap: 10px;
      min-width: 280px;
    }}
    .shimmer-label {{
      font-size: 12.5px;
      font-weight: 500;
      background: linear-gradient(
        90deg,
        var(--text-secondary) 0%,
        var(--accent-link) 45%,
        var(--text-primary) 55%,
        var(--text-secondary) 100%
      );
      background-size: 220% 100%;
      -webkit-background-clip: text;
      background-clip: text;
      color: transparent;
      animation: shimmerSweep 1.6s ease-in-out infinite;
    }}
    .shimmer-bar {{
      height: 10px;
      border-radius: var(--radius-pill);
      background: linear-gradient(
        90deg,
        var(--color-charcoal-750) 20%,
        rgba(34, 211, 155, 0.16) 50%,
        var(--color-charcoal-750) 80%
      );
      background-size: 220% 100%;
      animation: shimmerSweep 1.5s ease-in-out infinite;
    }}
    .shimmer-bar.w1 {{ width: 92%; }}
    .shimmer-bar.w2 {{ width: 76%; animation-delay: 0.12s; }}
    .shimmer-bar.w3 {{ width: 54%; animation-delay: 0.24s; }}
    .quick-chips {{
      padding: 0 20px 14px;
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }}
    .chip {{
      background: var(--bg-surface-elevated);
      border: 1px solid var(--border-subtle);
      color: var(--text-body);
      border-radius: var(--radius-pill);
      padding: 8px 15px;
      font-family: var(--font-sans);
      font-size: 12.5px;
      font-weight: 500;
      cursor: pointer;
      transition: border-color 0.15s ease, background 0.15s ease, transform 0.1s ease;
    }}
    .chip:hover {{
      border-color: var(--border-strong);
      background: var(--bg-surface-hover);
      color: var(--text-primary);
    }}
    .chip:active {{
      transform: scale(0.98);
    }}
    .composer {{
      border-top: 1px solid var(--border-subtle);
      padding: 14px 18px 16px;
      background: var(--bg-header);
    }}
    .composer-box {{
      display: flex;
      align-items: center;
      gap: 10px;
      background: var(--bg-canvas);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-lg);
      padding: 7px 8px 7px 16px;
      transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }}
    .composer-box:focus-within {{
      border-color: var(--border-focus);
      box-shadow: 0 0 0 3px rgba(25, 184, 133, 0.14);
    }}
    .composer-input {{
      flex: 1;
      background: transparent;
      border: none;
      outline: none;
      color: var(--text-primary);
      font-family: var(--font-sans);
      font-size: 14px;
    }}
    .composer-input::placeholder {{
      color: var(--text-muted);
    }}
    .send-btn {{
      background: var(--accent-primary);
      border: none;
      color: var(--text-on-accent);
      border-radius: var(--radius-pill);
      padding: 9px 18px;
      font-family: var(--font-sans);
      font-weight: 600;
      font-size: 13px;
      cursor: pointer;
      transition: background 0.15s ease, transform 0.1s ease, opacity 0.15s ease;
    }}
    .send-btn:hover:not(:disabled) {{
      background: var(--accent-primary-hover);
    }}
    .send-btn:active:not(:disabled) {{
      transform: scale(0.97);
    }}
    .send-btn:disabled {{
      opacity: 0.45;
      cursor: not-allowed;
    }}
  </style>
</head>
<body>
  <div class="banner">
    <span>Auth-protected test console comparing Managed Gemini File Search with an equivalent Self-Hosted RAG pipeline (Qdrant + Groq).</span>
  </div>
  <header class="topbar">
    <div style="display:flex; align-items:center; gap:28px;">
      <div class="brand">
        <span class="brand-mark">{BRAND_LOGO_SVG}</span>
        <span>KB Delta Sync</span>
      </div>
      <nav class="nav-links">
        <a class="nav-link" href="/logs">Daily Job Logs</a>
        <a class="nav-link active" href="/demo">Assistant Demo</a>
      </nav>
    </div>
  </header>

  <main class="layout">
    <aside class="info-card">
      <h2 class="info-title">RAG Pipeline Context</h2>
      <p class="info-copy" id="context-desc">
        Google AI Studio's web UI does not expose API-created <code>FileSearchStore</code> resources. Switch between <strong>Managed</strong> (Gemini File Search) and <strong>Self-Hosted</strong> (custom Python chunker + Qdrant + Groq) to compare both retrieval architectures side by side.
      </p>
      <div class="meta-row">
        <span class="meta-label">Architecture</span>
        <span class="meta-val mono" id="backend-val">Managed (Gemini File Search)</span>
      </div>
      <div class="meta-row">
        <span class="meta-label">Store / Collection</span>
        <span class="meta-val mono" id="store-id-val">{safe_store}</span>
      </div>
      <div class="meta-row">
        <span class="meta-label">Model</span>
        <span class="meta-val mono" id="model-val">{safe_gemini_model}</span>
      </div>
      <div class="meta-row">
        <span class="meta-label">Chunking Strategy</span>
        <span class="meta-val mono" id="chunk-val">300 words / 50 overlap</span>
      </div>
      <div class="meta-row">
        <span class="meta-label">Embeddings</span>
        <span class="meta-val mono" id="embed-val">Managed (Gemini)</span>
      </div>
      <div style="margin-top:14px; font-size:12px; color:var(--text-secondary); font-weight:600;">
        Verbatim System Prompt
      </div>
      <div class="prompt-box">{safe_prompt}</div>
    </aside>

    <section class="chat-panel">
      <div class="chat-header">
        <div class="chat-title-group">
          <span class="bot-avatar">{OPTIBOT_MARK_SVG}</span>
          <div>
            <div class="chat-name">OptiBot</div>
            <div class="chat-sub" id="chat-sub">Managed Gemini File Search Store (API-synced Help Center docs)</div>
          </div>
        </div>
        <div class="mode-switch" role="group" aria-label="RAG architecture mode">
          <button class="mode-btn active" type="button" id="mode-managed" data-mode="managed">Managed</button>
          <button class="mode-btn self-hosted" type="button" id="mode-self-hosted" data-mode="self_hosted"{sh_disabled_attr}>{STACK_SVG}<span>Self-Hosted</span></button>
        </div>
      </div>

      <div class="messages" id="messages">
        <div class="msg-bot-wrap" id="welcome-msg">
          <span class="bot-avatar">{OPTIBOT_MARK_SVG}</span>
          <div class="msg-bot-body">
            <div class="msg-bot-bubble">
              <p>Hi! Ask me a question about OptiSigns and I answer from the API-synced docs with Article URL citations. Switch between <strong>Managed</strong> and <strong>Self-Hosted</strong> to inspect both RAG architectures.</p>
            </div>
          </div>
        </div>
      </div>

      <div class="quick-chips">
        <button class="chip" type="button" data-q="How do I add a YouTube video?">How do I add a YouTube video?</button>
        <button class="chip" type="button" data-q="How do I set up and pair a screen?">How do I set up and pair a screen?</button>
      </div>

      <form class="composer" id="ask-form">
        <div class="composer-box">
          <input
            class="composer-input"
            id="question-input"
            type="text"
            minlength="2"
            maxlength="500"
            aria-label="Ask a question about OptiSigns"
            placeholder="Ask me anything..."
            autocomplete="off"
            required
          />
          <button class="send-btn" id="send-btn" type="submit">Send</button>
        </div>
      </form>
    </section>
  </main>

  <script>
    const form = document.getElementById("ask-form");
    const input = document.getElementById("question-input");
    const sendBtn = document.getElementById("send-btn");
    const messagesEl = document.getElementById("messages");
    const backendVal = document.getElementById("backend-val");
    const storeIdEl = document.getElementById("store-id-val");
    const modelVal = document.getElementById("model-val");
    const chunkVal = document.getElementById("chunk-val");
    const embedVal = document.getElementById("embed-val");
    const chatSub = document.getElementById("chat-sub");
    const modeManagedBtn = document.getElementById("mode-managed");
    const modeSelfHostedBtn = document.getElementById("mode-self-hosted");

    const BOT_AVATAR_HTML = {js_bot_avatar};
    const GEMINI_STORE_DISPLAY = {js_store};
    const GEMINI_MODEL = {js_gemini_model};
    const GROQ_MODEL = {js_groq_model};
    const QDRANT_COLLECTION = {js_qdrant_collection};
    const SELF_HOSTED_EMBEDDER = {js_embedder};

    let activeMode = "managed";
    let resolvedGeminiStore = GEMINI_STORE_DISPLAY;

    function setMode(mode) {{
      if (mode === "self_hosted" && modeSelfHostedBtn.disabled) return;
      activeMode = mode;
      modeManagedBtn.classList.toggle("active", mode === "managed");
      modeSelfHostedBtn.classList.toggle("active", mode === "self_hosted");
      if (mode === "self_hosted") {{
        backendVal.textContent = "Self-Hosted (Qdrant + Groq)";
        storeIdEl.textContent = QDRANT_COLLECTION;
        modelVal.textContent = GROQ_MODEL;
        chunkVal.textContent = "Heading-aware (max 350w / 50w)";
        embedVal.textContent = SELF_HOSTED_EMBEDDER;
        chatSub.textContent = "Tool-calling self-hosted RAG: search_kb → Qdrant → Groq";
      }} else {{
        backendVal.textContent = "Managed (Gemini File Search)";
        storeIdEl.textContent = resolvedGeminiStore;
        modelVal.textContent = GEMINI_MODEL;
        chunkVal.textContent = "300 words / 50 overlap";
        embedVal.textContent = "Managed (Gemini)";
        chatSub.textContent = "Managed Gemini File Search Store (API-synced Help Center docs)";
      }}
    }}

    modeManagedBtn.addEventListener("click", () => setMode("managed"));
    modeSelfHostedBtn.addEventListener("click", () => setMode("self_hosted"));

    function formatTime(isoStr) {{
      const d = isoStr ? new Date(isoStr) : new Date();
      return d.toLocaleTimeString([], {{ hour: "2-digit", minute: "2-digit" }});
    }}

    function formatLatency(ms) {{
      if (typeof ms !== "number" || Number.isNaN(ms)) return "";
      return ms >= 1000 ? `${{(ms / 1000).toFixed(2)}}s` : `${{ms}}ms`;
    }}

    function appendInlineText(parent, text) {{
      // Safe inline renderer supporting **bold**, [label](url), and bare https:// links without innerHTML.
      const tokenRegex = /([*]{{2}}[^*]+[*]{{2}}|\\[[^\\]]+\\]\\(https?:\\/\\/[^)\\s]+\\)|https?:\\/\\/[^\\s)<>]+)/g;
      let lastIndex = 0;
      let match;
      while ((match = tokenRegex.exec(text)) !== null) {{
        if (match.index > lastIndex) {{
          parent.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
        }}
        const tok = match[0];
        if (tok.startsWith("**") && tok.endsWith("**")) {{
          const strong = document.createElement("strong");
          strong.textContent = tok.slice(2, -2);
          parent.appendChild(strong);
        }} else if (tok.startsWith("[")) {{
          const m = tok.match(/^\\[([^\\]]+)\\]\\((https?:\\/\\/[^)\\s]+)\\)$/);
          if (m) {{
            const a = document.createElement("a");
            a.href = m[2];
            a.target = "_blank";
            a.rel = "noopener noreferrer";
            a.textContent = m[1];
            parent.appendChild(a);
          }} else {{
            parent.appendChild(document.createTextNode(tok));
          }}
        }} else {{
          const cleanUrl = tok.replace(/[.,;!?]+$/, "");
          const trailing = tok.slice(cleanUrl.length);
          const a = document.createElement("a");
          a.href = cleanUrl;
          a.target = "_blank";
          a.rel = "noopener noreferrer";
          a.textContent = cleanUrl;
          parent.appendChild(a);
          if (trailing) parent.appendChild(document.createTextNode(trailing));
        }}
        lastIndex = tokenRegex.lastIndex;
      }}
      if (lastIndex < text.length) {{
        parent.appendChild(document.createTextNode(text.slice(lastIndex)));
      }}
    }}

    function renderAnswerDom(container, answerText) {{
      const lines = answerText.split(/\\r?\\n/);
      let activeList = null;
      for (let i = 0; i < lines.length; i++) {{
        const line = lines[i].trim();
        if (!line) {{
          activeList = null;
          continue;
        }}
        if (/^Article URL:/i.test(line)) {{
          activeList = null;
          let fullLine = line;
          if (/^Article URL:\\s*$/i.test(line)) {{
            let j = i + 1;
            while (j < lines.length && !lines[j].trim()) j++;
            if (j < lines.length) {{
              const candidate = lines[j].trim().replace(/^[-*•]\\s+/, "");
              if (/^https?:\\/\\//i.test(candidate)) {{
                fullLine = `${{line}} ${{candidate}}`;
                i = j;
              }}
            }}
          }}
          const cite = document.createElement("div");
          cite.className = "citation-row";
          appendInlineText(cite, fullLine);
          container.appendChild(cite);
          continue;
        }}
        if (/^[-*•]\\s+/.test(line)) {{
          if (!activeList) {{
            activeList = document.createElement("ul");
            container.appendChild(activeList);
          }}
          const li = document.createElement("li");
          appendInlineText(li, line.replace(/^[-*•]\\s+/, ""));
          activeList.appendChild(li);
          continue;
        }}
        activeList = null;
        const p = document.createElement("p");
        appendInlineText(p, line);
        container.appendChild(p);
      }}
    }}

    function appendUserMessage(text) {{
      const welcome = document.getElementById("welcome-msg");
      if (welcome) welcome.remove();
      const wrap = document.createElement("div");
      wrap.className = "msg-user-wrap";
      const bubble = document.createElement("div");
      bubble.className = "msg-user";
      bubble.textContent = text;
      const time = document.createElement("div");
      time.className = "msg-meta-line";
      time.textContent = formatTime();
      wrap.append(bubble, time);
      messagesEl.appendChild(wrap);
      messagesEl.scrollTop = messagesEl.scrollHeight;
    }}

    function appendBotShimmer(mode) {{
      const wrap = document.createElement("div");
      wrap.className = "msg-bot-wrap";
      wrap.setAttribute("aria-busy", "true");

      const avatar = document.createElement("span");
      avatar.className = "bot-avatar";
      avatar.innerHTML = BOT_AVATAR_HTML;

      const body = document.createElement("div");
      body.className = "msg-bot-body";

      const shimmer = document.createElement("div");
      shimmer.className = "shimmer-bubble";

      const label = document.createElement("div");
      label.className = "shimmer-label";
      label.textContent =
        mode === "self_hosted"
          ? "Embedding query, searching Qdrant & synthesizing via Groq..."
          : "Searching Gemini File Search Store & generating reply...";

      const b1 = document.createElement("div");
      b1.className = "shimmer-bar w1";
      const b2 = document.createElement("div");
      b2.className = "shimmer-bar w2";
      const b3 = document.createElement("div");
      b3.className = "shimmer-bar w3";

      shimmer.append(label, b1, b2, b3);
      body.appendChild(shimmer);
      wrap.append(avatar, body);
      messagesEl.appendChild(wrap);
      messagesEl.scrollTop = messagesEl.scrollHeight;
      return wrap;
    }}

    function buildBotMessage(data) {{
      const wrap = document.createElement("div");
      wrap.className = "msg-bot-wrap";

      const avatar = document.createElement("span");
      avatar.className = "bot-avatar";
      avatar.innerHTML = BOT_AVATAR_HTML;

      const body = document.createElement("div");
      body.className = "msg-bot-body";

      const bubble = document.createElement("div");
      bubble.className = "msg-bot-bubble";
      renderAnswerDom(bubble, data.answer || "(Empty response)");
      body.appendChild(bubble);

      const metaLine = document.createElement("div");
      metaLine.className = "msg-meta-line";
      const parts = [];
      if (data.mode === "self_hosted") {{
        parts.push("Self-Hosted (Qdrant + Groq)");
        if (Array.isArray(data.search_queries) && data.search_queries.length > 0) {{
          const firstQ = String(data.search_queries[0] || "").trim();
          if (firstQ) {{
            const shortQ = firstQ.length > 42 ? firstQ.slice(0, 41) + "…" : firstQ;
            parts.push(`search_kb("${{shortQ}}")`);
          }}
        }}
      }} else if (data.mode === "managed") {{
        parts.push("Managed (Gemini File Search)");
      }}
      if (Array.isArray(data.grounding_chunks) && data.grounding_chunks.length > 0) {{
        const topScore = data.grounding_chunks[0] && typeof data.grounding_chunks[0].score === "number"
          ? ` (top ${{data.grounding_chunks[0].score.toFixed(2)}})`
          : "";
        parts.push(`${{data.grounding_chunks.length}} chunks${{topScore}}`);
      }}
      const lat = formatLatency(data.latency_ms);
      if (lat) parts.push(lat);
      parts.push(formatTime(data.timestamp));
      metaLine.textContent = parts.join(" · ");
      body.appendChild(metaLine);

      wrap.append(avatar, body);
      return wrap;
    }}

    async function sendQuestion(question) {{
      const reqMode = activeMode;
      appendUserMessage(question);
      const shimmerEl = appendBotShimmer(reqMode);
      input.value = "";
      sendBtn.disabled = true;

      try {{
        const res = await fetch("/api/ask", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ question, mode: reqMode }}),
        }});
        const rawBody = await res.text();
        let data = null;
        try {{
          data = JSON.parse(rawBody);
        }} catch {{
          throw new Error(`HTTP ${{res.status}} — upstream timeout or non-JSON response`);
        }}
        if (!res.ok) {{
          const detail = Array.isArray(data.detail)
            ? data.detail.map((item) => item.msg || JSON.stringify(item)).join("; ")
            : data.detail;
          throw new Error(detail || `HTTP ${{res.status}}`);
        }}
        if (reqMode === "managed" && data.store_name) {{
          resolvedGeminiStore = data.store_name;
          if (activeMode === "managed") storeIdEl.textContent = data.store_name;
        }}
        shimmerEl.replaceWith(buildBotMessage(data));
      }} catch (err) {{
        shimmerEl.replaceWith(buildBotMessage({{
          answer: `Error querying assistant: ${{err.message}}`,
          grounding_chunks: [],
        }}));
      }} finally {{
        sendBtn.disabled = false;
        messagesEl.scrollTop = messagesEl.scrollHeight;
        input.focus();
      }}
    }}

    form.addEventListener("submit", (e) => {{
      e.preventDefault();
      const q = input.value.trim();
      if (q && !sendBtn.disabled) sendQuestion(q);
    }});

    document.querySelectorAll(".chip").forEach((btn) => {{
      btn.addEventListener("click", () => {{
        const q = btn.getAttribute("data-q");
        if (q && !sendBtn.disabled) sendQuestion(q);
      }});
    }});
  </script>
</body>
</html>"""


def create_app(
    *,
    data_dir: Path | None = None,
    enable_local_chat: bool | None = None,
    sink: GeminiFileSearchSink | None = None,
    custom_rag_engine: CustomRagEngine | None = None,
) -> FastAPI:
    """Create the FastAPI application for job logs and auth-gated assistant demo."""
    load_dotenv()

    resolved_data_dir = data_dir or Path(os.getenv("DATA_DIR", "./data"))
    if enable_local_chat is None:
        chat_enabled = os.getenv("ENABLE_LOCAL_CHAT", "false").strip().lower() in {
            "1",
            "true",
            "yes",
        }
    else:
        chat_enabled = enable_local_chat

    store_display_name = (
        os.getenv("GEMINI_STORE_NAME")
        or os.getenv("GEMINI_STORE_DISPLAY_NAME")
        or "kb-delta-sync-store"
    ).strip()
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    groq_model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip()
    qdrant_collection = os.getenv("QDRANT_COLLECTION", "kb_articles").strip()
    embedding_provider = os.getenv("EMBEDDING_PROVIDER", "gemini").strip().lower()
    if embedding_provider == "openrouter":
        or_model = (
            os.getenv("OPENROUTER_EMBEDDING_MODEL")
            or os.getenv("EMBEDDING_MODEL")
            or "openai/text-embedding-3-small"
        ).strip()
        short_or = or_model.split("/")[-1]
        self_hosted_embedder_label = f"{short_or} (1536d)"
        has_embed_key = bool((os.getenv("OPENROUTER_API_KEY") or "").strip())
    else:
        gem_embed_model = (os.getenv("EMBEDDING_MODEL") or "gemini-embedding-001").strip()
        self_hosted_embedder_label = f"{gem_embed_model} (768d)"
        has_embed_key = bool(
            (os.getenv("GEMINI_API_KEY") or os.getenv("API_KEY") or "").strip()
        )
    self_hosted_configured = custom_rag_engine is not None or bool(
        (os.getenv("QDRANT_URL") or "").strip()
        and (os.getenv("GROQ_API_KEY") or "").strip()
        and has_embed_key
    )

    cached_sink: dict[str, GeminiFileSearchSink | None] = {"instance": sink}
    cached_custom_rag: dict[str, CustomRagEngine | None] = {"instance": custom_rag_engine}
    owned_custom_rag = {"created": False}
    state_lock = threading.Lock()
    ask_timestamps: deque[float] = deque()
    ask_rate_limit = max(1, int(os.getenv("ASK_RATE_LIMIT_PER_MIN", "20")))

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if owned_custom_rag["created"] and cached_custom_rag["instance"] is not None:
                cached_custom_rag["instance"].qdrant_sink.close()

    app = FastAPI(title="KB Delta Sync Logs", docs_url=None, redoc_url=None, lifespan=lifespan)

    def _get_sink() -> GeminiFileSearchSink:
        with state_lock:
            if cached_sink["instance"] is None:
                settings = load_settings(require_api_key=True, require_writable_data_dir=False)
                cached_sink["instance"] = GeminiFileSearchSink(
                    api_key=settings.api_key,
                    store_display_name=settings.gemini_store_display_name,
                    store_name=settings.gemini_store_name,
                    model=settings.gemini_model,
                    chunk_max_words=settings.chunk_max_words,
                    chunk_overlap_words=settings.chunk_overlap_words,
                )
            return cached_sink["instance"]

    def _get_custom_rag_engine() -> CustomRagEngine:
        with state_lock:
            if cached_custom_rag["instance"] is None:
                settings = load_settings(require_api_key=False, require_writable_data_dir=False)
                if not settings.qdrant_url or not settings.groq_api_key:
                    raise HTTPException(
                        status_code=503,
                        detail="Self-Hosted RAG mode requires QDRANT_URL and GROQ_API_KEY.",
                    )
                if settings.embedding_provider == "gemini" and not settings.api_key:
                    raise HTTPException(
                        status_code=503,
                        detail="Self-Hosted RAG mode requires GEMINI_API_KEY for Gemini query embeddings.",
                    )
                if settings.embedding_provider == "openrouter" and not settings.openrouter_api_key:
                    raise HTTPException(
                        status_code=503,
                        detail="Self-Hosted RAG mode requires OPENROUTER_API_KEY for OpenRouter query embeddings.",
                    )
                embedder = BatchEmbedder(
                    provider=settings.embedding_provider,
                    gemini_api_key=settings.api_key,
                    openrouter_api_key=settings.openrouter_api_key or "",
                    model=settings.embedding_model,
                )
                qsink = QdrantSink(
                    qdrant_url=settings.qdrant_url,
                    collection=settings.qdrant_collection,
                    api_key=settings.qdrant_api_key,
                    embedder=embedder,
                )
                cached_custom_rag["instance"] = CustomRagEngine(
                    qdrant_sink=qsink,
                    groq_api_key=settings.groq_api_key,
                    groq_model=settings.groq_model,
                )
                owned_custom_rag["created"] = True
            return cached_custom_rag["instance"]

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/logs")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "local_chat_enabled": chat_enabled,
            "self_hosted_enabled": chat_enabled and self_hosted_configured,
        }

    @app.get("/api/logs")
    def api_logs(limit: int = 100) -> dict[str, Any]:
        bounded = max(1, min(limit, 500))
        runs = read_run_logs(resolved_data_dir, limit=bounded)
        return {"count": len(runs), "runs": runs}

    @app.get("/logs", response_class=HTMLResponse)
    def logs_page() -> HTMLResponse:
        runs = read_run_logs(resolved_data_dir, limit=100)
        return HTMLResponse(
            content=_render_logs_html(runs, local_chat_enabled=chat_enabled)
        )

    @app.get("/demo", response_class=HTMLResponse)
    def demo_page() -> HTMLResponse:
        if not chat_enabled:
            raise HTTPException(
                status_code=404,
                detail="Assistant demo UI is disabled. Set ENABLE_LOCAL_CHAT=true to enable.",
            )
        return HTMLResponse(
            content=_render_demo_html(
                store_display_name,
                gemini_model,
                self_hosted_enabled=self_hosted_configured,
                groq_model=groq_model,
                qdrant_collection=qdrant_collection,
                self_hosted_embedder_label=self_hosted_embedder_label,
            )
        )

    @app.post("/api/ask")
    def api_ask(payload: AskRequest) -> dict[str, Any]:
        if not chat_enabled:
            raise HTTPException(
                status_code=403,
                detail="Assistant demo endpoint is disabled in read-only logs mode.",
            )
        with state_lock:
            now = time.monotonic()
            while ask_timestamps and now - ask_timestamps[0] >= 60.0:
                ask_timestamps.popleft()
            if len(ask_timestamps) >= ask_rate_limit:
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded. Please wait a moment before asking again.",
                )
            ask_timestamps.append(now)

        if payload.mode == "self_hosted":
            try:
                sh_res = _get_custom_rag_engine().ask(payload.question)
            except HTTPException:
                raise
            except Exception as exc:
                logger.exception("Self-Hosted RAG query failed")
                raise HTTPException(
                    status_code=500,
                    detail="Self-Hosted RAG backend error. Please try again shortly.",
                ) from exc
            return {
                "mode": "self_hosted",
                "question": sh_res.question,
                "answer": sh_res.answer,
                "model": sh_res.model,
                "store_name": sh_res.store_name,
                "grounding_chunks": sh_res.grounding_chunks,
                "latency_ms": sh_res.latency_ms,
                "retrieval_ms": sh_res.retrieval_ms,
                "generation_ms": sh_res.generation_ms,
                "search_queries": sh_res.search_queries,
                "timestamp": datetime.now(UTC).isoformat(),
            }

        t0 = time.monotonic()
        try:
            res = _get_sink().ask(payload.question)
        except Exception as exc:
            logger.exception("Managed Gemini query failed")
            raise HTTPException(
                status_code=500,
                detail="Managed Gemini backend error. Please try again shortly.",
            ) from exc
        latency_ms = int((time.monotonic() - t0) * 1000)
        return {
            "mode": "managed",
            "question": res.question,
            "answer": res.answer,
            "model": res.model,
            "store_name": res.store_name,
            "grounding_chunks": res.grounding_chunks,
            "latency_ms": latency_ms,
            "timestamp": datetime.now(UTC).isoformat(),
        }

    return app


app = create_app()
