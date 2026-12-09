# KB Delta Sync

Stateless Help Center scraper, HTML-to-Markdown normalizer, and daily incremental uploader into a **Google Gemini File Search Store** (fully programmatic API upload — no manual UI upload).

## Setup & Local Run

```bash
cp .env.sample .env          # Set GEMINI_API_KEY (or pass API_KEY via Docker)
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python main.py               # Scrape 50 articles -> data/articles/<slug>.md -> delta sync
python main.py --ask "How do I add a YouTube video?"
pytest -v                    # Run automated unit tests (34 tests)
```

> **Note:** `API_KEY` and `GEMINI_API_KEY` both accept a **Google Gemini API key**. Default query model is `gemini-3.5-flash-lite` (officially supported for File Search; override via `GEMINI_MODEL`). Because the live demo runs on the Gemini Free Tier, `Managed` queries may occasionally return transient `429 RESOURCE_EXHAUSTED` or `503 UNAVAILABLE` errors — retry after a few seconds or toggle to `Self-Hosted` on `/demo` for more consistent availability (decoupled from Google's quota).

## Docker & Daily Scheduled Job

```bash
docker build -t kb-delta-sync .
docker run --rm -e API_KEY="$GEMINI_API_KEY" kb-delta-sync main.py
```

`main.py` strips redundant leading `python`/`main.py` args, prints a full structured JSON + human summary to `stdout` (visible via `docker logs`), appends run history to `data/runs.jsonl`, and exits `0`. Production runs daily at `02:00 UTC` via `deploy/cron-daily-sync.sh` (`flock -n` concurrency lock, triggered by `systemd --user` timer or cron) alongside the web container (`deploy/docker-compose.vps.yml`, `ENABLE_LOCAL_CHAT=false` by default; `/demo` enabled on VPS behind Nginx HTTP Basic Auth).

- **Daily Job Logs (Public Read-Only):** https://kds.dounus.id.vn/logs (JSON API: https://kds.dounus.id.vn/api/logs).
- **Assistant Demo (HTTP Basic Auth protected — credentials included in submission email):** https://kds.dounus.id.vn/demo.

## Chunking & Stateless Delta Strategy

- **Chunking:** Uploads `.md` files (`text/markdown`, with `text/plain` fallback on MIME rejection) using Gemini `white_space_config` (`max_tokens_per_chunk=300`, `max_overlap_tokens=50` whitespace words, below Gemini's 512-word ceiling). Because the Gemini File Search API does not expose a server-side `chunkCount` field, logs report API-returned counts (`files_uploaded`, `store_active_documents`, `store_size_bytes`) plus a client-side **`estimated_chunks_embedded`** using the same 300/50 sliding window. When the optional Self-Hosted Qdrant sink is enabled, `src/chunker.py` splits articles along Markdown headings (`##`–`######`, max `350` words / `50` overlap, keeping fenced code blocks intact) and logs observed `chunks_embedded` / `points_count` directly alongside Gemini estimates on `/logs`.
- **Hash-Only Delta Sync:** Canonical Markdown hashes `SHA-256(# Title + Article URL + cleaned body)` and intentionally **excludes `updated_at`** (Zendesk bumps `updated_at` on votes/comments without body edits). Each run paginates remote documents (`page_size=20`), skips matching active hashes, and applies upload-before-delete updates (**upload new → poll `op.error is None` → `force=True` delete old**, with next-run reconciliation if a delete fails transiently). Store policy is additive (older articles aging out of the top-50 window are retained).

## Assistant Sanity Check (`"How do I add a YouTube video?"`)

Google AI Studio's web UI currently does not expose API-created `FileSearchStore` resources (`fileSearchStores/*`) for interactive attachment. To verify the API-populated store (`fileSearchStores/kbdeltasyncstore-0416v9dk8yl4`) without manual UI upload, we query it live via `python main.py --ask "..."` or the demo UI (`/demo`):

![Assistant grounded reply with Article URL citations](docs/screenshot-assistant.png)

## What I Cut & Optional Extra Credit

- **Unauthenticated public chat:** Gated `/demo` and `/api/ask` behind `ENABLE_LOCAL_CHAT` (default `false`), Nginx HTTP Basic Auth, and an in-process per-minute rate limit to protect API quota.
- **Equivalent Self-Hosted RAG (Extra Credit):** Implemented an opt-in tool-calling `Self-Hosted` architecture (custom Python heading-aware chunker + internal Qdrant + OpenRouter 1536d embeddings + Groq `openai/gpt-oss-120b` invoking `search_kb`) alongside `Managed` Gemini File Search to demonstrate full-stack RAG internals and honest trade-offs — see [docs/EXTRA_CREDIT.md](docs/EXTRA_CREDIT.md).
