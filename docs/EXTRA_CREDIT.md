# Extra Credit (Milestone 2): Self-Hosted Qdrant Sink, Heading-Aware Chunking & Boost RAG (Groq)

While the primary pipeline targets Google Gemini's managed `FileSearchStore`, the sink layer (`src/sinks/`) also supports an **optional, opt-in self-hosted Qdrant vector store + Groq Boost RAG engine** (`src/sinks/boost_rag.py`) selectable directly via the **Gemini | Boost** segmented toggle on `/demo`.

## Why Add a Self-Hosted Sink?

| Capability | Gemini `FileSearchStore` (Core) | Self-Hosted Qdrant Sink (Extra Credit) |
| --- | --- | --- |
| Chunking strategy | Server-side `white_space_config` (300/50 words) | **Structure-aware Markdown chunking** (`##`/`###` headings, never splits inside fenced code blocks, contextual `[Title > Heading]` + `Article URL:` header on every chunk) |
| Chunk count logging | Client-side `estimated_chunks_embedded` | **Exact `chunks_embedded` & `points_count`** |
| Retrieval control | Managed 1-round-trip server tool | Direct cosine search (`--search-qdrant`), payload keyword indexes (`article_id`, `content_hash`) |
| Embedding model | Managed by File Search | Batched `gemini-embedding-001` (768-dim Matryoshka, `RETRIEVAL_DOCUMENT`/`RETRIEVAL_QUERY`) or optional OpenRouter `openai/text-embedding-3-small` |

## Atomic Stateless Delta Sync (`src/sinks/qdrant_sink.py`)

1. **Collection & Dimension Guard:** Checks `GET /collections/{name}` on startup and fails fast if the existing collection's vector dimension disagrees with the configured embedding model; creates `Cosine` collection + `keyword` payload indexes on `article_id` and `content_hash` when missing.
2. **Cursor-Paginated Scroll:** Paginates `POST /points/scroll` (`limit=256`, following `next_page_offset`) to build the remote `article_id -> {content_hash}` map without any local state database.
3. **Zero-Downtime Atomic Update Order:**
   - Generates deterministic **UUIDv5** point IDs from `article_id:content_hash:chunk_index` (safe on retries).
   - **Step A:** `PUT /points?wait=true` upserts all new chunks FIRST.
   - **Step B:** `POST /points/delete?wait=true` deletes stale hashes (`article_id == X AND content_hash != new_hash`) ONLY after Step A succeeds.
4. **Zero Heavy Dependencies & Rate-Limit Resilience:** Speaks Qdrant's official REST API directly via `httpx` (no `grpcio` bloat in the Docker image) and automatically parses Gemini's `429 RESOURCE_EXHAUSTED` `retryDelay` on Free Tier embedding limits (100 chunks/min).

## Live Verification Snapshot

Verified end-to-end against `qdrant/qdrant:v1.13.6` + `gemini-embedding-001` (768-dim):
- Run #1 (12 articles): `added=12, chunks_embedded=165, points_count=165, failed=0`
- Run #2 (idempotency): `skipped=12, chunks_embedded=0, points_count=165`
- Mutation + clean restore: `updated=1, points_count: 165 -> 166 -> 165` (zero orphaned points)
- `--search-qdrant "How do I add a YouTube video?"` -> Top-1 hit: `How to Use YouTube with OptiSigns > Creating a YouTube App` (`score=0.7345`)

## Security & Running with Docker

In `deploy/docker-compose.vps.yml`, Qdrant runs under the optional `qdrant` profile on an **internal Docker bridge network (`kb-delta-sync-net`)** with `QDRANT__SERVICE__API_KEY` and **zero host port bindings** (`0.0.0.0:6333` is never exposed publicly).

```bash
# Start internal Qdrant alongside logs service
docker compose --profile qdrant --env-file .env -f deploy/docker-compose.vps.yml up -d

# Run dual-sink sync on the same Docker network (Gemini + Qdrant)
docker run --rm --network kb-delta-sync-net --env-file .env \
  -e QDRANT_URL=http://qdrant:6333 kb-delta-sync:latest

# Query self-hosted Qdrant directly via CLI
python main.py --search-qdrant "How do I add a YouTube video?"
```
