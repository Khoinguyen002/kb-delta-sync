# Extra Credit (Milestone 2): Equivalent Self-Hosted RAG Pipeline (Qdrant + Groq)

Google's managed `FileSearchStore` fulfills the core assignment with minimal operational overhead, abstracting away chunking, embedding, vector indexing, and retrieval into a single server-side tool call.

To demonstrate full-stack understanding of what a managed File Search Store actually executes under the hood — and to evaluate the real architectural trade-offs honestly — this repository also includes an **equivalent, opt-in Self-Hosted RAG pipeline** (`src/chunker.py`, `src/sinks/qdrant_sink.py`, `src/sinks/custom_rag.py`) selectable alongside `Managed` on `/demo`.

## Honest Architectural Comparison (Managed vs. Self-Hosted)

Neither architecture is strictly superior in all dimensions; each carries distinct trade-offs:

| Dimension | Managed (`Gemini FileSearchStore`) | Self-Hosted (`Qdrant + OpenRouter + Groq`) |
| --- | --- | --- |
| **Operational footprint** | **Zero vector-DB ops** (fully managed container on Google Cloud) | Must run, secure, and back up a Qdrant container + volume |
| **Network & retrieval loop** | **1 API round-trip** (server-side tool call, query rewrite, search & synthesis inside Google Cloud) | **Tool-calling loop** (Groq Turn 1 rewrites query via `search_kb(query)` → OpenRouter query embedding + local Qdrant `<20ms` search → Groq Turn 2 synthesis) |
| **Chunking control** | Server-side `white_space_config` (`300 / 50` words); chunk count is estimated client-side | **Custom Python heading-aware chunker** (`##`/`###`, max `350w / 50w` overlap, atomic fenced code blocks); **exact `points_count` (`636` chunks across 50 articles)** |
| **Retrieval transparency** | Opaque server ranking (exposes retrieved snippets in `grounding_metadata`) | Explicit **cosine similarity scores**, heading paths, and custom payload keyword indexes (`article_id`, `content_hash`) |
| **LLM / embedding isolation** | Coupled to Google Gemini quota & model lifecycle | Decoupled: `openai/text-embedding-3-small` (1536d) + `openai/gpt-oss-120b` on Groq |

## Self-Hosted Pipeline Design

1. **Heading-Aware Chunking (`src/chunker.py`):** Splits normalized Markdown along `##`/`###` boundaries while keeping fenced code blocks intact, prefixing each chunk with `[Title > Section Heading]` so mid-article chunks retain topic context during vector search. Across 50 live articles, this produces **636 chunks** (median `83` words, mean `112` words, max `360` words).
2. **Stateless Qdrant Delta Sync (`src/sinks/qdrant_sink.py`):**
   - Validates vector dimension on startup (`GET /collections/{name}`) to fail fast on embedding mismatches, and creates `keyword` payload indexes on `article_id` and `content_hash`.
   - Cursor-paginates `POST /points/scroll` (`limit=256`) for stateless delta detection — zero local SQLite/state file required.
   - **Atomic update order:** Generates deterministic **UUIDv5** point IDs (`article_id:content_hash:chunk_index`), runs `PUT /points?wait=true` FIRST, and deletes stale hashes (`article_id == X AND content_hash != new_hash`) ONLY after upsert succeeds.
   - Speaks Qdrant's official REST API directly via `httpx` (zero heavy `grpcio` dependency) and supports both `openrouter` (`1536d`) and `gemini` (`768d`, with automatic `429 retryDelay` backoff).
3. **Tool-Calling Retrieval & Synthesis (`src/sinks/custom_rag.py`):** Mirrors how `FileSearchStore` works under the hood instead of naive pre-retrieval:
   - **Turn 1 (Query Planning):** Passes the **exact verbatim `SYSTEM_PROMPT`** and user question to Groq (`openai/gpt-oss-120b`, `reasoning_effort="low"`) with a `search_kb(query)` tool (`tool_choice="required"`). Broad queries like `"what can you do?"` are rewritten by the LLM into domain-rich searches (lifting top cosine similarity from `~0.30` to `~0.67`).
   - **Tool Execution:** Runs Qdrant cosine search (`top_k=5`, capped at 2 tool calls per turn, deduplicated by chunk key) and exposes the rewritten `search_queries` in the API/UI footer.
   - **Turn 2 (Grounded Synthesis):** Synthesizes the reply from tool outputs with tools omitted (preventing loops), then applies the deterministic guardrail (`enforce_reply_constraints`, shared with `gemini_sink.py`) to guarantee `<= 5` flat bullets and `1–3` deduplicated `Article URL:` lines.

## Security & Running with Docker

In `deploy/docker-compose.vps.yml`, Qdrant runs under the optional `qdrant` profile inside an **internal Docker bridge network (`kb-delta-sync-net`)** with `QDRANT__SERVICE__API_KEY` and **zero host port bindings** (`0.0.0.0:6333` is never exposed publicly).

```bash
# Start internal Qdrant alongside the web service
docker compose --profile qdrant --env-file .env -f deploy/docker-compose.vps.yml up -d

# Run dual-sink sync on the internal Docker network (Managed Gemini + Self-Hosted Qdrant)
docker run --rm --network kb-delta-sync-net --env-file .env \
  -v "$(pwd)/data:/app/data" -e QDRANT_URL=http://qdrant:6333 kb-delta-sync:latest

# Query self-hosted Qdrant directly inside the internal Docker network
docker run --rm --network kb-delta-sync-net --env-file .env \
  -e QDRANT_URL=http://qdrant:6333 kb-delta-sync:latest \
  --search-qdrant "How do I add a YouTube video?"
```

## Live Verification Snapshot

- Dual-sink VPS sync (`50` articles): Gemini `skipped=50, active=50`; Qdrant (`openai/text-embedding-3-small`, `1536d`) `points_count=636, failed=0`.
- Mutation & restore test against live `qdrant/qdrant:v1.13.6`: `updated=1`, `points_count` cleanly returned to original count with zero orphaned points.
- `--search-qdrant "How do I add a YouTube video?"` ranked `How to Use YouTube with OptiSigns > Creating a YouTube App` and `Deploying a YouTube App` at the top with exact `Article URL:` metadata.
