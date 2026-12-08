# VPS Deployment Guide (Daily Sync + Public `/logs` + Auth-Gated `/demo`)

## 1. Build Image & Configure Secrets

```bash
cp .env.sample .env
# Populate GEMINI_API_KEY (and optional QDRANT/OPENROUTER/GROQ keys) in .env — never commit .env
mkdir -p data
chmod +x deploy/cron-daily-sync.sh
docker build -t kb-delta-sync:latest .
```

## 2. Start Web Server (and Optional Internal Qdrant)

```bash
# Default read-only logs server (ENABLE_LOCAL_CHAT=false):
docker compose --env-file .env -f deploy/docker-compose.vps.yml up -d

# Or with optional Self-Hosted Qdrant + auth-gated /demo (set ENABLE_LOCAL_CHAT=true in .env):
docker compose --profile qdrant --env-file .env -f deploy/docker-compose.vps.yml up -d

curl -s http://127.0.0.1:8080/health
```

The web container mounts `./data:/app/data:ro`. Keep `ENABLE_LOCAL_CHAT=false` unless `/demo` and `/api/ask` are protected behind Nginx HTTP Basic Auth (below).

## 3. Schedule Daily Sync (`02:00 UTC`)

**Option A — `systemd --user` timer (recommended on minimal VPS with `loginctl enable-linger`):**

```bash
mkdir -p ~/.config/systemd/user
cp deploy/systemd/kb-delta-sync.{service,timer} ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now kb-delta-sync.timer
systemctl --user list-timers kb-delta-sync.timer
```

**Option B — Traditional cron (`crontab -e`):**

```cron
0 2 * * * /srv/kb-delta-sync/deploy/cron-daily-sync.sh
```

`cron-daily-sync.sh` uses `flock -n` so overlapping runs are safely skipped, executes one ephemeral containerized delta sync (`--rm`), and appends each run summary to `data/runs.jsonl`.

## 4. Reverse Proxy (Nginx Example: Public `/logs`, Auth-Gated `/demo`)

```nginx
# Public read-only endpoints: /, /logs, /api/logs, /health
location / {
    proxy_pass http://127.0.0.1:8080;
    proxy_http_version 1.1;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_read_timeout 95s;
}

# Auth-protected interactive demo & LLM inference endpoints
location ~* ^/(demo|api/ask)(/|$) {
    auth_basic "OptiBot Assistant Demo";
    auth_basic_user_file /etc/nginx/.htpasswd_kds;

    proxy_pass http://127.0.0.1:8080;
    proxy_http_version 1.1;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_read_timeout 95s;
}
```
