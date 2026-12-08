# VPS Deployment Guide (Daily Sync Cron + Public Read-Only `/logs`)

## 1. Build Image & Configure Secrets

```bash
cp .env.sample .env
# Populate GEMINI_API_KEY in .env (never commit .env)
mkdir -p data
chmod +x deploy/cron-daily-sync.sh
docker build -t kb-delta-sync:latest .
```

## 2. Start Read-Only Logs Server (`ENABLE_LOCAL_CHAT=false`)

```bash
docker compose -f deploy/docker-compose.vps.yml up -d
curl -s http://127.0.0.1:8080/health
```

The logs server mounts `./data:/app/data:ro` and exposes ONLY `/health`, `/logs`, and `/api/logs` — zero LLM API keys or chat endpoints are exposed publicly.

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

`cron-daily-sync.sh` uses `flock -n` so overlapping runs are safely skipped, executes one containerized delta sync, and appends each run summary to `data/runs.jsonl`.

## 4. Reverse Proxy (Nginx Example)

```nginx
location / {
    proxy_pass http://127.0.0.1:8080;
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
}
```
