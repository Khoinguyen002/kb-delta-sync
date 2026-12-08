#!/usr/bin/env bash
set -euo pipefail

# Concurrency-safe daily sync wrapper for cron (prevents overlapping runs).
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
ENV_FILE="${ENV_FILE:-${REPO_DIR}/.env}"
DATA_DIR="${DATA_DIR:-${REPO_DIR}/data}"
IMAGE_NAME="${IMAGE_NAME:-kb-delta-sync:latest}"
LOCK_FILE="${LOCK_FILE:-/tmp/kb-delta-sync.lock}"
CRON_LOG="${CRON_LOG:-${REPO_DIR}/cron.log}"

mkdir -p "${DATA_DIR}"

exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "$(date -u +"%Y-%m-%dT%H:%M:%SZ") [SKIP] Previous kb-delta-sync run still active." >> "${CRON_LOG}"
  exit 0
fi

{
  echo "=== $(date -u +"%Y-%m-%dT%H:%M:%SZ") Starting daily delta sync ==="
  DOCKER_ARGS=(--rm --env-file "${ENV_FILE}" -v "${DATA_DIR}:/app/data")
  if [[ -n "${DOCKER_NETWORK:-}" ]]; then
    DOCKER_ARGS+=(--network "${DOCKER_NETWORK}")
  fi
  docker run "${DOCKER_ARGS[@]}" "${IMAGE_NAME}"
  echo "=== $(date -u +"%Y-%m-%dT%H:%M:%SZ") Finished daily delta sync ==="
} >> "${CRON_LOG}" 2>&1
