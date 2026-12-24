#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${DATA_DIR:-/app/data}"
DB_PATH="${DATA_DIR}/revamp.db"
DB_URL="${DATABASE_URL:-sqlite:///${DB_PATH}}"

mkdir -p "${DATA_DIR}/dossiers"

if [[ "${DB_URL}" == sqlite* ]] && [[ ! -s "${DB_PATH}" ]] && [[ -n "${DEMO_DB_URL:-}" ]]; then
    echo "[entrypoint] Bootstrapping demo SQLite database from ${DEMO_DB_URL}..."
    TMP_GZ="${DB_PATH}.gz.tmp"
    TMP_DB="${DB_PATH}.tmp"
    curl -fsSL "${DEMO_DB_URL}" -o "${TMP_GZ}"
    printf '%s  %s\n' "${DEMO_DB_SHA256:?Missing snapshot checksum}" "${TMP_GZ}" | sha256sum -c -
    gzip -dc "${TMP_GZ}" > "${TMP_DB}"
    rm -f "${TMP_GZ}"
    mv "${TMP_DB}" "${DB_PATH}"
    echo "[entrypoint] Ready: ${DB_PATH} ($(du -h "${DB_PATH}" | cut -f1))"
fi

exec /app/.venv/bin/revamp-api
