#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${DATA_DIR:-/app/data}"
# The API reads the same variable, so it always opens the database prepared here.
export DATABASE_URL="${DATABASE_URL:-sqlite:///${DATA_DIR}/revamp.db}"

mkdir -p "${DATA_DIR}/dossiers"

if [[ "${DATABASE_URL}" == sqlite:///* ]] && [[ -n "${DEMO_DB_URL:-}" ]]; then
    DB_PATH="${DATABASE_URL#sqlite:///}"
    SOURCE_NOTE="${DB_PATH}.source"
    if [[ ! -s "${DB_PATH}" ]]; then
        echo "[entrypoint] Bootstrapping demo SQLite database from ${DEMO_DB_URL}..."
        mkdir -p "$(dirname "${DB_PATH}")"
        TMP_GZ="${DB_PATH}.gz.tmp"
        TMP_DB="${DB_PATH}.tmp"
        curl -fsSL "${DEMO_DB_URL}" -o "${TMP_GZ}"
        printf '%s  %s\n' "${DEMO_DB_SHA256:?Missing snapshot checksum}" "${TMP_GZ}" | sha256sum -c -
        gzip -dc "${TMP_GZ}" > "${TMP_DB}"
        rm -f "${TMP_GZ}"
        mv "${TMP_DB}" "${DB_PATH}"
        echo "${DEMO_DB_SHA256}" > "${SOURCE_NOTE}"
        echo "[entrypoint] Ready: ${DB_PATH} ($(du -h "${DB_PATH}" | cut -f1))"
    elif [[ "$(cat "${SOURCE_NOTE}" 2>/dev/null || true)" != "${DEMO_DB_SHA256:-}" ]]; then
        echo "[entrypoint] Keeping the existing ${DB_PATH}. It is not this version's demo database."
        echo "[entrypoint] To use the new demo data, move that file away and restart."
    fi
fi

exec /app/.venv/bin/revamp-api
