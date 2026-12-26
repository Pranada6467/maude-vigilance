#!/usr/bin/env bash
# Prepare a fresh clone: packages, built web app, sample database, embedding model.
# Safe to run again. An existing data/revamp.db is kept.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null; then
    curl -fsSL https://astral.sh/uv/0.11.32/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
command -v npm >/dev/null || { echo "Install Node 22 with npm first." >&2; exit 1; }

uv sync --frozen
npm --prefix web ci
npm --prefix web run build

mkdir -p data
if [[ ! -s data/revamp.db ]]; then
    # The Dockerfile holds the one pinned sample release.
    pinned() { sed -n "s/^ *$1=\([^ ]*\).*/\1/p" Dockerfile; }
    seed=$(mktemp -d data/seed.XXXXXXXX)
    trap 'rm -rf "$seed"' EXIT
    curl -fL --retry 3 "$(pinned DEMO_DB_URL)" -o "$seed/sample.gz"
    if command -v sha256sum >/dev/null; then sum=(sha256sum); else sum=(shasum -a 256); fi
    echo "$(pinned DEMO_DB_SHA256)  $seed/sample.gz" | "${sum[@]}" -c -
    gzip -dc "$seed/sample.gz" > "$seed/sample.db"
    # The released sample is older than the newest tables. The app adds them when it starts.
    .venv/bin/python -c "import sys
from revamp.db.sqlite_store import SQLiteRepository
repo = SQLiteRepository(sys.argv[1])
repo.init_schema()
repo.close()" "$seed/sample.db"
    mv "$seed/sample.db" data/revamp.db
fi

.venv/bin/python -c "from revamp.config import get_settings
from fastembed import TextEmbedding
list(TextEmbedding(get_settings().embedding_model).embed(['warmup']))"
echo "Setup finished."
