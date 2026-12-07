#!/bin/sh
# Build-time data for the Space image: database from the release snapshot, and every model.
set -eu
url=$(sed -n 's/.*THEMIS_SNAPSHOT_URL:-\(http[^}]*\)}.*/\1/p' compose.yaml)
sha=$(sed -n 's/.*THEMIS_SNAPSHOT_SHA256:-\([0-9a-f]*\)}.*/\1/p' compose.yaml)

local=$(ls /tmp/snapshot/*.dump 2>/dev/null | head -1 || true)
if [ -n "$local" ]; then
  echo "snapshot: $local (local build context)"
  mv "$local" /tmp/themis.dump
else
  echo "snapshot: $url"
  curl -fL --retry 5 -o /tmp/themis.dump "$url"
fi
echo "$sha  /tmp/themis.dump" | sha256sum -c -

initdb -U themis --auth=trust -E UTF8 >/dev/null
# Kept in the image's PGDATA, so start.sh gets them too. uid 1000 can't write
# /var/run/postgresql, and builds and Spaces give /dev/shm only 64 MB (parallel
# vacuum and queries need more), so the socket and shared memory live elsewhere.
cat >> "$PGDATA/postgresql.conf" <<'CONF'
listen_addresses = '127.0.0.1'
unix_socket_directories = '/tmp'
dynamic_shared_memory_type = mmap
shared_buffers = 256MB
CONF
pg_ctl -w -l /tmp/pg.log start || { cat /tmp/pg.log; exit 1; }
createdb -h 127.0.0.1 -U themis themis
pg_restore -h 127.0.0.1 -U themis -d themis --no-owner --exit-on-error /tmp/themis.dump
rm /tmp/themis.dump
alembic upgrade head
psql -h 127.0.0.1 -U themis -d themis -qc "vacuum analyze"

# The embedding, reranking and NLI models download on first use; use them once now.
python - <<'PY'
from themis.config import get_settings
from themis.db import make_engine
from themis.retrieval.base import SearchFilters
from themis.retrieval.strategies import build_retriever
from themis.verify.verifier import build_verifier

settings = get_settings()
with make_engine(settings).connect() as conn:
    build_retriever("hybrid-rerank", settings).search(conn, "bail", SearchFilters(), 5)
build_verifier(settings)
print("models cached")
PY
pg_ctl -w stop

ollama serve >/tmp/ollama.log 2>&1 &
until ollama list >/dev/null 2>&1; do sleep 1; done
ollama pull "$THEMIS_LLM_MODEL"
kill %1
