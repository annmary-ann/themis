#!/bin/sh
# Make the corpus snapshot that `docker compose --profile demo up` downloads (#90).
# Run from the repo root with the dev stack up: sh scripts/demo/make-snapshot.sh
# Writes snapshot/themis-corpus.dump and prints its SHA-256 for THEMIS_SNAPSHOT_SHA256 in
# compose.yaml. Cached model calls (llm_calls) are left out: they hold prompts, not corpus.
set -eu
mkdir -p snapshot
docker compose exec -T db pg_dump -U themis -d themis -Fc -Z 9 \
  --exclude-table-data=llm_calls -f /tmp/themis-corpus.dump
docker compose cp db:/tmp/themis-corpus.dump snapshot/themis-corpus.dump
docker compose exec -T db rm /tmp/themis-corpus.dump
sha256sum snapshot/themis-corpus.dump
