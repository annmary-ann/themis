#!/bin/sh
# Make the corpus snapshot that `docker compose --profile demo up` downloads (#90).
# Run from the repo root with the dev stack up: sh scripts/demo/make-snapshot.sh
# Writes snapshot/themis-corpus-v1.dump and prints its SHA-256 for THEMIS_SNAPSHOT_SHA256 in
# compose.yaml. Cached model calls (llm_calls) are left out: they hold prompts, not corpus.
set -eu
export MSYS_NO_PATHCONV=1 # Git Bash on Windows would rewrite the container paths below
mkdir -p snapshot
docker compose exec -T db pg_dump -U themis -d themis -Fc -Z 9 \
  --exclude-table-data=llm_calls -f /tmp/themis-corpus-v1.dump
docker compose cp db:/tmp/themis-corpus-v1.dump snapshot/themis-corpus-v1.dump
docker compose exec -T db rm /tmp/themis-corpus-v1.dump
sha256sum snapshot/themis-corpus-v1.dump
