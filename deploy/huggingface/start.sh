#!/bin/sh
# Start Postgres and Ollama in the background, then serve Themis on the Space's port.
set -eu
pg_ctl -w -o "-c listen_addresses=127.0.0.1 -c shared_buffers=256MB" -l /tmp/pg.log start
ollama serve >/tmp/ollama.log 2>&1 &
until ollama list >/dev/null 2>&1; do sleep 1; done
exec themis serve --host 0.0.0.0 --port 7860
