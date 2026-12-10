#!/bin/sh
# Start Postgres and Ollama in the background, then serve Themis on the Space's port.
# Postgres settings are in the image's postgresql.conf (see build-data.sh).
set -eu
pg_ctl -w -l /tmp/pg.log start || { cat /tmp/pg.log; exit 1; }
ollama serve >/tmp/ollama.log 2>&1 &
until ollama list >/dev/null 2>&1; do sleep 1; done
exec themis serve --host 0.0.0.0 --port 7860
