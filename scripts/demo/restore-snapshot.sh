#!/bin/sh
# Restore the corpus snapshot into the database when it holds no judgments yet (compose profile
# "demo", #90). Runs in the pgvector image, before migrations, so `alembic upgrade head` then
# brings an older snapshot up to date. A database that already has judgments is never touched.
set -eu
export PGPASSWORD="$POSTGRES_PASSWORD"
psql_q() { psql -h db -U "$POSTGRES_USER" -d "$POSTGRES_DB" -tAc "$1"; }

if [ "$(psql_q "select to_regclass('public.judgments') is not null")" = "t" ] \
  && [ "$(psql_q "select exists (select 1 from judgments)")" = "t" ]; then
  echo "restore: database already has judgments, leaving it alone"
  exit 0
fi

echo "restore: loading the snapshot (builds search indexes; a few minutes)"
pg_restore -h db -U "$POSTGRES_USER" -d "$POSTGRES_DB" --clean --if-exists --no-owner \
  --exit-on-error /snapshot/themis.dump
psql_q "analyze" >/dev/null
echo "restore: done, $(psql_q "select count(*) from judgments") judgments," \
  "$(psql_q "select count(*) from paragraphs") paragraphs"
