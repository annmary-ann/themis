#!/bin/sh
# Download the prebuilt corpus snapshot once and check its SHA-256 (compose profile "demo", #90).
# Runs in curlimages/curl. Skips the download when a file with the right hash is already there.
set -eu
dest=/snapshot/themis.dump

if [ -f "$dest" ] && echo "$THEMIS_SNAPSHOT_SHA256  $dest" | sha256sum -c -s 2>/dev/null; then
  echo "snapshot: already downloaded and verified"
  exit 0
fi

echo "snapshot: downloading $THEMIS_SNAPSHOT_URL (about 330 MB, once)"
curl -fL --retry 5 --retry-delay 5 --progress-bar -o "$dest.part" "$THEMIS_SNAPSHOT_URL"
if ! echo "$THEMIS_SNAPSHOT_SHA256  $dest.part" | sha256sum -c -s; then
  echo "snapshot: SHA-256 mismatch, refusing to use the download" >&2
  rm -f "$dest.part"
  exit 1
fi
mv "$dest.part" "$dest"
echo "snapshot: downloaded and verified"
