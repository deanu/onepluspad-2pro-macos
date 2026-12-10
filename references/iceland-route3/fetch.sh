#!/bin/bash
# Verify the pinned Actions artifact metadata for the Iceland Route 3 references.
# Downloading artifact *contents* needs GitHub authentication; this only checks
# the public run/artifact listing and the sha256 of files already pinned here.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
RUN=48461691516
REPO=mzakamin-hub/iceland-gpu-userland

echo "=== artifact listing for run $RUN ==="
curl -sS --fail --max-time 30 \
  "https://api.github.com/repos/$REPO/actions/runs/$RUN/artifacts" \
  | python3 -c '
import json, sys
d = json.load(sys.stdin)
for a in d.get("artifacts", []):
    print("  id=%s name=%s size=%d expired=%s" %
          (a["id"], a["name"], a["size_in_bytes"], a.get("expired")))
'

echo "=== pinned sha256 (from the artifact) ==="
cat "$HERE/sha256.txt"

echo "=== local sha256 of pinned files ==="
sha256sum "$HERE/clients/nmm5.m" "$HERE"/a8xx-host-tests.txt \
          "$HERE"/objc-test-a740.txt "$HERE"/objc-test-a840.txt
echo
echo "Note: nmm5.m sha256 will not match sha256.txt (that entry is for the"
echo "compiled binary). clients/clients.json records the binary hashes."
