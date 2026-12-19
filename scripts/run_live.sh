#!/usr/bin/env bash
# Live simulator: walk a virtual phone through the warehouse and watch the 3D map grow.
#   bash scripts/run_live.sh               # opens the browser; drive with WASD + arrow keys
#   bash scripts/run_live.sh --autopilot   # explores by itself from the start
# Extra options go to karstos_live (see karstos_live --help). Results: out/live/<time>/
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=""
for d in build/Release build; do
  if [[ -z "$BIN" && -x "$d/karstos_live" ]]; then BIN=$d/karstos_live; fi
done
[[ -n "$BIN" ]] || { echo "build first: bash scripts/build.sh"; exit 1; }

PORT=8765 OPEN=1 prev=""
for a in "$@"; do
  if [[ "$prev" == "--port" ]]; then PORT=$a; fi
  if [[ "$a" == "--headless" || "$a" == "--help" ]]; then OPEN=0; fi
  prev=$a
done
if [[ $OPEN == 1 ]] && command -v open >/dev/null; then
  # open the page once the server answers
  (for _ in $(seq 50); do
     if curl -fs -o /dev/null "http://127.0.0.1:$PORT/"; then open "http://127.0.0.1:$PORT/"; break; fi
     sleep 0.2
   done) &
fi
exec "$BIN" "$@"
