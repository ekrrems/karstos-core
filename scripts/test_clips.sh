#!/usr/bin/env bash
# Other warehouses: runs the dashboard on one-minute clips and scores people and vehicles against the true positions.
#   bash scripts/test_clips.sh                  # all four clips, about 650 MB
#   bash scripts/test_clips.sh Warehouse_017    # one clip: Warehouse_017, Warehouse_022, Warehouse_012 or Warehouse_027
#   bash scripts/test_clips.sh --delete         # removes the clips and their results
# About 45 minutes per clip on an Apple M4 (Warehouse_027 has seven cameras: about 90). Results: out/test_clips/<clip>
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/cctv_setup.sh
$VENV/bin/python cctv/test_clips.py "$@"
if [[ " $* " != *" --delete "* && " $* " != *" --score "* ]] && command -v open >/dev/null && [[ -z "${NO_OPEN:-}" ]]; then
	for f in out/test_clips/*/index.html; do [[ -f $f ]] && open "$f"; done
fi
