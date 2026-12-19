#!/usr/bin/env bash
# End-to-end demo: synthetic warehouse -> multi-camera SfM -> digital twin -> accuracy report.
# Runs the full system and an ablation without the Manhattan constraint for comparison.
set -euo pipefail
cd "$(dirname "$0")/.."
export GLOG_minloglevel=2  # silence Ceres internal warnings

BIN=${BIN:-}
for d in build/Release build; do
  if [[ -z "$BIN" && -x "$d/karstos_map" ]]; then BIN=$d; fi
done
[[ -n "$BIN" ]] || { echo "build first: bash scripts/build.sh"; exit 1; }

CAMS=${CAMS:-3}
CCTV=${CCTV:-2}
DATA=data/synth
if [[ ! -f $DATA/frames.csv ]]; then
  "$BIN/karstos_synth" --out $DATA --cameras "$CAMS" --cctv "$CCTV" --aisles 2 --bays 6
fi

"$BIN/karstos_map" --data $DATA --out out/full
"$BIN/karstos_map" --data $DATA --out out/no_manhattan --no-manhattan --quiet > /dev/null

echo
echo "===== ablation: without Manhattan constraint ====="
grep -E "ATE|rotation|faces found" out/no_manhattan/report.txt
echo
echo "open out/full/twin_topdown.png and out/full/twin_side.png; load out/full/twin_points.ply in MeshLab/CloudCompare"
