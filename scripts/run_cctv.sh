#!/usr/bin/env bash
# Real warehouse: blurs people, checks every location and opens the dashboard.
#   bash scripts/run_cctv.sh
#   WMS=export.csv bash scripts/run_cctv.sh   # your own data: location, occupied, article, quantity
#   FIND=1 bash scripts/run_cctv.sh           # ignore the hand-drawn racks and places, find them automatically
# The first run downloads 1.1 GB. Slow results are kept in out/cctv/<site>/cache.
set -euo pipefail
cd "$(dirname "$0")/.."
SITE=warehouse_026
DATA=data/smartspaces/Warehouse_026
SITE_FILE=cctv/sites/$SITE.json
OUT=${OUT:-out/cctv/$SITE${FIND:+_found}}
source scripts/cctv_setup.sh
for c in 0 1 2 3; do
	get $DATA/videos/Camera_000$c.mp4 $HF/datasets/nvidia/PhysicalAI-SmartSpaces/resolve/main/MTMC_Tracking_2026/test/Warehouse_026/videos/Camera_000$c.mp4
done
get $DATA/calibration.json $HF/datasets/nvidia/PhysicalAI-SmartSpaces/resolve/main/MTMC_Tracking_2026/test/Warehouse_026/calibration.json

mkdir -p $OUT
LOCK=$OUT/running
if [[ -f $LOCK ]] && ps -p "$(cat $LOCK)" -o command= | grep -q run_cctv; then echo "Another run is still going. Wait for it, or stop it with Ctrl+C in its window."; exit 1; fi
echo $$ > $LOCK
if [[ -n "${FIND:-}" ]]; then  # the same site without anything drawn by hand
	SITE_FILE=$OUT/site_found.json
	$VENV/bin/python -c "import json, sys; s = json.load(open('cctv/sites/$SITE.json')); s['plan'] = {'racks': [], 'aisles': [], 'bay': 2.5, 'needed_width': 2.0}
for c in s['cameras']: c['locations'] = []; c.pop('aisle', None)
s['note'] = 'Racks, aisles and shelf places found automatically.'; json.dump(s, open('$SITE_FILE', 'w'))"
fi
STEP=0
step() { STEP=$((STEP + 1)); echo; echo "[$STEP/8] $(date +%H:%M:%S) $1"; }
trap 'code=$?; rm -f $LOCK $OUT/*.part.*; if [[ $code != 0 ]]; then echo; echo "STOPPED in step $STEP of 8, the result is not complete. Run the same command again."; fi' EXIT
trap 'exit 130' INT TERM
echo "Eight steps, about 10 minutes on an Apple M4 (30 the first time). Some steps print nothing for minutes: that is normal."
step "finding people (kept for the next run)"
$VENV/bin/python cctv/detect.py --site $SITE_FILE --videos $DATA/videos --out $OUT/cache
step "cutting out their shapes (kept for the next run)"
$VENV/bin/python cctv/silhouettes.py --site $SITE_FILE --videos $DATA/videos --out $OUT/cache
step "connecting the outlines from frame to frame (kept for the next run)"
$VENV/bin/python cctv/flow.py --site $SITE_FILE --videos $DATA/videos --out $OUT/cache
step "blurring and checking locations, about 3 minutes"
$VENV/bin/python cctv/process.py --site $SITE_FILE --videos $DATA/videos --out $OUT
step "finding racks and aisles where none are drawn, building the floor plan and 3D view"
$VENV/bin/python cctv/layout.py --site $SITE_FILE --calibration $DATA/calibration.json --out $OUT
$VENV/bin/python cctv/site_map.py --site $SITE_FILE --calibration $DATA/calibration.json --out $OUT
step "finding people and the forklift on the floor plan, 2 to 6 minutes"
$VENV/bin/python cctv/track.py --site $SITE_FILE --videos $DATA/videos --calibration $DATA/calibration.json --out $OUT
step "comparing with the warehouse system, checking the aisles"
if [[ -n "${FIND:-}" ]]; then $VENV/bin/python cctv/report.py --out $OUT
elif [[ -n "${WMS:-}" ]]; then $VENV/bin/python cctv/report.py --wms "$WMS" --out $OUT
else $VENV/bin/python cctv/report.py --wms cctv/sites/${SITE}_wms_demo.csv --wms-demo --out $OUT; fi
step "rendering the videos"
$VENV/bin/python cctv/demo.py --out $OUT
echo; echo "DONE $(date +%H:%M:%S): $(cd $OUT && pwd)/index.html"
if command -v open >/dev/null && [[ -z "${NO_OPEN:-}" ]]; then open $OUT/index.html; fi
