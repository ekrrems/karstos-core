#!/usr/bin/env bash
# Storage check from fixed cameras: blur people, judge every marked location, open the result page.
#   bash scripts/run_cctv.sh
# First run: downloads the demo videos (106 MB) and the models (1 GB), then needs about 25 minutes.
# Later runs keep the slow results and take a few minutes; delete out/cctv/<site>/cache to start over.
set -euo pipefail
cd "$(dirname "$0")/.."
SITE=warehouse_026
DATA=data/smartspaces/Warehouse_026
OUT=out/cctv/$SITE
VENV=build/vision-venv
command -v ffmpeg >/dev/null || { echo "install ffmpeg: brew install ffmpeg"; exit 1; }

get() {  # file, url: download once, never leave half a file behind
  [[ -s "$1" ]] && return
  echo "downloading $(basename "$1")"
  mkdir -p "$(dirname "$1")"
  curl -fL --retry 3 --progress-bar -o "$1.part" "$2"
  mv "$1.part" "$1"
}
HF=https://huggingface.co
for c in 0 1 2 3; do
  get $DATA/videos/Camera_000$c.mp4 $HF/datasets/nvidia/PhysicalAI-SmartSpaces/resolve/main/MTMC_Tracking_2026/test/Warehouse_026/videos/Camera_000$c.mp4
done
CLIP=$HF/Xenova/clip-vit-base-patch16/resolve/main
get data/models/clip_vision_model.onnx $CLIP/onnx/vision_model.onnx
get data/models/clip_text_model.onnx $CLIP/onnx/text_model.onnx
get data/models/clip_tokenizer.json $CLIP/tokenizer.json
SAM=$HF/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/main/onnx
for f in vision_encoder prompt_encoder_mask_decoder; do
  for e in onnx onnx_data; do get data/models/sam2/$f.$e $SAM/$f.$e; done
done
get data/models/depth_anything_v2_small.onnx $HF/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx
get $DATA/calibration.json $HF/datasets/nvidia/PhysicalAI-SmartSpaces/resolve/main/MTMC_Tracking_2026/test/Warehouse_026/calibration.json
get data/models/yolox_m.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.onnx

if [[ ! -x $VENV/bin/python ]]; then
  PY=$(command -v python3.12 || command -v python3.13 || command -v python3.11) || { echo "needs Python 3.11 to 3.13"; exit 1; }
  "$PY" -m venv $VENV
fi
cmp -s cctv/requirements.txt $VENV/installed.txt || { $VENV/bin/pip install -q -r cctv/requirements.txt; cp cctv/requirements.txt $VENV/installed.txt; }

mkdir -p $OUT
LOCK=$OUT/running
if [[ -f $LOCK ]] && ps -p "$(cat $LOCK)" -o command= | grep -q run_cctv; then echo "Another run is still going. Wait for it, or stop it with Ctrl+C in its window."; exit 1; fi
echo $$ > $LOCK
STEP=0
step() { STEP=$((STEP + 1)); echo; echo "[$STEP/7] $(date +%H:%M:%S) $1"; }
trap 'code=$?; rm -f $LOCK $OUT/*.part.*; if [[ $code != 0 ]]; then echo; echo "STOPPED in step $STEP of 7, the result is not complete. Run the same command again."; fi' EXIT
trap 'exit 130' INT TERM
echo "Seven steps, about 5 minutes on an Apple M4 (25 the first time). Some steps print nothing for 2 minutes: that is normal."
step "finding people (kept for the next run)"
$VENV/bin/python cctv/detect.py --site cctv/sites/$SITE.json --videos $DATA/videos --out $OUT/cache
step "cutting out their shapes (kept for the next run)"
$VENV/bin/python cctv/silhouettes.py --site cctv/sites/$SITE.json --videos $DATA/videos --out $OUT/cache
step "blurring and checking locations, about 2 minutes"
$VENV/bin/python cctv/process.py --site cctv/sites/$SITE.json --videos $DATA/videos --out $OUT
step "building the floor plan and 3D view"
$VENV/bin/python cctv/site_map.py --site cctv/sites/$SITE.json --calibration $DATA/calibration.json --out $OUT
step "finding people and the forklift on the floor plan, 2 to 3 minutes"
$VENV/bin/python cctv/track.py --site cctv/sites/$SITE.json --videos $DATA/videos --calibration $DATA/calibration.json --out $OUT
step "comparing with the warehouse system, checking the aisles"
# WMS=your_export.csv bash scripts/run_cctv.sh uses your own data (columns: location, occupied, article, quantity)
if [[ -n "${WMS:-}" ]]; then $VENV/bin/python cctv/report.py --wms "$WMS" --out $OUT
else $VENV/bin/python cctv/report.py --wms cctv/sites/${SITE}_wms_demo.csv --wms-demo --out $OUT; fi
step "rendering the videos"
$VENV/bin/python cctv/demo.py --out $OUT
echo; echo "DONE $(date +%H:%M:%S): $PWD/$OUT/index.html"
if command -v open >/dev/null && [[ -z "${NO_OPEN:-}" ]]; then open $OUT/index.html; fi
