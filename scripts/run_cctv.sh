#!/usr/bin/env bash
# Storage check from fixed cameras: blur people, judge every marked location, open the result page.
#   bash scripts/run_cctv.sh
# First run: downloads the demo videos (106 MB) and the models (700 MB), then needs several minutes.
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
get data/models/yolox_m.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.onnx

if [[ ! -x $VENV/bin/python ]]; then
  PY=$(command -v python3.12 || command -v python3.13 || command -v python3.11) || { echo "needs Python 3.11 to 3.13"; exit 1; }
  "$PY" -m venv $VENV
fi
cmp -s cctv/requirements.txt $VENV/installed.txt || { $VENV/bin/pip install -q -r cctv/requirements.txt; cp cctv/requirements.txt $VENV/installed.txt; }

echo "finding people (kept for the next run)"
$VENV/bin/python cctv/detect.py --site cctv/sites/$SITE.json --videos $DATA/videos --out $OUT/cache
echo "blurring and checking locations"
$VENV/bin/python cctv/process.py --site cctv/sites/$SITE.json --videos $DATA/videos --out $OUT
echo "result: $PWD/$OUT/index.html"
if command -v open >/dev/null && [[ -z "${NO_OPEN:-}" ]]; then open $OUT/index.html; fi
