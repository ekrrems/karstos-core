#!/usr/bin/env bash
# Shared by run_cctv.sh and test_clips.sh: ffmpeg, the AI models and the Python environment.
command -v ffmpeg >/dev/null || { echo "install ffmpeg: brew install ffmpeg"; exit 1; }
VENV=build/vision-venv
HF=https://huggingface.co

get() {  # file, url; never leaves half a file behind
	[[ -s "$1" ]] && return
	echo "downloading $(basename "$1")"
	mkdir -p "$(dirname "$1")"
	curl -fL --retry 3 --progress-bar -o "$1.part" "$2"
	mv "$1.part" "$1"
}
CLIP=$HF/Xenova/clip-vit-base-patch16/resolve/main
get data/models/clip_vision_model.onnx $CLIP/onnx/vision_model.onnx
get data/models/clip_text_model.onnx $CLIP/onnx/text_model.onnx
get data/models/clip_tokenizer.json $CLIP/tokenizer.json
SAM=$HF/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/main/onnx
for f in vision_encoder prompt_encoder_mask_decoder; do
	for e in onnx onnx_data; do get data/models/sam2/$f.$e $SAM/$f.$e; done
done
get data/models/depth_anything_v2_small.onnx $HF/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx
get data/models/yolox_m.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.onnx

if [[ ! -x $VENV/bin/python ]]; then
	PY=$(command -v python3.12 || command -v python3.13 || command -v python3.11) || { echo "needs Python 3.11 to 3.13"; exit 1; }
	"$PY" -m venv $VENV
fi
cmp -s cctv/requirements.txt $VENV/installed.txt || { $VENV/bin/pip install -q -r cctv/requirements.txt; cp cctv/requirements.txt $VENV/installed.txt; }
