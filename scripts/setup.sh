#!/usr/bin/env bash
# Installs everything after cloning. Safe to run again: it only adds what is missing.
#   bash scripts/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
VENV=build/vision-venv

if [[ "$(uname)" == Darwin && -z "${SKIP_BREW:-}" ]]; then
  xcode-select -p >/dev/null 2>&1 || { echo "Apple's compiler is missing. Run: xcode-select --install"; exit 1; }
  command -v brew >/dev/null || { echo "Homebrew is missing. Install it from https://brew.sh"; exit 1; }
  echo "programs (Brewfile)"
  brew bundle --no-upgrade --file Brewfile
fi
missing=""
for p in ffmpeg cmake ninja conan; do command -v $p >/dev/null || missing="$missing $p"; done
PY=$(command -v python3.12 || command -v python3.13 || true)
[[ -n "$PY" ]] || missing="$missing python3.12"
[[ -z "$missing" ]] || { echo "please install:$missing"; exit 1; }

echo "Python packages (requirements.txt)"
[[ -x $VENV/bin/python ]] || "$PY" -m venv $VENV
$VENV/bin/pip install -q -r requirements.txt
cp cctv/requirements.txt $VENV/installed.txt
$VENV/bin/python -c "import cv2, numpy, onnxruntime, tokenizers"
echo
echo "Ready. Next:"
echo "  bash scripts/run_cctv.sh     real warehouse: the dashboard (first time: 1.1 GB download, about 25 minutes)"
echo "  bash scripts/build.sh        builds the mapping core (first time up to 30 minutes), then:"
echo "  bash scripts/run_live.sh     phone simulation"
