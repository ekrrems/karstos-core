#!/usr/bin/env bash
# Builds the C++ core with Conan 2. The first run may compile OpenCV and Ceres (15-30 min).
#   bash scripts/build.sh
#   BUILD_TYPE=Debug bash scripts/build.sh
set -euo pipefail
cd "$(dirname "$0")/.."
BUILD_TYPE=${BUILD_TYPE:-Release}
PRESET=conan-$(echo "$BUILD_TYPE" | tr '[:upper:]' '[:lower:]')

conan profile detect --exist-ok
# a string, not an array: with bash 3.2 (macOS), an empty array fails under `set -u`
LOCK_ARG=""
if [[ -f conan.lock ]]; then
	LOCK_ARG="--lockfile=conan.lock"
	echo "using conan.lock (pinned versions + revisions)"
fi
conan install . --build=missing -s build_type="$BUILD_TYPE" -s compiler.cppstd=17 $LOCK_ARG
cmake --preset "$PRESET"
cmake --build --preset "$PRESET" -j
ctest --preset "$PRESET" --output-on-failure
echo
echo "binaries: build/$BUILD_TYPE/  (karstos_live, karstos_synth, karstos_map, karstos_eval)"
