#!/usr/bin/env bash
# Build karstos-core with Conan 2 (dependencies pinned through conan.lock once it exists).
#   bash scripts/build.sh            # Release
#   BUILD_TYPE=Debug bash scripts/build.sh
# First run builds OpenCV/Ceres from source if no prebuilt binary matches your Mac (15-30 min).
set -euo pipefail
cd "$(dirname "$0")/.."
BUILD_TYPE=${BUILD_TYPE:-Release}
PRESET=conan-$(echo "$BUILD_TYPE" | tr '[:upper:]' '[:lower:]')

conan profile detect --exist-ok
# plain string (not an array): macOS ships bash 3.2, where an empty array trips `set -u`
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
