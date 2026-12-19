#!/usr/bin/env bash
# Fallback build without Conan, using Homebrew packages (quick to try, versions not pinned).
set -euo pipefail
cd "$(dirname "$0")/.."
brew install cmake ninja eigen opencv ceres-solver cpp-httplib
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
echo "binaries: build/"
