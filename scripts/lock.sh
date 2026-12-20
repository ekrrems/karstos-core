#!/usr/bin/env bash
# Freezes all dependency versions into conan.lock. Commit that file; revert the commit to undo an update.
set -euo pipefail
cd "$(dirname "$0")/.."
conan lock create . -s build_type=Release -s compiler.cppstd=17 --lockfile-out=conan.lock
echo "wrote conan.lock: commit it"
