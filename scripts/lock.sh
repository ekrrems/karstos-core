#!/usr/bin/env bash
# Freeze the current dependency graph (versions + recipe revisions) into conan.lock.
# Commit conan.lock. To roll back a bad update: git revert the lock commit and rebuild.
set -euo pipefail
cd "$(dirname "$0")/.."
conan lock create . -s build_type=Release -s compiler.cppstd=17 --lockfile-out=conan.lock
echo "wrote conan.lock: commit it"
