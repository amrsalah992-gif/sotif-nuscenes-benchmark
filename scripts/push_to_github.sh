#!/bin/bash
# Push benchmark to GitHub using CLT git (works when /usr/bin/git is broken).
set -euo pipefail
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export DEVELOPER_DIR=/Library/Developer/CommandLineTools
GIT="/Library/Developer/CommandLineTools/usr/bin/git"

cd "$REPO_DIR"

if [ ! -d .git ]; then
  "$GIT" init
  "$GIT" add -A
  "$GIT" commit -m "Initial benchmark release: SOTIF non-circular nuScenes benchmark"
fi

"$GIT" remote remove origin 2>/dev/null || true
"$GIT" remote add origin https://github.com/amrsalah992-gif/sotif-nuscenes-benchmark.git
"$GIT" branch -M main

echo "Pushing to GitHub (you will be prompted to sign in)..."
"$GIT" push -u origin main

echo "Done: https://github.com/amrsalah992-gif/sotif-nuscenes-benchmark"
