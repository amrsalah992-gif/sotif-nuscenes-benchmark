#!/bin/bash
# Create public GitHub repo and push. Requires: gh auth login
set -euo pipefail
REPO="${1:-sotif-nuscenes-benchmark}"
cd "$(dirname "$0")/.."
export DEVELOPER_DIR=/Library/Developer/CommandLineTools

if ! command -v gh >/dev/null 2>&1; then
  echo "Install GitHub CLI: brew install gh && gh auth login"
  exit 1
fi

if [ ! -d .git ]; then
  git init
  git add -A
  git commit -m "Initial public release: SOTIF non-circular nuScenes benchmark"
fi

gh repo create "$REPO" --public --source=. --remote=origin --push
echo "Published: https://github.com/$(gh api user -q .login)/${REPO}"
