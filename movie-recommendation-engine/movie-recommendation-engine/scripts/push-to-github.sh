#!/usr/bin/env bash
# Pushes this repository (with its full commit history) to YOUR GitHub repo.
#   1. Create an empty repo on GitHub (no README/license).
#   2. bash scripts/push-to-github.sh https://github.com/<your-username>/<repo>.git
# Authentication uses your own git credentials (credential manager, SSH key, or `gh auth login`).
set -euo pipefail
REPO_URL="${1:?usage: bash scripts/push-to-github.sh https://github.com/<user>/<repo>.git}"
git remote remove origin 2>/dev/null || true
git remote add origin "$REPO_URL"
git branch -M main
git push -u origin main
