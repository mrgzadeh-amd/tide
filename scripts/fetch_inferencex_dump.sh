#!/usr/bin/env bash
# Fetch and extract an InferenceX DB dump from GitHub Releases.
#
# Usage: scripts/fetch_inferencex_dump.sh <YYYY-MM-DD> [<target_dir>]
#
# Example:
#   scripts/fetch_inferencex_dump.sh 2026-05-11 /tmp/ix
#
# Requires `gh` (GitHub CLI) authenticated.

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <YYYY-MM-DD> [<target_dir>]" >&2
    echo "  List available dates with: gh release list --repo SemiAnalysisAI/InferenceX-app" >&2
    exit 1
fi

DATE="$1"
TARGET="${2:-./inferencex-${DATE}}"
TAG="db-dump/${DATE}"
ZIP_NAME="inferencex-dump-${DATE}.zip"

mkdir -p "$TARGET"
cd "$TARGET"

echo "Downloading $TAG from SemiAnalysisAI/InferenceX-app..."
gh release download "$TAG" \
    --repo SemiAnalysisAI/InferenceX-app \
    --pattern '*.zip' \
    --clobber

if [[ ! -f "$ZIP_NAME" ]]; then
    echo "Error: expected $ZIP_NAME after download, not found" >&2
    exit 1
fi

# Extract only the files TIDE needs (the full dump is ~13GB unzipped; we
# only need ~70MB of benchmark_results.json + configs.json).
echo "Extracting benchmark_results.json and configs.json..."
unzip -j -o "$ZIP_NAME" \
    "inferencex-dump-${DATE}/benchmark_results.json" \
    "inferencex-dump-${DATE}/configs.json"

ls -la benchmark_results.json configs.json
echo
echo "Ready. Score with:"
echo "  scripts/score_inferencex.py $TARGET --hardware mi355x"
