#!/usr/bin/env bash
# Run on the Mac: make ONE file to send to whoever has the GPU (code at HEAD + the question table).
#   bash gpu/pack.sh   ->  medical-router-gpu.tar.gz
set -euo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"
test -f data/questions.parquet || { echo "Build the table first: python3 scripts/02_build_table.py"; exit 1; }
git diff --quiet HEAD -- . ':!data' || echo "note: uncommitted changes are NOT included (git archive packs HEAD)"
tmp=$(mktemp -d)
git archive --format=tar --prefix=medical-router/ HEAD | tar -x -C "$tmp"
mkdir -p "$tmp/medical-router/data"
cp data/questions.parquet "$tmp/medical-router/data/"
[ -f data/questions_holdout.parquet ] && cp data/questions_holdout.parquet "$tmp/medical-router/data/"
tar czf medical-router-gpu.tar.gz -C "$tmp" medical-router
rm -rf "$tmp"
echo "Send: $(pwd)/medical-router-gpu.tar.gz"
echo "They run:  tar xzf medical-router-gpu.tar.gz && cd medical-router && bash gpu/run.sh"
