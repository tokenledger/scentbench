#!/usr/bin/env bash
# Fetch the BFCL v3 subsets used by bfcl_prompts.py. Upstream is Apache-2.0; we do not
# redistribute it. Writes to data/bfcl/, then upload to the Modal volume:
#   modal volume put scentbench-data data/bfcl /bfcl --force
set -euo pipefail
OUT="${1:-data/bfcl}"
B=https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main
mkdir -p "$OUT/possible_answer"
for f in BFCL_v3_simple.json BFCL_v3_multiple.json BFCL_v3_irrelevance.json \
         BFCL_v3_live_relevance.json BFCL_v3_live_irrelevance.json BFCL_v3_live_simple.json; do
  curl -sL "$B/$f" -o "$OUT/$f"
done
for f in BFCL_v3_simple.json BFCL_v3_multiple.json BFCL_v3_live_simple.json; do
  curl -sL "$B/possible_answer/$f" -o "$OUT/possible_answer/$f"
done
echo "fetched into $OUT"
