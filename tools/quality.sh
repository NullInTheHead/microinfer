#!/bin/sh
# Recompute the four-window check after exporting the three GPT-2 variants.
set -eu
export THREADS=2 TILE=64
mkdir -p results
workfile=$(mktemp models/quality.XXXXXX)
python tools/ppl.py --windows 4 > "$workfile"
python tests/check_quality.py "$workfile"
mv "$workfile" results/quality.jsonl
