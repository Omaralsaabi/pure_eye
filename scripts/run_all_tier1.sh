#!/usr/bin/env bash
# Run every Tier 1 baseline on val and test, then score them.
set -u
cd "$(dirname "$0")/.."
MODELS=${MODELS:-"2s:siglip2 2s:ov0238 2s:fairface yolov8s-oiv7 yolov8x-oiv7 owlv2"}
for m in $MODELS; do
  for s in val test; do
    echo "=== $m $s $(date +%T)"
    uv run python scripts/run_tier1.py --model "$m" --split "$s" 2>&1 | grep -E "saved|Error|error" | grep -v Warning
  done
done
uv run python scripts/eval_tier1.py
