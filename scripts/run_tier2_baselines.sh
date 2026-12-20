#!/usr/bin/env bash
# Tier 2 video runs for the existing-model baselines (sequential).
set -u
cd "$(dirname "$0")/.."
for m in 2s:siglip2 yolov8x-oiv7 2s:fairface; do
  echo "=== $m $(date +%T)"
  uv run python scripts/run_tier2.py --model "$m" 2>&1 | grep -E "saved|Error|rror" | grep -v Warning
done
echo "=== done $(date +%T)"
