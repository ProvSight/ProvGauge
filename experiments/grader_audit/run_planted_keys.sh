#!/usr/bin/env bash
# Answer-key auditor recall on planted key errors (Section "Calibrating Grader Audit").
# Claude Opus 5.5 audits every row; the two string judges are free and only satisfy the
# panel format. Opus has a built-in price, so the $4 cap covers all spend.
#
# Usage (from the ProvGauge root, with ANTHROPIC_API_KEY set):
#   PLANTED=data/planted OUT=results/planted_keys bash experiments/grader_audit/run_planted_keys.sh
set -euo pipefail
: "${PLANTED:?set PLANTED to the folder written by build_planted_keys.py}"
: "${OUT:?set OUT to an output folder}"
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
uv run provgauge grader-audit --cases "$PLANTED/planted_keys.jsonl" --panel "$HERE/panel_planted.json" \
  --audit all --budget-usd 4 --out "$OUT" > "$OUT/run.log" 2>&1
uv run python "$HERE/score_planted_keys.py" --truth "$PLANTED/planted_keys_truth.jsonl" \
  --checkpoint "$OUT/grader_audit.checkpoint.jsonl" --out "$OUT/score.json"
