#!/usr/bin/env bash
# Grader Audit from the paper (Section "Calibrating Grader Audit"): three judges from three
# providers grade one saved set of Claude Sonnet 5.5 BioASQ answers, and Claude Opus 5.5
# audits every reference answer against the BioASQ gold snippets.
#
# Usage (from the ProvGauge root):
#   SAVED=data/samples/bioasq_saved_answers.jsonl OUT=results/grader_audit GCP_PROJECT=my-project \
#     bash experiments/grader_audit/run_grader_audit.sh
#
# Keys: ANTHROPIC_API_KEY and OPENAI_API_KEY in the environment; the Gemini judge runs
# through Vertex AI with Application Default Credentials (gcloud auth application-default
# login). The panel file names the models; the cap of $3 covers priced models only.
set -euo pipefail
: "${SAVED:?set SAVED to the file written by build_saved_answers.py}"
: "${OUT:?set OUT to an output folder}"
: "${GCP_PROJECT:?set GCP_PROJECT for the Vertex AI Gemini judge}"
HERE=$(cd "$(dirname "$0")" && pwd)
VERTEX_ADC_TOKEN=$(gcloud auth application-default print-access-token); export VERTEX_ADC_TOKEN
mkdir -p "$OUT"
PANEL="$OUT/panel.json"
sed "s/\${GCP_PROJECT}/$GCP_PROJECT/" "$HERE/panel.json" > "$PANEL"
uv run provgauge grader-audit --cases "$SAVED" --panel "$PANEL" --audit all \
  --budget-usd 3 --out "$OUT" 2>&1 | tee "$OUT/run.log"
