#!/usr/bin/env bash
# Regime runs from the paper (Section "Calibrating the Regime Label"): Claude Sonnet 5.5
# answers each sample question with no documents; each run uses one judge.
#
# Usage (from the ProvGauge root):
#   SAMPLES=data/samples OUT=results/regime bash experiments/regime/run_regime.sh [haiku] [openai] [gemini]
# With no judge names, only the Claude Haiku 5.5 judge runs.
#
# Keys come from the environment: ANTHROPIC_API_KEY always; OPENAI_API_KEY for the openai
# judge; for the gemini judge (Vertex AI, OpenAI-compatible endpoint), set GCP_PROJECT and
# log in with `gcloud auth application-default login`. Optional: GCP_LOCATION (default
# global), OPENAI_JUDGE_MODEL (default gpt-5-mini), GEMINI_JUDGE_MODEL (default
# google/gemini-3.8-flash). Each run stops at a $2 cap on priced models; OpenAI and Gemini
# judge calls are priced only when you pass --price (see the README).
set -euo pipefail
: "${SAMPLES:?set SAMPLES to the folder written by experiments/datasets/build_samples.py}"
: "${OUT:?set OUT to an output folder}"
JUDGES=("${@:-haiku}")
mkdir -p "$OUT"

run() {  # $1 sample name, $2 tag, remaining args: judge flags
  local name=$1 tag=$2; shift 2
  local qfield=question
  [[ $name == pmc_* ]] && qfield=query
  uv run provgauge regime --cases "$SAMPLES/$name.jsonl" --question-field "$qfield" \
    --provider anthropic --model claude-sonnet-5-5 \
    --judge llm "$@" --budget-usd 2 --out "$OUT/${name}_$tag" > "$OUT/${name}_$tag.log" 2>&1
  echo "$name / $tag: exit $?"
}

for judge in "${JUDGES[@]}"; do
  case $judge in
    haiku)
      flags=(--judge-provider anthropic --judge-model claude-haiku-5-5) ;;
    openai)
      flags=(--judge-provider openai-compat --judge-base-url https://api.openai.com/v1
             --judge-model "${OPENAI_JUDGE_MODEL:-gpt-5-mini}" --judge-api-key-env OPENAI_API_KEY
             --judge-max-tokens 2048 --judge-max-tokens-param max_completion_tokens) ;;
    gemini)
      : "${GCP_PROJECT:?set GCP_PROJECT for the gemini judge}"
      loc=${GCP_LOCATION:-global}
      host=aiplatform.googleapis.com; [[ $loc != global ]] && host=$loc-aiplatform.googleapis.com
      VERTEX_ADC_TOKEN=$(gcloud auth application-default print-access-token); export VERTEX_ADC_TOKEN
      flags=(--judge-provider openai-compat
             --judge-base-url "https://$host/v1/projects/$GCP_PROJECT/locations/$loc/endpoints/openapi"
             --judge-model "${GEMINI_JUDGE_MODEL:-google/gemini-3.8-flash}" --judge-api-key-env VERTEX_ADC_TOKEN
             --judge-max-tokens 2048) ;;
    *) echo "unknown judge: $judge (use haiku, openai, gemini)"; exit 2 ;;
  esac
  run bioasq_factoid_100 "$judge" "${flags[@]}" &
  run pmc_100 "$judge" "${flags[@]}" &
done
wait
