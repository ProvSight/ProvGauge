#!/usr/bin/env bash
# Lift calibration grid from the paper (Section "Calibrating Lift"): two corpora (PMC case
# reports, LoCoMo) by two readers (Claude Sonnet 5.5, GPT-6.2 Sol), three planted clients
# each (oracle, distractor, bm25). Claude Haiku 5.5 judges every run.
#
# Usage (from the ProvGauge root):
#   PMC=data/lift/pmc LOCOMO=data/lift/locomo OUT=results/lift \
#     bash experiments/lift/run_lift_grid.sh [pmc_sonnet] [pmc_sol] [locomo_sonnet] [locomo_sol]
# With no cell names, all four cells run; cells run in parallel, clients within a cell in turn.
#
# Keys: ANTHROPIC_API_KEY, and OPENAI_API_KEY for the Sol cells. GPT-6.2 Sol is priced at
# $2 / $10 per 1M tokens here (the OpenAI price on 2026-11-30); update --price if it changed.
# Each run stops at a $3 cap. In the paper the four cells cost about $6.70 in total.
set -euo pipefail
: "${PMC:?set PMC to the folder written by build_pmc.py}"
: "${LOCOMO:?set LOCOMO to the folder written by build_locomo.py}"
: "${OUT:?set OUT to an output folder}"
CELLS=("${@:-pmc_sonnet pmc_sol locomo_sonnet locomo_sol}")
read -r -a CELLS <<< "${CELLS[*]}"
mkdir -p "$OUT"
SONNET=(--provider anthropic --model claude-sonnet-5-5)
SOL=(--provider openai-compat --model gpt-6.2-sol --base-url https://api.openai.com/v1
     --api-key-env OPENAI_API_KEY --max-tokens 4096 --max-tokens-param max_completion_tokens
     --price gpt-6.2-sol=2,10)

cell() {  # $1 cell name; reads the corpus and reader from the name
  local name=$1 dir reader
  case $name in
    pmc_*) dir=$PMC ;;
    locomo_*) dir=$LOCOMO ;;
  esac
  case $name in
    *_sonnet) reader=("${SONNET[@]}") ;;
    *_sol) reader=("${SOL[@]}") ;;
  esac
  for client in oracle distractor bm25; do
    local status=0
    uv run provgauge lift --cases "$dir/cases_$client.jsonl" --corpus "$dir/corpus.jsonl" "${reader[@]}" \
      --judge llm --judge-provider anthropic --judge-model claude-haiku-5-5 \
      --budget-usd 3 --out "$OUT/${name}_$client" > "$OUT/${name}_$client.log" 2>&1 || status=$?
    echo "$name $client: exit $status"
  done
}

for c in "${CELLS[@]}"; do
  case $c in
    pmc_sonnet|pmc_sol|locomo_sonnet|locomo_sol) cell "$c" & ;;
    *) echo "unknown cell: $c"; exit 2 ;;
  esac
done
wait
