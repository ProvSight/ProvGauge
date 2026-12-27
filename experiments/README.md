# Experiments reproduce every result in the ProvGauge paper

These scripts rebuild the inputs, run the model calls, and compute the tables and figure in
*Auditing RAG and Agent-Memory Evaluations with Measured Error Rates*. ProvGauge does not
redistribute any dataset or any label derived from one: each script takes the path to your
own copy. Inputs go in `data/` and outputs in `results/` by convention; both folders are
gitignored.

Run every command from the repository root after `uv sync --all-extras`. Model keys come
from the environment (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`); the Gemini judge runs through
Vertex AI with Application Default Credentials (`gcloud auth application-default login`
and `GCP_PROJECT`).

## Obtain the datasets yourself

| Dataset | Where to get it | Used for |
|---|---|---|
| BioASQ training set (`training13b.json` in the paper) | Register at [bioasq.org](http://bioasq.org) and download the Task B training data | Regime, Grader Audit |
| PMC open-access case reports | Fetched from PubMed Central with NCBI E-utilities by `datasets/fetch_pmc_case_reports.py` (NCBI asks for your email address) | Regime, Lift |
| LoCoMo (`locomo10.json`) | The authors' repository, [github.com/snap-research/locomo](https://github.com/snap-research/locomo) | Lift |

PubMed Central keeps adding case reports, and `datasets/build_pmc_qa.py` asks a model to
write the questions, so a rebuilt PMC set differs from the paper's. The BioASQ and LoCoMo
inputs rebuild exactly from the same source files.

## Build the inputs

```bash
python experiments/datasets/fetch_pmc_case_reports.py --out data/pmc-case-reports/raw.jsonl \
  --n 150 --year-from 2024 --year-to 2026 --email you@example.org
uv run python experiments/datasets/build_pmc_qa.py --in data/pmc-case-reports/raw.jsonl \
  --out data/pmc-case-reports/qa.jsonl --n-per-report 2 --budget-usd 8
python experiments/datasets/build_samples.py --bioasq PATH/training13b.json \
  --pmc-qa data/pmc-case-reports/qa.jsonl --out data/samples
```

## Regime (paper Section 6)

```bash
SAMPLES=data/samples OUT=results/regime bash experiments/regime/run_regime.sh haiku openai gemini
uv run python experiments/regime/regime_curve.py \
  --judge haiku results/regime/bioasq_factoid_100_haiku results/regime/pmc_100_haiku \
  --judge openai results/regime/bioasq_factoid_100_openai results/regime/pmc_100_openai \
  --judge gemini results/regime/bioasq_factoid_100_gemini results/regime/pmc_100_gemini \
  --out results/regime_curve.json
```

The paper's Regime runs predate a fix to the abstention rule (a leading sentence now counts
as a decline only when it is a bare decline such as "I don't know."). Replaying the saved
answers under the current rule changes the grade of one BioASQ answer and one PMC answer
and changes no label.

## Grader Audit (paper Section 5)

```bash
python experiments/grader_audit/build_saved_answers.py --bioasq PATH/training13b.json \
  --sample data/samples/bioasq_factoid_100.jsonl \
  --regime-run results/regime/bioasq_factoid_100_haiku --out data/samples/bioasq_saved_answers.jsonl
SAVED=data/samples/bioasq_saved_answers.jsonl OUT=results/grader_audit GCP_PROJECT=my-project \
  bash experiments/grader_audit/run_grader_audit.sh
```

Judge error rates need reference labels for the saved answers. ProvGauge does not ship the
paper's labels, because they derive from BioASQ. Review `results/grader_audit/review_queue.jsonl`
and the remaining rows yourself, write a labels file in the format described in
`grader_audit/judge_errors.py`, then run:

```bash
uv run python experiments/grader_audit/judge_errors.py \
  --checkpoint results/grader_audit/grader_audit.checkpoint.jsonl \
  --labels my_labels.jsonl --out results/judge_errors.json
```

The same labels give the error rates of the free string judges (`exact`, `contains`,
`contains-spelling`), with no model calls:

```bash
uv run python experiments/grader_audit/string_judge_errors.py \
  --saved data/samples/bioasq_saved_answers.jsonl \
  --labels my_labels.jsonl --out results/string_judge_errors.json
```

Auditor recall on planted key errors:

```bash
python experiments/grader_audit/build_planted_keys.py \
  --saved-answers data/samples/bioasq_saved_answers.jsonl \
  --audit-checkpoint results/grader_audit/grader_audit.checkpoint.jsonl --out data/planted
PLANTED=data/planted OUT=results/planted_keys bash experiments/grader_audit/run_planted_keys.sh
```

## Lift (paper Section 4)

```bash
uv run python experiments/lift/build_pmc.py --raw data/pmc-case-reports/raw.jsonl \
  --qa data/pmc-case-reports/qa.jsonl --out data/lift/pmc
uv run python experiments/lift/build_locomo.py --locomo PATH/locomo10.json --out data/lift/locomo
PMC=data/lift/pmc LOCOMO=data/lift/locomo OUT=results/lift bash experiments/lift/run_lift_grid.sh
uv run python experiments/lift/score_grid.py --results results/lift --out results/lift_grid.json
uv run --with matplotlib python paper/make_figures.py --grid results/lift_grid.json
```

`score_grid.py` recomputes verdict stability, the noise floor, and the detection curve for
planted effects from the saved rows, with no model calls. Each curve row also gives the share
of replicates on which the initial equivalence rule (paper Section 4.5) would have returned
"no measurable advantage", computed on the same draws. The `replicates` field gives, for every
replicate, the true gain of the client over each baseline in the mixed population and the
verdict of both rules at each sample size. Section 4.5 counts a finding of equivalence as an
error on the replicates whose gain over at least one baseline reaches the 5-point margin.

### Regrading the grid and auditing Mem0

The paper reports the grid under a majority of three judges. `experiments/memory_audit/regrade_lift.py`
regrades a Lift run's saved answers without reader calls (GPT-5-mini grades every answer
the Lift judge graded; Claude Opus 5.5 grades the disagreements) and writes a checkpoint in
Lift's format that `score_grid.py` reads. `paper/grid_numbers.py` prints every grid
statistic the paper quotes. For each of the 12 grid runs:

```
uv run python experiments/memory_audit/regrade_lift.py --lift results/lift/locomo_sonnet_bm25 \
  --cases data/lift/locomo/cases_bm25.jsonl --out results/regrade/locomo_sonnet_bm25 --candidates 50 --budget-usd 1
uv run python experiments/lift/score_grid.py --cell "locomo_sonnet=results/regrade/locomo_sonnet_{}" ... \
  --out results/grid_majority.json
python paper/grid_numbers.py --grid results/grid_majority.json --regrade results/regrade
```

In the Mem0 audit (paper Section 7),
`mem0_locomo.py` builds Mem0's memories and the Lift input in a separate virtual
environment, Lift, Regime, and Grader Audit run on it, and `regrade_lift.py` regrades the
Lift answers. `build_review.py` builds the blind human review of the regrade, `review_ui.py` serves a
local page that records the reviewer's grades in the sheet, and `score_review.py` scores it.
`extend_locomo_sample.py` extends the 120 questions to a larger random sample by the same
rule; the 400-question run searches the finished memories for the added questions, runs
Lift on all 400, and regrades them with GPT-6.2 Sol as the second judge
(`regrade_lift.py --second-model gpt-6.2-sol`), because OpenAI retired GPT-5-mini.

### Reviewing the LoCoMo answer keys

The key reviews of Section 7 run without judge calls, except the key audit of the added
questions. Each review sheet is blind: it mixes the keys under review with control keys,
shuffles them, and keeps the labels in a separate key file. `review_ui.py` serves the sheet
and, with `--corpus`, shows the whole conversation and searches it, because the reviewer
judges each key against the whole conversation.

1. Audit the keys of the added questions. `build_key_audit_cases.py` copies each question's
   cited evidence turn into `source_passages`, and the Grader Audit labels each key in
   key-only mode (Claude Opus 5.5, about $1.20 for 280 keys):

   ```
   python3 experiments/memory_audit/build_key_audit_cases.py --locomo data/locomo10.json \
     --questions runs/mem0-400-2026-12-17/questions_new.jsonl \
     --corpus runs/preprint/locomo/corpus.jsonl --out runs/mem0-400-2026-12-17/key_audit_cases.jsonl
   provgauge grader-audit --cases runs/mem0-400-2026-12-17/key_audit_cases.jsonl --keys-only \
     --auditor-provider anthropic --auditor-model claude-opus-5-5 \
     --auditor-api-key-env ANTHROPIC_API_KEY --budget-usd 3 --out runs/mem0-400-2026-12-17/key_audit
   ```

2. Review the flagged keys with an equal number of keys that the auditor labeled OK, once
   for each audit (the first 120 questions used `all_grader_audit/report.json` and the
   cases of the 120-question run):

   ```
   python3 experiments/memory_audit/build_key_review.py \
     --audit runs/mem0-400-2026-12-17/key_audit/report.json \
     --saved runs/mem0-400-2026-12-17/key_audit_cases.jsonl \
     --corpus runs/preprint/locomo/corpus.jsonl --out runs/mem0-400-2026-12-17/key_review
   python3 experiments/memory_audit/review_ui.py --review runs/mem0-400-2026-12-17/key_review \
     --corpus runs/preprint/locomo/corpus.jsonl
   python3 experiments/memory_audit/build_key_review.py --score --out runs/mem0-400-2026-12-17/key_review
   ```

3. Compare the reviews with the independent audit of LoCoMo
   ([github.com/dial481/locomo-audit](https://github.com/dial481/locomo-audit), CC BY-NC
   4.0). Download its `errors.json` yourself; this repository leaves it out.
   `compare_external_audit.py` maps its question ids to ours, checks each question against
   `locomo10.json`, and with `--write-dispute` writes the selection for a third blind sheet:
   the keys that the audit lists and our reviews judged sound or never examined, with
   controls that neither source found defective. `cases400.jsonl` is the concatenation of
   the evidence cases of the first 120 questions and `key_audit_cases.jsonl`.

   ```
   uv run python experiments/memory_audit/compare_external_audit.py --errors errors.json \
     --locomo data/locomo10.json \
     --audit runs/mem0-2026-12-06/all_grader_audit/report.json \
     --audit runs/mem0-400-2026-12-17/key_audit/report.json \
     --review runs/mem0-2026-12-06/key_review --review runs/mem0-400-2026-12-17/key_review \
     --write-dispute runs/mem0-400-2026-12-17/dispute_review
   python3 experiments/memory_audit/build_key_review.py \
     --audit runs/mem0-400-2026-12-17/dispute_review/selection.json \
     --saved runs/mem0-400-2026-12-17/dispute_review/cases400.jsonl \
     --corpus runs/preprint/locomo/corpus.jsonl --controls 15 --seed 20261226 \
     --out runs/mem0-400-2026-12-17/dispute_review
   ```

4. After the third review, rerun the comparison with all three review folders and the Lift
   run. It prints the agreement with the independent audit, the final list of defective
   keys, and Lift's verdicts without our defective questions and without every question
   that either source lists. `key_defect_bound.py` gives the worst-case bound for the same
   keys:

   ```
   uv run python experiments/memory_audit/compare_external_audit.py --errors errors.json \
     --locomo data/locomo10.json --audit runs/mem0-2026-12-06/all_grader_audit/report.json \
     --audit runs/mem0-400-2026-12-17/key_audit/report.json \
     --review runs/mem0-2026-12-06/key_review --review runs/mem0-400-2026-12-17/key_review \
     --review runs/mem0-400-2026-12-17/dispute_review --run runs/mem0-400-2026-12-17
   uv run python experiments/memory_audit/key_defect_bound.py \
     --run runs/mem0-2026-12-06 --run runs/mem0-400-2026-12-17 --ids <the printed list>
   ```

## Model spend in the paper

| Experiment | Priced spend |
|---|---|
| Regime, six runs | $0.96 (Claude calls; OpenAI and Gemini judge calls were not priced) |
| Grader Audit, one run | $0.59 (Claude calls; OpenAI and Gemini judge calls were not priced) |
| Planted key errors | $0.61 |
| Lift grid, 12 runs | $6.73 |
| Regrade of the Lift grid | $1.22 |
| Mem0 audit (memory construction $21.15, Lift $10.37, Regime $0.15, Grader Audit $0.49, regrade $0.52) | $32.68 |
| Screen for a strict judge from another provider | $1.86 (Gemini calls at upper-bound price estimates) |
| Regrade of the Mem0 answers by the seven screened judges | $10.37 (Gemini calls at upper-bound price estimates; $10.367, against $10.371 for the Mem0 Lift run) |
| Mem0 audit extended to 400 questions (Lift $23.64 for the 280 added questions, regrade of all 400 $1.70) | $25.34 |
| Key audit of the 280 added LoCoMo keys | $1.18 |
| Regrade of the gate-declined BioASQ answer | under $0.01 |
| Total | $81.54 |

Hosted models change over time, so a rerun can give different numbers. Every report records
the requested model names and the input file hashes; the call log below also records the
model identifiers that the providers returned.

## Raw outputs and run parameters are archived

Setting `PROVGAUGE_CALL_LOG` to a file path makes every model adapter append one JSON line
per call: the full request (model, messages, system prompt, token limit, sampling and effort
settings), the parsed result with token usage, latency, stop reason, and request ID, the
model identifier that the API returned, and the raw response body. The log contains no API
keys. It does contain dataset text, so it stays with the local run outputs. Calls that
Mem0 makes through its own OpenAI client during memory construction do not pass through
these adapters and are not logged; Mem0's history database in the run folder holds its
outputs.

A run script sets the variable before the first model call and archives the run when it
finishes:

```bash
export PROVGAUGE_CALL_LOG="$S/calls.jsonl"
# ... provgauge or experiment commands ...
uv run python experiments/archive_runs.py --archive ~/Documents/Code/ProvGauge-archive \
  --run "${S:t}"
```

`archive_runs.py` copies each run folder (without virtual environments, bytecode, or `.env`
files) into the archive, records `pip freeze` output for any virtual environment in place
of the environment, copies the input files that reports and run scripts reference outside
the run folder, and writes a manifest with the SHA-256 of every file, the text of every run
script, and the `run` block of every report. Each invocation also stores a snapshot of the
ProvGauge source and `uv.lock`. A changed file replaces its archived copy only after the
script moves that copy to `superseded/<timestamp>/`, and the script refuses any file that
contains a string shaped like an API key. The archive holds third-party dataset text and is
not for redistribution.
