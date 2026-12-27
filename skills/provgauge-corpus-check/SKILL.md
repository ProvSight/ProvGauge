---
name: provgauge-corpus-check
description: Periodic check that an evaluation corpus and question set built with AI still measure retrieval. Use when a user generates documents, questions, or reference answers with a model and wants to know whether the set stays meaningful as it grows; when they ask to "check the corpus", "audit the eval set", or "run ProvGauge"; or on a schedule after each batch of generated questions. Runs the free ProvGauge input check every time, audits model-written answer keys, and runs the paid ProvGauge Regime, Grader Audit, and Lift diagnostics when their conditions hold, then compares the results with the previous run.
---

# ProvGauge corpus check

A question set built with a model can look healthy and still measure little. Generated
questions often repeat, contain their own answer, carry reference answers the corpus does
not support, or ask about facts the model under test already knows from training. Each of
these makes retrieval accuracy misleading. This skill measures them with ProvGauge, keeps
each run's reports, and states how the set changed since the last run.

## ProvGauge runs through the CLI or the MCP tools

Use the MCP tools when the `provgauge` MCP server is connected (`check_inputs`, `run_regime`,
`run_grader_audit`, `run_lift`, `read_report`). Otherwise run the CLI (`provgauge check`,
`provgauge regime`, `provgauge grader-audit`, `provgauge lift`). The MCP tools also include
`run_key_audit`, the same as `provgauge grader-audit --keys-only`. Both write the same report
files. If neither is available, tell the user to install it: `pip install 'provgauge[all]'`.

## Configuration lives in .provgauge/corpus-check.json

Every run reads `.provgauge/corpus-check.json` in the project root. On the first run the file
does not exist: ask the user for the values below, write the file, and show it to them.

```json
{
  "cases": "eval/questions.jsonl",
  "corpus": "eval/corpus.jsonl",
  "fields": {"question": "question", "answer": "answer"},
  "model": {"provider": "anthropic", "model": "claude-sonnet-5-5"},
  "judge": {"judge": "llm", "judge_provider": "anthropic", "judge_model": "claude-haiku-5-5"},
  "auditor": {"provider": "anthropic", "model": "claude-opus-5-5"},
  "keys_model_written": true,
  "regime_sample": 100,
  "budget_usd_per_run": 2.0,
  "panel": null
}
```

- `cases`: JSONL, one question per line with a reference answer. `corpus`: JSONL passages
  with `id`, `text`, and an optional `doc_id`. `fields` renames keys when the user's files
  use other names.
- `model` is the model the user's application answers with in production. Regime results
  describe that model only, so do not substitute a different one.
- `budget_usd_per_run` caps each paid diagnostic. The user sets it; never raise it without
  asking.
- `judge` grades Regime and Lift answers. Pick a judge from a different provider than
  `model`; the ProvGauge README lists measured judge error rates.
- `auditor` checks reference answers. `keys_model_written` is true when a model wrote the
  reference answers, which turns on the key audit.
- `panel` is the path to a Grader Audit panel file (at least two judges and an auditor), or
  null to skip Grader Audit. `examples/panel_recommended.json` in ProvGauge is a starting point.
- Rows can carry `source_passages`, the passages each question was written from. The key
  audit uses them as evidence, and the check uses them to link questions to documents.
  When the user's generator records them, ask for them to be kept in the cases file.

## Each run follows the same steps

Create a run folder `.provgauge/history/<UTC timestamp>/` and put every output under it.

1. **Input check (free, every run).** Run `provgauge check --cases <cases> --corpus <corpus>
   --sample <regime_sample> --out <run>/check` (MCP: `check_inputs` with `sample`). Duplicate
   questions and answers inside their question set its status. It also reports, for review,
   duplicate passages and references not found in the corpus, reports coverage (documents
   with at least one question, and the largest share of questions on one document), and
   writes a random sample for Regime.
2. **Key audit (paid, when `keys_model_written`).** Before running, copy
   `grader_audit.checkpoint.jsonl` from the previous run's `key-audit` folder into
   `<run>/key-audit/`, so questions audited before are reused and only new questions cost a
   call. Then run `provgauge grader-audit --keys-only --cases <cases> --auditor-provider ...
   --auditor-model ... --budget-usd <budget_usd_per_run> --out <run>/key-audit` (MCP:
   `run_key_audit`). The checkpoint matches rows by id, so a row whose question or answer
   changed under the same id keeps its old label; delete that row from the copied checkpoint.
3. **Regime (paid).** Run it on the first run, when at least 50 questions were added since
   the last Regime run, or when the user asks. Use `<run>/check/sample.jsonl` as the cases,
   the configured model and judge, `--budget-usd <budget_usd_per_run>`, and
   `--out <run>/regime`. It reports zero-context accuracy, the share of questions the model
   answers with no documents, and writes `needs_retrieval.jsonl`.
4. **Grader Audit (paid).** Run it only when `panel` is set and the cases carry the user's
   system answers (`system_answer`). It shows whether the grade depends on the judge and
   flags reference answers that look wrong, ambiguous, or unsupported.
5. **Lift (paid).** Run it only when the cases carry the system's retrieved chunks and the
   set has at least 200 graded questions (about 400 when the reader is a smaller model).
   With fewer, Lift reports Inconclusive most of the time and the spend buys little.

Before the first paid diagnostic in a session, tell the user which diagnostics will run,
on how many questions, and the cap, and wait for approval. A user who approved a recurring
schedule with a stated cap has approved runs within that cap.

## Compare each run with the previous one

Read the previous run's reports from the newest older folder in `.provgauge/history/` and
compare these numbers:

| Number | Report field | A rise means |
|---|---|---|
| Duplicate question groups | check `duplicate_question_groups` | the generator repeats questions |
| References in the question | check `references_in_question` | questions give away their answers |
| Share not found in the corpus | check `share_not_found_in_corpus` | references the corpus does not support, or answers paraphrased away from the text (review; exact matching) |
| Document coverage | check `document_coverage` | a fall means new documents without questions |
| Largest document share | check `largest_document_share` | questions concentrate on one document |
| Zero-context accuracy | regime `zero_context_accuracy` | more questions answerable from training data alone |
| Auditor flag rate | key audit `flag_rate` (Grader Audit (answer key)) | more reference answers that look wrong; about half of flags on real keys need no change |

Regime samples differ between runs, so treat a change in zero-context accuracy as real only
when the two 95% intervals (`ci95_low`, `ci95_high`) do not overlap.

## Tell the user what to change

Report a short table of the numbers above for this run and the previous one, the status of
each finding, the spend, and the report paths. Then list actions tied to what the reports
show:

- Duplicate questions or answers inside questions: name the ids (the report details list
  them) and suggest removing or rewriting those rows.
- References not found in the corpus: show a few of the listed ids with their question and
  reference, so the user can see whether the reference is wrong or only paraphrased.
- Regime label `PARAMETRIC-FRIENDLY` or `MIXED`: the model answers many questions without the
  corpus, so retrieval metrics on those questions do not show which passages it used.
  Suggest restricting retrieval metrics to `needs_retrieval.jsonl`, and asking the question
  generator for details specific to the corpus documents (names, figures, dates, and
  events that appear only there) instead of general facts.
- Low or falling coverage: list some documents without questions (the check details name
  them) and suggest generating questions from them.
- Key audit or Grader Audit flags: point to `review_queue.jsonl` for a person to settle.

State only what the reports show. Each report lists its own limitations; repeat the ones
that bear on the user's decision.

## Running the check on a schedule

The skill makes no schedule of its own. To run it after every batch or on a fixed interval,
the user can wrap it in their scheduler or agent loop with a stated budget cap.
