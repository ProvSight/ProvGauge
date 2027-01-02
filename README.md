# ProvGauge

ProvGauge audits RAG and agent-memory evaluations. It runs on your own system and
data and reports whether your evaluation metrics can measure what they claim, with
the method, limitations, and a reproduce command attached to every number.

**Status**: 1.0.0. ProvGauge Regime, ProvGauge Grader Audit, and ProvGauge Lift are stable:
their commands, options, input format, and report fields change only with a new major
version. Further diagnostics follow in the order listed under "Diagnostics".

**Project page**: https://www.provsight.com/provgauge/

**Preprint**: [Auditing RAG and Agent-Memory Evaluations with Measured Error Rates](https://doi.org/10.48550/arXiv.2612.43880) on arXiv.
The preprint's runs used the development version 0.1.0.dev0, which each run's `report.json`
records. Version 1.0.0 has the same commands, options, input format, and report fields, and
it produces the same results.

## ProvGauge Regime shows whether retrieval metrics mean anything on your questions

Many evaluation sets contain questions the model answers correctly from its
training data alone. On those questions, retrieval metrics and passage-relevance
labels do not show which passages the model used, and a "show the source" feature
cites passages the model did not need.

`provgauge regime` asks your model each question with no retrieved context,
grades the answers against your reference answers, and reports:

- zero-context accuracy with a 95% interval;
- a regime label: `PARAMETRIC-FRIENDLY`, `MIXED`, or `INSTANCE-SPECIFIC`;
- a status: `Action recommended`, `No action needed`, or `Inconclusive`;
- `needs_retrieval.jsonl`: the subset of your rows where retrieval metrics are
  interpretable, in your original format.

## Quick start

```bash
pip install 'provgauge[all]'   # or: uv sync --all-extras
```

Run the offline demo (no key, no network):

```bash
provgauge regime --cases examples/golden_sample.jsonl \
  --provider mock --mock-knowledge examples/mock_knowledge.json --out runs/demo
```

Run against a real model. Use the model and settings your application uses in
production, because the result describes that configuration:

```bash
# Any OpenAI-compatible endpoint (OpenAI, Azure, Gemini, Together, vLLM, LM Studio)
provgauge regime --cases eval.jsonl \
  --provider openai-compat --base-url https://api.openai.com/v1 \
  --model gpt-4o-mini --api-key-env OPENAI_API_KEY \
  --judge llm --judge-provider anthropic --judge-model claude-sonnet-5-5 \
  --budget-usd 5 --out runs/regime

# Claude
provgauge regime --cases eval.jsonl --provider anthropic --model claude-opus-5-5 \
  --effort medium --judge contains --budget-usd 5 --out runs/regime
```

Input is JSONL with one question per line. `id` and `answer` are optional key
names; `--id-field`, `--question-field`, and `--answer-field` rename them. A list
answer counts as several acceptable answers.

```json
{"id": "q1", "question": "What is the capital of France?", "answer": "Paris"}
{"id": "q2", "question": "Which gas do plants absorb?", "answer": ["carbon dioxide", "CO2"]}
```

## ProvGauge Grader Audit shows whether the grade depends on the judge or the key

`provgauge grader-audit` reads saved answers from your system (no live access) and
grades each one with every judge in a panel file. It reports:

- accuracy per judge with a 95% interval, the spread between judges, and pairwise
  agreement (Cohen's kappa);
- an answer-key audit: an auditor model labels each reference answer OK, WRONG,
  AMBIGUOUS, or UNSUPPORTED (against evidence passages when the row has them);
- `review_queue.jsonl`: every row where the judges disagree or the auditor flagged
  the reference, with blank fields for a person's verdict.

```bash
provgauge grader-audit --cases answers.jsonl --panel panel.json --budget-usd 5 --out runs/grader-audit
```

Each row needs `question`, `answer`, and `system_answer` (`--system-answer-field`
renames it). `source_passages` (the passages the question was written from) or
`retrieved_chunks` give the auditor evidence; `source_passages` comes first when a row has
both. The panel file lists at least two judges and an optional auditor;
`examples/panel_recommended.json` shows the panel the paper measured and
`examples/panel_mock.json` an offline one. Each entry takes the same settings
as the model flags (`provider`, `model`, `base_url`, `api_key_env`, `max_tokens`,
`max_tokens_param`, `effort`, `temperature`, `timeout`), plus `kind` (`llm`, `contains`,
`contains-spelling`, or `exact`) and `trials`. An optional top-level `prices` object gives per-model prices
in the `--price` format below, for example `{"gpt-5-mini": [0.25, 2.0]}`.

### A key-only audit checks reference answers before any system exists

`--keys-only` runs the auditor alone. Rows need only `question` and `answer`, ideally with
`source_passages`; no judges and no system answers are needed, and the run costs one
auditor call per question. Use it on answer keys a model wrote.

```bash
provgauge grader-audit --keys-only --cases questions.jsonl \
  --auditor-provider anthropic --auditor-model claude-opus-5-5 --budget-usd 5 --out runs/key-audit
```

```json
{"id": "q1", "question": "What dose was given?", "answer": "40 mg", "source_passages": ["The patient received 40 mg daily."]}
```

In the paper, the auditor (Claude Opus 5.5) flagged all 30 planted key errors and 1 of 54
untouched keys. On natural BioASQ keys, review confirmed 8 of its 16 flags, so expect about
half of the flags on a real set to need no change. Every flag goes to `review_queue.jsonl`.

### Choosing judges: measured error rates

Regime and Lift take one judge (`--judge`); Grader Audit takes a panel. The string judges
are free and run offline:

- `exact` accepts an answer whose words equal a reference's words.
- `contains` (the default) accepts an answer that contains a reference as a sequence of
  whole words. A leading "the", "a", or "an" in the reference is optional, and a word may
  differ by the ending "s", "es", or "ly".
- `contains-spelling` also accepts a word of five or more letters that differs from the
  reference word by one character ("tumour" and "tumor", or a typo). It also accepts
  different terms that differ by one character, such as "ileum" and "ilium".

Before matching, the string judges lowercase both texts, fold accents to the base letter,
write number words up to ninety-nine as digits, write "%" as "percent", and remove
thousands separators and a hyphen between a letter and a digit ("IL-6"). The string judges support English
text only: they remove letters outside the Latin alphabet, so use an LLM judge for other
languages.

The string judges mark a paraphrased correct answer wrong, so use an LLM judge when answers
are free text, and pick one from a different provider than the model under test. The paper
measured three LLM judges on 100 saved BioASQ answers against reviewed labels (22 model
drafts an author accepted, 78 model spot checks), and
`experiments/grader_audit/string_judge_errors.py` measures the string judges on the same
answers and labels. The LLM judges' counts cover the 99 answers that reached them: an
earlier abstention rule declined one correct answer before any judge graded it.

| Judge | Errors (95% interval) | Marked a correct answer wrong | Marked a wrong answer correct |
|---|---|---|---|
| Gemini 3.8 Flash | 1 of 99 (0 to 6) | 1 | 0 |
| Majority of the three | 3 of 99 (1 to 9) | 3 | 0 |
| GPT-5-mini | 4 of 99 (2 to 10) | 3 | 1 |
| Claude Haiku 5.5 | 11 of 99 (6 to 19) | 11 | 0 |
| `contains-spelling` | 34 of 100 (26 to 44) | 33 | 1 |
| `contains` | 35 of 100 (26 to 45) | 34 | 1 |
| `exact` | 90 of 100 (83 to 95) | 90 | 0 |

Most `contains` errors on these answers are paraphrases, which no string rule matches. The
number handling and the word endings each recovered one answer, and the spelling tolerance
recovered one more.

These numbers come from one domain and one answer style; a judge's error rate on your data
can differ, which is what Grader Audit measures. A majority vote made fewer errors than the
weakest judge and more than the strongest. Haiku's errors were systematic (it repeated its
verdict on 98 of 100 answers), so voting over repeated calls of one judge (`--judge-trials`)
does not remove them.

`examples/panel_recommended.json` sets up those three judges and the Opus auditor. It needs
`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, and, for Gemini through Vertex AI, your project id in
place of `YOUR_GCP_PROJECT` and an access token in `VERTEX_ADC_TOKEN`
(`export VERTEX_ADC_TOKEN=$(gcloud auth print-access-token)`; the token expires after about
an hour). Add a `prices` entry for the OpenAI and Gemini models so their spend counts
against `--budget-usd`. To use fewer providers, delete entries; the panel needs at least
two judges.

## ProvGauge Lift compares your retrieval with flat BM25 at the same token budget

`provgauge lift` reads your system's logged retrieval and your corpus. For each
question it counts the tokens of the evidence your system retrieved, then builds flat
baselines from the corpus that fit the same count: BM25 top-ranked passages (`bm25`) and
the same passages in corpus order (`doc_order`). One reader model answers every arm with
the same prompt, and one judge grades every answer, so the arms differ only in their
evidence. Two controls run at the same budget: no documents and random passages.

```bash
provgauge lift --cases logs.jsonl --corpus corpus.jsonl \
  --provider anthropic --model claude-sonnet-5-5 --judge llm \
  --judge-provider openai-compat --judge-model gpt-5-mini --judge-base-url https://api.openai.com/v1 \
  --judge-api-key-env OPENAI_API_KEY --judge-max-tokens 2048 --judge-max-tokens-param max_completion_tokens \
  --price gpt-5-mini=IN,OUT --budget-usd 10 --out runs/lift
```

Replace `IN,OUT` with current prices, so the judge's spend counts against the cap.
Each case row needs `question`, `answer`, and `retrieved_chunks` (a list of strings or
of `{"id", "text"}` objects). `system_answer` is optional; when present, the report
compares its grades with the re-read client arm, which shows whether the reader in the
run behaves like production. An optional `trace` object with `aux_tokens` (query-time
model tokens besides the reader: rewriting, reranking, extra hops) and `ingest_tokens`
(the answer's share of indexing and memory-construction tokens) enables two more budget
tiers, in which those tokens become extra evidence budget for the baseline. When every row
logs `aux_tokens` of 0, the query tier would repeat the evidence tier, so it does not run.
An optional
`corpus_scope` (a `doc_id` or a list of them) limits the baselines and the random control
to those documents, for systems that search one user's or one tenant's data. Each corpus
row needs `id` and `text`, with an optional `doc_id`; line order counts as the order of
passages within their documents.

The report gives one finding per tier. `action` means a flat baseline answered
significantly more questions correctly (exact McNemar test, Holm-adjusted), or the
95% interval on your system's gain lies below the margin (`--margin`, default 5 points).
`no_action` means your system beat every baseline significantly. Below
`--min-questions` (default 100) the finding is `inconclusive`.

How many questions you need depends on how often the reader and the judge treat the same
evidence differently. In the paper's calibration (two corpora, PMC case reports and LoCoMo;
two readers, Claude Sonnet 5.5 and GPT-6.2 Sol; gains and losses planted by mixing
known-good and known-bad retrieval), Lift never returned a verdict in the wrong direction.
To detect a 10-point gain at least 80% of the time:

| Judge | Reader | Questions answered differently on the same evidence | Questions needed |
|---|---|---|---|
| Majority of three judges | GPT-6.2 Sol | 0 to 3 of 120 | 100 to 200 (80% to 82% at 100) |
| Majority of three judges | Claude Sonnet 5.5 | 2 to 5 of 120 | 100 to 200 (77% to 80% at 100) |
| Claude Haiku 5.5 alone | GPT-6.2 Sol | 0 to 3 of 120 | 100 to 200 (78% to 80% at 100) |
| Claude Haiku 5.5 alone | Claude Sonnet 5.5 | 10 to 11 of 120 | 200 to 400 (78% to 84% at 200) |

Haiku rejects correct answers that are worded differently from the reference answer.
Sonnet writes long, qualified answers, so with Haiku as the only judge its runs need about
twice as many questions. When the system's evidence changes how the reader words its
answers, a strict judge can also change the verdict: in the paper's audit of Mem0, Mem0
led flat retrieval by 21.7 points under the majority grades and by 7.5 points, not
resolved, under Haiku's grades. Run Grader Audit on a sample of the Lift answers
before acting on a verdict. A "no measurable advantage" verdict needs more questions: at a
true difference of zero and 400 questions, it came back 96% to 100% of the time with Sol
and 55% to 60% with Sonnet, under the majority grades. Every
report states the smallest difference its sample can detect. With Claude as the reader,
token counts come from the free token-count endpoint; other providers use a
character-length estimate, and the report says so. Published studies run the same
comparison by hand (arXiv 2506.03989, 2607.16848, 2610.30755); this command applies it
to one system's logs with a budget per question.

Each Lift run also writes `per_question.jsonl`, with one row per question: the grade,
answer, passage ids, and token count of every arm. `outcome_vs_bm25` labels the question
`client_only`, `baseline_only`, `both`, `neither`, or `not_graded` (a failed call), comparing
your system's evidence with BM25 at the evidence budget. `closed_book_correct` is true when
the reader answered correctly with no documents. The `baseline_only` rows are the questions
where BM25 found evidence that your retrieval missed.

## ProvGauge Compare runs a paired test on two finished runs

`provgauge compare` reads the `report.json` of two finished runs on the same questions and
makes no model calls. It pairs the grades by question id and reports the accuracy
difference (B minus A) with an exact McNemar test and a paired 95% score interval (Tango).

```bash
provgauge compare --a runs/lift-v1 --b runs/lift-v2 --a-label v1 --b-label v2 --out runs/compare
```

It accepts two kinds of pairs:

- Two Lift runs compare two versions of your retrieval. Log the retrieved chunks of each
  version for the same questions, run `provgauge lift` on each with the same reader and
  judge, and compare the two output folders. The comparison uses the reader's answers from
  each version's evidence. The report also gives each version's mean evidence tokens, and
  the number of questions where the no-documents control received a different grade in
  the two runs, which measures variation from the reader and the judge alone.
- Two Grader Audit runs compare two systems' saved answers, for example your system and
  an off-the-shelf assistant that searches the same documents. Collect each system's
  answers to the same questions, run `provgauge grader-audit` on each with the same panel
  file (`--audit none` on the second run avoids auditing the answer key twice), and
  compare the two output folders. The comparison uses the panel majority, and the
  `by_judge` table repeats it with each judge alone. The reading names any judge whose own
  comparison reaches a different conclusion.

`action` means one run answered significantly more questions correctly. `no_action` means
the interval lies inside the margin in both directions (`--margin`, default 5 points).
Below `--min-questions` (default 100), or when the two runs used a different reader, judge,
or panel, the finding is `inconclusive`. `paired_questions.jsonl` lists each question's
grade in both runs. The margin and the minimum sample are provisional: the paper measures
Lift's error rates against flat baselines and does not measure this comparison. Questions
pair by id, and ProvGauge does not verify that the two runs used the same question text
and reference answers.

## The input check finds structural problems for free

`provgauge check` makes no model calls. Two problems set its status to `action`: duplicate
questions and reference answers that appear in their own question. It also reports, for
review, duplicate corpus passages, reference answers not found in any passage, and retrieved
chunks that lack the reference answer. With `--corpus`, it reports coverage: the documents
with at least one question, how each question was linked to a document (declared through
`corpus_scope`, `source_passages`, or `gold_evidence`, or by finding its answer in at most
three documents), and the largest share of questions on one document. `--sample N` also
writes `sample.jsonl`, a seeded random subset in your original format, for the paid
diagnostics.

```bash
provgauge check --cases eval.jsonl --corpus corpus.jsonl --sample 100 --out runs/check
```

Matching is exact on normalized words, so a paraphrased or reformatted answer counts as
not found: on the LoCoMo questions, whose answers paraphrase the conversations, half the
references were not found. Treat those rows as unconfirmed and review them.

## AI agents can run the diagnostics over MCP

`provgauge mcp` serves the diagnostics as MCP tools over stdio: `check_inputs`,
`run_regime`, `run_key_audit`, `run_grader_audit`, `run_lift`, `compare_runs`, and `read_report`. Each tool runs the same
command a person would type, so caps, checkpoints, resume, and reports behave identically,
and every result includes the command. The paid tools require `budget_usd`, and their
extra arguments cannot override the cap or the output folder. The server uses the API keys
in its own environment.

```bash
pip install 'provgauge[mcp]'
claude mcp add provgauge -- provgauge mcp      # Claude Code; other clients take the same command
```

Long runs can outlast a client's tool timeout. Calling the tool again with the same `out`
folder resumes from the checkpoint.

## A skill checks a corpus built with AI on a schedule

[`skills/provgauge-corpus-check`](skills/provgauge-corpus-check/SKILL.md) is an agent skill
for users who generate documents, questions, or reference answers with a model. Each run
does the free input check, audits model-written answer keys, runs Regime on a sample when
enough questions were added, runs Grader Audit and Lift when their inputs exist, and compares the numbers with the previous
run. It keeps its settings in `.provgauge/corpus-check.json` and its reports in
`.provgauge/history/`. To install it for Claude Code, copy the folder into
`~/.claude/skills/` or the project's `.claude/skills/`.

## Runs are reproducible, resumable, and capped

- `report.md` and `report.json` record the ProvGauge version, models, the SHA-256
  of each input file, metered spend, and the exact command.
- `--budget-usd` stops a run when spend passes the cap. A stopped run writes no
  report, because a partial sample misstates the result. Rerunning the same
  command resumes from the checkpoint and retries failed cases.
- A resumed run's report states the spend and model calls of every session that
  wrote to the same `--out` directory (kept in `spend_ledger.json`), and the
  budget cap applies to that total.
- ProvGauge has built-in prices for Claude models only. Spend on any other model
  counts as $0 and the report lists it as not metered, so `--budget-usd` does not
  cap it. `--price MODEL=INPUT,OUTPUT` (USD per 1M tokens, repeatable) supplies a
  price; add `,CACHE_READ,CACHE_WRITE` for providers with cache rates, which
  otherwise default to the input rate. The name matches by prefix, so
  `gpt-5-mini` covers `gpt-5-mini-2025-08-07`. A supplied price overrides a
  built-in one, a `--price` overrides the panel file's, and the report lists every
  supplied price.
- Model or judge failures are excluded from the accuracy and counted in the
  report. A refusal counts as a failure. ProvGauge never switches to a fallback
  model, so the report always describes the model under test.
- Use a judge from a different provider than the model under test. The report
  flags a judge that shares the model's provider.

## Diagnostics

| Diagnostic | Status | Question it answers |
|---|---|---|
| `regime` (ProvGauge Regime) | available | Does the model answer these questions without retrieval? |
| `grader-audit` (ProvGauge Grader Audit) | available | Does the accuracy depend on the judge, and does the answer key hold up? |
| `lift` (ProvGauge Lift) | available | Does the retrieval system beat flat retrieval at the same token budget? |
| `compare` (ProvGauge Compare) | available | Which of two runs on the same questions answers more of them correctly? |
| `check` (input check) | available | Does the set repeat questions or give away answers, and how much of the corpus does it cover? |
| `cost-latency` | planned | What does each quality level cost per answer? |

## ProvGauge publishes its own error rates

The ProvGauge paper measures each diagnostic on cases with known answers: planted clients
and planted effect sizes for Lift, planted answer-key errors and reviewed labels for Grader
Audit, and the sampling error of the Regime label near its thresholds.
[`experiments/`](experiments/README.md) reproduces every result from your own copies of the
datasets; ProvGauge does not redistribute them. Grader Audit's agreement thresholds remain
provisional, and its reports say so.

## Your data goes to the model providers you choose

ProvGauge runs on your machine and sends no data to its authors. Each run sends your
questions, reference answers, saved answers, and retrieved passages to the model providers
named on the command line or in the panel file (for example Anthropic, OpenAI, or Google),
under those providers' terms. The `mock` provider makes no network calls. Reports and
checkpoints stay in the `--out` folder.

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md). Report security problems privately as described in
[SECURITY.md](SECURITY.md).

## Maintainer

ProvSight LLC maintains ProvGauge. The [project page](https://www.provsight.com/provgauge/)
describes ProvSight's validation service, which uses ProvGauge and delivers a report and a
signed attestation of the examination.

## License

Apache-2.0. See `LICENSE`.
