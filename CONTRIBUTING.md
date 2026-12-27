# Contributing to ProvGauge

Issues and pull requests are welcome: bug reports, new trace or log formats, provider
adapters, and stronger baselines for Lift (for example a dense retriever).

## Every change passes the offline checks

```bash
uv sync --all-extras
uv run pytest -q                                      # offline; makes no model calls
uvx ruff@0.17.6 check src tests experiments paper     # the same lint CI runs
```

The tests use the offline `mock` provider. A pull request must not require an API key to
pass.

## Diagnostics follow the integrity rules

Every diagnostic returns a finding with status `action`, `no_action`, or `inconclusive`,
together with its method, its limitations, and the command that reproduces it. A change
to a diagnostic keeps these rules:

- A clean result says so in plain words; a report never lists only failures.
- Failed model calls are counted and excluded from rates; a failure never counts as a
  wrong answer.
- A run stopped by the spend cap writes no report.
- ProvGauge never switches models: no fallback model and no retry on a different model.
- A change to a decision rule or threshold states its effect on the measured error rates,
  rerun with the scripts in `experiments/`.

## Data stays with its owners

Do not add datasets, model outputs on licensed data, or labels derived from them to the
repository. Scripts take the path to the user's own copy.

## License

By contributing, you agree that your contribution is licensed under Apache-2.0.
