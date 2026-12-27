"""Command-line entry point: `provgauge <diagnostic> [options]`."""

from __future__ import annotations

import argparse
import importlib.util
import json
import shlex
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import __version__
from .check import run_check, sample_cases, write_sample
from .cost import BudgetExceeded, CostGuard, MeteredProvider, make_price, parse_price, resume_spend, save_spend
from .diagnostics.compare import Settings as CompareSettings
from .diagnostics.compare import load_run, run_compare
from .diagnostics.grader_audit import Thresholds as EvalThresholds
from .diagnostics.grader_audit import review_queue, run_grader_audit
from .diagnostics.lift import OUTCOMES as LIFT_OUTCOMES
from .diagnostics.lift import Settings as BudgetSettings
from .diagnostics.lift import question_log, run_lift
from .diagnostics.regime import RegimeThresholds, needs_retrieval_ids, run_regime
from .ingest import FieldMap, IngestError, file_sha256, load_cases, write_rows
from .judges import ContainsJudge, ExactJudge, Judge, LLMJudge, MajorityJudge
from .providers import PROVIDER_KINDS, Provider, ProviderConfigError, make_provider
from .report import RunInfo, write_report
from .retrieval import load_corpus

EXIT_OK, EXIT_INPUT, EXIT_BUDGET = 0, 2, 3

Command = Callable[[argparse.Namespace, list[str], CostGuard, int], int]


def _add_model_args(p: argparse.ArgumentParser, prefix: str, label: str) -> None:
    """Adds the provider, model, and request options for one model role, under `--<prefix>-`."""
    dash = f"--{prefix}-" if prefix else "--"
    p.add_argument(f"{dash}provider", choices=PROVIDER_KINDS, help=f"Adapter for the {label}.")
    p.add_argument(f"{dash}model", help=f"Model id of the {label}.")
    p.add_argument(f"{dash}base-url", help="Endpoint for openai-compat adapters.")
    p.add_argument(f"{dash}api-key-env", help="Environment variable that holds the API key.")
    p.add_argument(f"{dash}effort", help="Effort setting for Claude models (match production).")
    p.add_argument(f"{dash}max-tokens", type=int, help="Output token cap per call.")
    p.add_argument(
        f"{dash}max-tokens-param",
        default="max_tokens",
        help="Request field for the token cap; some OpenAI models need max_completion_tokens.",
    )
    p.add_argument(f"{dash}temperature", type=float, help="Sampling temperature (openai-compat only).")
    p.add_argument(
        f"{dash}timeout", type=float, help="Seconds to wait for one response (openai-compat only; default 120)."
    )


def _build(args: argparse.Namespace, prefix: str) -> Provider:
    """Builds the provider for the model role whose options carry `prefix`."""

    def get(name: str) -> Any:
        return getattr(args, f"{prefix}_{name}" if prefix else name)

    return make_provider(
        get("provider"),
        model=get("model"),
        base_url=get("base_url"),
        api_key_env=get("api_key_env"),
        effort=get("effort"),
        max_tokens=get("max_tokens"),
        max_tokens_param=get("max_tokens_param"),
        temperature=get("temperature"),
        timeout=get("timeout"),
        mock_knowledge=args.mock_knowledge if not prefix else None,
    )


def build_parser() -> argparse.ArgumentParser:
    """Builds the argument parser with one subcommand per diagnostic."""
    parser = argparse.ArgumentParser(prog="provgauge", description="Audit whether RAG evaluations measure what they claim.")
    parser.add_argument("--version", action="version", version=f"provgauge {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    r = sub.add_parser("regime", help="Zero-context accuracy: are retrieval metrics interpretable on this set?")
    r.add_argument("--cases", type=Path, required=True, help="JSONL with one question and reference answer per line.")
    r.add_argument("--id-field", default="id")
    r.add_argument("--question-field", default="question")
    r.add_argument("--answer-field", default="answer")
    _add_model_args(r, "", "model under test")
    r.add_argument("--mock-knowledge", type=Path, help="JSON map of question substring to answer, for the mock adapter.")
    r.add_argument("--judge", choices=["contains", "contains-spelling", "exact", "llm"], default="contains")
    _add_model_args(r, "judge", "LLM judge")
    r.add_argument("--judge-trials", type=int, default=1, help="Majority vote over this many judge calls.")
    r.add_argument("--limit", type=int, help="Grade only the first N cases.")
    r.add_argument("--budget-usd", type=float, help="Stop when metered spend passes this amount.")
    r.add_argument("--price", action="append", default=[], metavar="MODEL=IN,OUT[,CACHE_READ,CACHE_WRITE]",
                   help="USD per 1M tokens for a model, so its spend counts against --budget-usd. "
                        "Repeatable; matches model names by prefix and overrides built-in prices.")
    r.add_argument("--parametric-threshold", type=float, default=0.50)
    r.add_argument("--mixed-threshold", type=float, default=0.15)
    r.add_argument("--out", type=Path, default=Path("runs/regime"), help="Directory for the report and checkpoint.")

    e = sub.add_parser("grader-audit", help="Judge agreement and answer-key audit over saved system answers.")
    e.add_argument("--cases", type=Path, required=True,
                   help="JSONL with question, reference answer, and the system's answer per line.")
    e.add_argument("--id-field", default="id")
    e.add_argument("--question-field", default="question")
    e.add_argument("--answer-field", default="answer")
    e.add_argument("--system-answer-field", default="system_answer")
    e.add_argument("--retrieved-field", default="retrieved_chunks")
    e.add_argument("--source-field", default="source_passages",
                   help="Case field with the passages each question was written from (auditor evidence).")
    e.add_argument("--panel", type=Path,
                   help="JSON file listing the judges (at least two) and an optional auditor. "
                        "Required unless --keys-only.")
    e.add_argument("--keys-only", action="store_true",
                   help="Audit the reference answers only: no judges and no saved system answers needed.")
    _add_model_args(e, "auditor", "answer-key auditor (overrides the panel's auditor)")
    e.add_argument("--audit", choices=["all", "disputed", "none"], default="all",
                   help="Which rows the auditor checks (default all; needs an auditor). --keys-only audits all.")
    e.add_argument("--limit", type=int, help="Grade only the first N cases.")
    e.add_argument("--budget-usd", type=float, help="Stop when metered spend passes this amount.")
    e.add_argument("--price", action="append", default=[], metavar="MODEL=IN,OUT[,CACHE_READ,CACHE_WRITE]",
                   help="USD per 1M tokens for a model, so its spend counts against --budget-usd. "
                        "Repeatable; matches model names by prefix and overrides built-in prices.")
    e.add_argument("--spread-threshold", type=float, default=0.05)
    e.add_argument("--kappa-threshold", type=float, default=0.60)
    e.add_argument("--key-flag-threshold", type=float, default=0.05)
    e.add_argument("--out", type=Path, default=Path("runs/grader-audit"))

    b = sub.add_parser("lift", help="Client retrieval against flat BM25 at the same token budget.")
    b.add_argument("--cases", type=Path, required=True,
                   help="JSONL with question, reference answer, and the client's retrieved chunks per line.")
    b.add_argument("--corpus", type=Path, required=True, help="JSONL of corpus passages with id, text, optional doc_id.")
    b.add_argument("--id-field", default="id")
    b.add_argument("--question-field", default="question")
    b.add_argument("--answer-field", default="answer")
    b.add_argument("--retrieved-field", default="retrieved_chunks")
    b.add_argument("--system-answer-field", default="system_answer")
    b.add_argument("--trace-field", default="trace")
    b.add_argument("--corpus-scope-field", default="corpus_scope",
                   help="Case field listing the doc_ids a question may search (for per-user memory).")
    b.add_argument("--corpus-id-field", default="id")
    b.add_argument("--corpus-text-field", default="text")
    b.add_argument("--corpus-doc-field", default="doc_id")
    _add_model_args(b, "", "reader model (match the production reader)")
    b.add_argument("--mock-knowledge", type=Path, help="JSON map of prompt substring to answer, for the mock adapter.")
    b.add_argument("--judge", choices=["contains", "contains-spelling", "exact", "llm"], default="contains")
    _add_model_args(b, "judge", "LLM judge")
    b.add_argument("--judge-trials", type=int, default=1, help="Majority vote over this many judge calls.")
    b.add_argument("--limit", type=int, help="Grade only the first N cases.")
    b.add_argument("--budget-usd", type=float, help="Stop when metered spend passes this amount.")
    b.add_argument("--price", action="append", default=[], metavar="MODEL=IN,OUT[,CACHE_READ,CACHE_WRITE]",
                   help="USD per 1M tokens for a model, so its spend counts against --budget-usd. "
                        "Repeatable; matches model names by prefix and overrides built-in prices.")
    b.add_argument("--margin", type=float, default=0.05, help="Accuracy gain below this counts as no advantage.")
    b.add_argument("--min-questions", type=int, default=100, help="Below this many graded questions, inconclusive.")
    b.add_argument("--candidates", type=int, default=50, help="BM25 passages considered per question before packing.")
    b.add_argument("--seed", type=int, default=0, help="Seed for the random-passage control.")
    b.add_argument("--out", type=Path, default=Path("runs/lift"))

    c = sub.add_parser("check", help="Free input check: duplicates, answers in the question, corpus coverage.")
    c.add_argument("--cases", type=Path, required=True, help="JSONL of questions in any of the diagnostics' formats.")
    c.add_argument("--corpus", type=Path, help="Optional corpus JSONL; enables the corpus-support counts.")
    c.add_argument("--id-field", default="id")
    c.add_argument("--question-field", default="question")
    c.add_argument("--answer-field", default="answer")
    c.add_argument("--retrieved-field", default="retrieved_chunks")
    c.add_argument("--system-answer-field", default="system_answer")
    c.add_argument("--corpus-scope-field", default="corpus_scope")
    c.add_argument("--corpus-id-field", default="id")
    c.add_argument("--corpus-text-field", default="text")
    c.add_argument("--corpus-doc-field", default="doc_id")
    c.add_argument("--source-field", default="source_passages")
    c.add_argument("--gold-evidence-field", default="gold_evidence",
                   help="Case field listing the corpus passage ids that hold the answer (used for coverage).")
    c.add_argument("--sample", type=int, help="Also write sample.jsonl with this many random cases.")
    c.add_argument("--seed", type=int, default=0, help="Seed for --sample.")
    c.add_argument("--out", type=Path, default=Path("runs/check"))

    k = sub.add_parser("compare", help="Free paired comparison of two finished Lift or Grader Audit runs.")
    k.add_argument("--a", type=Path, required=True, help="Output folder of the first run (the reference).")
    k.add_argument("--b", type=Path, required=True, help="Output folder of the second run, on the same questions.")
    k.add_argument("--a-label", default="A", help="Name for the first run in the report.")
    k.add_argument("--b-label", default="B", help="Name for the second run in the report.")
    k.add_argument("--margin", type=float, default=0.05,
                   help="An interval inside plus or minus this margin counts as no difference.")
    k.add_argument("--min-questions", type=int, default=100, help="Below this many paired questions, inconclusive.")
    k.add_argument("--out", type=Path, default=Path("runs/compare"))

    sub.add_parser("mcp", help="Serve the diagnostics to AI agents over MCP (stdio). Needs provgauge[mcp].")
    return parser


_MODEL_KEYS = (
    "provider", "model", "base_url", "api_key_env", "effort", "max_tokens", "max_tokens_param", "temperature", "timeout"
)


def _provider_from_spec(spec: dict, guard: CostGuard) -> MeteredProvider:
    """Builds a metered provider from one panel entry, rejecting unknown keys."""
    unknown = set(spec) - set(_MODEL_KEYS) - {"label", "kind", "trials", "mock_knowledge"}
    if unknown:
        raise ProviderConfigError(f"panel entry {spec.get('label', '?')!r} has unknown keys: {sorted(unknown)}")
    if not spec.get("provider"):
        raise ProviderConfigError(f"panel entry {spec.get('label', '?')!r} needs a provider")
    kwargs = {k: spec[k] for k in _MODEL_KEYS[1:] if k in spec}
    return MeteredProvider(make_provider(spec["provider"], mock_knowledge=spec.get("mock_knowledge"), **kwargs), guard)


def load_panel(path: Path, guard: CostGuard, *, require_judges: bool = True
               ) -> tuple[dict[str, Judge], list[MeteredProvider], MeteredProvider | None]:
    """Reads the panel file. Returns (judges by label, LLM providers to preflight, auditor or None).

    With `require_judges` false (a key-only audit), the panel may list fewer than two judges.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    prices = data.get("prices") or {}
    if not isinstance(prices, dict):
        raise ProviderConfigError("panel prices must map model names to [input, output] or 4 numbers")
    for model, values in prices.items():
        try:
            name, price = make_price(model, values if isinstance(values, list) else [values])
        except ValueError as exc:
            raise ProviderConfigError(f"panel prices: {exc}") from None
        guard.prices.setdefault(name, price)  # a --price on the command line wins
    judges: dict[str, Judge] = {}
    providers: list[MeteredProvider] = []
    for i, spec in enumerate(data.get("judges") or []):
        kind = spec.get("kind", "llm")
        label = spec.get("label") or f"judge{i + 1}"
        if label in judges:
            raise ProviderConfigError(f"duplicate judge label {label!r}")
        judge: Judge
        if kind in ("contains", "contains-spelling"):
            judge = ContainsJudge(spelling=kind == "contains-spelling")
        elif kind == "exact":
            judge = ExactJudge()
        elif kind == "llm":
            provider = _provider_from_spec(spec, guard)
            providers.append(provider)
            judge = LLMJudge(provider)
        else:
            raise ProviderConfigError(f"judge {label!r}: kind must be llm, contains, contains-spelling, or exact")
        if int(spec.get("trials", 1)) > 1:
            judge = MajorityJudge(judge, trials=int(spec["trials"]))
        judges[label] = judge
    if require_judges and len(judges) < 2:
        raise ProviderConfigError("the panel needs at least two judges")
    auditor = None
    if data.get("auditor"):
        auditor = _provider_from_spec(data["auditor"], guard)
        providers.append(auditor)
    return judges, providers, auditor


def _preflight(providers: list[MeteredProvider]) -> int | None:
    """One call per model before work starts, so a wrong model id, key, or endpoint stops the run early."""
    for p in providers:
        try:
            r = p.generate([{"role": "user", "content": "Reply with the single word OK."}])
        except ProviderConfigError as exc:
            print(f"provgauge: preflight failed: {exc}", file=sys.stderr)
            return EXIT_INPUT
        except BudgetExceeded as exc:
            print(f"provgauge: preflight {exc}. No report written.", file=sys.stderr)
            return EXIT_BUDGET
        if not r.ok:
            print(f"provgauge: preflight call to {p.describe()} failed ({r.error}); continuing, "
                  "and failed cases will be counted in the report.", file=sys.stderr)
    return None


def _with_ledger(fn: Command) -> Callable[[argparse.Namespace, list[str]], int]:
    """Runs a command with a CostGuard that carries earlier sessions' spend for the same --out.

    The ledger is written on every exit after a model call, including a budget stop, so a
    resumed run reports, and caps, the total spend of all its sessions.
    """

    def run(args: argparse.Namespace, argv: list[str]) -> int:
        """Parses prices, resumes the ledger, runs the command, and saves the ledger."""
        try:
            prices = dict(parse_price(text) for text in args.price)
        except ValueError as exc:
            print(f"provgauge: {exc}", file=sys.stderr)
            return EXIT_INPUT
        guard = CostGuard(args.budget_usd, prices)
        try:
            session = resume_spend(guard, args.out)
        except (OSError, ValueError) as exc:
            print(f"provgauge: unreadable spend ledger in {args.out}: {exc}", file=sys.stderr)
            return EXIT_INPUT
        calls_before = guard.calls
        try:
            return fn(args, argv, guard, session)
        finally:
            if guard.calls > calls_before:
                save_spend(guard, args.out, session)

    return run


def _build_judge(args: argparse.Namespace, guard: CostGuard) -> tuple[Judge, MeteredProvider | None]:
    """Returns (judge, metered judge provider or None) from the --judge options."""
    judge_provider = None
    judge: Judge
    if args.judge == "llm":
        if not args.judge_provider:
            raise ProviderConfigError("--judge llm needs --judge-provider and --judge-model")
        judge_provider = MeteredProvider(_build(args, "judge"), guard)
        judge = LLMJudge(judge_provider)
    else:
        judge = ExactJudge() if args.judge == "exact" else ContainsJudge(spelling=args.judge == "contains-spelling")
    if args.judge_trials > 1:
        judge = MajorityJudge(judge, trials=args.judge_trials)
    return judge, judge_provider


@_with_ledger
def cmd_regime(args: argparse.Namespace, argv: list[str], guard: CostGuard, session: int) -> int:
    """Runs `provgauge regime` and writes the report, the checkpoint, and needs_retrieval.jsonl."""
    fields = FieldMap(id=args.id_field, question=args.question_field, answer=args.answer_field)
    try:
        cases = load_cases(args.cases, fields)
        thresholds = RegimeThresholds(parametric=args.parametric_threshold, mixed=args.mixed_threshold)
    except (IngestError, ValueError, OSError) as exc:
        print(f"provgauge: {exc}", file=sys.stderr)
        return EXIT_INPUT
    if args.limit:
        cases = cases[: args.limit]
    if not args.provider:
        print("provgauge: --provider is required (use mock only for demos and tests)", file=sys.stderr)
        return EXIT_INPUT

    try:
        model = MeteredProvider(_build(args, ""), guard)
        judge, judge_provider = _build_judge(args, guard)
    except ProviderConfigError as exc:
        print(f"provgauge: {exc}", file=sys.stderr)
        return EXIT_INPUT

    code = _preflight([model] + ([judge_provider] if judge_provider is not None else []))
    if code is not None:
        return code

    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "regime.checkpoint.jsonl"

    def progress(i: int, total: int) -> None:
        if i == total or i % 25 == 0:
            print(f"[regime] {i}/{total} graded, spend ${guard.spent:.4f}", file=sys.stderr)

    try:
        finding = run_regime(
            cases,
            model=model,
            judge=judge,
            thresholds=thresholds,
            checkpoint=checkpoint,
            reproduce="provgauge " + shlex.join(argv),
            progress=progress,
        )
    except BudgetExceeded as exc:
        print(
            f"provgauge: {exc}. No report written, because a partial sample would misstate the result. "
            f"Rerun with a higher --budget-usd; graded cases resume from {checkpoint}.",
            file=sys.stderr,
        )
        return EXIT_BUDGET
    except ProviderConfigError as exc:
        print(f"provgauge: {exc}", file=sys.stderr)
        return EXIT_INPUT

    keep = needs_retrieval_ids(finding)
    write_rows(args.out / "needs_retrieval.jsonl", [c for c in cases if c.id in keep])
    models = {"model under test": model.describe()}
    if args.judge == "llm":
        models["judge"] = judge.name
    run = RunInfo(
        inputs={str(args.cases): file_sha256(args.cases)},
        models=models,
        spend_usd=guard.spent,
        model_calls=guard.calls,
        unpriced_models=sorted(guard.unpriced_models),
        prices={m: list(v) for m, v in sorted(guard.prices.items())},
        sessions=session,
    )
    _, md_path = write_report(args.out, run, [finding])
    print(f"[regime] {finding.headline}. Status: {finding.status}. Report: {md_path}", file=sys.stderr)
    return EXIT_OK


@_with_ledger
def cmd_grader_audit(args: argparse.Namespace, argv: list[str], guard: CostGuard, session: int) -> int:
    """Runs `provgauge grader-audit` and writes the report, the checkpoint, and review_queue.jsonl."""
    fields = FieldMap(id=args.id_field, question=args.question_field, answer=args.answer_field,
                      system_answer=args.system_answer_field, retrieved=args.retrieved_field,
                      source=args.source_field)
    judges: dict[str, Judge] = {}
    providers: list[MeteredProvider] = []
    auditor: MeteredProvider | None = None
    try:
        cases = load_cases(args.cases, fields)
        thresholds = EvalThresholds(judge_spread=args.spread_threshold, min_kappa=args.kappa_threshold,
                                    key_flag_rate=args.key_flag_threshold)
        if args.panel is None and not args.keys_only:
            raise ProviderConfigError("--panel is required unless --keys-only")
        if args.panel is not None:
            judges, providers, auditor = load_panel(args.panel, guard, require_judges=not args.keys_only)
        if args.auditor_provider:
            providers = [p for p in providers if p is not auditor]
            auditor = MeteredProvider(_build(args, "auditor"), guard)
            providers.append(auditor)
        if args.keys_only:
            if auditor is None:
                raise ProviderConfigError("--keys-only needs an auditor: --auditor-provider and --auditor-model, "
                                          "or an auditor in the panel file")
            providers = [auditor]  # no judges run, so only the auditor gets a preflight call
    except (IngestError, ValueError, OSError, ProviderConfigError) as exc:
        print(f"provgauge: {exc}", file=sys.stderr)
        return EXIT_INPUT
    if args.limit:
        cases = cases[: args.limit]
    if not args.keys_only and not any(c.system_answer is not None for c in cases):
        print(f"provgauge: no row has a {args.system_answer_field!r} field; Grader Audit grades saved "
              "system answers", file=sys.stderr)
        return EXIT_INPUT
    if args.audit != "none" and auditor is None:
        print("provgauge: no auditor in the panel, so the answer-key audit is skipped", file=sys.stderr)

    if args.audit == "none" and auditor is not None and not args.keys_only:
        providers = [p for p in providers if p is not auditor]  # no audit, so no preflight call to it
    code = _preflight(providers)
    if code is not None:
        return code

    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "grader_audit.checkpoint.jsonl"

    def progress(i: int, total: int) -> None:
        if i == total or i % 25 == 0:
            print(f"[grader-audit] {i}/{total} rows, spend ${guard.spent:.4f}", file=sys.stderr)

    try:
        findings, rows = run_grader_audit(
            cases, judges=judges, auditor=auditor, audit=args.audit, thresholds=thresholds,
            checkpoint=checkpoint, reproduce="provgauge " + shlex.join(argv), progress=progress,
            keys_only=args.keys_only,
        )
    except BudgetExceeded as exc:
        print(
            f"provgauge: {exc}. No report written, because a partial sample would misstate the result. "
            f"Rerun with a higher --budget-usd; finished rows resume from {checkpoint}.",
            file=sys.stderr,
        )
        return EXIT_BUDGET
    except ProviderConfigError as exc:
        print(f"provgauge: {exc}", file=sys.stderr)
        return EXIT_INPUT

    queue = review_queue(cases, rows)
    with (args.out / "review_queue.jsonl").open("w", encoding="utf-8") as fh:
        for item in queue:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    models = {f"judge {k}": getattr(j, "name", k) for k, j in judges.items()}
    if auditor is not None and (args.keys_only or args.audit != "none"):
        models["auditor"] = auditor.describe()
    run = RunInfo(
        inputs={str(p): file_sha256(p) for p in (args.cases, args.panel) if p is not None},
        models=models,
        spend_usd=guard.spent,
        model_calls=guard.calls,
        unpriced_models=sorted(guard.unpriced_models),
        prices={m: list(v) for m, v in sorted(guard.prices.items())},
        sessions=session,
    )
    _, md_path = write_report(args.out, run, findings)
    for f in findings:
        print(f"[grader-audit] {f.diagnostic}: {f.headline}. Status: {f.status}.", file=sys.stderr)
    print(f"[grader-audit] {len(queue)} row(s) in review_queue.jsonl. Report: {md_path}", file=sys.stderr)
    return EXIT_OK


@_with_ledger
def cmd_lift(args: argparse.Namespace, argv: list[str], guard: CostGuard, session: int) -> int:
    """Runs `provgauge lift` and writes the report, the checkpoint, and per_question.jsonl."""
    fields = FieldMap(id=args.id_field, question=args.question_field, answer=args.answer_field,
                      retrieved=args.retrieved_field, system_answer=args.system_answer_field, trace=args.trace_field,
                      corpus_scope=args.corpus_scope_field)
    try:
        cases = load_cases(args.cases, fields)
        passages = load_corpus(args.corpus, id_field=args.corpus_id_field, text_field=args.corpus_text_field,
                               doc_field=args.corpus_doc_field)
        settings = BudgetSettings(margin=args.margin, min_questions=args.min_questions,
                                  candidates=args.candidates, seed=args.seed)
    except (IngestError, ValueError, OSError) as exc:
        print(f"provgauge: {exc}", file=sys.stderr)
        return EXIT_INPUT
    if args.limit:
        cases = cases[: args.limit]
    if not args.provider:
        print("provgauge: --provider is required (use mock only for demos and tests)", file=sys.stderr)
        return EXIT_INPUT
    known_docs = {p.doc_id for p in passages}
    bad_scope = [c.id for c in cases if c.corpus_scope and not set(c.corpus_scope) & known_docs]
    if bad_scope:
        print(f"provgauge: corpus_scope of {len(bad_scope)} case(s) names no doc_id in the corpus "
              f"(first: {bad_scope[0]!r})", file=sys.stderr)
        return EXIT_INPUT
    if not any(c.retrieved_chunks for c in cases):
        print(f"provgauge: no row has a non-empty {args.retrieved_field!r} field; Lift compares the "
              "client's retrieved evidence with flat retrieval", file=sys.stderr)
        return EXIT_INPUT
    try:
        model = MeteredProvider(_build(args, ""), guard)
        judge, judge_provider = _build_judge(args, guard)
    except ProviderConfigError as exc:
        print(f"provgauge: {exc}", file=sys.stderr)
        return EXIT_INPUT

    code = _preflight([model] + ([judge_provider] if judge_provider is not None else []))
    if code is not None:
        return code

    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "lift.checkpoint.jsonl"

    def progress(i: int, total: int) -> None:
        if i == total or i % 10 == 0:
            print(f"[lift] {i}/{total} questions, spend ${guard.spent:.4f}", file=sys.stderr)

    try:
        findings = run_lift(cases, passages, model=model, judge=judge, settings=settings,
                                    checkpoint=checkpoint, reproduce="provgauge " + shlex.join(argv),
                                    progress=progress)
    except BudgetExceeded as exc:
        print(
            f"provgauge: {exc}. No report written, because a partial sample would misstate the result. "
            f"Rerun with a higher --budget-usd; finished arms resume from {checkpoint}.",
            file=sys.stderr,
        )
        return EXIT_BUDGET
    except ProviderConfigError as exc:
        print(f"provgauge: {exc}", file=sys.stderr)
        return EXIT_INPUT

    # The judge is recorded for every kind, so `provgauge compare` can tell whether two runs share one.
    models = {"reader model": model.describe(), "judge": judge.name}
    run = RunInfo(
        inputs={str(args.cases): file_sha256(args.cases), str(args.corpus): file_sha256(args.corpus)},
        models=models,
        spend_usd=guard.spent,
        model_calls=guard.calls,
        unpriced_models=sorted(guard.unpriced_models),
        prices={m: list(v) for m, v in sorted(guard.prices.items())},
        sessions=session,
    )
    _, md_path = write_report(args.out, run, findings)
    for f in findings:
        print(f"[lift] {f.diagnostic}: {f.headline}. Status: {f.status}.", file=sys.stderr)
    log = question_log(cases, findings)
    with (args.out / "per_question.jsonl").open("w", encoding="utf-8") as fh:
        for item in log:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    counts = {o: sum(1 for item in log if item["outcome_vs_bm25"] == o) for o in LIFT_OUTCOMES}
    print("[lift] per_question.jsonl, client against BM25 at the evidence budget: "
          + ", ".join(f"{n} {o}" for o, n in counts.items()), file=sys.stderr)
    print(f"[lift] Report: {md_path}", file=sys.stderr)
    return EXIT_OK


def cmd_check(args: argparse.Namespace, argv: list[str]) -> int:
    """Runs `provgauge check` and writes the report and, with --sample, sample.jsonl."""
    fields = FieldMap(id=args.id_field, question=args.question_field, answer=args.answer_field,
                      retrieved=args.retrieved_field, system_answer=args.system_answer_field,
                      corpus_scope=args.corpus_scope_field, source=args.source_field,
                      gold_evidence=args.gold_evidence_field)
    try:
        cases = load_cases(args.cases, fields)
        passages = None
        if args.corpus:
            passages = load_corpus(args.corpus, id_field=args.corpus_id_field, text_field=args.corpus_text_field,
                                   doc_field=args.corpus_doc_field)
        finding = run_check(cases, passages, reproduce="provgauge " + shlex.join(argv))
        sample = sample_cases(cases, args.sample, args.seed) if args.sample is not None else None
    except (IngestError, ValueError, OSError) as exc:
        print(f"provgauge: {exc}", file=sys.stderr)
        return EXIT_INPUT
    inputs = {str(args.cases): file_sha256(args.cases)}
    if args.corpus:
        inputs[str(args.corpus)] = file_sha256(args.corpus)
    _, md_path = write_report(args.out, RunInfo(inputs=inputs, models={}), [finding])
    if sample is not None:
        write_sample(args.out / "sample.jsonl", sample)
        print(f"[check] wrote {len(sample)} cases to {args.out / 'sample.jsonl'}", file=sys.stderr)
    print(f"[check] {finding.headline}. Status: {finding.status}. Report: {md_path}", file=sys.stderr)
    return EXIT_OK


def cmd_compare(args: argparse.Namespace, argv: list[str]) -> int:
    """Runs `provgauge compare` and writes the report and paired_questions.jsonl."""
    try:
        settings = CompareSettings(margin=args.margin, min_questions=args.min_questions)
        finding, rows = run_compare(load_run(args.a), load_run(args.b), a_label=args.a_label, b_label=args.b_label,
                                    settings=settings, reproduce="provgauge " + shlex.join(argv))
    except (ValueError, OSError, KeyError) as exc:
        print(f"provgauge: {exc}", file=sys.stderr)
        return EXIT_INPUT
    inputs = {str(d / "report.json"): file_sha256(d / "report.json") for d in (args.a, args.b)}
    _, md_path = write_report(args.out, RunInfo(inputs=inputs, models={}), [finding])
    with (args.out / "paired_questions.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[compare] {finding.headline}. Status: {finding.status}. Report: {md_path}", file=sys.stderr)
    return EXIT_OK


def cmd_mcp() -> int:
    """Serves the MCP tools over stdio until the client disconnects."""
    if importlib.util.find_spec("mcp") is None:
        print("provgauge: the MCP server needs the mcp package: pip install 'provgauge[mcp]'", file=sys.stderr)
        return EXIT_INPUT
    from .mcp_server import serve

    serve()
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    """Parses `argv` (default: the process arguments), runs the subcommand, and returns its exit code."""
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    if args.command == "regime":
        return cmd_regime(args, argv)
    if args.command == "grader-audit":
        return cmd_grader_audit(args, argv)
    if args.command == "lift":
        return cmd_lift(args, argv)
    if args.command == "check":
        return cmd_check(args, argv)
    if args.command == "compare":
        return cmd_compare(args, argv)
    if args.command == "mcp":
        return cmd_mcp()
    return EXIT_INPUT


if __name__ == "__main__":
    sys.exit(main())
