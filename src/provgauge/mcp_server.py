"""MCP server: the ProvGauge diagnostics as tools for AI agents.

`provgauge mcp` serves these tools over stdio. Each tool builds the same command line a
person would type and runs it in this process, so validation, budget caps, checkpoints,
resume, and the report files behave exactly as they do from the shell, and every report
carries a reproduce command a person can rerun.

The tools read and write files on the machine that runs the server, and the paid tools
call model providers with the API keys in the server's environment. Every paid tool
requires a `budget_usd` cap. Calls run one at a time.

The functions in this module work without the `mcp` package; only `build_server` and
`serve` import it, so the test suite covers the tools offline.
"""

from __future__ import annotations

import io
import json
import re
import threading
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import __version__
from .cli import EXIT_BUDGET, EXIT_INPUT, EXIT_OK
from .cli import main as cli_main

if TYPE_CHECKING:
    from mcp.server import MCPServer

_LOCK = threading.Lock()  # the CLI redirects the process-wide stdout and stderr, so runs cannot overlap
_LOG_CHARS = 8000  # tail of the run log returned to the agent

# Flags that a named tool parameter sets; `extra_args` may not repeat them, so the budget
# cap and the output folder cannot be overridden.
_RESERVED = {"--cases", "--corpus", "--panel", "--out", "--budget-usd", "--a", "--b", "--help", "-h", "--version"}
_FIELD_NAME = re.compile(r"^[a-z][a-z_]*$")

OUTCOMES = {
    EXIT_OK: "report written",
    EXIT_INPUT: "input or configuration error; see log",
    EXIT_BUDGET: "budget cap reached; no report written. Rerun with a higher budget_usd and the same out "
                 "folder: finished work resumes from the checkpoint and its spend counts against the new cap",
}

INSTRUCTIONS = """\
ProvGauge audits RAG and agent-memory evaluation sets. Suggested order:
1. check_inputs (free, no model calls): duplicate questions and answers inside their own question set the
   status; corpus coverage and references not found in the corpus are reported for review. Use sample= to
   write a random subset for the paid tools.
2. run_regime (paid): asks the model each question with no context. A PARAMETRIC-FRIENDLY label means the
   model answers most questions without the corpus, so the set does not test retrieval.
3. run_key_audit (paid; needs only questions, answers, and ideally source_passages): an auditor model checks
   each reference answer. Use it on model-written answer keys.
4. run_grader_audit (paid; needs saved system answers and a panel file): judge agreement and an audit of
   the reference answers.
5. run_lift (paid; needs the system's retrieved chunks and the corpus): the system's retrieval against flat
   BM25 at the same token budget.
6. compare_runs (free, no model calls): a paired test of two finished run_lift runs (two versions of the
   system's retrieval) or two finished run_grader_audit runs (two systems' saved answers, same panel) on
   the same questions. run_lift also writes per_question.jsonl: each question's grade under every arm.
Paid tools require budget_usd and use the API keys in the server's environment. Reports land in `out`;
read_report returns them. Lift needs about 200 graded questions for a strong reader model and about 400
for a weaker one to detect a 10-point difference; smaller runs report Inconclusive more often.
"""


def _check_extra(extra_args: list[str] | None) -> list[str]:
    """Returns `extra_args`, or raises ValueError when one repeats a reserved flag."""
    extra = list(extra_args or [])
    for arg in extra:
        if arg.split("=", 1)[0] in _RESERVED:
            raise ValueError(f"extra_args may not set {arg.split('=', 1)[0]}; use the named parameter")
    return extra


def _field_args(fields: dict[str, str] | None) -> list[str]:
    """Turns {"question": "prompt"} into ["--question-field", "prompt"]."""
    out: list[str] = []
    for name, key in (fields or {}).items():
        if not _FIELD_NAME.match(name):
            raise ValueError(f"unknown field name {name!r}")
        out += [f"--{name.replace('_', '-')}-field", str(key)]
    return out


def _summary(report: dict[str, Any]) -> dict[str, Any]:
    """Drops per-case details from a parsed report.json and records how many each finding had."""
    findings = []
    for f in report.get("findings", []):
        slim = {k: v for k, v in f.items() if k != "details"}
        slim["details_count"] = len(f.get("details", []))
        findings.append(slim)
    return {"run": report.get("run", {}), "findings": findings}


def _run(argv: list[str], out: str) -> dict[str, Any]:
    """Runs the CLI with `argv`, captures its output, and returns the outcome with the report summary."""
    stdout, stderr = io.StringIO(), io.StringIO()
    with _LOCK, redirect_stdout(stdout), redirect_stderr(stderr):
        try:
            code = cli_main(argv)
        except SystemExit as exc:  # argparse reports a bad argument this way
            code = exc.code if isinstance(exc.code, int) else EXIT_INPUT
    log = (stderr.getvalue() + stdout.getvalue())[-_LOG_CHARS:]
    result: dict[str, Any] = {
        "exit_code": code,
        "outcome": OUTCOMES.get(code, "unexpected exit code; see log"),
        "command": "provgauge " + " ".join(argv),
        "log": log,
    }
    report = Path(out) / "report.json"
    if code == EXIT_OK and report.exists():
        result["report_path"] = str(report)
        result["report_markdown_path"] = str(Path(out) / "report.md")
        result["report"] = _summary(json.loads(report.read_text(encoding="utf-8")))
    return result


def _require_budget(budget_usd: float) -> None:
    """Raises ValueError unless `budget_usd` is a positive amount."""
    if not budget_usd > 0:
        raise ValueError("budget_usd must be a positive amount in USD")


def check_inputs(
    cases: str,
    out: str,
    corpus: str | None = None,
    sample: int | None = None,
    seed: int = 0,
    fields: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Free input check with no model calls.

    Status `action` means duplicate questions or reference answers inside their own question.
    For review, it also counts duplicate corpus passages, reference answers not found in any
    passage (exact matching, so paraphrases count as not found), and retrieved chunks that
    lack the reference. With `corpus`, it reports coverage: documents with at least one
    question and the largest share of questions on one document. With `sample`, it also
    writes `<out>/sample.jsonl` with that many random cases for the paid tools.

    Args:
        cases: path to the JSONL evaluation set.
        out: folder for report.json, report.md, and sample.jsonl.
        corpus: optional path to the corpus JSONL (id, text, optional doc_id per line).
        sample: number of random cases to write to sample.jsonl.
        seed: seed for the sample.
        fields: key renames, for example {"question": "prompt", "answer": "gold"}. Names: id, question,
            answer, retrieved, source, gold_evidence, system_answer, corpus_scope, corpus_id,
            corpus_text, corpus_doc.
    """
    argv = ["check", "--cases", cases, "--out", out, "--seed", str(seed)]
    if corpus:
        argv += ["--corpus", corpus]
    if sample is not None:
        argv += ["--sample", str(sample)]
    return _run(argv + _field_args(fields), out)


def _model_args(provider: str, model: str, judge: str, judge_provider: str | None,
                judge_model: str | None) -> list[str]:
    """Builds the reader and judge flags shared by Regime and Lift."""
    argv = ["--provider", provider, "--model", model, "--judge", judge]
    if judge_provider:
        argv += ["--judge-provider", judge_provider]
    if judge_model:
        argv += ["--judge-model", judge_model]
    return argv


def run_regime(
    cases: str,
    out: str,
    provider: str,
    model: str,
    budget_usd: float,
    judge: str = "contains",
    judge_provider: str | None = None,
    judge_model: str | None = None,
    limit: int | None = None,
    fields: dict[str, str] | None = None,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """ProvGauge Regime (paid): zero-context accuracy of the model under test on the questions.

    Asks the model each question with no documents, grades the answers, and labels the set
    PARAMETRIC-FRIENDLY, MIXED, or INSTANCE-SPECIFIC. Also writes `<out>/needs_retrieval.jsonl`,
    the rows the model could not answer without context.

    Args:
        cases: path to the JSONL evaluation set (question and answer per line).
        out: folder for the report and checkpoint; rerunning with the same folder resumes.
        provider: anthropic, openai-compat, or mock.
        model: model id of the model under test; use the production model.
        budget_usd: spend cap in USD; the run stops with no report when spend passes it.
        judge: contains, contains-spelling, exact, or llm (see the README for each one's error rate).
        judge_provider: provider of the LLM judge (judge="llm" only).
        judge_model: model id of the LLM judge (judge="llm" only).
        limit: grade only the first N cases.
        fields: key renames, for example {"question": "prompt"}.
        extra_args: any other `provgauge regime` flags, for example ["--base-url", "https://...",
            "--api-key-env", "MY_KEY", "--price", "my-model=1,4"].
    """
    _require_budget(budget_usd)
    argv = ["regime", "--cases", cases, "--out", out, "--budget-usd", str(budget_usd),
            *_model_args(provider, model, judge, judge_provider, judge_model)]
    if limit:
        argv += ["--limit", str(limit)]
    return _run(argv + _field_args(fields) + _check_extra(extra_args), out)


def run_grader_audit(
    cases: str,
    panel: str,
    out: str,
    budget_usd: float,
    audit: str = "all",
    limit: int | None = None,
    fields: dict[str, str] | None = None,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """ProvGauge Grader Audit (paid): judge agreement on saved answers and an audit of the reference answers.

    Grades each saved system answer with every judge in the panel file and asks the panel's
    auditor whether each reference answer is OK, WRONG, AMBIGUOUS, or UNSUPPORTED. Writes
    `<out>/review_queue.jsonl` with the rows a person should review.

    Args:
        cases: path to JSONL with question, answer, and system_answer per line.
        panel: path to the panel JSON (at least two judges, optional auditor and prices).
        out: folder for the report and checkpoint; rerunning with the same folder resumes.
        budget_usd: spend cap in USD.
        audit: rows the auditor checks: all, disputed, or none.
        limit: grade only the first N cases.
        fields: key renames, for example {"system_answer": "prediction"}.
        extra_args: any other `provgauge grader-audit` flags.
    """
    _require_budget(budget_usd)
    argv = ["grader-audit", "--cases", cases, "--panel", panel, "--out", out,
            "--budget-usd", str(budget_usd), "--audit", audit]
    if limit:
        argv += ["--limit", str(limit)]
    return _run(argv + _field_args(fields) + _check_extra(extra_args), out)


def run_key_audit(
    cases: str,
    out: str,
    auditor_provider: str,
    auditor_model: str,
    budget_usd: float,
    limit: int | None = None,
    fields: dict[str, str] | None = None,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """ProvGauge Grader Audit, key-only (paid): an auditor model checks each reference answer.

    Needs no system answers and no judges. For each row, the auditor reads the question, the
    reference answers, and the row's source_passages (the passages the question was written
    from; retrieved_chunks when there are none) and labels the reference OK, WRONG,
    AMBIGUOUS, or UNSUPPORTED. One call per question. Writes `<out>/review_queue.jsonl` with
    the flagged rows. In the ProvGauge paper the auditor (Claude Opus 5.5) caught all 30
    planted key errors and false-flagged 1 of 54 untouched keys; review confirmed 8 of its 16
    flags on natural keys.

    Args:
        cases: path to JSONL with question and answer per line, ideally with source_passages.
        out: folder for the report and checkpoint; rerunning with the same folder resumes.
        auditor_provider: anthropic, openai-compat, or mock.
        auditor_model: model id of the auditor; a strong model, for example claude-opus-5-5.
        budget_usd: spend cap in USD.
        limit: audit only the first N cases.
        fields: key renames, for example {"source": "context"}.
        extra_args: any other `provgauge grader-audit` flags, for example
            ["--auditor-base-url", "https://...", "--auditor-api-key-env", "MY_KEY"].
    """
    _require_budget(budget_usd)
    argv = ["grader-audit", "--keys-only", "--cases", cases, "--out", out, "--budget-usd", str(budget_usd),
            "--auditor-provider", auditor_provider, "--auditor-model", auditor_model]
    if limit:
        argv += ["--limit", str(limit)]
    return _run(argv + _field_args(fields) + _check_extra(extra_args), out)


def run_lift(
    cases: str,
    corpus: str,
    out: str,
    provider: str,
    model: str,
    budget_usd: float,
    judge: str = "contains",
    judge_provider: str | None = None,
    judge_model: str | None = None,
    limit: int | None = None,
    fields: dict[str, str] | None = None,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """ProvGauge Lift (paid): the system's retrieval against flat BM25 at the same token budget.

    One reader model answers every question from the system's retrieved chunks and from
    flat baselines packed to the same token count; one judge grades every answer. About
    200 graded questions suit a strong reader and about 400 a weaker one.

    Args:
        cases: path to JSONL with question, answer, and retrieved_chunks per line.
        corpus: path to the corpus JSONL (id, text, optional doc_id per line).
        out: folder for the report and checkpoint; rerunning with the same folder resumes.
        provider: provider of the reader model; match the production reader.
        model: model id of the reader.
        budget_usd: spend cap in USD.
        judge: contains, contains-spelling, exact, or llm (see the README for each one's error rate).
        judge_provider: provider of the LLM judge (judge="llm" only).
        judge_model: model id of the LLM judge (judge="llm" only).
        limit: grade only the first N cases.
        fields: key renames, for example {"retrieved": "contexts"}.
        extra_args: any other `provgauge lift` flags, for example ["--margin", "0.05"].
    """
    _require_budget(budget_usd)
    argv = ["lift", "--cases", cases, "--corpus", corpus, "--out", out, "--budget-usd", str(budget_usd),
            *_model_args(provider, model, judge, judge_provider, judge_model)]
    if limit:
        argv += ["--limit", str(limit)]
    return _run(argv + _field_args(fields) + _check_extra(extra_args), out)


def compare_runs(
    a: str,
    b: str,
    out: str,
    a_label: str = "A",
    b_label: str = "B",
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """ProvGauge Compare (free): a paired test of two finished runs on the same questions.

    Reads the report.json of two Lift runs or two Grader Audit runs and makes no model calls.
    Two Lift runs compare two versions of the system's retrieval through the shared reader's
    answers. Two Grader Audit runs compare two systems' saved answers under the panel
    majority, with the same comparison under each judge alone. Both runs must use the same
    reader and judge, or the same judge panel; otherwise the result is Inconclusive. Writes
    `<out>/paired_questions.jsonl` with each question's grade in both runs.

    Args:
        a: output folder of the first run (the reference).
        b: output folder of the second run.
        out: folder for report.json, report.md, and paired_questions.jsonl.
        a_label: name for the first run in the report, for example "v1" or "assistant".
        b_label: name for the second run in the report.
        extra_args: other `provgauge compare` flags, for example ["--margin", "0.05", "--min-questions", "100"].
    """
    argv = ["compare", "--a", a, "--b", b, "--out", out, "--a-label", a_label, "--b-label", b_label]
    return _run(argv + _check_extra(extra_args), out)


def read_report(out: str, include_details: bool = False) -> dict[str, Any]:
    """Returns the report.json in `out`; per-case details only when `include_details` is true.

    Args:
        out: the folder a ProvGauge run wrote.
        include_details: include each finding's per-case rows, which can be long.
    """
    path = Path(out) / "report.json"
    if not path.exists():
        return {"error": f"no report.json in {out}"}
    report = json.loads(path.read_text(encoding="utf-8"))
    return report if include_details else _summary(report)


TOOLS = (check_inputs, run_regime, run_key_audit, run_grader_audit, run_lift, compare_runs, read_report)


def build_server() -> MCPServer:
    """Registers every tool on an MCP server named provgauge."""
    from mcp.server import MCPServer
    from mcp.types import ToolAnnotations

    server: MCPServer = MCPServer("provgauge", version=__version__, instructions=INSTRUCTIONS)
    local = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True,
                            open_world_hint=False)
    paid = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True,
                           open_world_hint=True)
    server.add_tool(check_inputs, annotations=local)
    server.add_tool(run_regime, annotations=paid)
    server.add_tool(run_key_audit, annotations=paid)
    server.add_tool(run_grader_audit, annotations=paid)
    server.add_tool(run_lift, annotations=paid)
    server.add_tool(compare_runs, annotations=local)
    server.add_tool(read_report, annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False))
    return server


def serve() -> None:
    """Serves the tools over stdio until the client disconnects."""
    build_server().run("stdio")
