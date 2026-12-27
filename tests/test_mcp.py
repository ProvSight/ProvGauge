"""Tests for the MCP tools, offline through the mock provider, and over stdio when the mcp package is present."""

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from provgauge import mcp_server
from provgauge.cli import EXIT_BUDGET, EXIT_INPUT, EXIT_OK

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
MOCK = ["--mock-knowledge", str(EXAMPLES / "mock_knowledge.json")]


def test_check_inputs_returns_summary_and_writes_sample(tmp_path: Path) -> None:
    """check_inputs returns the report summary without per-case details and writes the sample."""
    out = str(tmp_path / "check")
    r = mcp_server.check_inputs(str(EXAMPLES / "golden_sample.jsonl"), out, sample=2)
    assert r["exit_code"] == EXIT_OK
    finding = r["report"]["findings"][0]
    assert finding["diagnostic"] == "Input check" and "details" not in finding
    assert len((tmp_path / "check" / "sample.jsonl").read_text().splitlines()) == 2


def test_run_regime_with_mock_writes_report(tmp_path: Path) -> None:
    """run_regime runs the regime command in process and returns its finding and reproduce command."""
    out = str(tmp_path / "regime")
    r = mcp_server.run_regime(str(EXAMPLES / "golden_sample.jsonl"), out, "mock", "mock-1", budget_usd=1.0,
                              extra_args=MOCK)
    assert r["exit_code"] == EXIT_OK, r["log"]
    assert r["report"]["findings"][0]["diagnostic"].lower() == "regime"
    assert "--budget-usd 1.0" in r["command"]
    assert mcp_server.read_report(out)["findings"][0]["details_count"] > 0
    assert "details" in mcp_server.read_report(out, include_details=True)["findings"][0]


def test_paid_tools_require_a_budget_and_protect_reserved_flags(tmp_path: Path) -> None:
    """A zero budget and an extra argument that overrides the budget or output folder are refused."""
    cases = str(EXAMPLES / "golden_sample.jsonl")
    with pytest.raises(ValueError, match="budget_usd"):
        mcp_server.run_regime(cases, str(tmp_path), "mock", "m", budget_usd=0)
    for flag in (["--budget-usd", "100"], ["--budget-usd=100"], ["--out", "/elsewhere"], ["--help"]):
        with pytest.raises(ValueError, match="extra_args"):
            mcp_server.run_regime(cases, str(tmp_path), "mock", "m", budget_usd=1, extra_args=flag)


def test_bad_arguments_return_input_error_without_report(tmp_path: Path) -> None:
    """An argument the CLI rejects comes back as exit code 2 with the message in the log."""
    r = mcp_server.run_regime(str(EXAMPLES / "golden_sample.jsonl"), str(tmp_path / "x"), "mock", "m",
                              budget_usd=1, extra_args=["--no-such-flag"])
    assert r["exit_code"] == EXIT_INPUT and "report" not in r
    assert "no-such-flag" in r["log"]
    with pytest.raises(ValueError, match="field"):
        mcp_server.check_inputs("x.jsonl", str(tmp_path), fields={"Bad-Name": "q"})


def test_budget_stop_reports_resume_instructions(tmp_path: Path) -> None:
    """A run that passes its cap returns exit code 3 and the resume instructions."""
    r = mcp_server.run_regime(str(EXAMPLES / "golden_sample.jsonl"), str(tmp_path / "b"), "mock", "mock-1",
                              budget_usd=1e-9, extra_args=[*MOCK, "--price", "mock-1=1000,1000"])
    assert r["exit_code"] == EXIT_BUDGET
    assert "resumes from the checkpoint" in r["outcome"]


def test_run_key_audit_needs_no_system_answers(tmp_path: Path) -> None:
    """run_key_audit audits reference answers of a set without system answers or judges."""
    out = str(tmp_path / "keys")
    r = mcp_server.run_key_audit(str(EXAMPLES / "golden_sample.jsonl"), out, "mock", "mock-auditor", budget_usd=1)
    assert r["exit_code"] == EXIT_OK, r["log"]
    [finding] = r["report"]["findings"]
    assert finding["diagnostic"] == "Grader Audit (answer key)"
    assert finding["metrics"]["audit_scope"] == "keys-only"


def test_read_report_without_a_run(tmp_path: Path) -> None:
    """read_report on a folder with no report returns an error entry."""
    assert "error" in mcp_server.read_report(str(tmp_path))


@pytest.mark.skipif(importlib.util.find_spec("mcp") is None, reason="needs provgauge[mcp]")
def test_stdio_server_lists_and_calls_tools(tmp_path: Path) -> None:
    """`provgauge mcp` answers an MCP client over stdio: it lists the tools and runs check_inputs."""
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    async def session() -> tuple[list[str], dict]:
        """Starts the server, lists its tools, and calls check_inputs once."""
        params = StdioServerParameters(command=sys.executable, args=["-m", "provgauge", "mcp"])
        async with stdio_client(params) as (read, write), ClientSession(read, write) as s:
            await s.initialize()
            names = [t.name for t in (await s.list_tools()).tools]
            result = await s.call_tool("check_inputs", {"cases": str(EXAMPLES / "golden_sample.jsonl"),
                                                        "out": str(tmp_path / "c")})
            return names, json.loads(result.content[0].text)

    names, payload = asyncio.run(session())
    assert names == ["check_inputs", "run_regime", "run_key_audit", "run_grader_audit", "run_lift", "compare_runs", "read_report"]
    assert payload["exit_code"] == EXIT_OK
