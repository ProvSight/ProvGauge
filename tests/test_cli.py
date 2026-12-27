"""Tests for the provgauge command line: exit codes, budgets, prices, and reports."""

import json
from pathlib import Path
from typing import NoReturn

import pytest

from provgauge.cli import EXIT_BUDGET, EXIT_INPUT, EXIT_OK, main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_regime_end_to_end_with_mock(tmp_path: Path) -> None:
    """The regime command with the mock provider writes the report, the needs-retrieval file, and Markdown without em dashes."""
    out = tmp_path / "run"
    code = main([
        "regime", "--cases", str(EXAMPLES / "golden_sample.jsonl"),
        "--provider", "mock", "--mock-knowledge", str(EXAMPLES / "mock_knowledge.json"),
        "--out", str(out),
    ])
    assert code == EXIT_OK
    report = json.loads((out / "report.json").read_text())
    finding = report["findings"][0]
    assert finding["metrics"]["zero_context_accuracy"] == 0.5
    assert finding["metrics"]["regime"] == "PARAMETRIC-FRIENDLY"
    assert finding["reproduce"].startswith("provgauge regime --cases")
    assert len(report["run"]["inputs"]) == 1
    kept = [json.loads(line)["id"] for line in (out / "needs_retrieval.jsonl").read_text().splitlines()]
    assert kept == ["q4", "q5", "q6", "q7"]
    md = (out / "report.md").read_text()
    assert "Status: Action recommended" in md and "### Limitations" in md
    assert "—" not in md  # no em dashes in generated prose


def test_provider_is_required(tmp_path: Path) -> None:
    """The regime command exits with an input error when no provider is given."""
    code = main(["regime", "--cases", str(EXAMPLES / "golden_sample.jsonl"), "--out", str(tmp_path)])
    assert code == EXIT_INPUT


def test_missing_cases_file_is_an_input_error(tmp_path: Path) -> None:
    """The regime command exits with an input error when the cases file does not exist."""
    code = main(["regime", "--cases", str(tmp_path / "nope.jsonl"), "--provider", "mock", "--out", str(tmp_path)])
    assert code == EXIT_INPUT


def test_budget_stop_writes_no_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A budget stop during grading exits with the budget code, keeps the checkpoint, and writes no report."""
    from provgauge import cost

    # About $0.004 for the short preflight call, so the stop happens during grading.
    monkeypatch.setitem(cost.PRICES, "mock-1", (400.0, 400.0, 0.0, 0.0))
    out = tmp_path / "run"
    code = main([
        "regime", "--cases", str(EXAMPLES / "golden_sample.jsonl"), "--provider", "mock",
        "--budget-usd", "0.01", "--out", str(out),
    ])
    assert code == EXIT_BUDGET
    assert not (out / "report.json").exists()
    assert (out / "regime.checkpoint.jsonl").exists()


def test_preflight_stops_a_bad_judge_before_grading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The preflight call stops a run with a misconfigured judge before grading starts."""
    from provgauge.providers.base import GenerationResult, Message, ProviderConfigError
    from provgauge.providers.mock import MockProvider

    calls = {"n": 0}

    def broken(self: MockProvider, messages: list[Message], **kw: object) -> NoReturn:
        """Count the call and raise the configuration error of a missing model."""
        calls["n"] += 1
        raise ProviderConfigError("mock-judge: NotFoundError: model not found")

    out = tmp_path / "run"
    real = MockProvider.generate
    def generate(self: MockProvider, messages: list[Message], **kw: object) -> GenerationResult:
        """Route calls for the bad-judge model to broken and all other calls to the real method."""
        if self.model == "bad-judge":
            return broken(self, messages, **kw)
        return real(self, messages, **kw)
    monkeypatch.setattr(MockProvider, "generate", generate)
    code = main([
        "regime", "--cases", str(EXAMPLES / "golden_sample.jsonl"), "--provider", "mock",
        "--judge", "llm", "--judge-provider", "mock", "--judge-model", "bad-judge", "--out", str(out),
    ])
    assert code == EXIT_INPUT
    assert calls["n"] == 1
    assert not (out / "regime.checkpoint.jsonl").exists()


def test_resumed_run_reports_spend_of_every_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A resumed run reports spend, model calls, and the session count summed over every session."""
    from provgauge import cost

    monkeypatch.setitem(cost.PRICES, "mock-1", (1000.0, 1000.0, 0.0, 0.0))
    out = tmp_path / "run"
    args = ["regime", "--cases", str(EXAMPLES / "golden_sample.jsonl"), "--provider", "mock", "--out", str(out)]
    assert main([*args, "--budget-usd", "0.2"]) == EXIT_BUDGET  # session 1 stops partway
    first = json.loads((out / "spend_ledger.json").read_text())
    assert first["sessions"] == 1 and first["spend_usd"] > 0
    assert main([*args, "--budget-usd", "100"]) == EXIT_OK  # session 2 resumes and finishes
    run = json.loads((out / "report.json").read_text())["run"]
    assert run["sessions"] == 2
    assert run["spend_usd"] > first["spend_usd"]
    assert run["model_calls"] > first["model_calls"]
    assert "in 2 sessions" in (out / "report.md").read_text()


def test_budget_cap_applies_to_the_total_across_sessions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The budget cap applies to spend summed over sessions, so a second session with the same cap stops."""
    from provgauge import cost

    monkeypatch.setitem(cost.PRICES, "mock-1", (1000.0, 1000.0, 0.0, 0.0))
    out = tmp_path / "run"
    args = ["regime", "--cases", str(EXAMPLES / "golden_sample.jsonl"), "--provider", "mock", "--out", str(out)]
    assert main([*args, "--budget-usd", "0.2"]) == EXIT_BUDGET
    assert main([*args, "--budget-usd", "0.2"]) == EXIT_BUDGET  # earlier spend already used the cap


def test_price_flag_brings_an_unpriced_model_under_the_cap(tmp_path: Path) -> None:
    """A --price flag prices an unpriced model, so the budget cap stops the run."""
    out = tmp_path / "run"
    code = main([
        "regime", "--cases", str(EXAMPLES / "golden_sample.jsonl"), "--provider", "mock",
        "--price", "mock-1=400,400", "--budget-usd", "0.01", "--out", str(out),
    ])
    assert code == EXIT_BUDGET
    assert not (out / "report.json").exists()


def test_price_flag_is_recorded_in_the_report(tmp_path: Path) -> None:
    """Prices from --price flags appear in report.json and report.md."""
    out = tmp_path / "run"
    code = main([
        "regime", "--cases", str(EXAMPLES / "golden_sample.jsonl"), "--provider", "mock",
        "--price", "mock-1=1,2", "--out", str(out),
    ])
    assert code == EXIT_OK
    report = json.loads((out / "report.json").read_text())
    assert report["run"]["prices"] == {"mock-1": [1.0, 2.0, 1.0, 1.0]}
    assert report["run"]["unpriced_models"] == []
    assert "Prices supplied for this run" in (out / "report.md").read_text()


def test_malformed_price_flag_is_an_input_error(tmp_path: Path) -> None:
    """A malformed --price value exits with an input error."""
    code = main(["regime", "--cases", str(EXAMPLES / "golden_sample.jsonl"), "--provider", "mock",
                 "--price", "mock-1=cheap", "--out", str(tmp_path / "run")])
    assert code == EXIT_INPUT


def test_timeout_flag_reaches_the_openai_compat_client() -> None:
    """--timeout and --judge-timeout set the SDK client timeout; without them it stays 120 seconds."""
    pytest.importorskip("openai")
    from provgauge.cli import _build, build_parser

    args = build_parser().parse_args([
        "regime", "--cases", "x.jsonl", "--provider", "openai-compat", "--base-url", "http://localhost:1/v1",
        "--model", "m", "--timeout", "600", "--judge", "llm", "--judge-provider", "openai-compat",
        "--judge-base-url", "http://localhost:1/v1", "--judge-model", "j",
    ])
    assert _build(args, "").client.timeout == 600  # type: ignore[attr-defined]
    assert _build(args, "judge").client.timeout == 120  # type: ignore[attr-defined]
