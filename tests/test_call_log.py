"""The opt-in call log records every model call with its request and result."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from provgauge.providers.mock import MockProvider


def test_call_log_records_request_and_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each call appends one line with the request and the parsed result."""
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("PROVGAUGE_CALL_LOG", str(log))
    p = MockProvider(knowledge={"capital of france": "Paris"})
    p.generate([{"role": "user", "content": "What is the capital of France?"}], system="Answer briefly.")
    p.generate([{"role": "user", "content": "Unknown question"}])
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert len(lines) == 2
    assert lines[0]["request"]["system"] == "Answer briefly."
    assert lines[0]["request"]["messages"][0]["content"] == "What is the capital of France?"
    assert lines[0]["result"]["text"] == "Paris"
    assert lines[0]["result"]["model"] == "mock-1"
    assert lines[1]["result"]["text"] == "I don't know."


def test_no_log_without_variable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the variable, the adapters write no file."""
    monkeypatch.delenv("PROVGAUGE_CALL_LOG", raising=False)
    monkeypatch.chdir(tmp_path)
    MockProvider().generate([{"role": "user", "content": "x"}])
    assert list(tmp_path.iterdir()) == []


def test_billed_output_tokens_include_reasoning_reported_outside_completion() -> None:
    """Vertex AI counts Gemini's reasoning tokens only in the total; OpenAI counts them in the completion."""
    from types import SimpleNamespace

    from provgauge.providers.openai_compat import _billed_output_tokens

    vertex = SimpleNamespace(prompt_tokens=161, completion_tokens=2, total_tokens=266)
    openai = SimpleNamespace(prompt_tokens=193, completion_tokens=176, total_tokens=369)
    assert _billed_output_tokens(vertex) == 105
    assert _billed_output_tokens(openai) == 176
    assert _billed_output_tokens(SimpleNamespace(prompt_tokens=10, completion_tokens=5)) == 5
