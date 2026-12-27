"""Tests for loading, validating, and writing case files."""

import json
from pathlib import Path

import pytest

from provgauge.ingest import FieldMap, IngestError, file_sha256, load_cases, write_rows


def _write(tmp_path: Path, rows: list[dict], name: str = "cases.jsonl") -> Path:
    """Write rows as JSONL to a file under tmp_path and return its path."""
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def test_loads_fields_and_list_answers_as_aliases(tmp_path: Path) -> None:
    """load_cases reads every field, treats a list answer as aliases, and numbers rows that have no id."""
    path = _write(tmp_path, [
        {"id": "a", "question": "Q1", "answer": ["carbon dioxide", "CO2"],
         "retrieved_chunks": ["first", {"id": "c9", "text": "second", "rank": 3}],
         "trace": {"tokens_in": 10, "latency_ms": 5.0}},
        {"question": "Q2"},
    ])
    cases = load_cases(path)
    assert cases[0].gold_answer == "carbon dioxide"
    assert cases[0].references == ["carbon dioxide", "CO2"]
    assert [c.id for c in cases[0].retrieved_chunks] == ["0", "c9"]
    assert cases[0].retrieved_chunks[1].rank == 3
    assert cases[0].trace.tokens_in == 10
    assert cases[1].id == "2"  # line number when no id field
    assert cases[1].references == []


def test_custom_field_names(tmp_path: Path) -> None:
    """A FieldMap reads custom field names into the case fields."""
    path = _write(tmp_path, [{"qid": "x", "prompt": "Q", "gold": "A"}])
    cases = load_cases(path, FieldMap(id="qid", question="prompt", answer="gold"))
    assert (cases[0].id, cases[0].question, cases[0].gold_answer) == ("x", "Q", "A")


@pytest.mark.parametrize("content, message", [
    ('{"id": "a", "question": "Q"}\n{"id": "a", "question": "R"}\n', "duplicate id"),
    ('{"id": "a"}\n', "missing 'question'"),
    ("not json\n", "invalid JSON"),
    ("[1, 2]\n", "JSON object"),
])
def test_rejects_malformed_input(tmp_path: Path, content: str, message: str) -> None:
    """load_cases raises IngestError with a specific message for each malformed input."""
    path = tmp_path / "bad.jsonl"
    path.write_text(content)
    with pytest.raises(IngestError, match=message):
        load_cases(path)


def test_write_rows_round_trips_original_rows(tmp_path: Path) -> None:
    """write_rows writes the original rows unchanged, and file_sha256 returns a 64-character digest."""
    rows = [{"id": "a", "question": "Q", "answer": "A", "client_extra": 7}]
    cases = load_cases(_write(tmp_path, rows))
    out = tmp_path / "out.jsonl"
    assert write_rows(out, cases) == 1
    assert json.loads(out.read_text()) == rows[0]
    assert len(file_sha256(out)) == 64
