"""Load client data from JSONL into `ValidationCase` records.

Each line is one JSON object. `FieldMap` names the keys, so a client file with
different key names loads without conversion. A reference answer given as a list
loads as a primary answer plus aliases.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .schema import Chunk, Trace, ValidationCase


class IngestError(ValueError):
    """The input file does not match the expected format."""


@dataclass(frozen=True)
class FieldMap:
    """JSONL key names for each `ValidationCase` field; defaults match the documented format."""

    id: str = "id"
    question: str = "question"
    answer: str = "answer"
    gold_evidence: str = "gold_evidence"
    retrieved: str = "retrieved_chunks"
    system_answer: str = "system_answer"
    trace: str = "trace"
    corpus_scope: str = "corpus_scope"
    source: str = "source_passages"


def _chunks(value: Any, where: str) -> list[Chunk]:
    """Parses passages (retrieved or source) given as strings or as objects with id, text, and rank."""
    if not value:
        return []
    if not isinstance(value, list):
        raise IngestError(f"{where}: retrieved chunks must be a list")
    out: list[Chunk] = []
    for i, item in enumerate(value):
        if isinstance(item, str):
            out.append(Chunk(id=str(i), text=item, rank=i))
        elif isinstance(item, dict):
            out.append(
                Chunk(
                    id=str(item.get("id", i)),
                    text=str(item.get("text", "")),
                    rank=item.get("rank", i),
                )
            )
        else:
            raise IngestError(f"{where}: unsupported chunk entry {item!r}")
    return out


def _trace(value: Any) -> Trace | None:
    """Parses a usage trace object; any other value gives None."""
    if not isinstance(value, dict):
        return None
    return Trace(
        tokens_in=value.get("tokens_in"),
        tokens_out=value.get("tokens_out"),
        latency_ms=value.get("latency_ms"),
        cost_usd=value.get("cost_usd"),
        aux_tokens=value.get("aux_tokens"),
        ingest_tokens=value.get("ingest_tokens"),
    )


def _scope(value: Any, where: str) -> list[str]:
    """Parses corpus_scope given as one doc_id or a list of doc_ids."""
    if value is None or value == "" or value == []:
        return []
    if isinstance(value, (str, int)):
        return [str(value)]
    if isinstance(value, list) and all(isinstance(v, (str, int)) for v in value):
        return [str(v) for v in value]
    raise IngestError(f"{where}: corpus_scope must be a doc_id or a list of doc_ids")


def _answers(value: Any) -> tuple[str | None, list[str]]:
    """Splits a reference answer into the primary answer and its aliases."""
    if value is None or value == "":
        return None, []
    if isinstance(value, list):
        items = [str(v).strip() for v in value if str(v).strip()]
        return (items[0], items[1:]) if items else (None, [])
    return str(value).strip() or None, []


def load_cases(path: str | Path, fields: FieldMap = FieldMap()) -> list[ValidationCase]:
    """Loads one `ValidationCase` per non-empty JSONL line.

    Raises:
        IngestError: for invalid JSON, a missing question, a duplicate id, or a malformed field.
    """
    path = Path(path)
    cases: list[ValidationCase] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            where = f"{path}:{lineno}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise IngestError(f"{where}: invalid JSON ({exc.msg})") from exc
            if not isinstance(row, dict):
                raise IngestError(f"{where}: each line must be a JSON object")
            question = row.get(fields.question)
            if not question:
                raise IngestError(f"{where}: missing '{fields.question}' field")
            case_id = str(row.get(fields.id, lineno))
            if case_id in seen:
                raise IngestError(f"{where}: duplicate id {case_id!r}")
            seen.add(case_id)
            answer, aliases = _answers(row.get(fields.answer))
            system_answer = row.get(fields.system_answer)
            cases.append(
                ValidationCase(
                    id=case_id,
                    question=str(question),
                    gold_answer=answer,
                    gold_aliases=aliases,
                    gold_evidence=[str(x) for x in (row.get(fields.gold_evidence) or [])],
                    retrieved_chunks=_chunks(row.get(fields.retrieved), where),
                    system_answer=None if system_answer is None else str(system_answer),
                    trace=_trace(row.get(fields.trace)),
                    corpus_scope=_scope(row.get(fields.corpus_scope), where),
                    source_passages=_chunks(row.get(fields.source), where),
                    raw=row,
                )
            )
    return cases


def write_rows(path: str | Path, cases: Iterable[ValidationCase]) -> int:
    """Write the original rows of `cases` as JSONL; return the row count."""
    n = 0
    with Path(path).open("w", encoding="utf-8") as fh:
        for case in cases:
            fh.write(json.dumps(case.raw, ensure_ascii=False) + "\n")
            n += 1
    return n


def file_sha256(path: str | Path) -> str:
    """Returns the hex SHA-256 digest of the file's bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()
