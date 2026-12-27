"""Record types that every diagnostic reads.

Client data arrives in many shapes (eval sets, production logs, traces). The
ingest layer converts each row into one `ValidationCase`, so a diagnostic reads
only the fields it needs and never parses client formats itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Chunk:
    """One retrieved passage, as the client's system returned it."""

    id: str
    text: str = ""
    rank: int | None = None


@dataclass(frozen=True)
class Trace:
    """Usage that the client's system logged for one answer, when available."""

    tokens_in: int | None = None
    tokens_out: int | None = None
    latency_ms: float | None = None
    cost_usd: float | None = None
    aux_tokens: int | None = None  # query-time model tokens besides the reader (rewriting, reranking, extra hops)
    ingest_tokens: int | None = None  # this answer's share of indexing and memory-construction tokens


@dataclass
class ValidationCase:
    """One question from the client's evaluation set or production logs.

    `gold_aliases` holds additional acceptable reference answers. `raw` keeps
    the original row so that ProvGauge can write a filtered subset back in the
    client's own format.
    """

    id: str
    question: str
    gold_answer: str | None = None
    gold_aliases: list[str] = field(default_factory=list)
    gold_evidence: list[str] = field(default_factory=list)
    retrieved_chunks: list[Chunk] = field(default_factory=list)
    system_answer: str | None = None
    trace: Trace | None = None
    corpus_scope: list[str] = field(default_factory=list)  # doc_ids this question may search; empty = all
    source_passages: list[Chunk] = field(default_factory=list)  # passages the question was written from
    raw: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def references(self) -> list[str]:
        """All acceptable reference answers, primary answer first."""
        refs = [self.gold_answer] if self.gold_answer else []
        return refs + [a for a in self.gold_aliases if a]
