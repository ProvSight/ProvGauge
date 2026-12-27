"""Flat retrieval baselines over a client corpus: BM25 search and token-budget packing.

The corpus is a JSONL file of passages, one per line, with an `id`, a `text`, and an
optional `doc_id`. Line order counts: ProvGauge treats the file order as the order in
which passages appear in their documents, and the document-order baseline uses it.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .ingest import IngestError

_TOKEN = re.compile(r"[a-z0-9]+")


def terms(text: str) -> list[str]:
    """Splits lowercased `text` into alphanumeric terms."""
    return _TOKEN.findall(text.lower())


@dataclass(frozen=True)
class Passage:
    """One corpus passage with its document id and line position."""

    id: str
    text: str
    doc_id: str | None
    position: int  # line order in the corpus file


def load_corpus(path: str | Path, *, id_field: str = "id", text_field: str = "text",
                doc_field: str = "doc_id") -> list[Passage]:
    """Loads corpus passages in file order.

    Raises:
        IngestError: for invalid JSON, an empty text, a duplicate id, or an empty file.
    """
    path = Path(path)
    passages: list[Passage] = []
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
            if not isinstance(row, dict) or not str(row.get(text_field) or "").strip():
                raise IngestError(f"{where}: each corpus line needs a non-empty '{text_field}' field")
            pid = str(row.get(id_field, lineno))
            if pid in seen:
                raise IngestError(f"{where}: duplicate passage id {pid!r}")
            seen.add(pid)
            doc = row.get(doc_field)
            passages.append(Passage(pid, str(row[text_field]), None if doc is None else str(doc), len(passages)))
    if not passages:
        raise IngestError(f"{path}: the corpus is empty")
    return passages


class BM25:
    """Okapi BM25 over the corpus passages (k1 = 1.2, b = 0.75), with no stemming or stop list."""

    def __init__(self, passages: list[Passage], k1: float = 1.2, b: float = 0.75) -> None:
        """Builds the inverted index over `passages`."""
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.lengths: list[int] = []
        for i, p in enumerate(passages):
            counts = Counter(terms(p.text))
            self.lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                self.postings.setdefault(term, []).append((i, tf))
        n = len(passages)
        self.avg_len = (sum(self.lengths) / n) if n else 0.0
        self.idf = {t: math.log(1 + (n - len(post) + 0.5) / (len(post) + 0.5)) for t, post in self.postings.items()}

    def search(self, query: str, k: int, allowed: set[int] | None = None) -> list[int]:
        """Indices of the top `k` passages, best first; ties go to the earlier passage.

        With `allowed`, only those passage indices compete (a per-question corpus scope).
        """
        scores: dict[int, float] = {}
        for term in set(terms(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in self.postings[term]:
                norm = tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / (self.avg_len or 1))
                if allowed is None or i in allowed:
                    scores[i] = scores.get(i, 0.0) + idf * tf * (self.k1 + 1) / norm
        return sorted(scores, key=lambda i: (-scores[i], i))[:k]


def format_evidence(texts: list[str]) -> str:
    """The evidence block every arm sends to the reader, in one shared format."""
    return "\n\n".join(f"[{i}] {t.strip()}" for i, t in enumerate(texts, start=1))


def pack(candidates: list[str], budget: int, *, estimate: Callable[[str], int],
         count: Callable[[str], int]) -> tuple[list[int], int]:
    """Choose whole candidates, in order, whose evidence block fits within `budget` tokens.

    A candidate that does not fit is skipped and the scan continues, so a long passage
    early in the ranking does not leave the rest of the budget unused. Selection uses the
    cheap estimate, with an exact count for blocks near the limit; the exact count of the final block then trims from the end until the
    block fits. Returns the chosen candidate positions and the block's exact token count.
    """
    if budget <= 0:
        return [], 0
    chosen: list[int] = []
    for i in range(len(candidates)):
        trial = [*chosen, i]
        block = format_evidence([candidates[j] for j in trial])
        guess = estimate(block)
        # Near the limit the estimate can reject a passage that fits, so check it exactly there.
        if guess <= budget or (guess <= budget * 1.15 + 2 and count(block) <= budget):
            chosen = trial
    tokens = count(format_evidence([candidates[i] for i in chosen])) if chosen else 0
    while chosen and tokens > budget:
        chosen.pop()
        tokens = count(format_evidence([candidates[i] for i in chosen])) if chosen else 0
    return chosen, tokens
