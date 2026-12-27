"""Input check: structural problems and coverage of an evaluation set and its corpus, with no model calls.

The check reads the same JSONL files as the diagnostics. Two problems set its status,
because each one distorts every accuracy figure: a question that appears twice, and a
reference answer that appears in its own question. The report also gives counts to
review that do not set the status: reference answers that occur in no corpus passage,
duplicate passages, and retrieved chunks that lack the reference answer. When a corpus
is given, it reports coverage: how many documents have at least one question, and how
the questions concentrate. The check costs nothing, so it suits a run after every batch
of new questions, for example when a model writes the questions and the corpus grows.

Matching is exact on normalized text (lowercase, punctuation removed, whole words). A
paraphrased answer, a number written another way, or a yes/no answer does not match. On
the LoCoMo questions, whose human-written answers paraphrase the conversation, half of
the references were not found, so "not found in the corpus" means the check could not
confirm support. It does not mean the reference is wrong.
"""

from __future__ import annotations

import random
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

from .ingest import write_rows
from .judges import normalize
from .report import Finding
from .retrieval import Passage
from .schema import ValidationCase

MAX_LISTED = 50  # ids listed per problem in the report details
MAX_MATCH_DOCS = 3  # a reference found in more documents than this links the question to none of them
_SEP = " \n "  # passage separator; the spaces keep whole-word matches at passage edges


def _contains(haystack: str, needle: str) -> bool:
    """True when normalized `needle` occurs in normalized `haystack` as whole words."""
    return bool(needle) and f" {needle} " in f" {haystack} "


def _doc_key(p: Passage) -> str:
    """The document a passage belongs to: its doc_id, or the passage itself when it has none."""
    return p.doc_id if p.doc_id is not None else f"passage:{p.id}"


class _CorpusIndex:
    """Normalized corpus text, joined so a reference lookup is one substring search."""

    def __init__(self, passages: list[Passage]) -> None:
        """Normalizes every passage, records where each starts in the joined text, and groups text by document."""
        self.passages = passages
        self.doc_of_id = {p.id: _doc_key(p) for p in passages}
        self.documents = sorted({_doc_key(p) for p in passages})
        self.by_doc: dict[str, list[str]] = defaultdict(list)
        texts = [normalize(p.text) for p in passages]
        for p, t in zip(passages, texts, strict=True):
            self.by_doc[_doc_key(p)].append(t)
        # A newline never occurs in normalized text, so a match cannot span two passages.
        self.padded = " " + _SEP.join(texts) + " "
        self.starts: list[int] = []
        pos = 1
        for t in texts:
            self.starts.append(pos)
            pos += len(t) + len(_SEP)
        self._scoped: dict[frozenset[str], str] = {}

    def text_for(self, scope: list[str]) -> str:
        """Returns the joined normalized text of the documents in `scope`, or of the whole corpus."""
        if not scope:
            return self.padded
        key = frozenset(scope)
        if key not in self._scoped:
            self._scoped[key] = " " + _SEP.join(t for doc in sorted(key) for t in self.by_doc.get(doc, [])) + " "
        return self._scoped[key]

    def supports(self, case: ValidationCase) -> bool:
        """True when any reference answer of `case` occurs in a passage the case may search."""
        text = self.text_for(case.corpus_scope)
        return any(_contains(text, normalize(ref)) for ref in case.references)

    def docs_matching(self, case: ValidationCase) -> set[str]:
        """Documents whose passages contain a reference answer, or none when the match is too common to link."""
        docs: set[str] = set()
        for ref in case.references:
            needle = f" {normalize(ref)} "
            if not needle.strip():
                continue
            i = self.padded.find(needle)
            while i != -1:
                docs.add(_doc_key(self.passages[bisect_right(self.starts, i + 1) - 1]))
                if len(docs) > MAX_MATCH_DOCS:
                    return set()
                i = self.padded.find(needle, i + 1)
        return docs


def _coverage(cases: list[ValidationCase], index: _CorpusIndex) -> tuple[dict[str, object], list[str]]:
    """Links each question to documents and returns the coverage metrics and the uncovered documents.

    A question links to the documents named in its corpus_scope and to the documents of its
    source_passages and gold_evidence ids. A question with none of these links to the
    documents whose passages contain its reference answer, when at most MAX_MATCH_DOCS do.
    """
    per_doc: Counter[str] = Counter()
    how: Counter[str] = Counter()
    known = set(index.documents)
    for c in cases:
        ids = [ch.id for ch in c.source_passages] + list(c.gold_evidence)
        docs = {d for d in c.corpus_scope if d in known} | {index.doc_of_id[i] for i in ids if i in index.doc_of_id}
        if docs:
            how["declared"] += 1
        else:
            docs = index.docs_matching(c) if c.references else set()
            how["answer match" if docs else "unlinked"] += 1
        per_doc.update(docs)
    linked = how["declared"] + how["answer match"]
    top_share = per_doc.most_common(1)[0][1] / linked if per_doc and linked else 0.0
    uncovered = [d for d in index.documents if d not in per_doc]
    metrics: dict[str, object] = {
        "documents_with_questions": len(per_doc),
        "document_coverage": len(per_doc) / len(index.documents),
        "questions_linked": {"declared": how["declared"], "answer match": how["answer match"],
                             "unlinked": how["unlinked"]},
        "largest_document_share": top_share,
    }
    return metrics, uncovered


def run_check(cases: list[ValidationCase], passages: list[Passage] | None = None, *, reproduce: str = "") -> Finding:
    """Counts structural problems and coverage in `cases` (and `passages`, when given) and returns one finding.

    The status is `action` when any question repeats or any reference answer occurs in its
    own question. The other counts are for review and do not set the status.
    """
    n = len(cases)
    with_ref = [c for c in cases if c.references]
    by_question: dict[str, list[str]] = defaultdict(list)
    for c in cases:
        by_question[normalize(c.question)].append(c.id)
    duplicate_groups = [ids for ids in by_question.values() if len(ids) > 1]
    leaked = [c.id for c in with_ref if any(_contains(normalize(c.question), normalize(r)) for r in c.references)]

    with_retrieved = [c for c in with_ref if c.retrieved_chunks]
    evidence_miss = [
        c.id for c in with_retrieved
        if not any(_contains(normalize(" ".join(ch.text for ch in c.retrieved_chunks)), normalize(r))
                   for r in c.references)
    ]

    metrics: dict[str, object] = {
        "cases": n,
        "cases_with_reference": len(with_ref),
        "cases_with_system_answer": sum(c.system_answer is not None for c in cases),
        "cases_with_retrieved_chunks": len(with_retrieved),
        "cases_with_source_passages": sum(bool(c.source_passages) for c in cases),
        "duplicate_question_groups": len(duplicate_groups),
        "references_in_question": len(leaked),
    }
    if with_retrieved:
        metrics["retrieved_evidence_without_reference"] = len(evidence_miss)

    details: list[dict[str, object]] = []
    details += [{"problem": "duplicate_question", "ids": ids} for ids in duplicate_groups[:MAX_LISTED]]
    details += [{"problem": "reference_in_question", "id": i} for i in leaked[:MAX_LISTED]]
    details += [{"review": "retrieved_evidence_without_reference", "id": i} for i in evidence_miss[:MAX_LISTED]]

    reading = []
    if n - len(with_ref):
        reading.append(f"{n - len(with_ref)} of {n} cases have no reference answer; every diagnostic skips them.")
    if duplicate_groups:
        reading.append(f"{len(duplicate_groups)} questions appear more than once. A repeated question counts "
                       "twice in every accuracy figure; keep one copy of each. The details list the ids.")
    if leaked:
        reading.append(f"{len(leaked)} questions contain their own reference answer, so they measure copying. "
                       "Rewrite or remove them; the details list the ids.")

    if passages is not None:
        index = _CorpusIndex(passages)
        unsupported = [c.id for c in with_ref if not index.supports(c)]
        texts = Counter(normalize(p.text) for p in passages)
        duplicate_passages = sum(k - 1 for k in texts.values() if k > 1)
        coverage, uncovered = _coverage(cases, index)
        share = len(unsupported) / len(with_ref) if with_ref else 0.0
        metrics.update({
            "passages": len(passages),
            "documents": len(index.documents),
            "duplicate_passages": duplicate_passages,
            "references_not_found_in_corpus": len(unsupported),
            "share_not_found_in_corpus": share,
            **coverage,
        })
        details += [{"review": "reference_not_found_in_corpus", "id": i} for i in unsupported[:MAX_LISTED]]
        details += [{"review": "document_without_questions", "doc": d} for d in uncovered[:MAX_LISTED]]
        reading.append(
            f"{len(unsupported)} of {len(with_ref)} reference answers ({share:.0%}) were not found as written in "
            "any passage the question may search. Exact matching misses paraphrases, so this count is for "
            "review: a reference the corpus does not support makes its question unanswerable from retrieval."
        )
        if duplicate_passages:
            reading.append(f"{duplicate_passages} passages repeat another passage's text. Repeated boilerplate is "
                           "common in real corpora; repeated content passages give a retriever several copies "
                           "of one fact.")
        reading.append(
            f"Questions cover {coverage['documents_with_questions']} of {len(index.documents)} documents "
            f"({coverage['document_coverage']:.0%}); the most-asked document holds "
            f"{coverage['largest_document_share']:.0%} of the linked questions. Low coverage means accuracy "
            "describes a small part of the corpus."
        )
    if with_retrieved:
        reading.append(f"For {len(evidence_miss)} of {len(with_retrieved)} cases, the retrieved chunks do not "
                       "contain the reference answer as written; this count is for review.")

    action = bool(duplicate_groups or leaked)
    if not action:
        reading.append("No question repeats and no question contains its own answer.")
    headline = f"{n} cases; {len(duplicate_groups)} duplicate question groups; {len(leaked)} answers in the question"
    if passages is not None:
        headline += f"; questions cover {metrics['document_coverage']:.0%} of documents"
    return Finding(
        diagnostic="Input check",
        status="action" if action else "no_action",
        headline=headline,
        metrics=metrics,
        reading=reading,
        method=(
            "Normalizes questions, reference answers, passages, and retrieved chunks (lowercase, punctuation "
            "removed) and matches whole words exactly. Duplicates are exact matches after normalization. A case "
            "with a corpus_scope is matched only against passages of those documents. Coverage links a question "
            "to the documents in its corpus_scope, source_passages, and gold_evidence; a question with none links "
            f"to the documents whose passages contain its reference answer, when at most {MAX_MATCH_DOCS} do. "
            "A passage without a doc_id counts as its own document."
        ),
        limitations=[
            "Exact matching misses paraphrases, reformatted numbers, and yes/no answers, so the not-found count "
            "is an upper bound on unsupported references, and coverage by answer match is a lower bound.",
            "The check does not show whether a model can answer the questions without the corpus; ProvGauge "
            "Regime measures that.",
        ],
        reproduce=reproduce,
        details=details,
    )


def sample_cases(cases: list[ValidationCase], n: int, seed: int = 0) -> list[ValidationCase]:
    """Returns `n` cases drawn at random without replacement (all cases when `n` is larger), in input order."""
    if n < 1:
        raise ValueError("the sample size must be at least 1")
    if n >= len(cases):
        return list(cases)
    keep = set(random.Random(seed).sample(range(len(cases)), n))
    return [c for i, c in enumerate(cases) if i in keep]


def write_sample(path: Path, cases: list[ValidationCase]) -> None:
    """Writes the original rows of `cases` as JSONL, creating the parent folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_rows(path, cases)
