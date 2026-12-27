"""Regime diagnostic: how many questions the model answers with no retrieved context.

ProvGauge asks the model under test each question with no documents attached,
grades the answers against the references, and reports zero-context accuracy.
A high value means the model answers most questions from its training data, so
retrieval metrics and passage-relevance labels on that set do not show which
passages the model used. A low value means the questions depend on retrieved
documents, and those metrics measure what they claim.

Each case also gets a `needs_retrieval` flag, so the client can restrict
retrieval metrics to the questions where they are interpretable.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from ..judges import ContainsJudge, ExactJudge, Judge
from ..providers.base import Provider
from ..report import Finding
from ..schema import ValidationCase
from ..stats import wilson_interval

ZERO_CONTEXT_PROMPT = (
    "Answer the question directly and concisely from your own knowledge. "
    "Do not ask for additional context or documents. If you do not know, "
    'say "I don\'t know."\n\nQuestion: {question}\nAnswer:'
)

PARAMETRIC = "PARAMETRIC-FRIENDLY"
MIXED = "MIXED"
INSTANCE = "INSTANCE-SPECIFIC"


@dataclass(frozen=True)
class RegimeThresholds:
    """Zero-context accuracy cut points: design choices; the paper measures the label's sampling error at these values."""

    parametric: float = 0.50
    mixed: float = 0.15

    def __post_init__(self) -> None:
        """Rejects thresholds outside 0 <= mixed < parametric <= 1."""
        if not 0.0 <= self.mixed < self.parametric <= 1.0:
            raise ValueError("thresholds must satisfy 0 <= mixed < parametric <= 1")

    def classify(self, accuracy: float) -> str:
        """Returns the regime label for a zero-context accuracy."""
        if accuracy >= self.parametric:
            return PARAMETRIC
        if accuracy >= self.mixed:
            return MIXED
        return INSTANCE


@dataclass
class RegimeRow:
    """One graded zero-context answer, as the checkpoint stores it."""

    id: str
    correct: bool | None
    needs_retrieval: bool | None
    zero_context_answer: str
    reason: str = ""
    error: str | None = None


def _load_checkpoint(path: Path | None) -> dict[str, RegimeRow]:
    """Loads graded rows from a checkpoint, leaving out rows that failed."""
    if path is None or not path.exists():
        return {}
    done: dict[str, RegimeRow] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = RegimeRow(**json.loads(line))
            if row.error is None:  # failed cases run again on resume
                done[row.id] = row
    return done


def _shares_provider(model: Provider, judge: Judge) -> bool:
    """True when an LLM judge runs on the same adapter and endpoint as the model under test."""
    inner = getattr(judge, "base", judge)  # unwrap MajorityJudge
    jp = getattr(inner, "provider", None)
    if jp is None or jp.name != model.name:
        return False
    return getattr(jp, "base_url", None) == getattr(model, "base_url", None)


def _reading(label: str, acc: float, th: RegimeThresholds) -> list[str]:
    if label == PARAMETRIC:
        return [
            f"The model under test answered {acc:.0%} of these questions correctly with no retrieved "
            "context. On this set, a large share of correct answers needs no retrieval: the model "
            "answers from its training data.",
            "Retrieval metrics (recall@k against gold passages) and passage-relevance labels on this "
            "set do not show which passages the model used. Treat them as uninterpretable here.",
            "A feature that shows users the source of an answer will often cite a passage the model "
            "did not need. Present such passages as related material, or limit the feature to the "
            "needs-retrieval subset (needs_retrieval.jsonl).",
            "On this set, annotation budget buys more when spent on answer correctness than on "
            "passage relevance.",
        ]
    if label == MIXED:
        return [
            f"The model under test answered {acc:.0%} of these questions correctly with no retrieved "
            "context. The set mixes questions the model answers from training data with questions "
            "that depend on retrieved documents.",
            "Compute retrieval metrics and grounding checks on the needs-retrieval subset only. "
            "ProvGauge wrote that subset to needs_retrieval.jsonl.",
            "Source-citation features rest on retrieval for the needs-retrieval subset only.",
        ]
    return [
        f"The model under test answered {acc:.0%} of these questions correctly with no retrieved "
        f"context, below the {th.mixed:.0%} threshold. These questions depend on the retrieved documents.",
        "Retrieval metrics and passage-relevance labels on this set measure what they claim. "
        "This diagnostic finds no action to take.",
        "Source-citation features rest on retrieval here. A separate check that each cited passage "
        "contains the answer still applies.",
    ]


def run_regime(
    cases: list[ValidationCase],
    *,
    model: Provider,
    judge: Judge,
    thresholds: RegimeThresholds = RegimeThresholds(),
    checkpoint: Path | None = None,
    reproduce: str = "",
    progress: Callable[[int, int], None] | None = None,
) -> Finding:
    """Asks `model` every question with no context, grades the answers, and returns the Regime finding.

    Cases without a reference answer are skipped and counted. Rows already in `checkpoint`
    are reused, and each new row is appended as soon as it is graded.

    Raises:
        BudgetExceeded: when a metered model passes its budget cap.
        ProviderConfigError: when a model call fails for a reason retrying cannot fix.
    """
    graded = [c for c in cases if c.references]
    skipped = len(cases) - len(graded)
    done = _load_checkpoint(checkpoint)
    rows: dict[str, RegimeRow] = {c.id: done[c.id] for c in graded if c.id in done}

    todo = [c for c in graded if c.id not in rows]
    sink = checkpoint.open("a", encoding="utf-8") if checkpoint else None
    try:
        for i, case in enumerate(todo, start=1):
            r = model.generate([{"role": "user", "content": ZERO_CONTEXT_PROMPT.format(question=case.question)}])
            if not r.ok:
                row = RegimeRow(case.id, None, None, "", error=f"model: {r.error}")
            else:
                jr = judge.score(case.question, case.references, r.text)
                if jr.error:
                    row = RegimeRow(case.id, None, None, r.text, error=f"judge: {jr.error}")
                else:
                    row = RegimeRow(case.id, jr.correct, not jr.correct, r.text, reason=jr.reason)
            rows[case.id] = row
            if sink:
                sink.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")
                sink.flush()
            if progress:
                progress(i, len(todo))
    finally:
        if sink:
            sink.close()

    ordered = [rows[c.id] for c in graded]
    scored = [r for r in ordered if r.error is None]
    errors = len(ordered) - len(scored)
    n = len(scored)
    correct = sum(1 for r in scored if r.correct)

    limitations = [
        "The regime label describes the question set as a whole. It does not show that any "
        "individual answer is grounded.",
        f"The thresholds ({thresholds.mixed:.2f} and {thresholds.parametric:.2f}) are design choices. The "
        "sampling error of the label at these thresholds is measured in the ProvGauge paper (see "
        "experiments/README.md); judge error adds to it.",
        f"The result applies to the model under test ({model.describe()}), at its configured "
        "settings, on the date of this run. A different model or effort setting can change it.",
    ]
    if isinstance(judge, (ContainsJudge, ExactJudge)):
        limitations.append(
            "String-match grading misses paraphrased correct answers, so zero-context accuracy "
            "here is a lower bound."
        )
    else:
        limitations.append(
            "Judge errors move the result: a lenient judge raises zero-context accuracy and a strict "
            "judge lowers it."
        )
        if _shares_provider(model, judge):
            limitations.append(
                "The judge and the model under test come from the same provider. A judge from a "
                "different provider removes shared bias."
            )
    if skipped:
        limitations.append(f"{skipped} case(s) had no reference answer and were not graded.")
    if errors:
        limitations.append(
            f"{errors} case(s) failed (model or judge error) and are excluded. Rerunning the same "
            "command retries them."
        )

    method = (
        "ProvGauge sends each question to the model under test with no retrieved context and an "
        "instruction to answer from its own knowledge or say it does not know. The "
        f"{getattr(judge, 'name', 'configured')} judge compares each answer with the reference "
        "answers. Zero-context accuracy is the fraction graded correct, with a 95% Wilson score "
        "interval."
    )
    details = [asdict(r) for r in ordered]

    if n == 0:
        return Finding(
            diagnostic="regime",
            status="inconclusive",
            headline="no question could be graded",
            metrics={"n_graded": 0, "n_errors": errors, "n_skipped_no_reference": skipped},
            reading=["No question produced a gradable answer, so this run supports no conclusion."],
            method=method,
            limitations=limitations,
            reproduce=reproduce,
            details=details,
        )

    acc = correct / n
    low, high = wilson_interval(correct, n)
    label = thresholds.classify(acc)
    reading = _reading(label, acc, thresholds)
    if thresholds.classify(low) != thresholds.classify(high):
        reading.append(
            f"The 95% interval ({low:.0%} to {high:.0%}) crosses a threshold, so the label is "
            "uncertain at this sample size. A larger sample narrows the interval."
        )
    if n < 50:
        limitations.append(f"The sample has {n} graded questions; at least 100 gives a usable interval.")

    return Finding(
        diagnostic="regime",
        status="no_action" if label == INSTANCE else "action",
        headline=f"{label} (zero-context accuracy {acc:.1%})",
        metrics={
            "zero_context_accuracy": acc,
            "ci95_low": low,
            "ci95_high": high,
            "regime": label,
            "n_graded": n,
            "n_correct_without_context": correct,
            "n_needs_retrieval": n - correct,
            "n_errors": errors,
            "n_skipped_no_reference": skipped,
            "thresholds": {"mixed": thresholds.mixed, "parametric": thresholds.parametric},
        },
        reading=reading,
        method=method,
        limitations=limitations,
        reproduce=reproduce,
        details=details,
    )


def needs_retrieval_ids(finding: Finding) -> set[str]:
    """Returns the ids of cases the model could not answer without context."""
    return {d["id"] for d in finding.details if d.get("needs_retrieval")}
