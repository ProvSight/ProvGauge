"""Tests for the Regime diagnostic."""

from pathlib import Path

import pytest

from provgauge.diagnostics.regime import (
    INSTANCE,
    MIXED,
    PARAMETRIC,
    RegimeThresholds,
    needs_retrieval_ids,
    run_regime,
)
from provgauge.judges import ContainsJudge, LLMJudge
from provgauge.providers.mock import MockProvider
from provgauge.schema import ValidationCase


def _cases(n_known: int, n_unknown: int, n_unreferenced: int = 0) -> list[ValidationCase]:
    """Build cases the mock model answers, cases it cannot answer, and cases with no reference."""
    known = [ValidationCase(id=f"k{i}", question=f"known fact {i}?", gold_answer=f"answer{i}") for i in range(n_known)]
    unknown = [ValidationCase(id=f"u{i}", question=f"private record {i}?", gold_answer=f"secret{i}") for i in range(n_unknown)]
    unref = [ValidationCase(id=f"n{i}", question=f"no reference {i}?") for i in range(n_unreferenced)]
    return known + unknown + unref


def _model(n_known: int) -> MockProvider:
    """Return a mock model that answers the first n_known known-fact questions."""
    return MockProvider(knowledge={f"known fact {i}?": f"answer{i}" for i in range(n_known)})


@pytest.mark.parametrize("n_known, n_unknown, label, status", [
    (8, 2, PARAMETRIC, "action"),
    (3, 7, MIXED, "action"),
    (0, 10, INSTANCE, "no_action"),
])
def test_labels_and_status(n_known: int, n_unknown: int, label: str, status: str) -> None:
    """Regime assigns the expected label and status for each mix of answerable questions."""
    f = run_regime(_cases(n_known, n_unknown), model=_model(n_known), judge=ContainsJudge())
    assert f.metrics["regime"] == label
    assert f.status == status
    assert f.metrics["n_needs_retrieval"] == n_unknown
    assert needs_retrieval_ids(f) == {f"u{i}" for i in range(n_unknown)}


def test_clean_result_says_no_action() -> None:
    """An instance-specific result includes a reading that reports no action to take."""
    f = run_regime(_cases(0, 10), model=_model(0), judge=ContainsJudge())
    assert any("no action to take" in r for r in f.reading)


def test_skips_cases_without_reference_and_reports_them() -> None:
    """Regime skips cases without a reference answer and reports them as a limitation."""
    f = run_regime(_cases(1, 1, n_unreferenced=2), model=_model(1), judge=ContainsJudge())
    assert f.metrics["n_graded"] == 2
    assert f.metrics["n_skipped_no_reference"] == 2
    assert any("no reference answer" in lim for lim in f.limitations)


def test_model_errors_are_excluded_not_counted_wrong() -> None:
    """Regime excludes model errors from the graded count and from the accuracy."""
    model = MockProvider(knowledge={"known fact 0?": "answer0"}, fail_on=("private record 0",))
    f = run_regime(_cases(1, 2), model=model, judge=ContainsJudge())
    assert f.metrics["n_errors"] == 1
    assert f.metrics["n_graded"] == 2
    assert f.metrics["zero_context_accuracy"] == pytest.approx(0.5)


def test_all_errors_is_inconclusive() -> None:
    """A run in which every model call fails is inconclusive."""
    model = MockProvider(fail_on=("?",))
    f = run_regime(_cases(0, 3), model=model, judge=ContainsJudge())
    assert f.status == "inconclusive"


def test_checkpoint_resume_skips_graded_cases(tmp_path: Path) -> None:
    """A rerun with the same checkpoint makes no model calls for cases already graded."""
    ckpt = tmp_path / "ckpt.jsonl"
    first = _model(2)
    run_regime(_cases(2, 2), model=first, judge=ContainsJudge(), checkpoint=ckpt)
    assert first.calls == 4
    second = _model(2)
    f = run_regime(_cases(2, 2), model=second, judge=ContainsJudge(), checkpoint=ckpt)
    assert second.calls == 0
    assert f.metrics["n_graded"] == 4


def test_checkpoint_retries_failed_cases(tmp_path: Path) -> None:
    """A rerun with the same checkpoint retries only the failed cases."""
    ckpt = tmp_path / "ckpt.jsonl"
    run_regime(_cases(0, 2), model=MockProvider(fail_on=("record 1",)), judge=ContainsJudge(), checkpoint=ckpt)
    retry = MockProvider()
    f = run_regime(_cases(0, 2), model=retry, judge=ContainsJudge(), checkpoint=ckpt)
    assert retry.calls == 1 and f.metrics["n_errors"] == 0


def test_interval_crossing_threshold_is_flagged() -> None:
    """A Wilson interval that crosses a threshold produces a reading and a sample-size limitation."""
    f = run_regime(_cases(1, 3), model=_model(1), judge=ContainsJudge())
    assert any("crosses a threshold" in r for r in f.reading)
    assert any("graded questions" in lim for lim in f.limitations)


def test_same_provider_judge_is_flagged() -> None:
    """A judge from the same provider as the model produces a limitation."""
    model = _model(1)
    f = run_regime(_cases(1, 1), model=model, judge=LLMJudge(MockProvider()))
    assert any("same provider" in lim for lim in f.limitations)


def test_threshold_validation() -> None:
    """RegimeThresholds raises ValueError when the parametric threshold is below the mixed threshold."""
    with pytest.raises(ValueError):
        RegimeThresholds(parametric=0.2, mixed=0.3)
