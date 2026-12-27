"""Tests for the paired comparison of two runs and for Lift's per-question log."""

import json
from pathlib import Path

import pytest

from provgauge import mcp_server
from provgauge.cli import EXIT_INPUT, EXIT_OK, main
from provgauge.diagnostics.compare import GRADER, LIFT, MAJORITY, Run, Settings, load_run, run_compare

COLORS = ["teal", "amber", "violet", "crimson", "olive", "ivory", "cobalt", "saffron"]


def _lift_run(tmp_path: Path, name: str, n: int, client_finds_answer: bool, extra: list[str] | None = None) -> Path:
    """Runs `provgauge lift` with the mock reader on made-up questions that BM25 cannot answer.

    The answer passage uses a plural form of the question's key word, so BM25 misses it. The
    client's logged evidence is either the answer passage or an off-topic passage.
    """
    folder = tmp_path / name
    folder.mkdir()
    knowledge, cases, corpus = {}, [], []
    for i in range(n):
        creature, color = f"zorb{i}x", COLORS[i % len(COLORS)]
        fact = f"Plural {creature}s show {color} hues."
        knowledge[f"{creature}s show {color}"] = color
        filler = f"Unrelated filler passage number {i} about weather, tides, and the long history of the harbor."
        corpus += [{"id": f"a{i}", "text": fact, "doc_id": f"d{i}"},
                   {"id": f"n{i}", "text": f"Questions about what color the {creature} is come up often.", "doc_id": f"d{i}"},
                   {"id": f"x{i}", "text": filler, "doc_id": f"w{i}"}]
        chunk = {"id": f"a{i}", "text": fact} if client_finds_answer else {"id": f"x{i}", "text": filler}
        cases.append({"id": f"q{i}", "question": f"What color is the {creature}?", "answer": color,
                      "retrieved_chunks": [chunk]})
    for file, rows in (("cases.jsonl", cases), ("corpus.jsonl", corpus)):
        (folder / file).write_text("".join(json.dumps(r) + "\n" for r in rows))
    (folder / "kn.json").write_text(json.dumps(knowledge))
    out = folder / "run"
    code = main(["lift", "--cases", str(folder / "cases.jsonl"), "--corpus", str(folder / "corpus.jsonl"),
                 "--provider", "mock", "--mock-knowledge", str(folder / "kn.json"), "--min-questions", "10",
                 "--out", str(out), *(extra or [])])
    assert code == EXIT_OK
    return out


def _grader_run(tmp_path: Path, name: str, answers: list[str], kinds: tuple[str, str] = ("contains", "exact")) -> Path:
    """Runs `provgauge grader-audit` with two string judges on saved answers to fixed questions."""
    folder = tmp_path / name
    folder.mkdir()
    rows = [{"id": f"q{i}", "question": f"What is item {i}?", "answer": f"value{i}", "system_answer": ans}
            for i, ans in enumerate(answers)]
    (folder / "cases.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (folder / "panel.json").write_text(json.dumps({"judges": [{"label": k, "kind": k} for k in kinds]}))
    out = folder / "run"
    assert main(["grader-audit", "--cases", str(folder / "cases.jsonl"), "--panel", str(folder / "panel.json"),
                 "--out", str(out)]) == EXIT_OK
    return out


def _run(kind: str, grades: dict[str, dict[str, bool | None]], graders: dict[str, str] | None = None) -> Run:
    """Builds a Run in memory from grades by grader."""
    ids = next(iter(grades.values()))
    return Run(kind, Path("memory"), graders or {"judge": "contains"}, grades,
               dict.fromkeys(ids, False) if kind == LIFT else {}, dict.fromkeys(ids, 100) if kind == LIFT else {}, {})


def test_lift_writes_a_per_question_log(tmp_path: Path) -> None:
    """Lift writes one row per question with every arm's grade and the outcome against BM25."""
    out = _lift_run(tmp_path, "v2", 12, client_finds_answer=True)
    rows = [json.loads(line) for line in (out / "per_question.jsonl").read_text().splitlines()]
    assert len(rows) == 12
    first = rows[0]
    assert first["outcome_vs_bm25"] == "client_only" and first["closed_book_correct"] is False
    assert first["correct"]["client"] is True and first["correct"]["bm25@evidence"] is False
    assert first["passages"]["client"] == ["a0"] and first["answers"]["client"]
    assert first["question"] == "What color is the zorb0x?" and first["references"] == ["teal"]
    assert first["errors"] == {}


def test_compare_two_lift_runs_end_to_end(tmp_path: Path) -> None:
    """Comparing two Lift runs reports which version's evidence answers more questions, with no model calls."""
    a = _lift_run(tmp_path, "v1", 30, client_finds_answer=False)
    b = _lift_run(tmp_path, "v2", 30, client_finds_answer=True)
    out = tmp_path / "cmp"
    code = main(["compare", "--a", str(a), "--b", str(b), "--a-label", "v1", "--b-label", "v2",
                 "--min-questions", "20", "--out", str(out)])
    assert code == EXIT_OK
    report = json.loads((out / "report.json").read_text())
    finding = report["findings"][0]
    assert finding["diagnostic"] == "Compare (Lift client evidence)"
    assert finding["status"] == "action" and finding["headline"] == "v2 answers more questions correctly than v1"
    m = finding["metrics"]
    assert (m["n_paired"], m["a_accuracy"], m["b_accuracy"], m["b_only_correct"]) == (30, 0.0, 1.0, 30)
    assert m["closed_book_grade_differs"] == 0 and m["same_graders"] is True
    assert report["run"]["model_calls"] == 0 and len(report["run"]["inputs"]) == 2
    rows = [json.loads(line) for line in (out / "paired_questions.jsonl").read_text().splitlines()]
    assert len(rows) == 30 and {r["outcome"] for r in rows} == {"b_only"}
    assert "—" not in (out / "report.md").read_text()


def test_compare_two_grader_audit_runs_end_to_end(tmp_path: Path) -> None:
    """Comparing two Grader Audit runs uses the panel majority and repeats the test under each judge."""
    n = 30
    a = _grader_run(tmp_path, "assistant", [f"value{i}" for i in range(n)])
    b = _grader_run(tmp_path, "custom", ["something else"] * n)
    out = tmp_path / "cmp"
    assert main(["compare", "--a", str(a), "--b", str(b), "--a-label", "assistant", "--b-label", "custom",
                 "--min-questions", "20", "--out", str(out)]) == EXIT_OK
    finding = json.loads((out / "report.json").read_text())["findings"][0]
    assert finding["diagnostic"] == "Compare (Grader Audit panel majority)"
    assert finding["status"] == "action" and finding["headline"].startswith("assistant answers more")
    assert set(finding["metrics"]["by_judge"]) == {"contains", "exact"}
    assert finding["metrics"]["difference"] == -1.0
    row = json.loads((out / "paired_questions.jsonl").read_text().splitlines()[0])
    assert row["outcome"] == "a_only" and row["a_verdicts"] == {"contains": True, "exact": True}


def test_a_judge_that_reaches_another_conclusion_is_named(tmp_path: Path) -> None:
    """The reading names a judge whose own comparison differs from the panel majority's."""
    n = 40
    exact = _grader_run(tmp_path, "terse", [f"value{i}" for i in range(n)])
    wordy = _grader_run(tmp_path, "wordy", [f"The answer is value{i}." for i in range(n)])
    finding, _ = run_compare(*(load_run(p)
                               for p in (exact, wordy)), settings=Settings(min_questions=20))
    # The exact judge rejects every wordy answer and the contains judge accepts all of them; a
    # two-judge tie counts as incorrect, so the majority follows the exact judge.
    assert finding.status == "action"
    assert finding.metrics["by_judge"]["contains"]["difference"] == 0.0
    assert any("depends on the judge: contains" in line for line in finding.reading)


def test_different_graders_are_inconclusive(tmp_path: Path) -> None:
    """Two runs graded by different judges return inconclusive, whatever the difference."""
    a = _lift_run(tmp_path, "v1", 30, client_finds_answer=False)
    b = _lift_run(tmp_path, "v2", 30, client_finds_answer=True, extra=["--judge", "contains-spelling"])
    out = tmp_path / "cmp"
    assert main(["compare", "--a", str(a), "--b", str(b), "--min-questions", "20", "--out", str(out)]) == EXIT_OK
    finding = json.loads((out / "report.json").read_text())["findings"][0]
    assert finding["status"] == "inconclusive" and "different graders" in finding["headline"]


def test_equal_runs_are_no_action_and_small_or_unresolved_runs_are_inconclusive() -> None:
    """Identical grades give no_action; a small sample or a wide interval gives inconclusive."""
    ids = [f"q{i}" for i in range(200)]
    same = {i: n % 2 == 0 for n, i in enumerate(ids)}
    finding, _ = run_compare(_run(LIFT, {"judge": same}), _run(LIFT, {"judge": dict(same)}))
    assert finding.status == "no_action" and "no measurable accuracy difference" in finding.headline

    small = {i: same[i] for i in ids[:30]}
    finding, _ = run_compare(_run(LIFT, {"judge": small}), _run(LIFT, {"judge": dict(small)}))
    assert finding.status == "inconclusive" and "sample too small" in finding.headline

    # B gains 12 questions and loses 6: not significant, and the interval passes the margin.
    shifted = dict(same)
    wrong, right = [i for i in ids if not same[i]], [i for i in ids if same[i]]
    shifted.update(dict.fromkeys(wrong[:12], True))
    shifted.update(dict.fromkeys(right[:6], False))
    finding, _ = run_compare(_run(LIFT, {"judge": same}), _run(LIFT, {"judge": shifted}))
    assert finding.status == "inconclusive" and finding.headline.startswith("difference not resolved")
    assert (finding.metrics["a_only_correct"], finding.metrics["b_only_correct"]) == (6, 12)


def test_failed_and_unshared_questions_are_excluded_and_counted() -> None:
    """A question with a failed call in either run, or present in one run only, is excluded and counted."""
    a = {"q1": True, "q2": None, "q3": False, "only_a": True}
    b = {"q1": True, "q2": True, "q3": True, "only_b": False}
    grades = lambda g: {"j1": g, "j2": g, MAJORITY: g}
    finding, rows = run_compare(_run(GRADER, grades(a), {"judge j1": "x"}), _run(GRADER, grades(b), {"judge j1": "x"}))
    m = finding.metrics
    assert (m["n_paired"], m["n_failed"], m["n_only_in_a"], m["n_only_in_b"]) == (2, 1, 1, 1)
    outcomes = {r["id"]: r["outcome"] for r in rows}
    assert outcomes == {"q1": "both", "q2": "not_graded", "q3": "b_only", "only_a": "not_paired", "only_b": "not_paired"}
    assert any("failed call" in lim for lim in finding.limitations)


def test_input_errors(tmp_path: Path) -> None:
    """A folder without a report, a mixed pair, and a key-only audit are input errors that write no report."""
    lift = _lift_run(tmp_path, "v1", 12, client_finds_answer=True)
    grader = _grader_run(tmp_path, "g", ["value0", "value1"])
    out = tmp_path / "cmp"
    assert main(["compare", "--a", str(lift), "--b", str(tmp_path / "missing"), "--out", str(out)]) == EXIT_INPUT
    assert main(["compare", "--a", str(lift), "--b", str(grader), "--out", str(out)]) == EXIT_INPUT
    assert not (out / "report.json").exists()
    with pytest.raises(ValueError, match="between 0 and 1"):
        Settings(margin=0)


def test_mcp_compare_runs(tmp_path: Path) -> None:
    """The compare_runs tool returns the report summary, and extra_args cannot replace a run folder."""
    a = _lift_run(tmp_path, "v1", 12, client_finds_answer=False)
    b = _lift_run(tmp_path, "v2", 12, client_finds_answer=True)
    result = mcp_server.compare_runs(str(a), str(b), str(tmp_path / "cmp"), extra_args=["--min-questions", "10"])
    assert result["exit_code"] == EXIT_OK
    assert result["report"]["findings"][0]["status"] == "action"
    with pytest.raises(ValueError, match="may not set --a"):
        mcp_server.compare_runs(str(a), str(b), str(tmp_path / "cmp2"), extra_args=["--a", "elsewhere"])
