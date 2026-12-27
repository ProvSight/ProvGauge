"""Tests for the free input check and its command."""

import json
from pathlib import Path

import pytest

from provgauge.check import run_check, sample_cases
from provgauge.cli import EXIT_INPUT, EXIT_OK, main
from provgauge.retrieval import Passage
from provgauge.schema import Chunk, ValidationCase


def _case(i: str, q: str, a: str, scope: list[str] | None = None, chunks: list[str] | None = None) -> ValidationCase:
    """Builds a case with an optional corpus scope and retrieved chunk texts."""
    return ValidationCase(id=i, question=q, gold_answer=a, corpus_scope=scope or [],
                          retrieved_chunks=[Chunk(str(k), t) for k, t in enumerate(chunks or [])])


def _write(path: Path, rows: list[dict]) -> Path:
    """Writes `rows` as JSONL and returns the path."""
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_clean_input_needs_no_action() -> None:
    """Distinct questions whose answers the corpus contains give status no_action."""
    cases = [_case("q1", "Where does Ada live?", "Lisbon"), _case("q2", "What is Ada's dog called?", "Rex")]
    passages = [Passage("p1", "Ada lives in Lisbon.", "d1", 0), Passage("p2", "Her dog Rex sleeps a lot.", "d1", 1)]
    f = run_check(cases, passages)
    assert f.status == "no_action"
    assert f.metrics["references_not_found_in_corpus"] == 0


def test_duplicates_and_leaked_answers_need_action() -> None:
    """A repeated question and an answer inside its own question each set status action."""
    cases = [_case("q1", "Where does Ada live?", "Lisbon"), _case("q2", "where does ada live", "Lisbon"),
             _case("q3", "Is Lisbon the city where Ada lives?", "Lisbon")]
    f = run_check(cases)
    assert f.status == "action"
    assert f.metrics["duplicate_question_groups"] == 1
    assert f.metrics["references_in_question"] == 1
    assert {"problem": "duplicate_question", "ids": ["q1", "q2"]} in f.details


def test_matching_uses_whole_words_and_respects_scope() -> None:
    """A reference matches whole words only, and a scoped case searches only its documents."""
    passages = [Passage("p1", "The Rexford hotel.", "d1", 0), Passage("p2", "Rex barks.", "d2", 1)]
    in_scope = _case("q1", "Dog name?", "Rex", scope=["d2"])
    out_of_scope = _case("q2", "Name of the dog?", "Rex", scope=["d1"])
    f = run_check([in_scope, out_of_scope], passages)
    assert f.metrics["references_not_found_in_corpus"] == 1
    assert {"review": "reference_not_found_in_corpus", "id": "q2"} in f.details
    assert f.status == "no_action"


def test_review_counts_do_not_set_the_status() -> None:
    """References missing from the corpus and duplicate passages are reported without setting action."""
    passages = [Passage("p1", "Contact: none.", "d1", 0), Passage("p2", "Contact: none.", "d2", 1),
                Passage("p3", "Ada met Bo.", "d3", 2)]
    f = run_check([_case("q1", "Who did Ada meet?", "Bob")], passages)
    assert f.status == "no_action"
    assert f.metrics["duplicate_passages"] == 1
    assert f.metrics["references_not_found_in_corpus"] == 1


def test_coverage_links_declared_and_matched_documents() -> None:
    """Coverage counts documents linked by scope, source passage, or a specific answer match."""
    passages = [Passage("p1", "Ada lives in Lisbon.", "d1", 0), Passage("p2", "Bo has a dog named Rex.", "d2", 1),
                Passage("p3", "Cy plays chess.", "d3", 2), Passage("p4", "Di paints.", "d4", 3)]
    cases = [
        _case("q1", "Where does Ada live?", "Lisbon", scope=["d1"]),
        ValidationCase(id="q2", question="Bo's dog?", gold_answer="Rex", source_passages=[Chunk("p2", "")]),
        _case("q3", "What does Cy play?", "chess"),
        _case("q4", "Something unrelated?", "zebra"),
    ]
    m = run_check(cases, passages).metrics
    assert m["documents_with_questions"] == 3
    assert m["document_coverage"] == 0.75
    assert m["questions_linked"] == {"declared": 2, "answer match": 1, "unlinked": 1}
    assert m["largest_document_share"] == pytest.approx(1 / 3)


def test_common_answers_link_to_no_document() -> None:
    """An answer found in more documents than the cap leaves the question unlinked."""
    passages = [Passage(f"p{i}", "The answer is yes.", f"d{i}", i) for i in range(5)]
    m = run_check([_case("q1", "Is it?", "yes")], passages).metrics
    assert m["questions_linked"]["unlinked"] == 1
    assert m["documents_with_questions"] == 0


def test_passages_without_doc_id_count_as_documents() -> None:
    """Without doc_id, each passage counts as its own document for coverage."""
    passages = [Passage("p1", "Ada lives in Lisbon.", None, 0), Passage("p2", "Bo lives in Oslo.", None, 1)]
    m = run_check([_case("q1", "Where does Ada live?", "Lisbon")], passages).metrics
    assert m["documents"] == 2 and m["documents_with_questions"] == 1


def test_retrieved_evidence_without_reference_is_counted() -> None:
    """A case whose retrieved chunks lack the reference answer is counted and listed."""
    cases = [_case("q1", "City?", "Lisbon", chunks=["Ada lives in Lisbon."]),
             _case("q2", "Dog?", "Rex", chunks=["Ada likes tea."])]
    f = run_check(cases)
    assert f.metrics["retrieved_evidence_without_reference"] == 1
    assert {"review": "retrieved_evidence_without_reference", "id": "q2"} in f.details


def test_sample_is_reproducible_and_keeps_input_order() -> None:
    """The same seed draws the same cases, in input order."""
    cases = [_case(f"q{i}", f"Question {i}?", "x") for i in range(20)]
    a, b = sample_cases(cases, 5, seed=3), sample_cases(cases, 5, seed=3)
    assert [c.id for c in a] == [c.id for c in b]
    assert [int(c.id[1:]) for c in a] == sorted(int(c.id[1:]) for c in a)
    with pytest.raises(ValueError):
        sample_cases(cases, 0)


def test_check_command_writes_report_and_sample(tmp_path: Path) -> None:
    """The check command writes report.json and a sample in the original row format."""
    cases = _write(tmp_path / "cases.jsonl", [{"id": f"q{i}", "question": f"Q {i}?", "answer": "a", "extra": i}
                                              for i in range(10)])
    corpus = _write(tmp_path / "corpus.jsonl", [{"id": "p1", "text": "a b c"}])
    out = tmp_path / "out"
    code = main(["check", "--cases", str(cases), "--corpus", str(corpus), "--sample", "4", "--out", str(out)])
    assert code == EXIT_OK
    report = json.loads((out / "report.json").read_text())
    assert report["findings"][0]["diagnostic"] == "Input check"
    rows = [json.loads(line) for line in (out / "sample.jsonl").read_text().splitlines()]
    assert len(rows) == 4 and all("extra" in r for r in rows)


def test_check_command_rejects_bad_input(tmp_path: Path) -> None:
    """A malformed cases file exits with the input-error code and writes no report."""
    bad = tmp_path / "bad.jsonl"
    bad.write_text("not json\n")
    assert main(["check", "--cases", str(bad), "--out", str(tmp_path / "out")]) == EXIT_INPUT
    assert not (tmp_path / "out" / "report.json").exists()
