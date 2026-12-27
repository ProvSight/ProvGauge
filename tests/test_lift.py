"""Tests for the Lift diagnostic, its retrieval baselines, and its paired statistics."""

import json
from pathlib import Path

from provgauge.cli import EXIT_INPUT, EXIT_OK, main
from provgauge.diagnostics.lift import Settings, run_lift
from provgauge.judges import ContainsJudge
from provgauge.providers.mock import MockProvider
from provgauge.retrieval import BM25, Passage, format_evidence, pack
from provgauge.schema import Chunk, Trace, ValidationCase
from provgauge.stats import holm, mcnemar_exact, paired_mde, paired_score_ci
from provgauge.tokens import TokenCounter

COLORS = ["teal", "amber", "violet", "crimson", "olive", "ivory", "cobalt", "saffron"]


def _world(
    n: int, client_finds_answer: bool, answer_matches_question: bool
) -> tuple[list[ValidationCase], list[Passage], MockProvider]:
    """Synthetic questions, a corpus, and client logs.

    Each question asks for the color of a made-up creature. The answer passage either
    repeats the question's words (so BM25 finds it) or uses a plural form (so BM25 misses
    it). The client retrieves either the answer passage or an off-topic distractor.
    """
    passages, cases, knowledge = [], [], {}
    for i in range(n):
        name, color = f"zorb{i}x", COLORS[i % len(COLORS)]
        if answer_matches_question:
            fact = f"The {name} color is {color} in every season."
        else:
            fact = f"Plural {name}s show {color} hues."
        knowledge[f"{name}s show {color}" if not answer_matches_question else f"{name} color is {color}"] = color
        passages.append(Passage(f"a{i}", fact, f"d{i}", len(passages)))
        passages.append(Passage(f"n{i}", f"Questions about what color the {name} is come up often.", f"d{i}", len(passages)))
        passages.append(Passage(f"x{i}", f"Unrelated filler passage number {i} about weather.", f"w{i}", len(passages)))
        # Long enough that a flat baseline fits the two passages about this creature, and short
        # enough that it fits no third passage (the mock reader answers from the first fact it sees).
        filler = f"Unrelated filler passage number {i} about weather, tides, and the long history of the harbor and its ships."
        chunk = Chunk(f"a{i}", fact) if client_finds_answer else Chunk(f"x{i}", filler)
        cases.append(ValidationCase(id=f"q{i}", question=f"What color is the {name}?", gold_answer=color,
                                    retrieved_chunks=[chunk]))
    return cases, passages, MockProvider(knowledge=knowledge)


def test_flat_baseline_beating_the_client_is_action() -> None:
    """Lift reports action when a flat BM25 baseline answers the questions that the client misses."""
    cases, passages, model = _world(30, client_finds_answer=False, answer_matches_question=True)
    findings = run_lift(cases, passages, model=model, judge=ContainsJudge(),
                                settings=Settings(min_questions=20))
    ev = findings[0]
    assert ev.diagnostic == "Lift (evidence tokens)"
    assert ev.status == "action" and "flat retrieval beats" in ev.headline
    assert ev.metrics["arms"]["client"]["accuracy"] == 0.0
    assert ev.metrics["comparisons"]["bm25@evidence"]["baseline_accuracy"] > 0.5
    assert ev.metrics["token_count_method"] == "exact"


def test_client_beating_flat_retrieval_is_no_action() -> None:
    """Lift reports no action when the client finds answers that BM25 misses."""
    cases, passages, model = _world(30, client_finds_answer=True, answer_matches_question=False)
    ev = run_lift(cases, passages, model=model, judge=ContainsJudge(), settings=Settings(min_questions=20))[0]
    assert ev.status == "no_action"
    assert ev.metrics["arms"]["client"]["accuracy"] == 1.0
    assert ev.metrics["arms"]["closed_book"]["accuracy"] == 0.0


def test_equal_arms_below_margin_is_action_and_small_samples_are_inconclusive() -> None:
    """Lift reports no measurable advantage when the client matches BM25, and inconclusive on a small sample."""
    cases, passages, model = _world(120, client_finds_answer=True, answer_matches_question=True)
    ev = run_lift(cases, passages, model=model, judge=ContainsJudge())[0]
    assert ev.status == "action" and "no measurable advantage" in ev.headline
    small = run_lift(cases[:30], passages, model=model, judge=ContainsJudge())[0]
    assert small.status == "inconclusive" and "sample too small" in small.headline


def test_query_and_ingest_tiers_need_trace_fields() -> None:
    """The query and ingest tiers are inconclusive without trace fields, and the query tier runs once aux_tokens is set."""
    cases, passages, model = _world(20, client_finds_answer=True, answer_matches_question=False)
    findings = run_lift(cases, passages, model=model, judge=ContainsJudge(), settings=Settings(min_questions=10))
    assert [f.status for f in findings[1:]] == ["inconclusive", "inconclusive"]
    assert "trace.aux_tokens" in findings[1].headline
    assert not any("@query" in d["arm"] for d in findings[0].details)  # no paid calls for a tier that cannot run

    for c in cases:
        c.trace = Trace(aux_tokens=400)
    findings = run_lift(cases, passages, model=model, judge=ContainsJudge(), settings=Settings(min_questions=10))
    query = findings[1]
    assert "comparisons" in query.metrics
    arms = findings[0].metrics["arms"]
    # The client's extra query-time tokens become extra evidence budget for the baseline.
    assert arms["bm25@query"]["mean_evidence_tokens"] > arms["bm25@evidence"]["mean_evidence_tokens"]
    assert findings[2].status == "inconclusive"


def test_query_tier_skipped_when_no_question_logs_query_time_tokens() -> None:
    """With zero query-time tokens everywhere, the query tier makes no calls and leaves the Holm family."""
    cases, passages, model = _world(20, client_finds_answer=True, answer_matches_question=False)
    for c in cases:
        c.trace = Trace(aux_tokens=0, ingest_tokens=300)
    findings = run_lift(cases, passages, model=model, judge=ContainsJudge(), settings=Settings(min_questions=10))
    assert [f.diagnostic for f in findings] == ["Lift (evidence tokens)", "Lift (query-time plus ingest tokens)"]
    ev, ingest = findings
    assert not any("@query" in d["arm"] for d in ev.details)
    assert ev.metrics["query_tier"].startswith("not run")
    assert any("no query-time model tokens" in line for line in ev.reading)
    comps = [*ev.metrics["comparisons"].values(), *ingest.metrics["comparisons"].values()]
    assert [c["p_holm"] for c in comps] == holm([c["p_mcnemar"] for c in comps])

    cases[0].trace = Trace(aux_tokens=50, ingest_tokens=300)  # one question with query-time calls
    findings = run_lift(cases, passages, model=model, judge=ContainsJudge(), settings=Settings(min_questions=10))
    assert [f.diagnostic for f in findings][1] == "Lift (query-time model tokens)"
    assert "query_tier" not in findings[0].metrics


def test_baseline_respects_each_question_budget() -> None:
    """Every baseline arm packs no more evidence tokens than the question's budget."""
    cases, passages, model = _world(15, client_finds_answer=True, answer_matches_question=True)
    ev = run_lift(cases, passages, model=model, judge=ContainsJudge(), settings=Settings(min_questions=5))[0]
    for d in ev.details:
        if d["arm"].startswith("bm25") or d["arm"] == "random":
            assert d["evidence_tokens"] <= d["budget"]


def test_failed_arms_are_excluded_and_resume(tmp_path: Path) -> None:
    """Lift excludes failed arms from grading, and a resumed run repeats only the arms of the failed question."""
    cases, passages, model = _world(12, client_finds_answer=True, answer_matches_question=True)
    model.fail_on = ("zorb3x",)
    ckpt = tmp_path / "ck.jsonl"
    ev = run_lift(cases, passages, model=model, judge=ContainsJudge(), settings=Settings(min_questions=5),
                          checkpoint=ckpt)[0]
    assert ev.metrics["n_errors"] == 1 and ev.metrics["n_graded"] == 11
    model.fail_on = ()
    calls = model.calls
    ev = run_lift(cases, passages, model=model, judge=ContainsJudge(), settings=Settings(min_questions=5),
                          checkpoint=ckpt)[0]
    assert ev.metrics["n_graded"] == 12
    assert model.calls - calls <= 6  # only the failed question's arms ran again


def test_logged_answers_report_reader_agreement() -> None:
    """Logged system answers produce a logged-versus-reread grade agreement and a reading about the difference."""
    cases, passages, model = _world(10, client_finds_answer=True, answer_matches_question=True)
    for c in cases:
        c.system_answer = "I am not sure."
    ev = run_lift(cases, passages, model=model, judge=ContainsJudge(), settings=Settings(min_questions=5))[0]
    assert ev.metrics["logged_vs_reread_grade_agreement"] == 0.0
    assert any("differs from production" in r for r in ev.reading)


def test_estimate_used_when_provider_cannot_count() -> None:
    """TokenCounter uses a character estimate when the provider returns no token count."""
    class NoCount(MockProvider):
        """Mock provider that returns no token count."""

        def count_tokens(self, text: str) -> int | None:
            """Return None for every text."""
            return None

    counter = TokenCounter(NoCount())
    assert counter.method == "estimate"
    assert counter.count("x" * 40) == 10


def test_bm25_ranks_matching_passage_first() -> None:
    """BM25 ranks the passage that shares query terms first and returns nothing for unmatched terms."""
    ps = [Passage("1", "cats sleep a lot", None, 0), Passage("2", "dogs bark at cats", None, 1),
          Passage("3", "the stock market fell", None, 2)]
    assert BM25(ps).search("why do dogs bark", 2)[0] == 1
    assert BM25(ps).search("unrelated words", 3) == []


def test_pack_skips_long_passages_and_fits_budget() -> None:
    """pack skips a passage that exceeds the budget, and format_evidence numbers the passages."""
    count = lambda t: len(t) // 4
    texts = ["a" * 400, "b" * 40, "c" * 40]
    chosen, tokens = pack(texts, 30, estimate=count, count=count)
    assert chosen == [1, 2] and tokens <= 30
    assert pack(texts, 0, estimate=count, count=count) == ([], 0)
    assert format_evidence(["x", "y"]) == "[1] x\n\n[2] y"


def test_paired_statistics() -> None:
    """McNemar, Holm, the paired score interval, and the minimum detectable effect return known values."""
    assert mcnemar_exact(0, 0) == 1.0
    assert abs(mcnemar_exact(10, 0) - 2 / 1024) < 1e-12
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    x = [True] * 60 + [False] * 40
    lo, hi = paired_score_ci(x, [False] * 100)
    assert 0.48 < lo < 0.6 < hi < 0.72
    assert 0.09 < paired_mde(155, 0.2) < 0.105  # about 10 points at n = 155


def test_score_interval_keeps_a_sparse_gain_open() -> None:
    """With 2 client-only wins in 120 questions, the upper bound stays at or above a 5-point gain."""
    x = [True] * 2 + [False] * 118
    lo, hi = paired_score_ci(x, [False] * 120)
    assert lo < 0
    assert hi >= 0.05
    assert paired_score_ci([], []) == (-1.0, 1.0)
    zero = paired_score_ci([True] * 50 + [False] * 70, [True] * 50 + [False] * 70)
    assert zero[0] < 0 < zero[1] and abs(zero[0] + zero[1]) < 1e-9


def test_cli_end_to_end(tmp_path: Path) -> None:
    """The lift command writes a report with the expected statuses and Markdown without em dashes."""
    cases, passages, model = _world(12, client_finds_answer=False, answer_matches_question=True)
    cases_path, corpus_path, kn_path = tmp_path / "cases.jsonl", tmp_path / "corpus.jsonl", tmp_path / "kn.json"
    with cases_path.open("w") as fh:
        for c in cases:
            fh.write(json.dumps({"id": c.id, "question": c.question, "answer": c.gold_answer,
                                 "retrieved_chunks": [{"id": ch.id, "text": ch.text} for ch in c.retrieved_chunks]}) + "\n")
    with corpus_path.open("w") as fh:
        for p in passages:
            fh.write(json.dumps({"id": p.id, "text": p.text, "doc_id": p.doc_id}) + "\n")
    kn_path.write_text(json.dumps(model.knowledge))
    out = tmp_path / "run"
    code = main(["lift", "--cases", str(cases_path), "--corpus", str(corpus_path), "--provider", "mock",
                 "--mock-knowledge", str(kn_path), "--min-questions", "10", "--out", str(out)])
    assert code == EXIT_OK
    report = json.loads((out / "report.json").read_text())
    assert [f["status"] for f in report["findings"]] == ["action", "inconclusive", "inconclusive"]
    assert len(report["run"]["inputs"]) == 2
    md = (out / "report.md").read_text()
    assert "**comparisons**" in md and "—" not in md


def test_cli_rejects_cases_without_retrieved_chunks(tmp_path: Path) -> None:
    """The lift command exits with an input error when the cases have no retrieved chunks."""
    cases_path, corpus_path = tmp_path / "c.jsonl", tmp_path / "corpus.jsonl"
    cases_path.write_text(json.dumps({"id": "1", "question": "q?", "answer": "a"}) + "\n")
    corpus_path.write_text(json.dumps({"id": "p", "text": "t"}) + "\n")
    code = main(["lift", "--cases", str(cases_path), "--corpus", str(corpus_path), "--provider", "mock",
                 "--out", str(tmp_path / "o")])
    assert code == EXIT_INPUT


def test_no_advantage_needs_the_bound_against_every_baseline() -> None:
    """A no-advantage verdict requires the upper bound to fall below the margin against every baseline."""
    from provgauge.diagnostics.lift import _decide

    def comp(hi: float, acc: float) -> dict:
        """Return a comparison row with the given upper bound and baseline accuracy."""
        return {"client_accuracy": 0.7, "baseline_accuracy": acc, "difference": 0.7 - acc, "ci95_low": -0.05,
                "ci95_high": hi, "p_mcnemar": 0.5, "p_holm": 1.0, "mde_80pct_power": 0.1}

    # The higher-scoring baseline bounds the gain below the margin, the other does not.
    status, headline, _ = _decide({"bm25@evidence": comp(0.08, 0.68), "doc_order@evidence": comp(0.04, 0.71)},
                                  150, "evidence", Settings())
    assert status == "inconclusive" and "not resolved" in headline
    status, headline, _ = _decide({"bm25@evidence": comp(0.04, 0.69), "doc_order@evidence": comp(0.03, 0.71)},
                                  150, "evidence", Settings())
    assert status == "action" and "no measurable advantage" in headline


def test_corpus_scope_limits_baselines_to_the_listed_documents() -> None:
    """corpus_scope limits every baseline arm to passages from the listed documents."""
    cases, passages, model = _world(12, client_finds_answer=False, answer_matches_question=True)
    for c in cases:
        c.corpus_scope = ["w" + c.id[1:]]  # only the weather filler of the question's own world
    ev = run_lift(cases, passages, model=model, judge=ContainsJudge(), settings=Settings(min_questions=5))[0]
    allowed = {f"x{c.id[1:]}" for c in cases}
    for d in ev.details:
        if d["arm"] != "client" and d["arm"] != "logged":
            assert set(d["passages"]) <= allowed
    assert ev.metrics["arms"]["bm25@evidence"]["accuracy"] == 0.0
    assert "corpus_scope" in ev.method


def test_bm25_search_respects_allowed_set() -> None:
    """BM25 search returns only passages in the allowed set."""
    ps = [Passage("1", "dogs bark", "a", 0), Passage("2", "dogs bark loudly", "b", 1)]
    assert BM25(ps).search("dogs bark", 5, allowed={1}) == [1]


def test_cli_rejects_a_scope_that_matches_no_document(tmp_path: Path) -> None:
    """The lift command exits with an input error when a corpus_scope matches no document."""
    cases_path, corpus_path = tmp_path / "c.jsonl", tmp_path / "corpus.jsonl"
    cases_path.write_text(json.dumps({"id": "1", "question": "q?", "answer": "a", "retrieved_chunks": ["t"],
                                      "corpus_scope": "nope"}) + "\n")
    corpus_path.write_text(json.dumps({"id": "p", "text": "t", "doc_id": "d"}) + "\n")
    code = main(["lift", "--cases", str(cases_path), "--corpus", str(corpus_path), "--provider", "mock",
                 "--out", str(tmp_path / "o")])
    assert code == EXIT_INPUT


def test_unresolved_reading_names_the_baselines_that_block_a_verdict() -> None:
    """A loss interval without a significant test, and a wide interval, are each explained by name."""
    from provgauge.diagnostics.lift import _decide

    def comp(diff: float, lo: float, hi: float, p: float, base: float) -> dict:
        return {"difference": diff, "ci95_low": lo, "ci95_high": hi, "p_holm": p, "baseline_accuracy": base,
                "client_accuracy": base + diff, "mde_80pct_power": 0.12}

    comps = {"bm25@ingest": comp(-0.125, -0.225, -0.025, 0.08, 0.67),
             "doc_order@ingest": comp(-0.05, -0.15, 0.06, 0.4, 0.59)}
    status, headline, reading = _decide(comps, 120, "ingest", Settings())
    assert status == "inconclusive" and headline.startswith("difference not resolved")
    text = " ".join(reading)
    assert "against bm25@ingest lies below zero" in text and "p = 0.080" in text
    assert "Against doc_order@ingest, the interval reaches a gain of at least the 5% margin and includes no" in text
    assert "includes both no difference" not in text
