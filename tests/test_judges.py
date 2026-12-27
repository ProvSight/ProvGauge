"""Tests for the abstention check and the built-in judges."""

from provgauge.judges import ContainsJudge, ExactJudge, LLMJudge, MajorityJudge, abstained, answer_tokens
from provgauge.providers.mock import MockProvider


def test_abstention_only_counts_short_declines() -> None:
    """abstained is true for a short decline or an empty answer and false for a long answer that mentions doubt."""
    assert abstained("I don't know.")
    assert abstained("I’m not sure.")  # noqa: RUF001 - curly apostrophe on purpose
    assert abstained("")
    long_answer = "Paris is the capital, although I am not sure the city has always held that role " * 2
    assert not abstained(long_answer)


def test_abstention_counts_a_leading_bare_decline() -> None:
    """abstained is true when the answer opens with a bare decline and false when the opening decline is qualified."""
    assert abstained(
        "I don't know. The question refers to a specific patient, but no case details were "
        "provided, so I cannot identify the value or the date it was recorded."
    )
    assert abstained(
        "Sorry, I don't know that. The case report is not available to me, so any value I "
        "gave for this patient would be a guess."
    )
    assert not abstained(
        "I don't know the exact figure, but most estimates put it at about eight amino acids, "
        "based on the published sequence of the peptide."
    )


def test_abstention_ignores_a_qualified_leading_decline() -> None:
    """abstained is false when the opening decline is qualified and the answer then commits to a claim."""
    # Live BioASQ case: the first sentence qualifies the doubt, and the answer then commits.
    assert not abstained(
        "I don't know the exact figures. As far as I recall, piRNA expression is dysregulated "
        "in ruptured intracranial aneurysms compared with unruptured ones. Most of the "
        "differentially expressed piRNAs appear to be downregulated, though I'm not certain of that."
    )


def test_contains_judge_matches_any_reference() -> None:
    """ContainsJudge accepts an answer that contains any reference and marks an abstention as incorrect."""
    j = ContainsJudge()
    assert j.score("q", ["carbon dioxide", "CO2"], "Plants take in CO2.").correct
    assert not j.score("q", ["Paris"], "Lyon").correct
    r = j.score("q", ["Paris"], "I don't know.")
    assert r.abstained and not r.correct


def test_answer_tokens_normalize_numbers_accents_and_hyphens() -> None:
    """answer_tokens folds accents, writes number words as digits, and joins a letter-digit hyphen."""
    assert answer_tokens("Bacillus Calmette-Guérin") == ["bacillus", "calmette", "guerin"]
    assert answer_tokens("twenty-five or Eight") == ["25", "or", "8"]
    assert answer_tokens("1:80,000 and 10%") == ["1", "80000", "and", "10", "percent"]
    assert answer_tokens("IL-6 and X-linked") == ["il6", "and", "x", "linked"]


def test_contains_judge_matches_whole_words() -> None:
    """ContainsJudge matches whole words, so a reference inside a longer word or number does not count."""
    j = ContainsJudge()
    assert not j.score("q", ["MAPK1"], "The kinase is MAPK14.").correct
    assert not j.score("q", ["no"], "There is not enough data.").correct
    assert j.score("q", ["MAPK1"], "It is MAPK1, a kinase.").correct


def test_contains_judge_accepts_numbers_articles_and_endings() -> None:
    """ContainsJudge accepts number words, an omitted leading article, and the endings s, es, and ly."""
    j = ContainsJudge()
    assert j.score("q", ["eight"], "It has 8 amino acids.").correct
    assert j.score("q", ["The iLIR database"], "It is the iLIR database.").correct
    assert j.score("q", ["A kinase inhibitor"], "Imatinib is a kinase inhibitor.").correct
    r = j.score("q", ["oral"], "It is given orally.")
    assert r.correct and r.reason == "reference found with a different word ending"
    assert j.score("q", ["orexin receptors"], "It blocks the orexin receptor.").correct
    assert not j.score("q", ["vitamin A"], "It is vitamin D.").correct


def test_spelling_tolerance_is_opt_in_and_skips_digits_and_short_words() -> None:
    """contains-spelling accepts a one-character difference in words of five or more letters only."""
    plain, spelling = ContainsJudge(), ContainsJudge(spelling=True)
    assert spelling.name == "contains-spelling"
    assert not plain.score("q", ["tumour"], "A tumor.").correct
    r = spelling.score("q", ["tumour"], "A tumor.")
    assert r.correct and "spelling" in r.reason
    assert spelling.score("q", ["orexin recptors"], "the orexin receptors").correct
    assert not spelling.score("q", ["IL6"], "IL8").correct
    assert not spelling.score("q", ["1990"], "in 1991").correct
    assert not spelling.score("q", ["cat"], "a bat").correct
    assert not spelling.score("q", ["hypothyroidism"], "hyperthyroidism").correct


def test_exact_judge_requires_whole_answer() -> None:
    """ExactJudge accepts only an answer that equals a reference after normalization."""
    j = ExactJudge()
    assert j.score("q", ["Paris"], "paris!").correct
    assert not j.score("q", ["Paris"], "It is Paris").correct
    assert j.score("q", ["The iLIR database"], "iLIR database").correct


def test_llm_judge_parses_verdicts_and_skips_abstentions() -> None:
    """LLMJudge parses the model verdict and makes no model call for an abstention."""
    provider = MockProvider()
    j = LLMJudge(provider)
    assert j.score("q", ["Paris"], "The answer is Paris").correct
    assert not j.score("q", ["Paris"], "Lyon").correct
    calls = provider.calls
    assert not j.score("q", ["Paris"], "I don't know").correct
    assert provider.calls == calls  # no model call for an abstention


def test_llm_judge_reports_failures_as_errors() -> None:
    """LLMJudge records a provider failure in the result's error field."""
    j = LLMJudge(MockProvider(fail_on=("model answer",)))
    r = j.score("q", ["Paris"], "Paris")
    assert r.error is not None


def test_majority_judge_records_agreement() -> None:
    """MajorityJudge reports how many of its trials agreed."""
    r = MajorityJudge(ContainsJudge(), trials=3).score("q", ["Paris"], "Paris")
    assert r.correct and (r.n_agree, r.n_trials) == (3, 3)
