"""Tests for the Grader Audit diagnostic, its answer-key auditor, and its command."""

import json
from pathlib import Path

import pytest

from provgauge.cli import EXIT_INPUT, EXIT_OK, main
from provgauge.diagnostics.grader_audit import audit_key, review_queue, run_grader_audit
from provgauge.judges import ContainsJudge, ExactJudge
from provgauge.providers.base import GenerationResult, Message, Provider
from provgauge.schema import ValidationCase
from provgauge.stats import cohen_kappa

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class ScriptedAuditor(Provider):
    """Flags the reference of any question that contains a listed substring."""

    name = "scripted"

    def __init__(self, flags: dict[str, str]) -> None:
        """Store the map from prompt substring to label and set the call count to zero."""
        self.flags = flags
        self.model = "scripted-auditor"
        self.calls = 0

    def generate(
        self, messages: list[Message], *, system: str | None = None, max_tokens: int | None = None
    ) -> GenerationResult:
        """Return the label of the first listed substring in the prompt, or OK when none matches."""
        self.calls += 1
        text = messages[0]["content"]
        label = next((lab for key, lab in self.flags.items() if key in text), "OK")
        return GenerationResult(text=f"{label}\nscripted reason", model=self.model, provider=self.name)


def case(i: str, q: str, ref: str, ans: str) -> ValidationCase:
    """Build a case with a reference answer and a saved system answer."""
    return ValidationCase(id=i, question=q, gold_answer=ref, system_answer=ans)


CASES = [
    case("a", "capital of France", "Paris", "Paris"),
    case("b", "author of Emma", "Jane Austen", "It was Jane Austen."),  # contains yes, exact no
    case("c", "largest planet", "Jupiter", "Saturn"),
    case("d", "OPMD incidence", "1:600 to 1:80,000", "about 1 in 100,000"),
    case("e", "refund limit", "$500", "I don't know."),
]


def test_cohen_kappa_basic_cases() -> None:
    """Cohen's kappa is 1 for identical labels, -1 for opposite labels, and None for no labels."""
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert cohen_kappa([True, True, False, False], [False, False, True, True]) == -1.0
    assert cohen_kappa([], []) is None
    assert cohen_kappa([True, True], [True, True]) == 1.0


def test_judge_spread_and_disputes() -> None:
    """Two judges that disagree produce the expected accuracy spread, dispute count, and action status."""
    findings, _rows = run_grader_audit(CASES, judges={"contains": ContainsJudge(), "exact": ExactJudge()})
    jf = findings[0]
    assert jf.diagnostic == "Grader Audit (judge agreement)" and len(findings) == 1  # no auditor, no key finding
    acc = jf.metrics["accuracy_by_judge"]
    assert acc["contains"]["accuracy"] == pytest.approx(0.4)
    assert acc["exact"]["accuracy"] == pytest.approx(0.2)
    assert jf.metrics["spread"] == pytest.approx(0.2)
    assert jf.metrics["n_disputed"] == 1
    assert jf.metrics["n_declined_answers"] == 1
    assert jf.status == "action"


def test_agreeing_judges_report_no_action() -> None:
    """Two identical judges produce a no-action finding."""
    findings, _ = run_grader_audit(CASES, judges={"c1": ContainsJudge(), "c2": ContainsJudge()})
    assert findings[0].status == "no_action"
    assert any("no action" in r for r in findings[0].reading)


def test_answer_key_audit_flags_and_queue() -> None:
    """An auditor flag appears in the answer-key finding, and the flagged row enters the review queue."""
    auditor = ScriptedAuditor({"OPMD": "AMBIGUOUS"})
    findings, rows = run_grader_audit(
        CASES, judges={"contains": ContainsJudge(), "exact": ExactJudge()}, auditor=auditor
    )
    kf = findings[1]
    assert kf.diagnostic == "Grader Audit (answer key)"
    assert kf.metrics["flags_by_label"]["AMBIGUOUS"] == 1
    assert kf.metrics["flag_rate"] == pytest.approx(0.2)
    assert kf.status == "action"
    queue = review_queue(CASES, rows)
    assert {q["id"] for q in queue} == {"b", "d"}
    d = next(q for q in queue if q["id"] == "d")
    assert d["why"] == ["reference flagged"] and d["human_reference_ok"] is None


def test_disputed_scope_audits_only_disputed_rows() -> None:
    """With the disputed audit scope, the auditor runs only on rows where the judges disagree."""
    auditor = ScriptedAuditor({})
    findings, _ = run_grader_audit(
        CASES, judges={"contains": ContainsJudge(), "exact": ExactJudge()}, auditor=auditor, audit="disputed"
    )
    assert auditor.calls == 1
    assert findings[1].metrics["audit_scope"] == "disputed"


def test_unparseable_audit_is_an_error_not_a_flag() -> None:
    """An auditor reply without a label returns an error and no label."""
    class Rambler(ScriptedAuditor):
        """Auditor whose reply contains no label."""

        def generate(self, messages: list[Message], **kw: object) -> GenerationResult:
            """Return a reply that starts with no audit label."""
            return GenerationResult(text="Well, it depends.", model="r", provider="scripted")

    label, _, err = audit_key(Rambler({}), CASES[0])
    assert label is None and "unparseable" in err


def test_checkpoint_resume_skips_finished_rows(tmp_path: Path) -> None:
    """A rerun with the same checkpoint makes no new auditor calls."""
    ck = tmp_path / "ck.jsonl"
    auditor = ScriptedAuditor({})
    judges = {"contains": ContainsJudge(), "exact": ExactJudge()}
    run_grader_audit(CASES, judges=judges, auditor=auditor, checkpoint=ck)
    first = auditor.calls
    run_grader_audit(CASES, judges=judges, auditor=auditor, checkpoint=ck)
    assert auditor.calls == first  # every row came from the checkpoint


def test_needs_two_judges() -> None:
    """run_grader_audit raises ValueError for a panel with one judge."""
    with pytest.raises(ValueError):
        run_grader_audit(CASES, judges={"contains": ContainsJudge()})


def test_cli_end_to_end_with_mock_panel(tmp_path: Path) -> None:
    """The grader-audit command with the mock panel writes both findings, the review queue, and Markdown without em dashes."""
    out = tmp_path / "ev"
    code = main([
        "grader-audit", "--cases", str(EXAMPLES / "eval_sample.jsonl"),
        "--panel", str(EXAMPLES / "panel_mock.json"), "--out", str(out),
    ])
    assert code == EXIT_OK
    report = json.loads((out / "report.json").read_text())
    names = [f["diagnostic"] for f in report["findings"]]
    assert names == ["Grader Audit (judge agreement)", "Grader Audit (answer key)"]
    assert len(report["run"]["inputs"]) == 2  # cases and panel are both hashed
    assert (out / "review_queue.jsonl").exists()
    md = (out / "report.md").read_text()
    assert "—" not in md


def test_cli_rejects_a_one_judge_panel(tmp_path: Path) -> None:
    """The grader-audit command exits with an input error for a panel with one judge."""
    panel = tmp_path / "p.json"
    panel.write_text(json.dumps({"judges": [{"kind": "contains"}]}))
    code = main(["grader-audit", "--cases", str(EXAMPLES / "eval_sample.jsonl"), "--panel", str(panel),
                 "--out", str(tmp_path / "o")])
    assert code == EXIT_INPUT


def test_cli_accepts_a_contains_spelling_judge(tmp_path: Path) -> None:
    """A panel may name the contains-spelling judge kind."""
    panel = tmp_path / "p.json"
    panel.write_text(json.dumps({"judges": [{"kind": "contains"}, {"kind": "contains-spelling", "label": "spell"}]}))
    out = tmp_path / "o"
    code = main(["grader-audit", "--cases", str(EXAMPLES / "eval_sample.jsonl"), "--panel", str(panel),
                 "--out", str(out)])
    assert code == 0
    report = json.loads((out / "report.json").read_text())
    assert "spell" in json.dumps(report)


def test_cli_rejects_cases_without_system_answers(tmp_path: Path) -> None:
    """The grader-audit command exits with an input error when the cases have no system answers."""
    code = main(["grader-audit", "--cases", str(EXAMPLES / "golden_sample.jsonl"),
                 "--panel", str(EXAMPLES / "panel_mock.json"), "--out", str(tmp_path / "o")])
    assert code == EXIT_INPUT


def test_same_provider_flag_uses_endpoint_not_adapter_name() -> None:
    """The same-provider limitation depends on the judges' base URLs and ignores the adapter name."""
    from provgauge.judges import LLMJudge
    from provgauge.providers.mock import MockProvider

    a, b = MockProvider(model="m1"), MockProvider(model="m2")
    a.base_url, b.base_url = "https://one.example/v1", "https://two.example/v1"
    findings, _ = run_grader_audit(CASES, judges={"a": LLMJudge(a), "b": LLMJudge(b)})
    assert not any("same provider" in lim for lim in findings[0].limitations)
    b.base_url = a.base_url
    findings, _ = run_grader_audit(CASES, judges={"a": LLMJudge(a), "b": LLMJudge(b)})
    assert any("same provider" in lim for lim in findings[0].limitations)


def test_panel_prices_cap_spend_and_the_flag_wins(tmp_path: Path) -> None:
    """Panel prices enforce the budget cap, and a --price flag replaces the panel price."""
    from provgauge.cli import EXIT_BUDGET, EXIT_OK, main

    panel = json.loads((EXAMPLES / "panel_mock.json").read_text())
    panel["prices"] = {"mock-judge": [400, 400], "mock-auditor": [400, 400]}
    path = tmp_path / "panel.json"
    path.write_text(json.dumps(panel))
    args = ["grader-audit", "--cases", str(EXAMPLES / "eval_sample.jsonl"), "--panel", str(path),
            "--budget-usd", "0.05"]
    assert main([*args, "--out", str(tmp_path / "a")]) == EXIT_BUDGET
    # The command-line price replaces the panel's, so the same cap is no longer reached.
    flags = ["--price", "mock-judge=0,0", "--price", "mock-auditor=0,0"]
    assert main(args + flags + ["--out", str(tmp_path / "b")]) == EXIT_OK


def test_panel_rejects_a_malformed_price(tmp_path: Path) -> None:
    """A panel price with too few values is an input error."""
    from provgauge.cli import EXIT_INPUT, main

    panel = json.loads((EXAMPLES / "panel_mock.json").read_text())
    panel["prices"] = {"mock-judge": [1]}
    path = tmp_path / "panel.json"
    path.write_text(json.dumps(panel))
    code = main(["grader-audit", "--cases", str(EXAMPLES / "eval_sample.jsonl"), "--panel", str(path),
                 "--out", str(tmp_path / "o")])
    assert code == EXIT_INPUT


class EvidenceEcho(Provider):
    """Records each auditor prompt and labels every key OK."""

    name = "echo"

    def __init__(self) -> None:
        """Start with no recorded prompts."""
        self.model = "echo-auditor"
        self.prompts: list[str] = []

    def generate(
        self, messages: list[Message], *, system: str | None = None, max_tokens: int | None = None
    ) -> GenerationResult:
        """Record the prompt and return the OK label."""
        self.prompts.append(messages[0]["content"])
        return GenerationResult(text="OK\nfine", model=self.model, provider=self.name)


def test_keys_only_audits_rows_without_system_answers() -> None:
    """A key-only audit needs no judges or system answers and returns only the answer-key finding."""
    cases = [ValidationCase(id="a", question="largest planet", gold_answer="Saturn"),
             ValidationCase(id="b", question="capital of France", gold_answer="Paris"),
             ValidationCase(id="c", question="no key")]
    findings, rows = run_grader_audit(cases, judges={}, auditor=ScriptedAuditor({"planet": "WRONG"}), keys_only=True)
    assert [f.diagnostic for f in findings] == ["Grader Audit (answer key)"]
    f = findings[0]
    assert f.metrics["n_audited"] == 2 and f.metrics["audit_scope"] == "keys-only"
    assert "n_flagged_graded_incorrect" not in f.metrics
    assert any("1 row(s) have no reference answer" in lim for lim in f.limitations)
    assert [q["id"] for q in review_queue(cases, rows)] == ["a"]


def test_keys_only_requires_an_auditor() -> None:
    """A key-only audit without an auditor raises ValueError."""
    with pytest.raises(ValueError, match="auditor"):
        run_grader_audit([], judges={}, auditor=None, keys_only=True)


def test_source_passages_are_the_auditor_evidence() -> None:
    """The auditor reads source_passages ahead of retrieved chunks."""
    from provgauge.schema import Chunk

    auditor = EvidenceEcho()
    c = ValidationCase(id="a", question="q", gold_answer="x", source_passages=[Chunk("s1", "SOURCE TEXT")],
                       retrieved_chunks=[Chunk("r1", "RETRIEVED TEXT")])
    audit_key(auditor, c)
    assert "SOURCE TEXT" in auditor.prompts[0] and "RETRIEVED TEXT" not in auditor.prompts[0]


def test_keys_only_command_with_auditor_flags(tmp_path: Path) -> None:
    """The grader-audit command with --keys-only and auditor flags needs no panel and no system answers."""
    out = tmp_path / "keys"
    code = main(["grader-audit", "--keys-only", "--cases", str(EXAMPLES / "golden_sample.jsonl"),
                 "--auditor-provider", "mock", "--auditor-model", "mock-auditor", "--out", str(out)])
    assert code == EXIT_OK
    report = json.loads((out / "report.json").read_text())
    assert [f["diagnostic"] for f in report["findings"]] == ["Grader Audit (answer key)"]
    assert report["run"]["models"] == {"auditor": "mock:mock-auditor"}


def test_grader_audit_without_panel_or_keys_only_is_an_input_error(tmp_path: Path) -> None:
    """Without --panel, the command needs --keys-only; --keys-only needs an auditor."""
    cases = str(EXAMPLES / "eval_sample.jsonl")
    assert main(["grader-audit", "--cases", cases, "--out", str(tmp_path / "a")]) == EXIT_INPUT
    assert main(["grader-audit", "--keys-only", "--cases", cases, "--out", str(tmp_path / "b")]) == EXIT_INPUT
