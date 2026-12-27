"""ProvGauge Compare: a paired comparison of two finished runs on the same questions.

It reads the `report.json` of two Lift runs or two Grader Audit runs and makes no model
calls. Questions are paired by id.

Two Lift runs. Each run's `client` arm holds the grade of the shared reader's answer from
one version of the client's retrieved evidence. Comparing the arms shows which version's
evidence lets the reader answer more questions. The no-documents control of the two runs
uses the same prompt for the same question, so the number of questions where its grade
differs between the runs measures how much the reader and the judge vary on their own.

Two Grader Audit runs. Each run holds every judge's verdict on one system's saved answers.
The comparison uses the panel majority, and reports the same comparison under each judge
alone, because two systems that word their answers differently can trade places when the
judge changes.

A run stopped by the budget cap writes no report, so it cannot be compared.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..report import Finding
from ..stats import mcnemar_exact, paired_mde, paired_score_ci

LIFT, GRADER = "lift", "grader-audit"
_LIFT_FINDING = "Lift (evidence tokens)"
_GRADER_FINDING = "Grader Audit (judge agreement)"
MAJORITY = "majority"


@dataclass(frozen=True)
class Settings:
    """Decision settings. The margin and minimum sample are design choices, and no calibration covers them yet."""

    margin: float = 0.05  # a difference whose interval lies inside +/- margin counts as no difference
    alpha: float = 0.05
    min_questions: int = 100

    def __post_init__(self) -> None:
        """Rejects a margin or alpha outside (0, 1) and a minimum sample below 1."""
        if not 0 < self.margin < 1 or not 0 < self.alpha < 1:
            raise ValueError("margin and alpha must lie between 0 and 1")
        if self.min_questions < 1:
            raise ValueError("min_questions must be at least 1")


@dataclass
class Run:
    """The grades one finished run holds, keyed by grader and then by question id.

    A grade of None marks a question with a failed call. For Lift, `grades` has one grader
    (the run's judge); for Grader Audit it has one per judge plus the panel majority.
    """

    kind: str
    path: Path
    graders: dict[str, str]  # role in the report -> model or judge description
    grades: dict[str, dict[str, bool | None]]
    closed_book: dict[str, bool | None]  # Lift only
    evidence_tokens: dict[str, int]  # Lift only: tokens of the client's evidence per question
    verdicts: dict[str, dict[str, bool | None]]  # Grader Audit only: question id -> judge -> verdict

    @property
    def primary(self) -> str:
        """The grader the decision uses."""
        return MAJORITY if self.kind == GRADER else next(iter(self.grades))


def load_run(out_dir: Path) -> Run:
    """Reads the report.json a Lift or Grader Audit run wrote to `out_dir`.

    Raises:
        ValueError: when the folder has no report, or the report comes from another diagnostic,
            or it holds no per-question grades.
    """
    path = Path(out_dir) / "report.json"
    if not path.exists():
        raise ValueError(f"no report.json in {out_dir}; a run stopped by the budget cap or an error writes none")
    report = json.loads(path.read_text(encoding="utf-8"))
    findings = {f.get("diagnostic"): f for f in report.get("findings", [])}
    models: dict[str, str] = report.get("run", {}).get("models", {})
    if _LIFT_FINDING in findings:
        details = findings[_LIFT_FINDING].get("details") or []
        if not details:
            raise ValueError(f"{path} holds no per-question grades; rerun Lift with this ProvGauge version")
        client = {d["id"]: d for d in details if d["arm"] == "client"}
        closed = {d["id"]: d for d in details if d["arm"] == "closed_book"}

        def grade(row: dict[str, Any] | None) -> bool | None:
            return None if row is None or row.get("error") or row.get("correct") is None else bool(row["correct"])

        return Run(
            LIFT, path,
            {k: v for k, v in models.items() if k in ("reader model", "judge")},
            {"judge": {i: grade(r) for i, r in client.items()}},
            {i: grade(closed.get(i)) for i in client},
            {i: int(r.get("evidence_tokens") or 0) for i, r in client.items()},
            {},
        )
    if _GRADER_FINDING in findings:
        details = findings[_GRADER_FINDING].get("details") or []
        if not details:
            raise ValueError(f"{path} holds no per-question verdicts")
        labels = list(details[0].get("verdicts", {}))
        grades: dict[str, dict[str, bool | None]] = {lab: {} for lab in [*labels, MAJORITY]}
        verdicts: dict[str, dict[str, bool | None]] = {}
        for d in details:
            v = d.get("verdicts", {})
            complete = not d.get("errors") and all(v.get(lab) is not None for lab in labels)
            verdicts[d["id"]] = dict(v)
            for lab in labels:
                grades[lab][d["id"]] = bool(v[lab]) if complete else None
            # The same rule as Grader Audit's majority accuracy: a tie counts as incorrect.
            grades[MAJORITY][d["id"]] = (sum(bool(v[lab]) for lab in labels) * 2 > len(labels)) if complete else None
        return Run(GRADER, path, {k: v for k, v in models.items() if k.startswith("judge ")}, grades, {}, {}, verdicts)
    raise ValueError(f"{path} is not a Lift or Grader Audit report (a key-only audit grades no answers)")


def _paired(a: dict[str, bool | None], b: dict[str, bool | None], ids: list[str]) -> dict[str, Any]:
    """Paired statistics for B minus A over `ids`, which hold a grade in both runs."""
    x = [bool(b[i]) for i in ids]
    y = [bool(a[i]) for i in ids]
    n = len(ids)
    b_only = sum(1 for p, q in zip(x, y, strict=True) if p and not q)
    a_only = sum(1 for p, q in zip(x, y, strict=True) if q and not p)
    lo, hi = paired_score_ci(x, y)
    return {
        "n": n,
        "a_accuracy": sum(y) / n,
        "b_accuracy": sum(x) / n,
        "difference": (sum(x) - sum(y)) / n,
        "ci95_low": lo,
        "ci95_high": hi,
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "p_mcnemar": mcnemar_exact(b_only, a_only),
        "mde_80pct_power": paired_mde(n, (a_only + b_only) / n),
    }


def _outcome(a: bool | None, b: bool | None) -> str:
    if a is None or b is None:
        return "not_graded"
    if a and b:
        return "both"
    if a:
        return "a_only"
    return "b_only" if b else "neither"


def run_compare(
    a: Run,
    b: Run,
    *,
    a_label: str = "A",
    b_label: str = "B",
    settings: Settings = Settings(),
    reproduce: str = "",
) -> tuple[Finding, list[dict[str, Any]]]:
    """Compares run B with run A on the questions both graded.

    Returns the finding and one row per question id found in either run. The status is
    `action` when one run answered significantly more questions correctly (exact McNemar
    test), `no_action` when the 95% interval on the difference lies inside the margin, and
    `inconclusive` otherwise, including when the two runs used different graders.

    Raises:
        ValueError: when the runs come from different diagnostics or share no question id.
    """
    if a.kind != b.kind:
        raise ValueError(f"cannot compare a {a.kind} run with a {b.kind} run")
    kind = a.kind
    primary = a.primary
    ga, gb = a.grades[primary], b.grades[primary]
    shared = [i for i in ga if i in gb]
    if not shared:
        raise ValueError("the two runs share no question id")
    only_a, only_b = len(ga) - len(shared), len(gb) - len(shared)
    ids = [i for i in shared if ga[i] is not None and gb[i] is not None]
    failed = len(shared) - len(ids)
    same_graders = a.graders == b.graders

    rows: list[dict[str, Any]] = []
    for i in [*ga, *(j for j in gb if j not in ga)]:
        row: dict[str, Any] = {"id": i, "a_correct": ga.get(i), "b_correct": gb.get(i),
                               "outcome": _outcome(ga.get(i), gb.get(i)) if i in ga and i in gb else "not_paired"}
        if kind == GRADER:
            row.update(a_verdicts=a.verdicts.get(i), b_verdicts=b.verdicts.get(i))
        else:
            row.update(a_closed_book_correct=a.closed_book.get(i), b_closed_book_correct=b.closed_book.get(i),
                       a_evidence_tokens=a.evidence_tokens.get(i), b_evidence_tokens=b.evidence_tokens.get(i))
        rows.append(row)

    what = ("the shared reader's answers from each run's client evidence" if kind == LIFT
            else "each system's saved answers under the panel majority")
    name = "Compare (Lift client evidence)" if kind == LIFT else "Compare (Grader Audit panel majority)"
    method = (
        f"ProvGauge reads the report.json of two finished runs (A = {a_label}, {a.path}; B = {b_label}, "
        f"{b.path}) and pairs their grades by question id. It compares {what}: the difference is B's "
        "accuracy minus A's on the questions both runs graded, with an exact McNemar test on the questions "
        "only one run answered correctly and a paired 95% score interval (Tango). The comparison makes no model "
        "calls."
    )
    if kind == GRADER:
        method += (" The panel majority counts an answer correct when more than half of the judges accept "
                   "it. The by_judge table repeats the comparison with each judge alone; those tests are "
                   "descriptive and unadjusted.")
    else:
        method += (" The no-documents control sends the same prompt in both runs, so the count of questions "
                   "where its grade differs measures variation from the reader and the judge alone.")
    limitations = [
        f"The margin ({settings.margin:.0%}) and minimum sample ({settings.min_questions} questions) are "
        "provisional design choices. The ProvGauge paper measures the error rates of Lift against flat "
        "baselines; it does not measure the error rates of this comparison of two runs.",
        "Questions are paired by id. ProvGauge does not verify that the two runs used the same question "
        "text and the same reference answers for an id.",
        "Accuracy is the only outcome compared. Cost, latency, and the quality of the evidence shown to a "
        "user lie outside this check.",
    ]
    if kind == LIFT:
        limitations.append("Both runs grade a shared reader's answers from logged evidence. The production "
                           "reader and prompt may respond to the same evidence differently.")
    else:
        limitations.append("ProvGauge grades the saved answers and did not produce them. The result describes "
                           "the two systems as they were when the answers were collected.")
    if only_a or only_b:
        limitations.append(f"{only_a} question id(s) appear only in A and {only_b} only in B; they are excluded.")
    if failed:
        limitations.append(f"{failed} shared question(s) had a failed call in at least one run and are excluded.")

    metrics: dict[str, Any] = {"n_paired": len(ids), "n_only_in_a": only_a, "n_only_in_b": only_b,
                               "n_failed": failed, "same_graders": same_graders}
    if not ids:
        return Finding(name, "inconclusive", "no question was graded in both runs", metrics,
                       ["No shared question holds a grade in both runs, so this comparison supports no conclusion."],
                       method, limitations, reproduce), rows

    comp = _paired(ga, gb, ids)
    metrics.update(comp)
    metrics["thresholds"] = {"margin": settings.margin, "alpha": settings.alpha, "min_questions": settings.min_questions}
    stats = (f"{a_label} {comp['a_accuracy']:.0%}, {b_label} {comp['b_accuracy']:.0%}, difference "
             f"{comp['difference']:+.1%} (95% CI {comp['ci95_low']:+.1%} to {comp['ci95_high']:+.1%}) on "
             f"{comp['n']} questions")
    reading = [
        f"{stats[0].upper()}{stats[1:]}.",
        f"{a_label} alone answered {comp['a_only_correct']} question(s) correctly and {b_label} alone "
        f"{comp['b_only_correct']} (exact McNemar p = {comp['p_mcnemar']:.3f}).",
    ]

    extra: list[str] = []
    if kind == GRADER:
        by_judge = {lab: _paired(a.grades[lab], b.grades[lab], ids)
                    for lab in a.grades if lab != MAJORITY and lab in b.grades}
        metrics["by_judge"] = {lab: {k: v[k] for k in ("a_accuracy", "b_accuracy", "difference", "ci95_low",
                                                       "ci95_high", "p_mcnemar")} for lab, v in by_judge.items()}
        if by_judge:
            diffs = {lab: v["difference"] for lab, v in by_judge.items()}
            lo_j, hi_j = min(diffs, key=lambda k: diffs[k]), max(diffs, key=lambda k: diffs[k])
            extra.append(f"With each judge alone, the difference ranges from {diffs[lo_j]:+.1%} ({lo_j}) to "
                         f"{diffs[hi_j]:+.1%} ({hi_j}).")
            split = [lab for lab, v in by_judge.items()
                     if (v["p_mcnemar"] < settings.alpha) != (comp["p_mcnemar"] < settings.alpha)
                     or v["difference"] * comp["difference"] < 0]
            if split:
                extra.append(f"The result depends on the judge: {', '.join(split)} alone reaches a different "
                             "conclusion from the panel majority. Settle the disputed rows by human review "
                             "before acting on this comparison.")
    else:
        both = [i for i in ids if a.closed_book.get(i) is not None and b.closed_book.get(i) is not None]
        flips = sum(1 for i in both if a.closed_book[i] != b.closed_book[i])
        ta = [a.evidence_tokens[i] for i in ids]
        tb = [b.evidence_tokens[i] for i in ids]
        metrics.update(closed_book_n=len(both), closed_book_grade_differs=flips,
                       a_mean_evidence_tokens=sum(ta) / len(ta), b_mean_evidence_tokens=sum(tb) / len(tb))
        extra.append(f"Mean evidence per question: {a_label} {sum(ta) / len(ta):.0f} tokens, {b_label} "
                     f"{sum(tb) / len(tb):.0f} tokens. A run that sends more evidence can score higher for "
                     "that reason alone; each run's own Lift report compares it with flat retrieval at its "
                     "own budget.")
        if both:
            extra.append(f"The no-documents control received a different grade in the two runs on {flips} of "
                         f"{len(both)} questions. The {comp['a_only_correct'] + comp['b_only_correct']} "
                         "question(s) that separate the runs include variation of this size.")

    n = comp["n"]
    if not same_graders:
        status, headline = "inconclusive", "the two runs used different graders"
        role = "reader model or judge" if kind == LIFT else "judge panel"
        reading.append(f"The runs do not share one {role} (A: {a.graders}; B: {b.graders}), so the difference "
                       "mixes the systems with the graders. Rerun one side with the other's settings.")
    elif n < settings.min_questions:
        status, headline = "inconclusive", f"sample too small ({n} questions)"
        reading.append(f"The runs share {n} graded questions, below the minimum of {settings.min_questions}. "
                       "The numbers are shown for reference; a larger sample is needed before acting on them.")
    elif comp["p_mcnemar"] < settings.alpha:
        better, worse = (b_label, a_label) if comp["difference"] > 0 else (a_label, b_label)
        status, headline = "action", f"{better} answers more questions correctly than {worse}"
        reading.append(f"{better} answered significantly more questions correctly than {worse}. Prefer {better} "
                       "on accuracy, and weigh the other properties this check does not measure.")
    elif comp["ci95_low"] > -settings.margin and comp["ci95_high"] < settings.margin:
        status, headline = "no_action", "no measurable accuracy difference between the runs"
        reading.append(f"The interval lies inside the {settings.margin:.0%} margin in both directions, so any "
                       "accuracy difference between the runs is smaller than the margin. This comparison finds "
                       "no reason to prefer either on accuracy.")
    else:
        status, headline = "inconclusive", "difference not resolved"
        reading.append("The interval includes both no difference and a difference at or above the margin. The "
                       f"smallest difference this sample detects at 80% power is about {comp['mde_80pct_power']:.0%}.")
    reading += extra
    return Finding(name, status, f"{headline} ({stats})" if status != "action" else headline,
                   metrics, reading, method, limitations, reproduce), rows
