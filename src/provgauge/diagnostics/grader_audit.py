"""ProvGauge Grader Audit diagnostic: does the evaluation's grade depend on the grader or the key?

It runs on logs alone: each row needs a question, reference answers, and the
answer the client's system produced. Two findings come out of one pass.

Judge agreement. Several judges grade the same saved answers. The finding
reports each judge's accuracy, the spread between the most lenient and the
strictest judge, and pairwise agreement (Cohen's kappa). A wide spread means the
evaluation's headline accuracy depends on which judge the client picked.

Answer key. An auditor model reads each question and its reference answers, and
the evidence passages when the row has them, and flags references that look
wrong, ambiguous, or unsupported. The flag rate is a model's judgment until a
person reviews the flagged items, so every flagged or disputed item goes to
`review_queue.jsonl` with blank fields for a human verdict.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any

from ..judges import Judge, abstained
from ..providers.base import Provider
from ..report import Finding
from ..schema import ValidationCase
from ..stats import cohen_kappa, wilson_interval

KEY_LABELS = ("OK", "WRONG", "AMBIGUOUS", "UNSUPPORTED")

_AUDIT_SYSTEM = (
    "You audit the answer key of an evaluation set. For one question, you receive the "
    "reference answers the key accepts and, when available, evidence passages. Decide "
    "whether the key would grade answers fairly. Reply with one label on the first line and "
    "one sentence of reason on the second line.\n"
    "WRONG: the reference answer is factually incorrect for the question as asked.\n"
    "AMBIGUOUS: the question admits several defensible answers that the key does not "
    "accept, or the reference answers a different question (for example, prevalence when "
    "the question asks for incidence), so a correct answer could be graded wrong.\n"
    "UNSUPPORTED: evidence passages are provided and they neither contain nor imply the "
    "reference answer.\n"
    "OK: none of the above. Use a flag only when you can name the problem in one sentence."
)

_MAX_EVIDENCE_CHARS = 6000


@dataclass(frozen=True)
class Thresholds:
    """Provisional cut points until calibration results are published."""

    judge_spread: float = 0.05  # accuracy gap between judges that changes a reported number
    min_kappa: float = 0.60  # pairwise agreement below this marks a judge pair as unreliable
    key_flag_rate: float = 0.05  # share of flagged references that calls for a key review


@dataclass
class Row:
    """One saved answer's verdicts from every judge and the auditor's label for its reference."""

    id: str
    panel: str
    verdicts: dict[str, bool | None] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    abstained: bool = False
    key_label: str | None = None
    key_reason: str = ""
    key_error: str | None = None

    @property
    def complete(self) -> bool:
        """True when every judge returned a verdict without an error."""
        return not self.errors and all(v is not None for v in self.verdicts.values())

    @property
    def disputed(self) -> bool:
        """True when the row is complete and the judges disagree."""
        vals = [v for v in self.verdicts.values() if v is not None]
        return self.complete and len(set(vals)) > 1


def _panel_signature(judges: dict[str, Judge], auditor: Provider | None, audit: str) -> str:
    desc = json.dumps(
        {"judges": {k: getattr(j, "name", k) for k, j in judges.items()},
         "auditor": auditor.describe() if auditor else None, "audit": audit},
        sort_keys=True,
    )
    return hashlib.sha256(desc.encode()).hexdigest()[:16]


def _load_checkpoint(path: Path | None, panel: str) -> dict[str, Row]:
    if path is None or not path.exists():
        return {}
    done: dict[str, Row] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = Row(**json.loads(line))
        if row.panel == panel and row.complete and row.key_error is None:
            done[row.id] = row  # rows with any failure, or from another panel, run again
    return done


def _evidence(case: ValidationCase) -> str:
    """Evidence text for the auditor: the source passages when the row has them, else the retrieved chunks.

    Retrieved chunks named in gold_evidence come first, then the rest by rank, up to a character cap.
    """
    gold = set(case.gold_evidence)
    chunks = [c for c in (case.source_passages or case.retrieved_chunks) if c.text]
    chunks.sort(key=lambda c: (c.id not in gold, c.rank if c.rank is not None else 1 << 30))
    if gold:
        chunks = [c for c in chunks if c.id in gold] or chunks
    text, used = [], 0
    for c in chunks:
        if used + len(c.text) > _MAX_EVIDENCE_CHARS:
            break
        text.append(f"[{c.id}] {c.text}")
        used += len(c.text)
    return "\n".join(text)


def audit_key(auditor: Provider, case: ValidationCase) -> tuple[str | None, str, str | None]:
    """Returns (label, reason, error) for one row's reference answers."""
    evidence = _evidence(case)
    prompt = (
        f"QUESTION: {case.question}\n"
        f"REFERENCE ANSWERS: {' | '.join(case.references)}\n"
        + (f"EVIDENCE PASSAGES:\n{evidence}\n" if evidence else "EVIDENCE PASSAGES: none provided\n")
        + "Label and reason:"
    )
    r = auditor.generate([{"role": "user", "content": prompt}], system=_AUDIT_SYSTEM, max_tokens=2048)
    if not r.ok:
        return None, "", f"auditor: {r.error}"
    lines = [ln.strip() for ln in r.text.strip().splitlines() if ln.strip()]
    first = lines[0].upper().strip("*:. ") if lines else ""
    label = next((lab for lab in KEY_LABELS if first.startswith(lab)), None)
    if label is None:
        return None, "", f"auditor: unparseable label {r.text[:80]!r}"
    reason = " ".join(lines[1:])[:400]
    return label, reason, None


def run_grader_audit(
    cases: list[ValidationCase],
    *,
    judges: dict[str, Judge],
    auditor: Provider | None = None,
    audit: str = "all",
    thresholds: Thresholds = Thresholds(),
    checkpoint: Path | None = None,
    reproduce: str = "",
    progress: Callable[[int, int], None] | None = None,
    keys_only: bool = False,
) -> tuple[list[Finding], list[Row]]:
    """Grades each saved system answer with every judge and audits reference answers.

    `audit` selects the rows the auditor checks: all, disputed (judges disagree), or none.
    Returns the judge-agreement finding, the answer-key finding when an audit ran, and the rows.

    With `keys_only`, the run grades nothing: the auditor checks every reference answer, rows
    need no saved system answer, `judges` may be empty, and only the answer-key finding returns.

    Raises:
        ValueError: for fewer than two judges (unless `keys_only`), an unknown `audit` value, or
            `keys_only` without an auditor.
        BudgetExceeded: when a metered model passes its budget cap.
    """
    if keys_only:
        if auditor is None:
            raise ValueError("a key-only audit needs an auditor")
        judges, audit = {}, "all"
    elif len(judges) < 2:
        raise ValueError("Grader Audit needs at least two judges")
    if audit not in ("all", "disputed", "none"):
        raise ValueError("audit must be all, disputed, or none")
    if auditor is None:
        audit = "none"

    usable = [c for c in cases if c.references and (keys_only or c.system_answer is not None)]
    skipped = len(cases) - len(usable)
    panel = _panel_signature(judges, auditor, audit)
    done = _load_checkpoint(checkpoint, panel)
    rows = {c.id: done[c.id] for c in usable if c.id in done}
    todo = [c for c in usable if c.id not in rows]

    sink = checkpoint.open("a", encoding="utf-8") if checkpoint else None
    try:
        for i, case in enumerate(todo, start=1):
            row = Row(case.id, panel, abstained=abstained(case.system_answer or ""))
            for label, judge in judges.items():
                jr = judge.score(case.question, case.references, case.system_answer or "")
                if jr.error:
                    row.verdicts[label] = None
                    row.errors[label] = jr.error
                else:
                    row.verdicts[label] = jr.correct
            if auditor is not None and (audit == "all" or (audit == "disputed" and row.disputed)):
                row.key_label, row.key_reason, row.key_error = audit_key(auditor, case)
            rows[case.id] = row
            if sink:
                sink.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")
                sink.flush()
            if progress:
                progress(i, len(todo))
    finally:
        if sink:
            sink.close()

    ordered = [rows[c.id] for c in usable]
    if keys_only:
        assert auditor is not None
        return [_key_finding(ordered, audit, auditor, thresholds, reproduce, graded=False, skipped=skipped)], ordered
    findings = [_judge_finding(ordered, judges, thresholds, skipped, reproduce)]
    if auditor is not None and audit != "none":
        findings.append(_key_finding(ordered, audit, auditor, thresholds, reproduce))
    return findings, ordered


def _judge_finding(rows: list[Row], judges: dict[str, Judge], th: Thresholds, skipped: int, reproduce: str) -> Finding:
    labels = list(judges)
    complete = [r for r in rows if r.complete]
    failed = len(rows) - len(complete)
    n = len(complete)
    method = (
        "ProvGauge grades every saved answer with each judge in the panel ("
        + ", ".join(f"{k} = {getattr(j, 'name', k)}" for k, j in judges.items())
        + "). Accuracy per judge uses the rows every judge graded, with a 95% Wilson score "
        "interval. Pairwise agreement is Cohen's kappa over rows where the answer did not "
        "decline, because every judge marks a declined answer incorrect without grading it."
    )
    limitations = [
        f"The thresholds (spread {th.judge_spread:.2f}, kappa {th.min_kappa:.2f}) are provisional. The "
        "ProvGauge paper measures judge error rates and auditor recall on one BioASQ set; it does not "
        "calibrate these thresholds.",
        "Agreement between judges does not show that they are right: judges can share an error. "
        "The answer-key audit and human review of the queue address part of this.",
    ]
    endpoints = []
    for j in judges.values():
        p = getattr(getattr(j, "base", j), "provider", None)  # unwrap MajorityJudge
        if p is not None:
            # The adapter name alone is not the provider: openai-compat serves many vendors.
            endpoints.append((p.name, getattr(p, "base_url", None)))
    if len(endpoints) != len(set(endpoints)):
        limitations.append(
            "Two or more judges come from the same provider, so their errors are less independent."
        )
    if skipped:
        limitations.append(f"{skipped} row(s) lacked a reference answer or a system answer and were not graded.")
    if failed:
        limitations.append(
            f"{failed} row(s) had at least one judge failure and are excluded. Rerunning the same command retries them."
        )
    if n == 0:
        return Finding("Grader Audit (judge agreement)", "inconclusive", "no row was graded by every judge",
                       {"n_rows": 0, "n_failed": failed}, ["No row has a complete set of verdicts, so this run supports no conclusion."],
                       method, limitations, reproduce)

    acc = {}
    for lab in labels:
        k = sum(1 for r in complete if r.verdicts[lab])
        low, high = wilson_interval(k, n)
        acc[lab] = {"accuracy": k / n, "ci95_low": low, "ci95_high": high}
    graded = [r for r in complete if not r.abstained]
    kappas: dict[str, dict[str, Any]] = {}
    for a, b in combinations(labels, 2):
        # Complete rows hold a verdict from every judge, so bool() changes no value.
        va = [bool(r.verdicts[a]) for r in graded]
        vb = [bool(r.verdicts[b]) for r in graded]
        agree = sum(x == y for x, y in zip(va, vb, strict=True)) / len(graded) if graded else None
        kappas[f"{a} vs {b}"] = {"agreement": agree, "kappa": cohen_kappa(va, vb)}
    hi = max(labels, key=lambda lab: acc[lab]["accuracy"])
    lo = min(labels, key=lambda lab: acc[lab]["accuracy"])
    spread = acc[hi]["accuracy"] - acc[lo]["accuracy"]
    disputed = sum(r.disputed for r in complete)
    valid_k = [v["kappa"] for v in kappas.values() if v["kappa"] is not None]
    min_k = min(valid_k) if valid_k else None
    majority = sum(1 for r in complete if sum(bool(v) for v in r.verdicts.values()) * 2 > len(labels)) / n

    action = spread >= th.judge_spread or (min_k is not None and min_k < th.min_kappa)
    reading = [
        f"Across the {len(labels)} judges, accuracy on the same answers ranges from {acc[lo]['accuracy']:.0%} "
        f"({lo}) to {acc[hi]['accuracy']:.0%} ({hi}), a spread of {spread * 100:.1f} points.",
        f"The judges disagree on {disputed} of {n} rows ({disputed / n:.0%}).",
    ]
    if action:
        reading.append(
            "The evaluation's accuracy depends on the choice of judge by more than the provisional "
            "threshold. Report accuracy as a range across judges, or settle the disputed rows by "
            "human review (review_queue.jsonl) before quoting a single number."
        )
        if min_k is not None and min_k < th.min_kappa:
            pair = min(kappas, key=lambda p: kappas[p]["kappa"] if kappas[p]["kappa"] is not None else 2)
            reading.append(f"The least consistent pair is {pair} (kappa {min_k:.2f}).")
    else:
        reading.append(
            "The judges agree closely, so the evaluation's accuracy does not depend on the choice "
            "of judge. This diagnostic finds no action to take on grading."
        )
    if n < 50:
        limitations.append(f"The sample has {n} rows graded by every judge; at least 100 gives a usable interval.")
    details = [asdict(r) for r in rows]
    return Finding(
        "Grader Audit (judge agreement)",
        "action" if action else "no_action",
        f"judge spread {spread * 100:.1f} points, minimum kappa {min_k:.2f}" if min_k is not None
        else f"judge spread {spread * 100:.1f} points",
        {
            "n_rows": n,
            "n_failed": failed,
            "n_skipped": skipped,
            "n_declined_answers": n - len(graded),
            "n_disputed": disputed,
            "accuracy_by_judge": acc,
            "majority_accuracy": majority,
            "spread": spread,
            "pairwise": kappas,
            "min_kappa": min_k,
            "thresholds": {"spread": th.judge_spread, "min_kappa": th.min_kappa},
        },
        reading,
        method,
        limitations,
        reproduce,
        details,
    )


def _key_finding(rows: list[Row], audit: str, auditor: Provider, th: Thresholds, reproduce: str,
                 graded: bool = True, skipped: int = 0) -> Finding:
    """Builds the answer-key finding; with `graded` false (a key-only audit), leaves out judge-based readings."""
    audited = [r for r in rows if r.key_label is not None]
    failed = sum(1 for r in rows if r.key_error)
    n = len(audited)
    method = (
        f"An auditor model ({auditor.describe()}) reads each "
        + ("row's" if audit == "all" else "disputed row's")
        + " question, reference answers, and evidence passages when the row has them, and labels "
        "the reference OK, WRONG, AMBIGUOUS, or UNSUPPORTED. The flag rate is the share labeled "
        "anything other than OK, with a 95% Wilson score interval."
    )
    if not graded:
        method += (" This was a key-only audit: no system answers were graded. Source passages "
                   "(source_passages) are the evidence when a row has them, otherwise retrieved chunks.")
    limitations = [
        "A flag is the auditor model's judgment. The flag rate estimates the answer-key error rate "
        "only after a person reviews the flagged rows in review_queue.jsonl.",
        "Without evidence passages, the auditor relies on its own knowledge, which can share the "
        "blind spots of the judges and of the system under evaluation.",
        f"The threshold ({th.key_flag_rate:.2f}) is provisional.",
    ]
    if audit == "disputed":
        limitations.append(
            "Only rows the judges disagreed on were audited, so the flag rate describes disputed "
            "rows and is not an estimate for the whole set."
        )
    if not graded:
        limitations.append(
            "In the ProvGauge paper's measurement on BioASQ, the auditor (Claude Opus 5.5) flagged all 30 "
            "planted key errors and 1 of 54 untouched keys; on natural keys, review confirmed 8 of its 16 "
            "flags. Expect about half of the flags on a real set to need no change."
        )
        if skipped:
            limitations.append(f"{skipped} row(s) have no reference answer and were not audited.")
    if failed:
        limitations.append(f"{failed} audit call(s) failed and are excluded. Rerunning the same command retries them.")
    if n == 0:
        return Finding("Grader Audit (answer key)", "inconclusive", "no reference answer was audited",
                       {"n_audited": 0, "n_failed": failed}, ["No audit produced a label, so this run supports no conclusion."],
                       method, limitations, reproduce)
    flagged = [r for r in audited if r.key_label != "OK"]
    by_label = {lab: sum(1 for r in audited if r.key_label == lab) for lab in KEY_LABELS}
    low, high = wilson_interval(len(flagged), n)
    rate = len(flagged) / n
    # A flag can change this evaluation's score only where the panel majority graded the
    # answer incorrect: a bad key there may have marked a correct answer wrong.
    def _majority_incorrect(r: Row) -> bool:
        vals = [v for v in r.verdicts.values() if v is not None]
        return bool(vals) and sum(vals) * 2 < len(vals)

    flagged_incorrect = sum(1 for r in flagged if _majority_incorrect(r))
    disputed = [r for r in audited if r.disputed]
    flagged_disputed = sum(1 for r in disputed if r.key_label != "OK")
    action = rate >= th.key_flag_rate
    reading = [
        f"The auditor flagged {len(flagged)} of {n} reference answers ({rate:.0%}, 95% interval "
        f"{low:.0%} to {high:.0%}): " + ", ".join(f"{by_label[lab]} {lab.lower()}" for lab in KEY_LABELS[1:]) + ".",
    ]
    if graded:
        reading.append(
            f"On {flagged_incorrect} of the {len(flagged)} flagged rows, the panel majority graded the system "
            "answer incorrect. Those rows can lower the reported accuracy if the flag holds; on the "
            "other flagged rows the answer passed, so the flag did not lower the score."
        )
    if disputed:
        reading.append(
            f"Of the {len(disputed)} rows the judges disagreed on, the auditor flagged the reference "
            f"on {flagged_disputed}. On those rows, a problem in the answer key is a likely cause of "
            "the disagreement."
        )
    if action:
        reading.append(
            ("Review the flagged rows before quoting accuracy" if graded else
             "Review the flagged rows before using the set to grade a system")
            + ": a reference that is wrong or ambiguous marks correct answers as errors. "
            "review_queue.jsonl lists them with the auditor's reason."
        )
    else:
        reading.append("The auditor found few problems in the answer key. This diagnostic finds no action to take on the key.")
    metrics: dict[str, object] = {
        "n_audited": n,
        "n_failed": failed,
        "flag_rate": rate,
        "ci95_low": low,
        "ci95_high": high,
        "flags_by_label": by_label,
    }
    if graded:
        metrics.update({
            "n_flagged_graded_incorrect": flagged_incorrect,
            "n_disputed_audited": len(disputed),
            "n_disputed_flagged": flagged_disputed,
        })
    metrics.update({"audit_scope": audit if graded else "keys-only", "threshold": th.key_flag_rate})
    return Finding(
        "Grader Audit (answer key)",
        "action" if action else "no_action",
        f"{rate:.1%} of reference answers flagged",
        metrics,
        reading,
        method,
        limitations,
        reproduce,
        [{"id": r.id, "label": r.key_label, "reason": r.key_reason} for r in audited],
    )


def review_queue(cases: list[ValidationCase], rows: list[Row]) -> list[dict]:
    """Rows a person should check: judges disagreed, or the auditor flagged the reference."""
    by_id = {c.id: c for c in cases}
    out = []
    for r in rows:
        flagged = r.key_label not in (None, "OK")
        if not (r.disputed or flagged):
            continue
        c = by_id[r.id]
        out.append({
            "id": r.id,
            "why": [w for w, on in (("judges disagree", r.disputed), ("reference flagged", flagged)) if on],
            "question": c.question,
            "references": c.references,
            "system_answer": c.system_answer,
            "verdicts": r.verdicts,
            "key_label": r.key_label,
            "key_reason": r.key_reason,
            "human_reference_ok": None,
            "human_answer_correct": None,
            "human_note": "",
        })
    return out
