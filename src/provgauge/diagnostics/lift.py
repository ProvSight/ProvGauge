"""ProvGauge Lift diagnostic: does the client's retrieval beat flat retrieval at the same token budget?

For each question, ProvGauge counts the tokens of the evidence the client's system
retrieved, then builds flat baselines over the client's corpus that fit the same count:
BM25 top-ranked passages, and the same passages in document order. One reader model
answers every arm with the same prompt, and one judge grades every answer, so the arms
differ only in the evidence. Two controls run at the evidence budget: no evidence
(closed-book) and randomly chosen passages.

The comparison runs at up to three budget tiers. The evidence tier matches evidence
tokens only. The query tier adds the client's other query-time model tokens (query
rewriting, reranking, extra hops) to the baseline's evidence budget, because the flat
baseline makes no such calls. The ingest tier also adds the client's per-answer share
of indexing and memory-construction tokens. A tier without the trace fields it needs
returns `inconclusive`. When every graded question logs zero query-time model tokens, the
query tier's budgets equal the evidence tier's, so the query tier does not run: it would
repeat the evidence comparison with fresh calls and add two tests to the Holm adjustment.

Prior work runs the same comparison by hand (arXiv 2506.03989, 2607.16848, 2610.30755).
This diagnostic applies it to one client's exported logs with per-question budgets.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from ..judges import Judge
from ..providers.base import Provider
from ..report import Finding
from ..retrieval import BM25, Passage, format_evidence, pack
from ..schema import ValidationCase
from ..stats import holm, mcnemar_exact, paired_mde, paired_score_ci
from ..tokens import TokenCounter
from .regime import _shares_provider

READER_PROMPT = (
    "Answer the question using the documents below. Answer directly and concisely. "
    'If the documents do not contain the answer and you do not know it, say "I don\'t know."\n\n'
    "Documents:\n{evidence}\n\nQuestion: {question}\nAnswer:"
)
NO_DOCUMENTS = "(no documents)"

TIERS = ("evidence", "query", "ingest")
TIER_TEXT = {
    "evidence": "evidence tokens",
    "query": "query-time model tokens",
    "ingest": "query-time plus ingest tokens",
}
BASELINES = ("bm25", "doc_order")


@dataclass(frozen=True)
class Settings:
    """Decision settings. The margin and minimum sample are design choices; the paper measures error rates at these values."""

    margin: float = 0.05  # a gain smaller than this does not count as an advantage
    alpha: float = 0.05
    min_questions: int = 100
    candidates: int = 50  # passages considered per baseline before packing
    seed: int = 0

    def __post_init__(self) -> None:
        """Rejects a margin or alpha outside (0, 1) and counts below 1."""
        if not 0 < self.margin < 1 or not 0 < self.alpha < 1:
            raise ValueError("margin and alpha must lie between 0 and 1")
        if self.min_questions < 1 or self.candidates < 1:
            raise ValueError("min_questions and candidates must be at least 1")


@dataclass
class ArmRow:
    """One graded answer for one question under one evidence arm, as the checkpoint stores it."""

    key: str  # "<case id>|<arm>"
    id: str
    arm: str  # client, closed_book, random, logged, or <baseline>@<tier>
    correct: bool | None
    answer: str
    evidence_tokens: int
    budget: int
    passages: list[str]
    reason: str = ""
    error: str | None = None


def _load_checkpoint(path: Path | None) -> dict[str, ArmRow]:
    """Loads graded arms from a checkpoint, leaving out arms that failed."""
    if path is None or not path.exists():
        return {}
    done: dict[str, ArmRow] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = ArmRow(**json.loads(line))
            if row.error is None:  # failed arms run again on resume
                done[row.key] = row
    return done


def _tier_budget(case: ValidationCase, evidence: int, tier: str) -> int | None:
    t = case.trace
    if tier == "evidence":
        return evidence
    if t is None or t.aux_tokens is None:
        return None
    if tier == "query":
        return evidence + int(t.aux_tokens)
    if t.ingest_tokens is None:
        return None
    return evidence + int(t.aux_tokens) + int(t.ingest_tokens)


def _arms_for(case: ValidationCase, evidence: int, tiers: list[str]) -> list[tuple[str, int]]:
    arms = [("client", evidence), ("closed_book", 0), ("random", evidence)]
    for tier in tiers:
        budget = _tier_budget(case, evidence, tier)
        assert budget is not None
        arms += [(f"{b}@{tier}", budget) for b in BASELINES]
    if case.system_answer is not None:
        arms.append(("logged", evidence))
    return arms


class _Runner:
    def __init__(self, passages: list[Passage], model: Provider, judge: Judge, counter: TokenCounter,
                 settings: Settings) -> None:
        self.passages = passages
        self.index = BM25(passages)
        self.model, self.judge, self.counter, self.settings = model, judge, counter, settings
        self._bm25_cache: dict[str, list[int]] = {}
        self._by_doc: dict[str, list[int]] = {}
        for i, p in enumerate(passages):
            self._by_doc.setdefault(p.doc_id or "", []).append(i)

    def scope(self, case: ValidationCase) -> list[int] | None:
        """Passage indices the question may search, or None for the whole corpus."""
        if not case.corpus_scope:
            return None
        return sorted(i for d in case.corpus_scope for i in self._by_doc.get(d, []))

    def _pack(self, case: ValidationCase, order: list[int], budget: int) -> tuple[list[int], int]:
        chosen, tokens = pack([self.passages[i].text for i in order], budget,
                              estimate=self.counter.estimate, count=self.counter.count)
        return [order[c] for c in chosen], tokens

    def evidence_for(self, case: ValidationCase, arm: str, budget: int) -> tuple[list[str], list[str], int]:
        """Returns (passage ids, passage texts, exact tokens) for one arm."""
        k = self.settings.candidates
        if arm == "client":
            texts = [c.text for c in case.retrieved_chunks]
            return [c.id for c in case.retrieved_chunks], texts, budget
        if arm == "closed_book":
            return [], [], 0
        if arm == "random":
            rng = random.Random(f"{self.settings.seed}:{case.id}")
            allowed = self.scope(case)
            pool: Sequence[int] = range(len(self.passages)) if allowed is None else allowed
            order = rng.sample(pool, min(k, len(pool)))
            chosen, tokens = self._pack(case, order, budget)
        else:
            baseline = arm.split("@")[0]
            if case.id not in self._bm25_cache:
                allowed = self.scope(case)
                self._bm25_cache[case.id] = self.index.search(case.question, k, None if allowed is None else set(allowed))
            ranked = self._bm25_cache[case.id]
            chosen, tokens = self._pack(case, ranked, budget)
            if baseline == "doc_order":
                chosen = sorted(chosen, key=lambda i: self.passages[i].position)
                if chosen:
                    tokens = self.counter.count(format_evidence([self.passages[i].text for i in chosen]))
        return [self.passages[i].id for i in chosen], [self.passages[i].text for i in chosen], tokens

    def run_arm(self, case: ValidationCase, arm: str, budget: int) -> ArmRow:
        key = f"{case.id}|{arm}"
        if arm == "logged":
            answer = case.system_answer or ""
            ids, tokens = [c.id for c in case.retrieved_chunks], budget
        else:
            ids, texts, tokens = self.evidence_for(case, arm, budget)
            evidence = format_evidence(texts) if texts else NO_DOCUMENTS
            r = self.model.generate([{"role": "user", "content": READER_PROMPT.format(evidence=evidence, question=case.question)}])
            if not r.ok:
                return ArmRow(key, case.id, arm, None, "", tokens, budget, ids, error=f"model: {r.error}")
            answer = r.text
        jr = self.judge.score(case.question, case.references, answer)
        if jr.error:
            return ArmRow(key, case.id, arm, None, answer, tokens, budget, ids, error=f"judge: {jr.error}")
        return ArmRow(key, case.id, arm, jr.correct, answer, tokens, budget, ids, reason=jr.reason)


def _compare(rows: dict[str, dict[str, ArmRow]], ids: list[str], arm: str, settings: Settings) -> dict:
    # Callers pass only ids whose arms all graded, so `correct` is never None here.
    x = [bool(rows[i]["client"].correct) for i in ids]
    y = [bool(rows[i][arm].correct) for i in ids]
    n = len(ids)
    b = sum(1 for p, q in zip(x, y, strict=True) if p and not q)
    c = sum(1 for p, q in zip(x, y, strict=True) if q and not p)
    lo, hi = paired_score_ci(x, y)
    return {
        "n": n,
        "client_accuracy": sum(x) / n,
        "baseline_accuracy": sum(y) / n,
        "difference": (sum(x) - sum(y)) / n,
        "ci95_low": lo,
        "ci95_high": hi,
        "client_only_correct": b,
        "baseline_only_correct": c,
        "p_mcnemar": mcnemar_exact(b, c),
        "mde_80pct_power": paired_mde(n, (b + c) / n),
    }


def _decide(comps: dict[str, dict], n: int, tier: str, settings: Settings) -> tuple[str, str, list[str]]:
    budget = TIER_TEXT[tier]
    best = max(comps, key=lambda a: comps[a]["baseline_accuracy"])
    gap = comps[best]
    worse = [a for a, v in comps.items() if v["p_holm"] < settings.alpha and v["difference"] < 0]
    better = all(v["p_holm"] < settings.alpha and v["difference"] > 0 for v in comps.values())
    stats = (f"system {gap['client_accuracy']:.0%}, best flat baseline ({best}) {gap['baseline_accuracy']:.0%}, "
             f"difference {gap['difference']:+.1%} (95% CI {gap['ci95_low']:+.1%} to {gap['ci95_high']:+.1%})")
    if n < settings.min_questions:
        return "inconclusive", f"sample too small ({n} questions; {stats})", [
            f"At equal {budget}: {stats}.",
            f"The run graded {n} questions in this tier, below the minimum of {settings.min_questions}. "
            "The numbers are shown for reference; a larger sample is needed before acting on them.",
        ]
    if worse:
        names = ", ".join(worse)
        return "action", f"flat retrieval beats the system at equal {budget}", [
            f"At equal {budget}: {stats}.",
            f"The flat baseline ({names}) answered significantly more questions correctly than the client's "
            "retrieval (Holm-adjusted McNemar test). The client's retrieval pipeline lowers accuracy compared "
            "with plain BM25 at the same budget.",
            "Before keeping the current pipeline, compare its other benefits (latency, access control, "
            "freshness) against this accuracy loss, or replace its ranking stage with the baseline.",
        ]
    if better:
        return "no_action", f"the system beats flat retrieval at equal {budget}", [
            f"At equal {budget}: {stats}.",
            "The client's retrieval answered significantly more questions correctly than every flat baseline "
            "(Holm-adjusted McNemar tests). This diagnostic finds no action to take at this budget.",
        ]
    # Equivalence needs the bound against every baseline. Testing only the baseline that scored
    # highest in the sample picks the comparison most favorable to equivalence after seeing the
    # data: on the paper's grid, on replicates whose true gain over some baseline reached the
    # margin, that rule returned "no advantage" in 4.3% of replicates and this rule in 0.9%.
    if all(v["ci95_high"] < settings.margin for v in comps.values()):
        return "action", f"no measurable advantage over flat retrieval at equal {budget}", [
            f"At equal {budget}: {stats}.",
            f"Against every flat baseline, the upper end of the interval is below the {settings.margin:.0%} "
            "margin, so any accuracy gain the client's retrieval has over flat retrieval at this budget is "
            "smaller than the margin.",
            "The extra retrieval machinery does not buy measurable accuracy here. Any case for it rests on "
            "other properties (latency, access control, freshness).",
        ]
    return "inconclusive", f"difference not resolved ({stats})", [
        f"At equal {budget}: {stats}.",
        *_unresolved_reading(comps, settings),
        f"The smallest difference this sample detects at 80% power is about {gap['mde_80pct_power']:.0%}.",
    ]


def _unresolved_reading(comps: dict[str, dict], settings: Settings) -> list[str]:
    """Explains, baseline by baseline, why neither a loss, a win, nor equivalence was established."""
    out = []
    below = [a for a, v in comps.items() if v["ci95_high"] < 0]
    if below:
        out.append(
            f"The 95% interval against {' and '.join(below)} lies below zero, but the Holm-adjusted McNemar "
            "test, which decides a loss, does not reach significance ("
            + ", ".join(f"{a}: p = {comps[a]['p_holm']:.3f}" for a in below)
            + "), so this diagnostic does not report that flat retrieval beats the system."
        )
    wide = [a for a, v in comps.items() if v["ci95_high"] >= settings.margin]
    out.append(
        f"Against {' and '.join(wide)}, the interval reaches a gain of at least the {settings.margin:.0%} margin"
        + (" and includes no difference" if any(comps[a]["ci95_low"] <= 0 for a in wide) else "")
        + ", so this sample cannot say whether the client's retrieval beats flat retrieval."
    )
    above = [a for a in wide if comps[a]["ci95_low"] > 0 and comps[a]["p_holm"] >= settings.alpha]
    if above:
        out.append(
            f"The 95% interval against {' and '.join(above)} lies above zero, but the Holm-adjusted McNemar "
            "test, which decides a win, does not reach significance ("
            + ", ".join(f"{a}: p = {comps[a]['p_holm']:.3f}" for a in above) + ")."
        )
    return out


def run_lift(
    cases: list[ValidationCase],
    passages: list[Passage],
    *,
    model: Provider,
    judge: Judge,
    settings: Settings = Settings(),
    checkpoint: Path | None = None,
    reproduce: str = "",
    progress: Callable[[int, int], None] | None = None,
) -> list[Finding]:
    """Compares the client's evidence with flat baselines at matched token budgets.

    For each graded case, `model` answers from the client's retrieved chunks and from each
    baseline packed to the same budget, plus closed-book and random-passage controls; `judge`
    grades every answer. Returns one finding per budget tier the cases support.

    Raises:
        BudgetExceeded: when a metered model passes its budget cap.
        ProviderConfigError: when a model call fails for a reason retrying cannot fix.
    """
    graded = [c for c in cases if c.references]
    skipped = len(cases) - len(graded)
    counter = TokenCounter(model)
    runner = _Runner(passages, model, judge, counter, settings)
    done = _load_checkpoint(checkpoint)
    rows: dict[str, dict[str, ArmRow]] = {}
    # A tier runs only when every graded row carries its trace fields; otherwise its baseline
    # calls would cost money for a comparison that cannot be completed.
    tier_missing = {t: sum(1 for c in graded if _tier_budget(c, 0, t) is None) for t in TIERS}
    tiers = [t for t in TIERS if graded and tier_missing[t] == 0]
    # With zero query-time model tokens on every question, the query tier repeats the evidence
    # tier at the same budgets; it would only cost calls and weaken the Holm adjustment.
    query_same_as_evidence = "query" in tiers and all(c.trace is not None and c.trace.aux_tokens == 0 for c in graded)
    if query_same_as_evidence:
        tiers.remove("query")

    sink = checkpoint.open("a", encoding="utf-8") if checkpoint else None
    try:
        for i, case in enumerate(graded, start=1):
            prior = done.get(f"{case.id}|client")
            texts = [c.text for c in case.retrieved_chunks]
            evidence = prior.budget if prior else (counter.count(format_evidence(texts)) if texts else 0)
            rows[case.id] = {}
            for arm, budget in _arms_for(case, evidence, tiers):
                row = done.get(f"{case.id}|{arm}")
                if row is None:
                    row = runner.run_arm(case, arm, budget)
                    if sink:
                        sink.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")
                        sink.flush()
                rows[case.id][arm] = row
            if progress:
                progress(i, len(graded))
    finally:
        if sink:
            sink.close()

    # Paired comparisons for every tier that has data, Holm-adjusted together.
    tier_ids: dict[str, list[str]] = {}
    tier_errors: dict[str, int] = {t: 0 for t in TIERS}
    comps: dict[str, dict[str, dict]] = {}
    for tier in TIERS:
        tier_ids[tier] = []
        if tier not in tiers:
            continue
        arms = ["client"] + [f"{b}@{tier}" for b in BASELINES]
        ok = [c.id for c in graded if all(rows[c.id][a].error is None for a in arms)]
        tier_errors[tier] = len(graded) - len(ok)
        tier_ids[tier] = ok
        if ok:
            comps[tier] = {f"{b}@{tier}": _compare(rows, ok, f"{b}@{tier}", settings) for b in BASELINES}
    flat = [(t, a) for t in comps for a in comps[t]]
    for (t, a), p in zip(flat, holm([comps[t][a]["p_mcnemar"] for t, a in flat]), strict=True):
        comps[t][a]["p_holm"] = p

    # Controls and reader fidelity, over questions where the client arm graded.
    def accuracy(arm: str) -> tuple[float | None, int]:
        ok = [r[arm] for r in rows.values() if arm in r and r[arm].error is None and r["client"].error is None]
        return (sum(1 for r in ok if r.correct) / len(ok), len(ok)) if ok else (None, 0)

    arm_table = {}
    for arm in ["client", "closed_book", "random"] + [f"{b}@{t}" for t in TIERS for b in BASELINES] + ["logged"]:
        acc, n = accuracy(arm)
        if n:
            toks = [r[arm].evidence_tokens for r in rows.values() if arm in r and r[arm].error is None]
            arm_table[arm] = {"accuracy": acc, "n": n, "mean_evidence_tokens": sum(toks) / len(toks)}

    budgets = [r["client"].budget for r in rows.values() if "client" in r]
    base_ev = [r["bm25@evidence"] for r in rows.values() if r.get("bm25@evidence") and r["bm25@evidence"].budget > 0
               and r["bm25@evidence"].error is None]
    utilization = (sum(r.evidence_tokens / r.budget for r in base_ev) / len(base_ev)) if base_ev else None
    needs = [i for i, r in rows.items() if r.get("closed_book") and r["closed_book"].error is None
             and r["closed_book"].correct is False and i in tier_ids["evidence"]]
    logged_pairs = [r for r in rows.values() if "logged" in r and r["logged"].error is None and r["client"].error is None]
    fidelity = (sum(1 for r in logged_pairs if r["logged"].correct == r["client"].correct) / len(logged_pairs)
                if logged_pairs else None)

    method = (
        "For each question, ProvGauge counts the tokens of the client's logged evidence with "
        f"{'the reader model token-count endpoint' if counter.method == 'exact' else 'a character-length estimate'}. "
        "It ranks the client's corpus with BM25 against the question, then packs whole top-ranked passages "
        "until the evidence block reaches the question's budget (bm25), and also sends the same passages in "
        "corpus order (doc_order). The reader model answers every arm with one shared prompt and evidence "
        f"format, and the {getattr(judge, 'name', 'configured')} judge grades every answer. Each tier compares "
        "the client arm with each baseline on the same questions: an exact McNemar test (Holm-adjusted across "
        "all comparisons in the run) and a paired 95% score interval (Tango) on the accuracy difference. Controls "
        "at the evidence budget: no documents (closed_book) and randomly chosen passages (random)."
    )
    limitations = [
        f"The margin ({settings.margin:.0%}) and minimum sample ({settings.min_questions} questions) are design "
        "choices. Error rates at these settings, measured on planted clients with two corpora and two readers, "
        "are in the ProvGauge paper (see experiments/README.md); they apply to effects built that way.",
        f"One reader model answers every arm ({model.describe()}). The client's production reader and prompt "
        "may respond to the same evidence differently.",
        "BM25 has no stemming or stop list, and no dense baseline runs yet. A stronger flat baseline can only "
        "narrow the client's lead, so the client's advantage measured here is an upper bound.",
        "Accuracy is the only outcome measured. Latency, freshness, and access control lie outside this check.",
        "The document-order baseline treats corpus line order as the order of passages in their documents.",
    ]
    n_scoped = sum(1 for c in graded if c.corpus_scope)
    if n_scoped:
        method += (f" For the {n_scoped} question(s) that give a corpus_scope, the baselines and the random "
                   "control search only the listed documents (for example, one user's own memory).")
    if counter.method != "exact":
        limitations.append(
            "The reader's provider offers no token-count endpoint, so budgets use a character-length estimate "
            "(about 4 characters per token). Both arms use the same estimate, so the match holds in characters; "
            "the token figures are approximate."
        )
    if counter.fallbacks:
        limitations.append(f"{counter.fallbacks} token count(s) failed and used the character estimate instead.")
    if _shares_provider(model, judge):
        limitations.append("The judge and the reader come from the same provider. A judge from a different "
                           "provider removes shared bias.")
    if skipped:
        limitations.append(f"{skipped} case(s) had no reference answer and were not graded.")

    metrics_common = {
        "token_count_method": counter.method,
        "mean_client_evidence_tokens": (sum(budgets) / len(budgets)) if budgets else 0.0,
        "bm25_budget_utilization": utilization,
        "n_zero_budget": sum(1 for b in budgets if b == 0),
        "arms": arm_table,
    }
    if fidelity is not None:
        metrics_common["logged_vs_reread_grade_agreement"] = fidelity
    details = [asdict(r) for case_rows in rows.values() for r in case_rows.values()]

    findings: list[Finding] = []
    for tier in TIERS:
        if tier == "query" and query_same_as_evidence:
            continue  # the evidence finding states why this tier did not run
        name = f"Lift ({TIER_TEXT[tier]})"
        lims = list(limitations)
        if tier_errors[tier]:
            lims.append(f"{tier_errors[tier]} question(s) had a failed call in this tier and are excluded from its "
                        "comparison. Rerunning the same command retries them.")
        if tier not in comps:
            if tier_missing[tier]:
                fields = ["aux_tokens"] + (["ingest_tokens"] if tier == "ingest" else [])
                absent = [f for f in fields if any(getattr(c.trace, f, None) is None for c in graded)]
                need = " and ".join(f"trace.{f}" for f in absent)
                reading = [f"{tier_missing[tier]} of {len(graded)} rows lack {need}, so this tier cannot set a "
                           "matched budget. Export the per-call token counts for every row to run it."]
                headline = f"no budget for this tier ({need} missing)"
            else:
                reading = ["No question produced gradable answers in every arm of this tier."]
                headline = "no question could be graded"
            # The evidence finding carries the per-arm rows even when no comparison ran, so the
            # per-question log and `provgauge compare` can read them from the report.
            findings.append(Finding(name, "inconclusive", headline, {"n_graded": len(tier_ids[tier])},
                                    reading, method, lims, reproduce, details if tier == "evidence" else []))
            continue
        n = len(tier_ids[tier])
        status, headline, reading = _decide(comps[tier], n, tier, settings)
        metrics = {"n_graded": n, "n_errors": tier_errors[tier], "comparisons": comps[tier]}
        if tier == "evidence":
            metrics.update(metrics_common)
            reading += _control_reading(arm_table, needs, rows, fidelity)
            if query_same_as_evidence:
                metrics["query_tier"] = "not run: zero query-time model tokens on every question"
                reading.append("The client logged no query-time model tokens on any question, so the query "
                               "tier's budgets equal this tier's; ProvGauge did not run it, and the Holm "
                               "adjustment covers the remaining comparisons.")
            findings.append(Finding(name, status, headline, metrics, reading, method, lims, reproduce, details))
        else:
            findings.append(Finding(name, status, headline, metrics, reading, method, lims, reproduce))
    return findings


OUTCOMES = ("client_only", "baseline_only", "both", "neither", "not_graded")


def question_log(cases: list[ValidationCase], findings: list[Finding]) -> list[dict]:
    """One row per graded question: the grade, answer, and passages of every arm.

    `outcome_vs_bm25` compares the client arm with BM25 at the evidence budget: client_only,
    baseline_only, both, neither, or not_graded when either arm had a failed call.
    `closed_book_correct` is true when the reader answered correctly with no documents.
    """
    details = next((f.details for f in findings if f.diagnostic == f"Lift ({TIER_TEXT['evidence']})"), [])
    by_id: dict[str, dict[str, dict]] = {}
    for d in details:
        by_id.setdefault(d["id"], {})[d["arm"]] = d
    out = []
    for case in cases:
        arms = by_id.get(case.id, {})
        if not arms:
            continue

        def grade(arm: str, arms: dict[str, dict] = arms) -> bool | None:
            row = arms.get(arm)
            return None if row is None or row["error"] else row["correct"]

        client, bm25 = grade("client"), grade("bm25@evidence")
        if client is None or bm25 is None:
            outcome = "not_graded"
        elif client and bm25:
            outcome = "both"
        elif client:
            outcome = "client_only"
        else:
            outcome = "baseline_only" if bm25 else "neither"
        out.append({
            "id": case.id,
            "question": case.question,
            "references": case.references,
            "outcome_vs_bm25": outcome,
            "closed_book_correct": grade("closed_book"),
            "correct": {a: grade(a) for a in arms},
            "answers": {a: r["answer"] for a, r in arms.items()},
            "evidence_tokens": {a: r["evidence_tokens"] for a, r in arms.items()},
            "passages": {a: r["passages"] for a, r in arms.items()},
            "errors": {a: r["error"] for a, r in arms.items() if r["error"]},
        })
    return out


def _control_reading(arm_table: dict, needs: list[str], rows: dict, fidelity: float | None) -> list[str]:
    out = []
    client, closed, rand = (arm_table.get(a, {}).get("accuracy") for a in ("client", "closed_book", "random"))
    if client is not None and closed is not None:
        out.append(f"Controls: with no documents the reader scored {closed:.0%}; with random passages at the same "
                   f"budget, {rand:.0%}; with the client's evidence, {client:.0%}.")
        if closed >= client:
            out.append("The client's evidence does not raise accuracy above the no-documents control.")
        if closed >= 0.5:
            out.append("The reader answers at least half of these questions without documents, so retrieval "
                       "differences move accuracy on fewer questions. Run the regime diagnostic on this set.")
    if needs:
        c = sum(1 for i in needs if rows[i]["client"].correct)
        b = sum(1 for i in needs if rows[i]["bm25@evidence"].correct)
        out.append(f"On the {len(needs)} questions the reader missed without documents, the client's evidence "
                   f"scored {c / len(needs):.0%} and BM25 {b / len(needs):.0%} (descriptive; no test).")
    if fidelity is not None and fidelity < 0.8:
        out.append(f"The grades of the logged production answers agree with the re-read client arm on only "
                   f"{fidelity:.0%} of questions, so this run's reader differs from production and the comparison "
                   "may not transfer to the production system.")
    return out
