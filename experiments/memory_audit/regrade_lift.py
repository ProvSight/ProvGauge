#!/usr/bin/env python3
"""Regrade the saved answers of a Lift run with a second judge and a tie-breaking judge.

The Grader Audit of the Mem0 run found that Claude Haiku 5.5, the judge of the Lift run,
marked 29 of Mem0's 120 answers incorrect that gpt-5-mini marked correct, and that most of
those answers match the reference answer. This script grades the Lift run's saved answers
again without new reader calls:

1. gpt-5-mini grades every answer that the Lift judge graded, with ProvGauge's LLM judge
   prompt. Answers that the abstention rule marked as declines stay incorrect and get no call.
2. Where gpt-5-mini and the Lift judge disagree, Claude Opus 5.5 grades the answer with the
   same prompt, and the final grade is the majority of the three judges.

The script then recomputes the Lift comparisons for three grade sets (the Lift judge alone,
gpt-5-mini alone, and the majority) at the evidence and ingest tiers. The query tier is
left out when no case logged query-time tokens, because its budgets then equal the evidence
tier's; Holm's adjustment covers the remaining comparisons. The report also gives judge
agreement by arm, which shows whether the Lift judge's strictness falls unevenly on Mem0 and
the baselines, and accuracy by LoCoMo question category.

Usage (from the ProvGauge root; keys in the environment):
  uv run python experiments/memory_audit/regrade_lift.py --lift results/mem0_lift \
    --cases results/mem0/cases_mem0.jsonl --out results/mem0_regrade --budget-usd 4
Pass --dry-run to use ProvGauge's mock provider in place of both models. Rerunning resumes
from regrade.checkpoint.jsonl in the output folder. The output folder also receives
lift.checkpoint.jsonl with the majority grades, which experiments/lift/score_grid.py reads.
"""

import argparse
import json
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import provgauge.diagnostics.lift as bm
from provgauge.cost import BudgetExceeded, CostGuard, MeteredProvider, make_price, resume_spend, save_spend
from provgauge.ingest import load_cases
from provgauge.judges import LLMJudge
from provgauge.providers import make_provider
from provgauge.stats import holm

CATEGORY = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}
SCHEMES = ("lift_judge", "gpt", "majority")
CHECKPOINTS = ("lift.checkpoint.jsonl", "budget_match.checkpoint.jsonl")  # the second is the pre-rename name


def judge(kind: str, model: str, guard: CostGuard, dry: bool, **kw: Any) -> LLMJudge:
    """Build an LLM judge whose calls count against `guard`."""
    inner = make_provider("mock", model=f"mock-{model}") if dry else make_provider(kind, model=model, **kw)
    # A reasoning model can spend a small reply budget on reasoning and return no text.
    return LLMJudge(MeteredProvider(inner, guard), max_tokens=kw.get("max_tokens", 2048))


def kappa(a: list[bool], b: list[bool]) -> float | None:
    """Cohen's kappa for two lists of binary grades."""
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def grade_all(todo: list[bm.ArmRow], refs: dict, questions: dict, gpt: LLMJudge, tie: LLMJudge,
              ck_path: Path, workers: int) -> tuple[dict[str, dict], str | None]:
    """Grade rows not yet in the checkpoint; return all checkpoint records and any stop reason."""
    done = {}
    if ck_path.exists():
        for line in ck_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["key"]] = rec
    pending = [r for r in todo if r.key not in done]
    lock = threading.Lock()
    stop: list[str] = []

    def work(r: bm.ArmRow) -> None:
        if stop:
            return
        try:
            g = gpt.score(questions[r.id], refs[r.id], r.answer)
            if g.error:
                return  # graded again on the next run
            rec = {"key": r.key, "id": r.id, "arm": r.arm, "lift_judge": bool(r.correct), "gpt": g.correct}
            if g.correct != bool(r.correct):
                t = tie.score(questions[r.id], refs[r.id], r.answer)
                if t.error:
                    return
                rec["opus"] = t.correct
        except BudgetExceeded as exc:
            stop.append(str(exc))
            return
        with lock, ck_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
            done[r.key] = rec

    print(f"[regrade] {len(done)} answers already regraded; {len(pending)} to grade")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work, pending))
    return done, (stop[0] if stop else None)


def final_grade(rec: dict, scheme: str) -> bool:
    """Return one answer's grade under a scheme: the Lift judge, gpt-5-mini, or the majority of three."""
    if scheme == "lift_judge":
        return rec["lift_judge"]
    if scheme == "gpt":
        return rec["gpt"]
    return rec["gpt"] if rec["gpt"] == rec["lift_judge"] else rec["opus"]


def score(rows: dict[str, dict[str, bm.ArmRow]], regraded: dict[str, dict], scheme: str, tiers: list[str],
          settings: bm.Settings, category: dict[str, int]) -> dict:
    """Recompute Lift's comparisons and arm accuracies under one grade scheme."""
    graded = {i: {a: (replace(r, correct=final_grade(regraded[r.key], scheme)) if r.key in regraded else r)
                  for a, r in arms.items()} for i, arms in rows.items()}
    ids = sorted(graded)
    comps = {t: {f"{b}@{t}": bm._compare(graded, ids, f"{b}@{t}", settings) for b in bm.BASELINES} for t in tiers}
    flat = [(t, a) for t in comps for a in comps[t]]
    for (t, a), p in zip(flat, holm([comps[t][a]["p_mcnemar"] for t, a in flat]), strict=True):
        comps[t][a]["p_holm"] = p
    verdicts = {t: bm._decide(comps[t], len(ids), t, settings)[1] for t in tiers}
    arms = sorted({a for r in graded.values() for a in r})
    accuracy = {a: sum(bool(graded[i][a].correct) for i in ids) / len(ids) for a in arms}
    by_cat: dict[str, dict[str, float]] = {}
    for c in sorted(set(category.values())):
        sub = [i for i in ids if category[i] == c]
        by_cat[f"{CATEGORY.get(c, c)} (n={len(sub)})"] = {
            a: round(sum(bool(graded[i][a].correct) for i in sub) / len(sub), 3) for a in arms}
    return {"verdicts": verdicts, "comparisons": comps, "accuracy": accuracy, "accuracy_by_category": by_cat}


def agreement(regraded: dict[str, dict]) -> dict:
    """Judge agreement overall and by arm, with the direction of each disagreement."""
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for rec in regraded.values():
        by_arm[rec["arm"]].append(rec)
    out = {}
    for arm, recs in [*sorted(by_arm.items()), ("all", list(regraded.values()))]:
        a = [r["lift_judge"] for r in recs]
        b = [r["gpt"] for r in recs]
        split = [r for r in recs if r["lift_judge"] != r["gpt"]]
        out[arm] = {
            "graded": len(recs),
            "lift_judge_correct": sum(a),
            "gpt_correct": sum(b),
            "kappa": None if (k := kappa(a, b)) is None else round(k, 3),
            "lift_judge_no_gpt_yes": sum(1 for r in split if r["gpt"]),
            "lift_judge_yes_gpt_no": sum(1 for r in split if not r["gpt"]),
            "opus_sided_with_gpt": sum(1 for r in split if r.get("opus") == r["gpt"]),
        }
    return out


def write_md(path: Path, report: dict) -> None:
    """Write a short Markdown summary of the regrade."""
    lines = ["# Lift regrade", "",
             f"Lift judge: {report['lift_judge_model']}. Second judge: {report['second_judge']}. "
             f"Tie-break: {report['tie_break']}. Tiers compared: {', '.join(report['tiers'])}; "
             f"Holm over {report['holm_family']} comparisons. Spend ${report['spend_usd']:.2f}.", "",
             "## Verdicts by grade set", "", "| Grade set | " + " | ".join(report["tiers"]) + " |",
             "|---|" + "---|" * len(report["tiers"])]
    for s in SCHEMES:
        lines.append(f"| {s} | " + " | ".join(report["schemes"][s]["verdicts"][t] for t in report["tiers"]) + " |")
    lines += ["", "## Comparisons by grade set", "",
              "| Grade set | Baseline | Client | Baseline acc. | Difference | 95% CI | Discordant | p | p (Holm) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for s in SCHEMES:
        for comps in report["schemes"][s]["comparisons"].values():
            for a, v in comps.items():
                lines.append(
                    f"| {s} | {a} | {v['client_accuracy']:.1%} | {v['baseline_accuracy']:.1%} | "
                    f"{v['difference']:+.1%} | {v['ci95_low']:+.1%} to {v['ci95_high']:+.1%} | "
                    f"{v['client_only_correct']}/{v['baseline_only_correct']} | {v['p_mcnemar']:.3f} | "
                    f"{v['p_holm']:.3f} |")
    lines += ["", "## Judge agreement by arm", "",
              f"| Arm | Graded | Lift judge correct | {report['second_judge']} correct | Kappa | "
              "Lift no, second yes | Lift yes, second no | Opus sided with second |",
              "|---|---|---|---|---|---|---|---|"]
    for arm, v in report["agreement"].items():
        lines.append(f"| {arm} | {v['graded']} | {v['lift_judge_correct']} | {v['gpt_correct']} | {v['kappa']} | "
                     f"{v['lift_judge_no_gpt_yes']} | {v['lift_judge_yes_gpt_no']} | {v['opus_sided_with_gpt']} |")
    lines += ["", "## Accuracy by arm and question category (majority grades)", ""]
    cats = report["schemes"]["majority"]["accuracy_by_category"]
    arms = list(report["schemes"]["majority"]["accuracy"])
    lines += ["| Arm | All | " + " | ".join(cats) + " |", "|---|---|" + "---|" * len(cats)]
    for a in arms:
        lines.append(f"| {a} | {report['schemes']['majority']['accuracy'][a]:.1%} | "
                     + " | ".join(f"{cats[c][a]:.1%}" for c in cats) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Parse arguments, regrade, score, and write the report."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lift", type=Path, required=True, help="Lift output folder")
    ap.add_argument("--cases", type=Path, required=True, help="the cases file the Lift run read")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--budget-usd", type=float, required=True)
    ap.add_argument("--candidates", type=int, default=700, help="the Lift run's --candidates (recorded only)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="mock judges; no API calls")
    ap.add_argument("--second-model", default="gpt-5-mini",
                    help="OpenAI model for the second judge (default gpt-5-mini, which the paper's runs used; "
                         "OpenAI retired it in December 2026)")
    ap.add_argument("--second-price", type=float, nargs=2, default=[0.25, 2.00], metavar=("IN", "OUT"),
                    help="USD per 1M tokens of the second judge")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cases = {c.id: c for c in load_cases(args.cases)}
    refs = {i: c.references for i, c in cases.items()}
    questions = {i: c.question for i, c in cases.items()}
    category = {i: int(c.raw.get("category", 0)) for i, c in cases.items()}
    rows: dict[str, dict[str, bm.ArmRow]] = {}
    ck = next((args.lift / n for n in CHECKPOINTS if (args.lift / n).exists()), None)
    if ck is None:
        raise SystemExit(f"no Lift checkpoint in {args.lift}")
    for r in bm._load_checkpoint(ck).values():
        rows.setdefault(r.id, {})[r.arm] = r
    missing = [i for i in rows if len(rows[i]) != len(next(iter(rows.values())))]
    if missing:
        raise SystemExit(f"{len(missing)} questions lack some arms in the Lift checkpoint; rerun Lift first")
    any_query = any(c.trace and c.trace.aux_tokens for c in cases.values())
    present = {a.split("@")[1] for arms in rows.values() for a in arms if "@" in a}
    tiers = [t for t in bm.TIERS if t in present and (t != "query" or any_query)]
    if not any_query:  # the query tier repeats the evidence tier's budgets, so its arms are left out
        rows = {i: {a: r for a, r in arms.items() if not a.endswith("@query")} for i, arms in rows.items()}
    todo = [r for arms in rows.values() for r in arms.values() if r.reason.startswith("judge")]

    guard = CostGuard(args.budget_usd, dict([make_price(args.second_model, list(args.second_price))]))
    session = resume_spend(guard, args.out)
    # The checkpoint and the schemes keep the key "gpt" for the second judge, whichever model it is.
    gpt = judge("openai-compat", args.second_model, guard, args.dry_run, base_url="https://api.openai.com/v1",
                api_key_env="OPENAI_API_KEY", max_tokens=8192, max_tokens_param="max_completion_tokens")
    tie = judge("anthropic", "claude-opus-5-5", guard, args.dry_run, api_key_env="ANTHROPIC_API_KEY")
    try:
        regraded, stop = grade_all(todo, refs, questions, gpt, tie, args.out / "regrade.checkpoint.jsonl",
                                   args.workers)
    finally:
        save_spend(guard, args.out, session)
    if stop or len(regraded) < len(todo):
        raise SystemExit(f"[regrade] {len(regraded)} of {len(todo)} answers regraded "
                         f"({stop or 'some judge calls failed'}); rerun to resume")

    # The majority grades in Lift's checkpoint format, so experiments/lift/score_grid.py can
    # rescore the run (pass the output folder as a --cell pattern).
    with (args.out / "lift.checkpoint.jsonl").open("w", encoding="utf-8") as fh:
        for arms in rows.values():
            for r in arms.values():
                if r.key in regraded:
                    r = replace(r, correct=final_grade(regraded[r.key], "majority"),
                                reason=f"regrade: majority ({r.reason})")
                fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
    settings = bm.Settings(candidates=args.candidates)
    report = {
        "lift_judge_model": "claude-haiku-5-5 (from the Lift run)",
        "second_judge": args.second_model,
        "tie_break": "claude-opus-5-5 on disagreements; final grade is the majority of three",
        "tiers": tiers,
        "holm_family": len(tiers) * len(bm.BASELINES),
        "answers_regraded": len(regraded),
        "declines_kept_incorrect": sum(1 for a in rows.values() for r in a.values() if r.reason == "abstained"),
        "spend_usd": guard.spent,
        "agreement": agreement(regraded),
        "schemes": {s: score(rows, regraded, s, tiers, settings, category) for s in SCHEMES},
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    write_md(args.out / "report.md", report)
    for s in SCHEMES:
        print(f"[regrade] {s}: " + "; ".join(f"{t}: {v}" for t, v in report["schemes"][s]["verdicts"].items()))
    print(f"[regrade] spend ${guard.spent:.2f}; report in {args.out}/report.md")


if __name__ == "__main__":
    main()
