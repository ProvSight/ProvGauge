#!/usr/bin/env python3
"""Tests whether a strict judge from another provider penalizes Mem0's answers as Claude Haiku 5.5 did.

The Mem0 audit found that Haiku, the Lift judge, rejected correct answers more often when
they came from Mem0's memories, so the shared judge lowered Mem0's measured lead. That
finding rests on one judge. This script runs two stages with no reader calls.

Stage 1 (screen). Each candidate judge from a provider other than Anthropic grades the 100
saved BioASQ answers of the Grader Audit run with ProvGauge's LLM judge prompt. Against the
reviewed labels, a strict error is a correct answer that the judge marks incorrect. On the
same answers, Haiku made 12 strict errors, GPT-5-mini 4, and Gemini 3.8 Flash 2. A
candidate counts as strict when it makes at least `--min-strict` strict errors (default 8,
between GPT-5-mini's 4 and Haiku's 12). The strict candidate with the most strict errors is
selected; ties go to the earlier candidate in the file. If no candidate is strict, the
script stops after stage 1 and reports that result.

Stage 2 (Mem0). The selected judge grades every Mem0 Lift answer that Haiku graded (the
answers that the regrade covered). The report compares the selected judge with Haiku and
with the majority grades of the regrade:
- for each arm, the share of the majority-accepted answers that each judge rejects;
- the Lift comparisons and verdicts with the selected judge's grades alone.

The criterion for replication, fixed before the run: at the evidence tier, the selected
judge rejects a larger share of Mem0's majority-accepted answers than of each baseline's,
and Mem0's difference against each evidence-tier baseline under the selected judge alone
is at least 5 points below the difference under the majority grades. The report states
whether the criterion holds; the paper reports the result either way.

The candidate file is a JSON list of judges in the panel format:
  {"label": ..., "provider": "openai-compat", "model": ..., "base_url": ...,
   "api_key_env": ..., "max_tokens": 2048, "max_tokens_param": ..., "price": [in, out]}
Every candidate needs a price (dollars per million input and output tokens), because the
spending cap counts only priced calls; an upper-bound price keeps the cap conservative. A
candidate whose model or key the provider rejects is reported as unavailable and skipped.

Usage (from the ProvGauge root; keys in the environment):
  uv run python experiments/memory_audit/strict_judge_check.py --candidates C.json \\
    --bioasq-answers runs/live-2026-11-20/bioasq_saved_answers.jsonl \\
    --bioasq-labels runs/preprint/bioasq_labels.jsonl \\
    --lift runs/mem0-2026-12-06/all_lift --cases runs/mem0-2026-12-06/all/cases_mem0.jsonl \\
    --regrade runs/mem0-2026-12-06/all_regrade --out OUT --budget-usd 5
Rerunning resumes from the checkpoints in the output folder. --dry-run uses mock judges.
"""

import argparse
import json
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from regrade_lift import CHECKPOINTS, final_grade, score  # same folder

import provgauge.diagnostics.lift as bm
from provgauge.cost import BudgetExceeded, CostGuard, MeteredProvider, make_price, resume_spend, save_spend
from provgauge.ingest import load_cases
from provgauge.judges import LLMJudge
from provgauge.providers import ProviderConfigError, make_provider
from provgauge.stats import wilson_interval

PRIOR_STRICT = {"claude-haiku-5-5": 12, "gpt-5-mini": 4, "google/gemini-3.8-flash": 2}


def load_jsonl(path: Path) -> list[dict]:
    """Returns the records of a JSONL file."""
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def build_judge(c: dict, guard: CostGuard, dry: bool) -> LLMJudge:
    """Builds the candidate's judge with its calls counted against `guard`."""
    if dry:
        return LLMJudge(MeteredProvider(make_provider("mock", model=f"mock-{c['label']}"), guard))
    kw = {k: c[k] for k in ("base_url", "api_key_env", "max_tokens", "max_tokens_param") if k in c}
    return LLMJudge(MeteredProvider(make_provider(c["provider"], model=c["model"], **kw), guard),
                    max_tokens=c.get("max_tokens", 2048))


def run_graded(items: list[tuple[str, str, list[str], str]], judge: LLMJudge, label: str, ck: Path,
               workers: int) -> tuple[dict[str, bool], str | None]:
    """Grades (key, question, references, answer) items not yet in `ck`; returns grades and any stop reason."""
    done: dict[str, bool] = {}
    if ck.exists():
        for rec in load_jsonl(ck):
            if rec["label"] == label:
                done[rec["key"]] = rec["correct"]
    lock = threading.Lock()
    stop: list[str] = []

    def work(item: tuple[str, str, list[str], str]) -> None:
        key, q, refs, ans = item
        if stop:
            return
        try:
            g = judge.score(q, refs, ans)
        except (BudgetExceeded, ProviderConfigError) as exc:
            stop.append(f"{type(exc).__name__}: {exc}")
            return
        if g.error:
            return  # graded again on the next run
        with lock, ck.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"label": label, "key": key, "correct": g.correct, "reason": g.reason}) + "\n")
            done[key] = g.correct

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work, [i for i in items if i[0] not in done]))
    return done, (stop[0] if stop else None)


def rate(k: int, n: int) -> dict[str, Any]:
    """Returns a count, its share, and the Wilson 95% interval."""
    if not n:
        return {"k": k, "n": n, "share": None, "ci95": None}
    lo, hi = wilson_interval(k, n)
    return {"k": k, "n": n, "share": round(k / n, 3), "ci95": [round(lo, 3), round(hi, 3)]}


def screen(args: argparse.Namespace, cands: list[dict], guard: CostGuard) -> dict:
    """Stage 1: grades the BioASQ answers with each candidate and counts strict and lenient errors."""
    answers = load_jsonl(args.bioasq_answers)
    labels = {r["id"]: r["answer_correct"] for r in load_jsonl(args.bioasq_labels)}
    items = [(r["id"], r["question"], r["answer"] if isinstance(r["answer"], list) else [r["answer"]],
              r["system_answer"]) for r in answers if r["id"] in labels]
    out: dict[str, Any] = {"n": len(items), "labeled_correct": sum(labels[i[0]] for i in items),
                           "min_strict": args.min_strict, "prior_strict_errors": PRIOR_STRICT, "candidates": {}}
    for c in cands:
        try:
            judge = build_judge(c, guard, args.dry_run)
        except ProviderConfigError as exc:
            out["candidates"][c["label"]] = {"model": c["model"], "unavailable": str(exc)}
            continue
        grades, stop = run_graded(items, judge, c["label"], args.out / "screen.checkpoint.jsonl", args.workers)
        entry: dict[str, Any] = {"model": c["model"], "graded": len(grades)}
        if stop and "ProviderConfigError" in stop:
            entry["unavailable"] = stop
        elif stop:
            raise SystemExit(f"[screen] {c['label']}: {stop}; rerun to resume")
        elif len(grades) < len(items):
            raise SystemExit(f"[screen] {c['label']}: {len(grades)} of {len(items)} graded; rerun to resume")
        else:
            entry["strict_errors"] = sum(1 for k, v in grades.items() if labels[k] and not v)
            entry["lenient_errors"] = sum(1 for k, v in grades.items() if v and not labels[k])
            entry["strict"] = entry["strict_errors"] >= args.min_strict
        out["candidates"][c["label"]] = entry
        print(f"[screen] {c['label']}: {entry}")
    strict = [(lab, e) for lab, e in out["candidates"].items() if e.get("strict")]
    out["selected"] = max(strict, key=lambda le: le[1]["strict_errors"])[0] if strict else None
    return out


def mem0_stage(args: argparse.Namespace, cand: dict, guard: CostGuard) -> dict:
    """Stage 2: grades the Mem0 Lift answers with the selected judge and compares it with Haiku and the majority."""
    cases = {c.id: c for c in load_cases(args.cases)}
    ck = next((args.lift / n for n in CHECKPOINTS if (args.lift / n).exists()), None)
    if ck is None:
        raise SystemExit(f"no Lift checkpoint in {args.lift}")
    regraded = {r["key"]: r for r in load_jsonl(args.regrade / "regrade.checkpoint.jsonl")}
    rows: dict[str, dict[str, bm.ArmRow]] = {}
    for r in bm._load_checkpoint(ck).values():
        if not r.arm.endswith("@query"):
            rows.setdefault(r.id, {})[r.arm] = r
    todo = [r for arms in rows.values() for r in arms.values() if r.key in regraded]
    items = [(r.key, cases[r.id].question, cases[r.id].references, r.answer) for r in todo]
    judge = build_judge(cand, guard, args.dry_run)
    grades, stop = run_graded(items, judge, cand["label"], args.out / "mem0.checkpoint.jsonl", args.workers)
    if stop or len(grades) < len(items):
        raise SystemExit(f"[mem0] {len(grades)} of {len(items)} graded ({stop or 'some calls failed'}); rerun")

    def rejects(arm: str, grade: Callable[[dict], bool]) -> dict:
        accepted = [k for k, rec in regraded.items() if rec["arm"] == arm and final_grade(rec, "majority")]
        return rate(sum(1 for k in accepted if not grade(regraded[k] | {"key": k})), len(accepted))

    arms = sorted({rec["arm"] for rec in regraded.values()})
    by_arm = {a: {"haiku": rejects(a, lambda rec: rec["lift_judge"]),
                  "selected": rejects(a, lambda rec: grades[rec["key"]])} for a in arms}
    # Score Lift with the selected judge's grades in the Lift-judge slot.
    swapped = {k: rec | {"lift_judge": grades[k]} for k, rec in regraded.items()}
    present = {a.split("@")[1] for arms_ in rows.values() for a in arms_ if "@" in a}
    tiers = [t for t in bm.TIERS if t in present and t != "query"]
    category = {i: int(c.raw.get("category", 0)) for i, c in cases.items()}
    settings = bm.Settings(candidates=700)
    schemes: dict[str, Any] = {"selected": score(rows, swapped, "lift_judge", tiers, settings, category),
               "haiku": score(rows, regraded, "lift_judge", tiers, settings, category),
               "majority": score(rows, regraded, "majority", tiers, settings, category)}

    def diff(scheme: str, base: str) -> float:
        return schemes[scheme]["comparisons"]["evidence"][f"{base}@evidence"]["difference"]

    ev_bases = [f"{b}@evidence" for b in bm.BASELINES]
    sel_client = by_arm["client"]["selected"]["share"]
    criterion: dict[str, Any] = {
        "rejects_more_of_mem0": all(sel_client > by_arm[b]["selected"]["share"] for b in ev_bases),
        "difference_drop_points": {b: round(100 * (diff("majority", b) - diff("selected", b)), 1)
                                   for b in bm.BASELINES},
    }
    criterion["replicates"] = criterion["rejects_more_of_mem0"] and all(
        v >= 5 for v in criterion["difference_drop_points"].values())
    agree = {"with_haiku": rate(sum(grades[k] == rec["lift_judge"] for k, rec in regraded.items()), len(regraded)),
             "with_majority": rate(sum(grades[k] == final_grade(rec, "majority") for k, rec in regraded.items()),
                                   len(regraded))}
    return {"judge": cand["model"], "answers": len(items), "rejection_of_majority_accepted": by_arm,
            "agreement": agree, "criterion": criterion,
            "verdicts": {s: v["verdicts"] for s, v in schemes.items()},
            "evidence_differences": {s: {b: round(100 * diff(s, b), 1) for b in bm.BASELINES} for s in schemes},
            "comparisons": {s: v["comparisons"] for s, v in schemes.items()},
            "accuracy": {s: v["accuracy"] for s, v in schemes.items()}}


def main() -> None:
    """Runs the screen and, when a strict judge exists, the Mem0 stage; writes report.json."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--bioasq-answers", type=Path, required=True)
    ap.add_argument("--bioasq-labels", type=Path, required=True)
    ap.add_argument("--lift", type=Path, required=True)
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--regrade", type=Path, required=True, help="regrade_lift.py output folder")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--budget-usd", type=float, required=True)
    ap.add_argument("--min-strict", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cands = json.loads(args.candidates.read_text())
    unpriced = [c["label"] for c in cands if "price" not in c]
    if unpriced:
        raise SystemExit(f"candidates need a price: {', '.join(unpriced)}")
    if any(c["provider"] == "anthropic" for c in cands):
        raise SystemExit("candidates must come from a provider other than Anthropic")
    guard = CostGuard(args.budget_usd, dict(make_price(c["model"], c["price"]) for c in cands))
    session = resume_spend(guard, args.out)
    report: dict[str, Any] = {}
    try:
        report["screen"] = screen(args, cands, guard)
        sel = report["screen"]["selected"]
        if sel is None:
            print(f"[screen] no candidate made {args.min_strict} or more strict errors; stage 2 not run")
        else:
            print(f"[screen] selected {sel}")
            report["mem0"] = mem0_stage(args, next(c for c in cands if c["label"] == sel), guard)
            c = report["mem0"]["criterion"]
            print(f"[mem0] replicates: {c['replicates']} (rejects more of Mem0: {c['rejects_more_of_mem0']}; "
                  f"difference drop: {c['difference_drop_points']})")
            print(f"[mem0] evidence differences: {report['mem0']['evidence_differences']}")
            print(f"[mem0] verdicts: {report['mem0']['verdicts']}")
    finally:
        save_spend(guard, args.out, session)
    report["spend_usd"] = guard.spent
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"[strict] spend ${guard.spent:.2f}; report in {args.out}/report.json")


if __name__ == "__main__":
    main()
