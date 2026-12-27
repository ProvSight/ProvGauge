#!/usr/bin/env python3
"""Regrades the Mem0 Lift answers with every screened judge and reports each judge's Lift verdict.

The strict-judge screen (strict_judge_check.py) found no strict judge outside Anthropic, so
its planned regrade did not run. That rule chose which judge would do one regrade; this
script is a separate, descriptive analysis. It measures directly how the choice of judge
changes the Mem0 result, on the Mem0 answers themselves, where the screen measured
strictness on BioASQ factoid answers.

Each candidate judge grades every Mem0 Lift answer that the regrade covered (the answers
Haiku graded), with ProvGauge's LLM judge prompt and no reader calls. For each judge alone,
and for Haiku, GPT-5-mini, and the majority of the regrade, the report gives:
- the Lift verdict at the evidence and ingest tiers;
- Mem0's accuracy difference against each evidence-tier baseline, in points;
- for each arm, the share of the majority-accepted answers that the judge rejects;
- the judge's agreement with the majority grades.
The summary counts the judges whose evidence-tier verdict is "the system beats flat
retrieval". The analysis fixes no threshold; the paper reports the counts and the range.

Usage (from the ProvGauge root; keys in the environment):
  uv run python experiments/memory_audit/judge_sweep_mem0.py --candidates C.json \\
    --lift runs/mem0-2026-12-06/all_lift --cases runs/mem0-2026-12-06/all/cases_mem0.jsonl \\
    --regrade runs/mem0-2026-12-06/all_regrade --out OUT --budget-usd 20
Rerunning resumes from the checkpoint in the output folder. --dry-run uses mock judges.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from regrade_lift import CHECKPOINTS, final_grade, score  # same folder
from strict_judge_check import load_jsonl, mem0_stage, rate  # same folder

import provgauge.diagnostics.lift as bm
from provgauge.cost import BudgetExceeded, CostGuard, make_price, resume_spend, save_spend
from provgauge.ingest import load_cases

BEATS = "the system beats flat retrieval at equal evidence tokens"


def reference_schemes(args: argparse.Namespace) -> dict[str, dict]:
    """Scores Haiku alone, GPT-5-mini alone, and the majority from the regrade checkpoint, with no model calls."""
    cases = {c.id: c for c in load_cases(args.cases)}
    ck = next(args.lift / n for n in CHECKPOINTS if (args.lift / n).exists())
    regraded = {r["key"]: r for r in load_jsonl(args.regrade / "regrade.checkpoint.jsonl")}
    rows: dict[str, dict[str, bm.ArmRow]] = {}
    for r in bm._load_checkpoint(ck).values():
        if not r.arm.endswith("@query"):
            rows.setdefault(r.id, {})[r.arm] = r
    present = {a.split("@")[1] for arms in rows.values() for a in arms if "@" in a}
    tiers = [t for t in bm.TIERS if t in present and t != "query"]
    category = {i: int(c.raw.get("category", 0)) for i, c in cases.items()}
    settings = bm.Settings(candidates=700)
    out = {}
    for label, scheme in (("claude-haiku-5-5", "lift_judge"), ("gpt-5-mini", "gpt"), ("majority", "majority")):
        s = score(rows, regraded, scheme, tiers, settings, category)
        by_arm = {}
        for arm in sorted({rec["arm"] for rec in regraded.values()}):
            accepted = [rec for rec in regraded.values() if rec["arm"] == arm and final_grade(rec, "majority")]
            by_arm[arm] = rate(sum(1 for rec in accepted if not final_grade(rec, scheme)), len(accepted))
        agree = rate(sum(final_grade(r, scheme) == final_grade(r, "majority") for r in regraded.values()),
                     len(regraded))
        out[label] = summarize(s["verdicts"], s["comparisons"], by_arm, agree)
    return out


def summarize(verdicts: dict, comparisons: dict, by_arm: dict, agree: dict) -> dict[str, Any]:
    """One judge's row: verdicts, evidence-tier differences with intervals, rejection shares, agreement."""
    ev = comparisons["evidence"]
    return {
        "verdicts": verdicts,
        "beats_flat_at_evidence": verdicts.get("evidence") == BEATS,
        "evidence_difference_points": {
            b: {"difference": round(100 * ev[f"{b}@evidence"]["difference"], 1),
                "ci95": [round(100 * ev[f"{b}@evidence"]["ci95_low"], 1),
                         round(100 * ev[f"{b}@evidence"]["ci95_high"], 1)]}
            for b in bm.BASELINES},
        "rejection_of_majority_accepted": by_arm,
        "agreement_with_majority": agree,
    }


def main() -> None:
    """Regrades the Mem0 answers with each candidate and writes report.json."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--lift", type=Path, required=True)
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--regrade", type=Path, required=True, help="regrade_lift.py output folder")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--budget-usd", type=float, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cands = json.loads(args.candidates.read_text())
    unpriced = [c["label"] for c in cands if "price" not in c]
    if unpriced:
        raise SystemExit(f"candidates need a price: {', '.join(unpriced)}")
    guard = CostGuard(args.budget_usd, dict(make_price(c["model"], c["price"]) for c in cands))
    session = resume_spend(guard, args.out)
    report: dict[str, Any] = {"judges": reference_schemes(args)}
    try:
        for c in cands:
            r = mem0_stage(args, c, guard)
            sel = r["rejection_of_majority_accepted"]
            report["judges"][c["label"]] = summarize(
                r["verdicts"]["selected"], r["comparisons"]["selected"],
                {arm: v["selected"] for arm, v in sel.items()}, r["agreement"]["with_majority"])
            row = report["judges"][c["label"]]
            print(f"[sweep] {c['label']}: evidence verdict: {row['verdicts']['evidence']}; differences "
                  f"{ {b: v['difference'] for b, v in row['evidence_difference_points'].items()} }")
    except BudgetExceeded as exc:
        raise SystemExit(f"[sweep] {exc}; rerun to resume") from exc
    finally:
        save_spend(guard, args.out, session)
    judges = {k: v for k, v in report["judges"].items() if k != "majority"}
    report["summary"] = {
        "judges": len(judges),
        "beats_flat_at_evidence": sorted(k for k, v in judges.items() if v["beats_flat_at_evidence"]),
        "other_verdicts": {k: v["verdicts"]["evidence"] for k, v in judges.items() if not v["beats_flat_at_evidence"]},
        "difference_range_points": {
            b: [min(v["evidence_difference_points"][b]["difference"] for v in judges.values()),
                max(v["evidence_difference_points"][b]["difference"] for v in judges.values())]
            for b in bm.BASELINES},
    }
    report["spend_usd"] = guard.spent
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    s = report["summary"]
    print(f"[sweep] {len(s['beats_flat_at_evidence'])} of {s['judges']} judges: system beats flat at the evidence "
          f"tier; difference ranges {s['difference_range_points']}")
    print(f"[sweep] spend ${guard.spent:.2f}; report in {args.out}/report.json")


if __name__ == "__main__":
    main()
