#!/usr/bin/env python3
"""Bound the effect of defective answer keys on Lift's verdicts without new judge calls.

For each run, the script loads the Lift checkpoint and the regrade checkpoint, applies each
grade set (the Lift judge, the second judge, and the majority of three), and recomputes Lift's
verdicts at the evidence and ingest tiers. It then sets the grades of every judged answer to
the listed questions against the verdict, first in the client's favor (client correct,
baselines incorrect) and then in the baselines' favor, and recomputes the verdicts again.
Declines keep the abstention rule's grade, because a judge never sees them. A verdict whose
label (its text without the figures) is the same in both directions holds whatever grades a
judge gives under corrected keys. Finally, it removes the listed questions and recomputes the
verdicts on the questions whose keys the review left sound.

Usage (from the ProvGauge root):
  uv run python experiments/memory_audit/key_defect_bound.py \
    --run runs/mem0-2026-12-06 --run runs/mem0-400-2026-12-17 \
    --ids conv-43-q165 conv-43-q74 conv-50-q151 conv-43-q164 conv-26-q5 conv-47-q77 conv-26-q119
Each run folder must contain all_lift/lift.checkpoint.jsonl and all_regrade/regrade.checkpoint.jsonl.
Pass --out to also write the results as JSON.
"""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import provgauge.diagnostics.lift as bm
from provgauge.stats import holm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from regrade_lift import SCHEMES, final_grade

TIERS = ["evidence", "ingest"]
DIRECTIONS = {"favor client": True, "favor baselines": False}


def verdicts(graded: dict, settings: bm.Settings) -> tuple[dict, dict]:
    """Recompute Lift's comparisons, with Holm's adjustment, and its verdict per tier."""
    ids = sorted(graded)
    comps = {t: {f"{b}@{t}": bm._compare(graded, ids, f"{b}@{t}", settings) for b in bm.BASELINES} for t in TIERS}
    flat = [(t, a) for t in comps for a in comps[t]]
    for (t, a), p in zip(flat, holm([comps[t][a]["p_mcnemar"] for t, a in flat]), strict=True):
        comps[t][a]["p_holm"] = p
    return {t: bm._decide(comps[t], len(ids), t, settings)[1] for t in TIERS}, comps


def label(verdict: str) -> str:
    """Return a verdict's label without the figures that an inconclusive verdict appends."""
    return verdict.split(" (")[0]


def load_run(run: Path) -> tuple[dict, dict]:
    """Return the Lift rows by question and arm (query tier left out) and the regrade records by key."""
    rows: dict[str, dict[str, bm.ArmRow]] = {}
    for r in bm._load_checkpoint(run / "all_lift" / "lift.checkpoint.jsonl").values():
        if not r.arm.endswith("@query"):
            rows.setdefault(r.id, {})[r.arm] = r
    regraded = {}
    for line in (run / "all_regrade" / "regrade.checkpoint.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            regraded[rec["key"]] = rec
    return rows, regraded


def judged(r: bm.ArmRow) -> bool:
    """True for a client or baseline answer that a judge graded (declines are graded by rule)."""
    return (r.arm == "client" or "@" in r.arm) and r.reason != "abstained"


def bound_run(run: Path, ids: list[str], settings: bm.Settings) -> dict:
    """Return the verdicts as run, under both adversarial settings, and with the defective
    questions removed, for every grade set."""
    rows, regraded = load_run(run)
    present = [i for i in ids if i in rows]
    out: dict[str, Any] = {"questions": len(rows), "defective_present": present,
           "judged_answers_set": sum(judged(r) for i in present for r in rows[i].values()), "schemes": {}}
    for scheme in SCHEMES:
        base = {i: {a: (replace(r, correct=final_grade(regraded[r.key], scheme)) if r.key in regraded else r)
                    for a, r in arms.items()} for i, arms in rows.items()}
        as_run, _ = verdicts(base, settings)
        res = {"as_run": as_run}
        for name, client_ok in DIRECTIONS.items():
            g = {i: dict(arms) for i, arms in base.items()}
            for i in present:
                for a, r in g[i].items():
                    if judged(r):
                        g[i][a] = replace(r, correct=client_ok if a == "client" else not client_ok)
            res[name], _ = verdicts(g, settings)
        res["without defective"], _ = verdicts({i: a for i, a in base.items() if i not in present}, settings)
        res["holds"] = {t: all(label(res[d][t]) == label(as_run[t]) for d in DIRECTIONS) for t in TIERS}
        out["schemes"][scheme] = res
    return out


def main() -> None:
    """Parse arguments, bound each run, print a summary, and optionally write JSON."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, action="append", required=True, help="run folder; repeat for several")
    ap.add_argument("--ids", nargs="+", required=True, help="question ids whose keys are defective")
    ap.add_argument("--candidates", type=int, default=700, help="the Lift run's --candidates (recorded only)")
    ap.add_argument("--out", type=Path, help="write the results to this JSON file")
    args = ap.parse_args()

    settings = bm.Settings(candidates=args.candidates)
    results = {str(run): bound_run(run, args.ids, settings) for run in args.run}
    for run, res in results.items():
        print(f"\n== {run}: {res['questions']} questions; {len(res['defective_present'])} defective keys present; "
              f"{res['judged_answers_set']} judged answers set against each verdict")
        for scheme, s in res["schemes"].items():
            for t in TIERS:
                print(f"  {scheme} / {t}: {'holds' if s['holds'][t] else 'changes'} | as run: {s['as_run'][t]}")
                for d in DIRECTIONS:
                    if label(s[d][t]) != label(s["as_run"][t]):
                        print(f"      {d}: {s[d][t]}")
                print(f"      without the {len(res['defective_present'])} defective questions: "
                      f"{s['without defective'][t]}")
    if args.out:
        args.out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
