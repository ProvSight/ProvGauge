#!/usr/bin/env python3
"""Build a blind human-review sheet from a Lift regrade (experiments/memory_audit/regrade_lift.py).

The sheet checks the regrade's tie-breaking judge against a person. It samples answers on
which the Lift judge and the second judge disagreed, stratified by arm (the client's
answers and the baselines' answers), and adds control answers on which both judges agreed
(half graded correct, half incorrect), so that the reviewer cannot infer the judges'
verdicts from membership in the sheet. Rows are shuffled, and the sheet shows no arm and
no judge grade; those go to a separate key file that score_review.py reads.

The sheet carries third-party benchmark text, so it stays in the local run folder.

Usage (from the ProvGauge root):
  python experiments/memory_audit/build_review.py --regrade results/mem0_regrade --lift results/mem0_lift \
    --cases results/mem0/cases_mem0.jsonl --oracle data/lift/locomo/cases_oracle.jsonl --out results/mem0_review
"""

import argparse
import csv
import json
import random
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--regrade", type=Path, required=True, help="output folder of regrade_lift.py")
ap.add_argument("--lift", type=Path, required=True, help="Lift output folder the regrade read")
ap.add_argument("--cases", type=Path, required=True, help="cases file the Lift run read")
ap.add_argument("--oracle", type=Path, required=True, help="cases_oracle.jsonl (evidence turns)")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--client-disputes", type=int, default=15)
ap.add_argument("--baseline-disputes", type=int, default=15)
ap.add_argument("--controls", type=int, default=10, help="agreed answers, half correct and half incorrect")
ap.add_argument("--seed", type=int, default=20261208)
args = ap.parse_args()

regraded = [json.loads(line) for line in (args.regrade / "regrade.checkpoint.jsonl").open() if line.strip()]
ck = next(p for p in (args.lift / "lift.checkpoint.jsonl", args.lift / "budget_match.checkpoint.jsonl") if p.exists())
answers = {r["key"]: r["answer"] for r in map(json.loads, ck.open()) if r.get("error") is None}
cases = {c["id"]: c for c in map(json.loads, args.cases.open())}
evidence = {c["id"]: c["retrieved_chunks"] for c in map(json.loads, args.oracle.open())}

rng = random.Random(args.seed)
disputes = [r for r in regraded if r["gpt"] != r["lift_judge"]]
client = [r for r in disputes if r["arm"] == "client"]
base = [r for r in disputes if r["arm"] != "client"]
agreed = [r for r in regraded if r["gpt"] == r["lift_judge"]]
yes = [r for r in agreed if r["gpt"]]
no = [r for r in agreed if not r["gpt"]]
picked = ([("dispute", r) for r in rng.sample(client, min(args.client_disputes, len(client)))]
          + [("dispute", r) for r in rng.sample(base, min(args.baseline_disputes, len(base)))]
          + [("control", r) for r in rng.sample(yes, args.controls // 2)]
          + [("control", r) for r in rng.sample(no, args.controls - args.controls // 2)])
rng.shuffle(picked)

args.out.mkdir(parents=True, exist_ok=True)
with (args.out / "review_sheet.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["item", "question", "reference_answer", "evidence_turn", "answer_to_grade",
                "human_verdict", "key_problem", "note"])
    for i, (_, r) in enumerate(picked, start=1):
        c = cases[r["id"]]
        ref = c["answer"] if isinstance(c["answer"], str) else " | ".join(map(str, c["answer"]))
        ev = " / ".join(ch["text"] for ch in evidence[r["id"]])
        w.writerow([i, c["question"], ref, ev, answers[r["key"]], "", "", ""])
with (args.out / "review_key.jsonl").open("w", encoding="utf-8") as fh:
    for i, (kind, r) in enumerate(picked, start=1):
        fh.write(json.dumps({"item": i, "kind": kind, **r}) + "\n")
print(f"{len(picked)} items ({len(client)} client and {len(base)} baseline disputes available; "
      f"{len(yes)} agreed-correct and {len(no)} agreed-incorrect controls available) written to {args.out}")
