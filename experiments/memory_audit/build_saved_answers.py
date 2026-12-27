#!/usr/bin/env python3
"""Build Grader Audit input from a Lift run on Mem0's memories.

Mem0's open-source release has no answer step, so the saved answer for each question is the
answer that the Lift reader gave from Mem0's memories (the `client` arm of the Lift
checkpoint). Each row also carries Mem0's memories as `retrieved_chunks` and the LoCoMo
evidence turn as `source_passages`, which the answer-key auditor reads.

Usage:
  python experiments/memory_audit/build_saved_answers.py --mem0-cases results/mem0/cases_mem0.jsonl \
    --lift results/mem0_lift --oracle data/lift/locomo/cases_oracle.jsonl --out results/mem0_saved.jsonl
"""

import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--mem0-cases", type=Path, required=True, help="cases_mem0.jsonl from mem0_locomo.py")
ap.add_argument("--lift", type=Path, required=True, help="Lift output folder for those cases")
ap.add_argument("--oracle", type=Path, required=True, help="cases_oracle.jsonl from build_locomo.py (evidence turns)")
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()

answers = {}
for line in (args.lift / "lift.checkpoint.jsonl").open():
    r = json.loads(line)
    if r["arm"] == "client" and r.get("error") is None:
        answers[r["id"]] = r["answer"]
evidence = {r["id"]: r["retrieved_chunks"] for r in map(json.loads, args.oracle.open())}

n = 0
with args.out.open("w") as fh:
    for line in args.mem0_cases.open():
        case = json.loads(line)
        if case["id"] not in answers:
            continue
        row = {k: case[k] for k in ("id", "question", "answer", "retrieved_chunks")}
        row["system_answer"] = answers[case["id"]]
        row["source_passages"] = evidence[case["id"]]
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        n += 1
print(f"{n} saved answers written to {args.out}")
