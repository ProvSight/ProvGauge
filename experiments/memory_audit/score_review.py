#!/usr/bin/env python3
"""Score a completed human-review sheet from build_review.py against each judge.

Reads review_sheet.csv (with human_verdict filled as correct, incorrect, or unsure) and
review_key.jsonl, and reports, for the disputed answers and the controls separately, how
often the person agrees with the Lift judge, the second judge, the tie-breaking judge
(disputes only), and the majority grade, with Wilson 95% intervals. Items marked unsure or
left blank are counted and left out of the rates. Items with a key_problem entry are
listed, because a wrong reference answer changes what a correct grade means.

Usage (from the ProvGauge root):
  python experiments/memory_audit/score_review.py --review results/mem0_review
"""

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


def wilson(k: int, n: int) -> tuple[float, float]:
    """Wilson 95% interval for k successes in n trials."""
    if n == 0:
        return (float("nan"), float("nan"))
    z = 1.959964
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--review", type=Path, required=True, help="folder written by build_review.py")
args = ap.parse_args()

key = {r["item"]: r for r in map(json.loads, (args.review / "review_key.jsonl").open())}
rows = list(csv.DictReader((args.review / "review_sheet.csv").open(encoding="utf-8")))
human: dict[int, bool] = {}
skipped, flagged = [], []
for row in rows:
    item = int(row["item"])
    v = row["human_verdict"].strip().lower()
    if v in ("correct", "c", "yes", "y", "1"):
        human[item] = True
    elif v in ("incorrect", "i", "no", "n", "0"):
        human[item] = False
    else:
        skipped.append(item)
    if row["key_problem"].strip():
        flagged.append((item, row["key_problem"].strip()))

out: dict[str, Any] = {"graded": len(human), "skipped": skipped, "key_problems": flagged, "groups": {}}
for kind in ("dispute", "control"):
    items = [i for i in human if key[i]["kind"] == kind]
    if not items:
        continue
    group: dict[str, Any] = {"n": len(items), "human_correct": sum(human[i] for i in items)}
    judges = {"lift_judge": lambda r: r["lift_judge"], "gpt": lambda r: r["gpt"],
              "majority": lambda r: r["gpt"] if r["gpt"] == r["lift_judge"] else r["opus"]}
    if kind == "dispute":
        judges["opus"] = lambda r: r["opus"]
    for name, grade in judges.items():
        k = sum(grade(key[i]) == human[i] for i in items)
        lo, hi = wilson(k, len(items))
        group[f"agree_{name}"] = f"{k}/{len(items)} ({100 * k / len(items):.0f}%, CI {100 * lo:.0f}-{100 * hi:.0f}%)"
    if kind == "dispute":
        for arm_kind in ("client", "baseline"):
            sub = [i for i in items if (key[i]["arm"] == "client") == (arm_kind == "client")]
            k = sum(key[i]["opus"] == human[i] for i in sub)
            group[f"agree_opus_{arm_kind}"] = f"{k}/{len(sub)}"
    out["groups"][kind] = group
print(json.dumps(out, indent=1))
(args.review / "review_score.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
