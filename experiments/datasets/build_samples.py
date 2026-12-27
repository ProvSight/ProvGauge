#!/usr/bin/env python3
"""Draw the 100-question BioASQ and PMC samples used by the Regime and Grader Audit runs.

BioASQ: factoid questions from the training set file (training13b.json in the paper),
shuffled with seed 0, first 100. Yes/no questions are excluded because guessing scores
about 50% on them. The reference answer is the flattened list of exact answers.
PMC: rows of qa.jsonl from build_pmc_qa.py, shuffled with seed 0, first 100.

Usage:
  python experiments/datasets/build_samples.py --bioasq PATH/training13b.json \\
      --pmc-qa data/pmc-case-reports/qa.jsonl --out data/samples
Writes bioasq_factoid_100.jsonl and pmc_100.jsonl into --out.
"""

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    """Write the BioASQ factoid sample and the PMC sample to --out."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bioasq", type=Path, required=True, help="BioASQ training JSON (obtain from bioasq.org)")
    ap.add_argument("--pmc-qa", type=Path, required=True, help="qa.jsonl from build_pmc_qa.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    questions = json.loads(args.bioasq.read_text())["questions"]
    factoid = [q for q in questions if q["type"] == "factoid"]
    random.Random(0).shuffle(factoid)
    with (args.out / f"bioasq_factoid_{args.n}.jsonl").open("w") as w:
        for q in factoid[: args.n]:
            flat: list[str] = []
            for a in q["exact_answer"]:
                flat += a if isinstance(a, list) else [a]
            w.write(json.dumps({"id": q["id"], "question": q["body"], "answer": flat}) + "\n")

    rows = [json.loads(line) for line in args.pmc_qa.read_text().splitlines() if line.strip()]
    random.Random(0).shuffle(rows)
    with (args.out / f"pmc_{args.n}.jsonl").open("w") as w:
        for r in rows[: args.n]:
            w.write(json.dumps(r) + "\n")
    print(f"{len(factoid)} BioASQ factoid questions, {len(rows)} PMC rows; wrote {args.n} of each to {args.out}")


if __name__ == "__main__":
    main()
