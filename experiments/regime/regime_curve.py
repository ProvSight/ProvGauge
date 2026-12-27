#!/usr/bin/env python3
"""Sampling error of the Regime label near its thresholds (no model calls).

Each replicate draws n questions from a population whose zero-context accuracy is set on
either side of a threshold (0.15 and 0.50), computes the label and its Wilson interval, and
compares the label with the population's label. Questions are drawn independently (a saved
BioASQ row with probability f, else a saved PMC row), so this measures sampling error with
grading taken as correct; judge error is measured separately (judge_errors.py). A "flagged"
result is one whose interval crosses a threshold, which the report marks as uncertain.

Usage (from the ProvGauge root), one --judge per judge, naming its BioASQ and PMC run folders:
  uv run python experiments/regime/regime_curve.py \\
      --judge haiku results/regime/bioasq_factoid_100_haiku results/regime/pmc_100_haiku \\
      --judge openai results/regime/bioasq_factoid_100_openai results/regime/pmc_100_openai \\
      --out results/regime_curve.json
"""

import argparse
import json
import random
from pathlib import Path

from provgauge.diagnostics.regime import RegimeThresholds
from provgauge.stats import wilson_interval

TH = RegimeThresholds()
TARGETS = [0.05, 0.10, 0.13, 0.17, 0.20, 0.30, 0.40, 0.45, 0.48, 0.52, 0.55, 0.60, 0.70]
SIZES = [50, 100, 200, 400]
REPS = 2000


def correct(run: Path) -> list[bool]:
    """Return the grade of each error-free row in the checkpoint of a Regime run folder."""
    rows = [json.loads(line) for line in (run / "regime.checkpoint.jsonl").read_text().splitlines() if line.strip()]
    return [bool(r["correct"]) for r in rows if r["error"] is None]


def main() -> None:
    """Simulate label error for each judge, target accuracy, and sample size, and write the rows to --out."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge", nargs=3, action="append", required=True, metavar=("NAME", "BIOASQ_RUN", "PMC_RUN"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    results = []
    for judge, bio_run, pmc_run in args.judge:
        bio, pmc = correct(Path(bio_run)), correct(Path(pmc_run))
        acc_b, acc_p = sum(bio) / len(bio), sum(pmc) / len(pmc)
        for target in TARGETS:
            f = (target - acc_p) / (acc_b - acc_p)  # share of BioASQ questions in the population
            truth = TH.classify(target)
            rng = random.Random(f"{judge}:{target}")
            for n in SIZES:
                wrong = flagged = wrong_unflagged = 0
                for _ in range(REPS):
                    k = sum(rng.choice(bio) if rng.random() < f else rng.choice(pmc) for _ in range(n))
                    lo, hi = wilson_interval(k, n)
                    is_flagged = TH.classify(lo) != TH.classify(hi)
                    is_wrong = TH.classify(k / n) != truth
                    wrong += is_wrong
                    flagged += is_flagged
                    wrong_unflagged += is_wrong and not is_flagged
                results.append({"judge": judge, "population_accuracy": target, "true_label": truth, "n": n,
                                "wrong_label": wrong / REPS, "flagged_uncertain": flagged / REPS,
                                "wrong_and_unflagged": wrong_unflagged / REPS})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    worst = max(results, key=lambda r: r["wrong_and_unflagged"])
    print(f"wrote {len(results)} rows to {args.out}; largest wrong-and-unflagged rate: {worst}")


if __name__ == "__main__":
    main()
