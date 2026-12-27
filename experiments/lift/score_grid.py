#!/usr/bin/env python3
"""Score the 2 x 2 Lift calibration grid (corpus x reader) from saved rows (no model calls).

For each cell (PMC or LoCoMo corpus; Claude Sonnet 5.5 or GPT-6.2 Sol reader), the script
reports three things:
- verdict stability: the evidence-tier verdict recomputed on 1,000 bootstrap samples of the
  120 questions, for each simulated client;
- the noise floor: discordant grades between the bm25 client and the bm25 baseline, which
  receive nearly the same evidence;
- the effect curve: detection rates for planted gains and losses, built the same way as
  runs/calib-2026-11-29/effect_curve.py (oracle rows mixed into the bm25 client plant a gain,
  distractor rows plant a loss). Each curve row also gives the share of replicates on which
  the initial equivalence rule, which tested only the baseline with the highest sample
  accuracy, would have returned "no measurable advantage", computed on the same draws.
  The per-replicate records under "replicates" give each replicate's population gain over
  each baseline and its verdict at each sample size, so equivalence findings can be counted
  separately for replicates whose true gain reaches the margin.

Usage (from the ProvGauge root), after run_lift_grid.sh:
  uv run python experiments/lift/score_grid.py --results results/lift --out results/lift_grid.json
Pass --cell NAME=PATTERN (PATTERN containing {} for the client name) to score runs kept
elsewhere. The script recomputes every verdict with the current decision code. It makes no
model calls; the four cells take about five minutes.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import provgauge.diagnostics.lift as bm
from provgauge.stats import holm

CELL_NAMES = ("pmc_sonnet", "pmc_sol", "locomo_sonnet", "locomo_sol")
CHECKPOINTS = ("lift.checkpoint.jsonl", "budget_match.checkpoint.jsonl")  # the second is the pre-rename name
SETTINGS = bm.Settings()
ARMS = [f"{b}@evidence" for b in bm.BASELINES]
TARGETS = [-0.10, -0.05, 0.0, 0.05, 0.10, 0.15]
SIZES = [100, 200, 400]
REPLICATES = 200
LABELS = {
    "the system beats flat retrieval": "system beats flat",
    "flat retrieval beats the system": "flat beats system",
    "no measurable advantage over flat retrieval": "no advantage",
    "difference not resolved": "unresolved",
}


def load(path: Path) -> dict[str, dict[str, bm.ArmRow]]:
    """Load the Lift checkpoint in a run folder as rows keyed by question id, then by arm."""
    ck = next((path / n for n in CHECKPOINTS if (path / n).exists()), None)
    if ck is None:
        raise SystemExit(f"no Lift checkpoint in {path}")
    rows: dict[str, dict[str, bm.ArmRow]] = {}
    for r in bm._load_checkpoint(ck).values():
        rows.setdefault(r.id, {})[r.arm] = r
    return rows


def verdict_and_initial_rule(rows: dict[str, dict[str, bm.ArmRow]], ids: list[str]) -> tuple[str, bool]:
    """Return the short label of the evidence-tier verdict and whether the initial rule finds equivalence.

    The initial rule returned "no measurable advantage" when no baseline was significantly
    better, the client was not significantly better than every baseline, and the interval's
    upper bound against the baseline with the highest sample accuracy fell below the margin.
    """
    comps = {a: bm._compare(rows, ids, a, SETTINGS) for a in ARMS}
    for a, p in zip(ARMS, holm([comps[a]["p_mcnemar"] for a in ARMS]), strict=True):
        comps[a]["p_holm"] = p
    _, headline, _ = bm._decide(comps, len(ids), "evidence", SETTINGS)
    worse = any(v["p_holm"] < SETTINGS.alpha and v["difference"] < 0 for v in comps.values())
    better = all(v["p_holm"] < SETTINGS.alpha and v["difference"] > 0 for v in comps.values())
    best = max(comps, key=lambda a: comps[a]["baseline_accuracy"])
    initial = (len(ids) >= SETTINGS.min_questions and not worse and not better
               and comps[best]["ci95_high"] < SETTINGS.margin)
    return LABELS[headline.split(" (")[0].replace(" at equal evidence tokens", "")], initial


def verdict(rows: dict[str, dict[str, bm.ArmRow]], ids: list[str]) -> str:
    """Return the short label of the evidence-tier verdict on the given questions."""
    return verdict_and_initial_rule(rows, ids)[0]


def effect(rows_by_id: dict[str, dict[str, bm.ArmRow]]) -> float:
    """Return client accuracy minus the accuracy of the best evidence-tier baseline."""
    n = len(rows_by_id)
    client = sum(bool(r["client"].correct) for r in rows_by_id.values()) / n
    best = max(sum(bool(r[a].correct) for r in rows_by_id.values()) / n for a in ARMS)
    return client - best


def gains(rows_by_id: dict[str, dict[str, bm.ArmRow]]) -> dict[str, float]:
    """Return client accuracy minus the accuracy of each evidence-tier baseline."""
    n = len(rows_by_id)
    client = sum(bool(r["client"].correct) for r in rows_by_id.values()) / n
    return {a: client - sum(bool(r[a].correct) for r in rows_by_id.values()) / n for a in ARMS}


def resample(rng: random.Random, rows: dict[str, dict[str, bm.ArmRow]], ids: list[str], n: int) -> dict[str, dict[str, bm.ArmRow]]:
    """Draw n question ids with replacement and return their rows under keys that stay unique."""
    draw = [rng.choice(ids) for _ in range(n)]
    return {f"{i}#{j}": rows[i] for j, i in enumerate(draw)}


def score_cell(name: str, pattern: str | Path) -> dict[str, Any]:
    """Score verdict stability, the noise floor, and the effect curve for one grid cell.

    Args:
        name: cell name, which also seeds the random draws.
        pattern: path of a run folder with {} in place of the client name (oracle, distractor, bm25).
    """
    scen = {s: load(Path(str(pattern).format(s))) for s in ("oracle", "distractor", "bm25")}
    ids = sorted(scen["bm25"])
    rng = random.Random(f"grid:{name}")
    out: dict[str, Any] = {"cell": name, "stability": {}, "curve": [], "replicates": {}}
    for s, rows in scen.items():
        tally = Counter(verdict(k, list(k)) for k in (resample(rng, rows, ids, len(ids)) for _ in range(1000)))
        out["stability"][s] = {lab: tally[lab] / 1000 for lab in LABELS.values()}
    null = scen["bm25"]
    out["noise_floor_discordant"] = sum(r["client"].correct != r["bm25@evidence"].correct for r in null.values())
    base = effect(null)
    for target in TARGETS:
        donor = "oracle" if target > 0 else "distractor"
        frac = 0.0 if target == 0 else (target - base) / (effect(scen[donor]) - base)
        k = max(0, min(len(ids), round(frac * len(ids))))
        tallies: dict[int, Counter[str]] = {n: Counter() for n in SIZES}
        initial: Counter[int] = Counter()
        planted = []
        records = []
        for _ in range(REPLICATES):
            donors = set(rng.sample(ids, k))
            mixed = {i: scen[donor if i in donors else "bm25"][i] for i in ids}
            planted.append(effect(mixed))
            record: dict[str, Any] = {"gains": {a: round(g, 4) for a, g in gains(mixed).items()}, "verdicts": {}}
            for n in SIZES:
                keyed = resample(rng, mixed, ids, n)
                label, initial_equivalence = verdict_and_initial_rule(keyed, list(keyed))
                tallies[n][label] += 1
                initial[n] += initial_equivalence
                record["verdicts"][str(n)] = [label, initial_equivalence]
            records.append(record)
        out["replicates"][str(target)] = records
        for n in SIZES:
            out["curve"].append({"target": target, "planted_effect": round(sum(planted) / len(planted), 4), "n": n,
                                 **{lab: tallies[n][lab] / REPLICATES for lab in LABELS.values()},
                                 "no advantage, initial rule": initial[n] / REPLICATES})
    return out


def main() -> None:
    """Score every requested grid cell and write the results to --out."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, help="OUT folder of run_lift_grid.sh")
    ap.add_argument("--cell", action="append", default=[], metavar="NAME=PATTERN")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cells = {n: args.results / f"{n}_{{}}" for n in CELL_NAMES} if args.results else {}
    for spec in args.cell:
        name, pattern = spec.split("=", 1)
        cells[name] = Path(pattern)
    if not cells:
        ap.error("give --results or at least one --cell")
    results = []
    for name, pattern in cells.items():
        r = score_cell(name, pattern)
        results.append(r)
        print(json.dumps({"cell": name, "stability": r["stability"], "noise_floor_discordant": r["noise_floor_discordant"]}))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
