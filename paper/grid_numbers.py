"""Print every grid statistic that the paper's Lift calibration section quotes (no model calls).

Reads the output of experiments/lift/score_grid.py (one or more grid files) and the regrade
reports of experiments/memory_audit/regrade_lift.py, and prints, per grid file:
- the detection-rate table (planted gains of +10 and +5 points);
- wrong-direction verdicts across all conditions;
- directional and equivalence rates in the zero-difference condition;
- the selection-rule comparison at the +5 condition: replicates whose true gain over at
  least one baseline reaches the margin, and the share on which each rule returns
  "no measurable advantage";
- stability of the oracle and distractor verdicts, and the noise floor.

Usage (from the ProvGauge root):
  python paper/grid_numbers.py --grid runs/preprint-regrade-2026-12-07/grid4_majority.json \
    --grid runs/preprint-regrade-2026-12-07/grid4_haiku.json \
    --regrade runs/preprint-regrade-2026-12-07
"""

import argparse
import json
from pathlib import Path

MARGIN = 0.05
CELLS = ("pmc_sonnet", "pmc_sol", "locomo_sonnet", "locomo_sol")


def pct(x: float) -> str:
    """Format a share as a percentage with one decimal when needed."""
    v = 100 * x
    return f"{v:.0f}" if abs(v - round(v)) < 1e-9 else f"{v:.1f}"


def grid_report(path: Path) -> None:
    """Print the statistics of one grid file."""
    cells = {c["cell"]: c for c in json.loads(path.read_text())}
    print(f"===== {path.name}")
    print("detection (system beats flat), n = 100 / 200 / 400")
    for target in (0.15, 0.10, 0.05):
        for name in CELLS:
            rows = [r for r in cells[name]["curve"] if r["target"] == target]
            print(f"  {target:+.2f} {name:14s} " + " / ".join(pct(r["system beats flat"]) for r in sorted(rows, key=lambda r: r["n"]))
                  + f"   planted {100 * rows[0]['planted_effect']:+.1f}")
    print("losses detected (flat beats system), n = 100 / 200 / 400")
    for target in (-0.10, -0.05):
        for name in CELLS:
            rows = sorted((r for r in cells[name]["curve"] if r["target"] == target), key=lambda r: r["n"])
            print(f"  {target:+.2f} {name:14s} " + " / ".join(pct(r["flat beats system"]) for r in rows))
    wrong = sum(r["flat beats system"] for c in cells.values() for r in c["curve"] if r["target"] > 0) + sum(
        r["system beats flat"] for c in cells.values() for r in c["curve"] if r["target"] < 0)
    print(f"wrong-direction share summed over all gain/loss conditions: {wrong}")
    print("zero-difference condition: directional / no advantage / initial-rule no advantage, n = 100 / 200 / 400")
    for name in CELLS:
        rows = sorted((r for r in cells[name]["curve"] if r["target"] == 0.0), key=lambda r: r["n"])
        print(f"  {name:14s} true {100 * rows[0]['planted_effect']:+.2f}: dir "
              + " / ".join(pct(r["system beats flat"] + r["flat beats system"]) for r in rows)
              + "; no adv " + " / ".join(pct(r["no advantage"]) for r in rows)
              + "; initial " + " / ".join(pct(r["no advantage, initial rule"]) for r in rows))
    print("selection rule at the +5 condition (replicates with a true gain >= margin over some baseline)")
    tot_e = tot_cur = tot_ini = 0
    rates_cur, rates_ini = [], []
    for name in CELLS:
        recs = cells[name]["replicates"]["0.05"]
        elig = [r for r in recs if max(r["gains"].values()) >= MARGIN - 1e-9]
        line = f"  {name:14s} eligible {len(elig)}/{len(recs)}:"
        for n in ("100", "200", "400"):
            cur = sum(r["verdicts"][n][0] == "no advantage" for r in elig)
            ini = sum(bool(r["verdicts"][n][1]) for r in elig)
            tot_e += len(elig)
            tot_cur += cur
            tot_ini += ini
            rates_cur.append(cur / len(elig))
            rates_ini.append(ini / len(elig))
            line += f" n={n} current {cur} initial {ini};"
        print(line)
    print(f"  total: current {tot_cur} of {tot_e} ({100 * tot_cur / tot_e:.1f}%), range {pct(min(rates_cur))}-{pct(max(rates_cur))}%;"
          f" initial {tot_ini} of {tot_e} ({100 * tot_ini / tot_e:.1f}%), range {pct(min(rates_ini))}-{pct(max(rates_ini))}%")
    print("stability of oracle and distractor verdicts; bm25-as-client stability; noise floor")
    for name in CELLS:
        st = cells[name]["stability"]
        print(f"  {name:14s} oracle beats {pct(st['oracle']['system beats flat'])}, distractor loses "
              f"{pct(st['distractor']['flat beats system'])}; bm25 {json.dumps(st['bm25'])}; "
              f"noise {cells[name]['noise_floor_discordant']}")


def regrade_report(folder: Path) -> None:
    """Print the per-run accuracies and verdicts under the majority grades, as Table tab:grid needs them."""
    print("===== per-run accuracies (majority grades): client / bm25 / doc_order; closed book; random; verdict")
    for corpus in ("pmc", "locomo"):
        for reader in ("sonnet", "sol"):
            for client in ("oracle", "distractor", "bm25"):
                r = json.loads((folder / f"{corpus}_{reader}_{client}" / "report.json").read_text())
                s = r["schemes"]["majority"]
                a = s["accuracy"]
                comps = s["comparisons"]["evidence"]
                ci = "; ".join(f"{k} {100 * v['ci95_low']:+.1f} to {100 * v['ci95_high']:+.1f}" for k, v in comps.items())
                print(f"  {corpus} {reader} {client}: {100 * a['client']:.1f} / {100 * a['bm25@evidence']:.1f} / "
                      f"{100 * a['doc_order@evidence']:.1f}; cb {100 * a['closed_book']:.1f}; rnd {100 * a['random']:.1f}; "
                      f"{s['verdicts']['evidence'].split(' (')[0]} [{ci}]")


def main() -> None:
    """Parse arguments and print the reports."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", type=Path, action="append", required=True)
    ap.add_argument("--regrade", type=Path)
    args = ap.parse_args()
    for g in args.grid:
        grid_report(g)
    if args.regrade:
        regrade_report(args.regrade)


if __name__ == "__main__":
    main()
