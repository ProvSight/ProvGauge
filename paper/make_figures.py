"""Render the paper's figures from saved results (no model calls).

Reads the output of experiments/lift/score_grid.py and writes paper/figures/detection_curve.pdf: one panel
per corpus and reader, x = planted accuracy difference, y = share of replicates that
returned the verdict in the planted direction ("system beats flat" for a gain, "flat
beats system" for a loss), one line per sample size.

Usage (from the ProvGauge root):
  uv run --with matplotlib python paper/make_figures.py --grid results/lift_grid.json
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "figures"
TITLES = {"pmc_sonnet": "PMC, Claude Sonnet 5.5", "pmc_sol": "PMC, GPT-6.2 Sol",
          "locomo_sonnet": "LoCoMo, Claude Sonnet 5.5", "locomo_sol": "LoCoMo, GPT-6.2 Sol"}
# Sequential blue steps (light to dark) for increasing sample size.
SIZES = {100: "#84b9f3", 200: "#257de0", 400: "#0f4a96"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def main() -> None:
    """Read the grid results and write the detection-curve figure as PDF and PNG."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", type=Path, required=True, help="JSON written by experiments/lift/score_grid.py")
    args = ap.parse_args()
    cells = {c["cell"]: c for c in json.loads(args.grid.read_text())}
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                         "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "serif"})
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.4), sharey=True)
    for ax, (key, title) in zip(axes, TITLES.items(), strict=True):
        for n, color in SIZES.items():
            pts = []
            for row in cells[key]["curve"]:
                if row["n"] != n or row["target"] == 0:
                    continue
                hit = row["system beats flat"] if row["target"] > 0 else row["flat beats system"]
                pts.append((100 * row["planted_effect"], 100 * hit))
            pts.sort()
            for side, label in ((lambda x: x < 0, None), (lambda x: x > 0, f"n = {n}")):
                seg = [p for p in pts if side(p[0])]
                ax.plot(*zip(*seg, strict=True), color=color, lw=1.5, marker="o", ms=3, label=label)
        ax.set_title(title, fontsize=8, color=TEXT)
        ax.set_xticks([-10, -5, 5, 10, 15])
        ax.axvline(0, color=GRID, lw=0.8, zorder=0)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_ylim(0, 104)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_ylabel("Correct-direction verdicts (%)")
    fig.supxlabel("Planted accuracy difference (points): loss left of zero, gain right", fontsize=8, color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "detection_curve.pdf")
    fig.savefig(OUT / "detection_curve.png", dpi=200)


if __name__ == "__main__":
    main()
