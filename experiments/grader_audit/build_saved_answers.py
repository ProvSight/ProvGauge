#!/usr/bin/env python3
"""Build the saved-answer set that Grader Audit grades: one Regime run's BioASQ answers.

Each row of the BioASQ sample gets the zero-context answer from the Regime run's report
(`system_answer`) and up to 8 of the question's BioASQ gold snippets as evidence
(`retrieved_chunks`), which the answer-key auditor reads.

Usage:
  python experiments/grader_audit/build_saved_answers.py --bioasq PATH/training13b.json \\
      --sample data/samples/bioasq_factoid_100.jsonl \\
      --regime-run results/regime/bioasq_factoid_100_haiku \\
      --out data/samples/bioasq_saved_answers.jsonl
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    """Write each sample row with its saved answer and evidence snippets to --out."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bioasq", type=Path, required=True)
    ap.add_argument("--sample", type=Path, required=True)
    ap.add_argument("--regime-run", type=Path, required=True, help="output folder of a Regime run on --sample")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-snippets", type=int, default=8)
    args = ap.parse_args()

    src = {q["id"]: q for q in json.loads(args.bioasq.read_text())["questions"]}
    details = {d["id"]: d for d in json.loads((args.regime_run / "report.json").read_text())["findings"][0]["details"]}
    n = 0
    with args.out.open("w") as w:
        for line in args.sample.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            snips = [{"id": f"s{i}", "text": s["text"], "rank": i}
                     for i, s in enumerate(src[row["id"]].get("snippets", [])[: args.max_snippets])]
            row.update(system_answer=details[row["id"]]["zero_context_answer"], retrieved_chunks=snips,
                       gold_evidence=[s["id"] for s in snips])
            w.write(json.dumps(row) + "\n")
            n += 1
    print(f"wrote {n} rows to {args.out}")


if __name__ == "__main__":
    main()
