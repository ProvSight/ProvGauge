#!/usr/bin/env python3
"""Error rates of the free string judges (exact, contains, contains-spelling) against your own labels.

The script grades the saved answers with each string judge and compares every verdict with
the labels file that `judge_errors.py` reads (one row per question with `id` and
`answer_correct`). It makes no model calls. The output has the same per-judge fields as
`judge_errors.py`, so the string judges sit in one table with the LLM judges.

Usage:
  python experiments/grader_audit/string_judge_errors.py \\
      --saved data/samples/bioasq_saved_answers.jsonl \\
      --labels my_labels.jsonl --out results/string_judge_errors.json
"""

import argparse
import json
from pathlib import Path
from typing import Any

from provgauge.judges import ContainsJudge, ExactJudge, Judge
from provgauge.stats import cohen_kappa, wilson_interval


def jsonl(path: Path) -> list[dict]:
    """Read a JSONL file into a list of rows, skipping blank lines."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    """Grade the saved answers with each string judge and write the error rates to --out."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--saved", type=Path, required=True, help="JSONL with id, question, answer, system_answer.")
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    saved = jsonl(args.saved)
    labels = {r["id"]: bool(r["answer_correct"]) for r in jsonl(args.labels)}
    missing = [r["id"] for r in saved if r["id"] not in labels]
    if missing:
        raise SystemExit(f"{len(missing)} saved answers have no label, for example {missing[0]}")

    judges: list[Judge] = [ExactJudge(), ContainsJudge(), ContainsJudge(spelling=True)]
    out: dict[str, Any] = {"n": len(saved), "label_accuracy": sum(labels[r["id"]] for r in saved) / len(saved),
                           "judges": {}, "kappa_vs_label": {}, "lenient_ids": {}}
    for judge in judges:
        verdicts, truth, lenient_ids = [], [], []
        strict = lenient = 0
        for r in saved:
            refs = r["answer"] if isinstance(r["answer"], list) else [r["answer"]]
            v = judge.score(r["question"], [x for x in refs if x], r["system_answer"]).correct
            label = labels[r["id"]]
            strict += label and not v   # a correct answer marked wrong
            if v and not label:         # a wrong answer marked correct
                lenient += 1
                lenient_ids.append(r["id"])
            verdicts.append(v)
            truth.append(label)
        lo, hi = wilson_interval(strict + lenient, len(saved))
        out["judges"][judge.name] = {"accuracy_reported": sum(verdicts) / len(saved), "errors": strict + lenient,
                                     "strict": strict, "lenient": lenient,
                                     "error_rate": (strict + lenient) / len(saved), "ci95": [lo, hi]}
        out["kappa_vs_label"][judge.name] = cohen_kappa(verdicts, truth)
        out["lenient_ids"][judge.name] = lenient_ids
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
