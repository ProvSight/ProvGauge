#!/usr/bin/env python3
"""Judge and auditor error rates for a Grader Audit run, against your own reference labels.

ProvGauge does not distribute labels derived from BioASQ, so you supply them: a JSONL file
with one row per question,
  {"id": "...", "answer_correct": true|false, "reference_ok": true|false|null, "source": "..."}
where `answer_correct` is your verdict on the system's saved answer, `reference_ok` is your
verdict on the reference answer (null when you did not review the key), and `source`
records who produced the label (for example "reviewed" or "spot check"), which the output
counts. In the paper, 22 rows were reviewed by an author (model drafts that the author
accepted) and 78 received a model spot check.

Rows that the abstention rule marked as declines reach no judge, so an error on such a row
belongs to the rule, not to a judge. The output counts these gate errors separately and
leaves them out of each judge's errors, so every judge's errors cover the same answers.
Pass --regraded with the checkpoint of a Grader Audit run over those rows under the current
rule (any subset of the panel), and the output lists each judge's verdict on them and
whether it matches the label.

Usage:
  python experiments/grader_audit/judge_errors.py \\
      --checkpoint results/grader_audit/grader_audit.checkpoint.jsonl \\
      --labels my_labels.jsonl --out results/judge_errors.json \\
      [--regraded results/gate_regrade/grader_audit.checkpoint.jsonl]
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from provgauge.stats import cohen_kappa, wilson_interval


def jsonl(path: Path) -> list[dict]:
    """Read a JSONL file into a list of rows, skipping blank lines."""
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def main() -> None:
    """Compute judge error rates, kappas, and auditor precision, and write them to --out."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--regraded", type=Path, help="checkpoint of a rerun over the rows that the gate declined")
    args = ap.parse_args()

    ck = {r["id"]: r for r in jsonl(args.checkpoint)}
    regraded = {r["id"]: r for r in jsonl(args.regraded)} if args.regraded else {}
    gate_ids = sorted(i for i, r in ck.items() if r.get("abstained"))
    labels = {r["id"]: r for r in jsonl(args.labels)}
    missing = set(ck) - set(labels)
    if missing:
        raise SystemExit(f"{len(missing)} checkpoint rows have no label, for example {min(missing)}")
    ids = sorted(ck)
    label = {i: bool(labels[i]["answer_correct"]) for i in ids}
    key_ok = {i: labels[i]["reference_ok"] for i in ids if labels[i].get("reference_ok") is not None}
    judges = sorted(next(iter(ck.values()))["verdicts"])
    declined = [i for i in ids if ck[i].get("abstained")]  # still declined by the gate
    graded = [i for i in ids if not ck[i].get("abstained")]

    out: dict[str, Any] = {"n": len(ids), "label_sources": dict(Counter(labels[i].get("source", "unspecified") for i in ids)),
           "label_accuracy": sum(label.values()) / len(ids), "judges": {}, "kappa_vs_label": {}, "pairwise_kappa": {},
           "gate": {"declined_by_old_rule": gate_ids,
                    "gate_errors": sum(1 for i in declined if label[i]),  # correct answers the gate rejected
                    "regrade_under_current_rule": {
                        i: {"label_correct": label[i], "declined_again": bool(regraded[i].get("abstained")),
                            "verdicts": regraded[i]["verdicts"],
                            "matches_label": {j: v == label[i] for j, v in regraded[i]["verdicts"].items()}}
                        for i in gate_ids if i in regraded}}}
    for j in [*judges, "majority"]:
        v = {i: (sum(ck[i]["verdicts"].values()) * 2 > len(judges)) if j == "majority" else ck[i]["verdicts"][j]
             for i in ids}
        strict = sum(1 for i in graded if label[i] and not v[i])   # a correct answer marked wrong
        lenient = sum(1 for i in graded if v[i] and not label[i])  # a wrong answer marked correct
        lo, hi = wilson_interval(strict + lenient, len(graded))
        out["judges"][j] = {"accuracy_reported": sum(v.values()) / len(ids), "errors": strict + lenient,
                            "strict": strict, "lenient": lenient, "n_graded": len(graded),
                            "error_rate": (strict + lenient) / len(graded),
                            "ci95": [lo, hi]}
        out["kappa_vs_label"][j] = cohen_kappa([v[i] for i in graded], [label[i] for i in graded])
    for a in range(len(judges)):
        for b in range(a + 1, len(judges)):
            x, y = judges[a], judges[b]
            out["pairwise_kappa"][f"{x}-{y}"] = cohen_kappa([ck[i]["verdicts"][x] for i in ids],
                                                            [ck[i]["verdicts"][y] for i in ids])

    flagged = [i for i in ids if ck[i]["key_label"] not in (None, "OK")]
    confirmed = [i for i in flagged if i in key_ok and not key_ok[i]]
    out["auditor"] = {"n_flagged": len(flagged),
                      "flags_by_label": dict(Counter(ck[i]["key_label"] for i in flagged)),
                      "flags_confirmed_wrong_key": len(confirmed),
                      "flags_unreviewed": sum(1 for i in flagged if i not in key_ok),
                      "precision": len(confirmed) / len(flagged) if flagged else None}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
