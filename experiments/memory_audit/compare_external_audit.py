#!/usr/bin/env python3
"""Compare our LoCoMo key reviews with an independent audit of LoCoMo's answer keys.

The independent audit (github.com/dial481/locomo-audit, February 2026) publishes
`errors.json`, one entry per questioned key, with an `error_type` and a `question_id` of the
form `locomo_<k>_qa<i>`: `k` indexes the conversations in `locomo10.json` and `i` indexes
that conversation's `qa` list, both from 0. Entries whose `error_type` is `WRONG_CITATION`
question only the cited evidence turn; every other entry is an error that changes a score.
The audit is licensed CC BY-NC 4.0, so this repository leaves it out: download
`errors.json` yourself.

The script maps the audit's ids to ours (`conv-26-q5` and so on), checks each mapped
question against `locomo10.json`, and reads our auditor's labels (`report.json` of each
Grader Audit run) and our review verdicts (`review_sheet.csv` and `key_review_key.jsonl`
of each key-review folder; a later folder overrides an earlier one for the same key). It
then reports:

- the overlap between the audit's errors and our verdicts, and Cohen's kappa on the keys
  that our reviews covered;
- with `--run`, Lift's verdicts on the questions left after removing our defective keys,
  and after also removing every key that the audit lists as a score-changing error, under
  each grade set (the Lift judge, the second judge, and the majority of three);
- with `--write-dispute DIR`, a selection file for `build_key_review.py` that marks as
  DISPUTED every key that the audit lists and our reviews judged sound or never examined,
  and as OK every key that neither source found defective (the pool for controls).

Usage (from the ProvGauge root), after the first two key reviews:
  uv run python experiments/memory_audit/compare_external_audit.py --errors ~/Downloads/errors.json \
    --locomo data/locomo10.json \
    --audit runs/mem0-2026-12-06/all_grader_audit/report.json \
    --audit runs/mem0-400-2026-12-17/key_audit/report.json \
    --review runs/mem0-2026-12-06/key_review --review runs/mem0-400-2026-12-17/key_review \
    --write-dispute runs/mem0-400-2026-12-17/dispute_review
and, after the dispute review, with all three review folders and the Lift run:
  uv run python experiments/memory_audit/compare_external_audit.py --errors ~/Downloads/errors.json \
    --locomo data/locomo10.json --audit ... --audit ... \
    --review runs/mem0-2026-12-06/key_review --review runs/mem0-400-2026-12-17/key_review \
    --review runs/mem0-400-2026-12-17/dispute_review --run runs/mem0-400-2026-12-17
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

ID = re.compile(r"locomo_(\d+)_qa(\d+)$")


def external_errors(path: Path, locomo: list[dict]) -> dict[str, str]:
    """Return the audit's entries as {our question id: error_type}, after checking each question."""
    out = {}
    for e in json.loads(path.read_text(encoding="utf-8")):
        m = ID.match(e["question_id"])
        if m is None:
            raise SystemExit(f"unexpected question_id {e['question_id']!r}")
        conv, qa = locomo[int(m.group(1))], int(m.group(2))
        if conv["qa"][qa]["question"].strip() != e["question"].strip():
            raise SystemExit(f"{e['question_id']}: the question differs from locomo10.json")
        out[f"{conv['sample_id']}-q{qa}"] = e["error_type"]
    return out


def auditor_labels(paths: list[Path]) -> dict[str, str]:
    """Return our auditor's label for every key in the given Grader Audit reports."""
    labels = {}
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        finding = next(f for f in report["findings"] if f["diagnostic"].endswith("(answer key)"))
        labels.update({d["id"]: d["label"] for d in finding["details"]})
    return labels


def review_verdicts(folders: list[Path]) -> dict[str, bool]:
    """Return {question id: True if defective} from the review folders, later folders first."""
    verdicts: dict[str, bool] = {}
    for folder in folders:
        key = {r["item"]: r["id"] for r in map(json.loads, (folder / "key_review_key.jsonl").open())}
        with (folder / "review_sheet.csv").open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["human_verdict"] in ("correct", "incorrect"):
                    verdicts[key[row["item"]]] = row["human_verdict"] == "incorrect"
    return verdicts


def kappa(a: int, b: int, c: int, d: int) -> float:
    """Cohen's kappa for a 2x2 table: both yes, first only, second only, both no."""
    n = a + b + c + d
    po = (a + d) / n
    p1, p2 = (a + b) / n, (a + c) / n
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    return (po - pe) / (1 - pe)


def lift_without(run: Path, removals: dict[str, set[str]], candidates: int) -> dict:
    """Return Lift's verdicts and BM25 comparisons after each removal, for every grade set."""
    import key_defect_bound as kdb
    from regrade_lift import SCHEMES, final_grade

    import provgauge.diagnostics.lift as bm

    rows, regraded = kdb.load_run(run)
    settings = bm.Settings(candidates=candidates)
    out: dict = {}
    for name, ids in removals.items():
        out[name] = {"removed": len(ids & set(rows)), "schemes": {}}
        for scheme in SCHEMES:
            graded = {i: {a: (replace(r, correct=final_grade(regraded[r.key], scheme)) if r.key in regraded else r)
                          for a, r in arms.items()} for i, arms in rows.items() if i not in ids}
            verdicts, comps = kdb.verdicts(graded, settings)
            out[name]["schemes"][scheme] = {
                t: {"verdict": verdicts[t],
                    "bm25": {k: v for k, v in comps[t][f"bm25@{t}"].items() if not isinstance(v, (list, dict))}}
                for t in kdb.TIERS}
    return out


def main() -> None:
    """Parse arguments, compare the two audits, and print and optionally write the results."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--errors", type=Path, required=True, help="errors.json of the independent audit")
    ap.add_argument("--locomo", type=Path, required=True, help="locomo10.json")
    ap.add_argument("--audit", type=Path, action="append", required=True, help="report.json of a key audit")
    ap.add_argument("--review", type=Path, action="append", default=[], help="key-review folder; repeat, oldest first")
    ap.add_argument("--run", type=Path, help="Lift run folder for the analyses without the defective questions")
    ap.add_argument("--candidates", type=int, default=700, help="the Lift run's --candidates")
    ap.add_argument("--write-dispute", type=Path, help="folder for selection.json and dispute_groups.json")
    ap.add_argument("--out", type=Path, help="write the results to this JSON file")
    args = ap.parse_args()

    locomo = json.loads(args.locomo.read_text(encoding="utf-8"))
    external = external_errors(args.errors, locomo)
    labels = auditor_labels(args.audit)
    ours = review_verdicts(args.review)
    keys = set(labels)
    ext_error = {i for i, t in external.items() if t != "WRONG_CITATION" and i in keys}
    ext_citation = {i for i, t in external.items() if t == "WRONG_CITATION" and i in keys}
    defective = {i for i, v in ours.items() if v}

    reviewed = set(ours)
    a = len(defective & ext_error)
    b = len(defective - ext_error)
    c = len((reviewed - defective) & ext_error)
    d = len(reviewed) - a - b - c
    result: dict[str, Any] = {
        "keys": len(keys),
        "external_errors_in_keys": len(ext_error),
        "external_citation_only_in_keys": len(ext_citation),
        "our_defective": sorted(defective),
        "external_errors": {
            "we_confirmed": len(ext_error & defective),
            "we_judged_sound": sorted(ext_error & (reviewed - defective)),
            "not_reviewed": sorted(ext_error - reviewed),
            "not_reviewed_auditor_ok": sorted(i for i in ext_error - reviewed if labels[i] == "OK"),
        },
        "our_defects_not_listed": sorted(defective - ext_error),
        "citation_only_flagged_and_judged_sound": len(
            {i for i in ext_citation if labels[i] != "OK" and ours.get(i) is False}),
        "agreement_on_reviewed_keys": {"n": len(reviewed), "agree": a + d, "both": a, "ours_only": b,
                                       "external_only": c, "kappa": round(kappa(a, b, c, d), 3)
                                       if reviewed else None},
    }
    print(json.dumps({k: v for k, v in result.items() if k != "our_defective"}, indent=1))
    print("our defective keys (for key_defect_bound.py --ids):", " ".join(sorted(defective)))

    if args.run:
        result["lift"] = lift_without(args.run, {"without ours": defective,
                                                 "without ours and external": defective | ext_error},
                                      args.candidates)
        for name, res in result["lift"].items():
            print(f"\n== {name}: {res['removed']} questions removed")
            for scheme, tiers in res["schemes"].items():
                for t, v in tiers.items():
                    x = v["bm25"]
                    print(f"  {scheme} / {t}: BM25 {100 * x['difference']:+.1f} points "
                          f"(95% CI {100 * x['ci95_low']:+.1f} to {100 * x['ci95_high']:+.1f}; "
                          f"Holm p = {x['p_holm']:.3f}) | {v['verdict']}")

    if args.write_dispute:
        disputed = sorted(ext_error - defective)
        pool = sorted(keys - defective - ext_error)
        args.write_dispute.mkdir(parents=True, exist_ok=True)
        details = [{"id": i, "label": "DISPUTED"} for i in disputed] + [{"id": i, "label": "OK"} for i in pool]
        (args.write_dispute / "selection.json").write_text(json.dumps(
            {"findings": [{"diagnostic": "dispute sheet (answer key)", "details": details}]}), encoding="utf-8")
        (args.write_dispute / "dispute_groups.json").write_text(json.dumps({
            "external_audit_only": sorted(ext_error & (reviewed - defective)),
            "external_audit_unreviewed": sorted(ext_error - reviewed),
        }, indent=1) + "\n", encoding="utf-8")
        print(f"\nwrote {len(disputed)} disputed keys and a pool of {len(pool)} controls to {args.write_dispute}")

    if args.out:
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
