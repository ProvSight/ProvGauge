#!/usr/bin/env python3
"""Score the planted-key audit: recall per kind of planted error, and false flags on untouched keys.

Usage:
  python experiments/grader_audit/score_planted_keys.py --truth data/planted/planted_keys_truth.jsonl \\
      --checkpoint results/planted_keys/grader_audit.checkpoint.jsonl --out results/planted_keys_score.json
"""

import argparse
import json
from pathlib import Path
from typing import Any


def main() -> None:
    """Write auditor recall per planted kind and the flag counts on unchanged keys to --out."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--truth", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True, help="checkpoint of the Grader Audit run on planted keys")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    truth = {json.loads(l)["id"]: json.loads(l) for l in args.truth.read_text().splitlines() if l.strip()}
    run = {json.loads(l)["id"]: json.loads(l) for l in args.checkpoint.read_text().splitlines() if l.strip()}
    out: dict[str, Any] = {"recall": {}, "labels_on_planted": {}}
    for kind in ("swap", "distractor", "numeric"):
        ids = [i for i, t in truth.items() if t["planted"] == kind and run[i]["key_error"] is None]
        caught = [i for i in ids if run[i]["key_label"] != "OK"]
        out["recall"][kind] = {"n": len(ids), "flagged": len(caught), "rate": len(caught) / len(ids) if ids else None}
        for i in ids:
            out["labels_on_planted"][run[i]["key_label"]] = out["labels_on_planted"].get(run[i]["key_label"], 0) + 1
    planted = [i for i, t in truth.items() if t["planted"] and run[i]["key_error"] is None]
    flagged = sum(run[i]["key_label"] != "OK" for i in planted)
    out["recall"]["all"] = {"n": len(planted), "flagged": flagged, "rate": flagged / len(planted) if planted else None}
    clean = [i for i, t in truth.items() if not t["planted"] and t["first_audit"] == "OK" and run[i]["key_error"] is None]
    out["false_flags_on_untouched"] = {"n": len(clean), "flagged": sum(run[i]["key_label"] != "OK" for i in clean)}
    prior = [i for i, t in truth.items() if t["first_audit"] != "OK" and run[i]["key_error"] is None]
    out["first_audit_flags_reflagged"] = {"n": len(prior), "flagged": sum(run[i]["key_label"] != "OK" for i in prior)}
    out["missed"] = [{"kind": truth[i]["planted"], "original": truth[i]["original_answer"][0],
                      "planted": truth[i]["planted_answer"][0], "reason": run[i]["key_reason"]}
                     for i in planted if run[i]["key_label"] == "OK"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
