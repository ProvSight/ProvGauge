#!/usr/bin/env python3
"""Extend the paper's 120 LoCoMo questions with further questions drawn by the same rule.

experiments/lift/build_locomo.py samples 120 questions (seed 0) from the LoCoMo single-hop and
temporal questions (categories 4 and 2) that cite exactly one evidence turn. This script
applies the same filter, keeps those 120 questions, and draws the remaining questions at
random (seed "extend:0") from the usable questions that the first sample left out. The union
of a uniform random sample and a uniform random sample of the remainder is a uniform random
sample of the total size, so the extended set is a random sample of --n usable questions
that contains the paper's 120.

The output holds the question fields only (id, question, answer, category, corpus_scope),
which is what experiments/memory_audit/mem0_locomo.py reads. --new-only writes only the
added questions.

Usage (from the ProvGauge root):
  python experiments/memory_audit/extend_locomo_sample.py --locomo PATH/locomo10.json \\
    --cases runs/preprint/locomo/cases_bm25.jsonl --n 400 --out OUT.jsonl [--new-only]
"""

import argparse
import json
import random
import re
from pathlib import Path


def norm(t: str) -> str:
    """Lowercase the text, keep letters, digits, and spaces, and collapse whitespace."""
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(t).lower()).split())


def usable_questions(data: list[dict]) -> list[dict]:
    """Return the questions that build_locomo.py can sample, in its order, as case rows."""
    turn: dict[tuple[str, str], str] = {}
    by_conv: dict[str, list[str]] = {}
    for conv in data:
        cid, c = conv["sample_id"], conv["conversation"]
        sessions = sorted(int(k.split("_")[1]) for k in c if re.fullmatch(r"session_\d+", k))
        for s in sessions:
            date = c.get(f"session_{s}_date_time", "")
            for t in c[f"session_{s}"]:
                text = f"[{date}] {t['speaker']}: {t['text']}"
                if t.get("blip_caption"):
                    text += f" [shares a photo: {t['blip_caption']}]"
                turn[(cid, t["dia_id"])] = text
                by_conv.setdefault(cid, []).append(text)
    rows = []
    for conv in data:
        cid = conv["sample_id"]
        for k, q in enumerate(conv["qa"]):
            if q.get("category") not in (2, 4) or len(q.get("evidence", [])) != 1 or "answer" not in q:
                continue
            gold = turn.get((cid, q["evidence"][0]))
            answer = str(q["answer"]).strip()
            others = [p for p in by_conv[cid] if p is not gold and norm(answer) not in norm(p)]
            if gold and answer and len(others) >= 2:
                rows.append({"id": f"{cid}-q{k}", "question": q["question"], "answer": answer,
                             "category": q["category"], "corpus_scope": cid})
    return rows


def main() -> None:
    """Write the extended (or the added) questions to --out."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--locomo", type=Path, required=True, help="locomo10.json")
    ap.add_argument("--cases", type=Path, required=True, help="the 120-question case file from build_locomo.py")
    ap.add_argument("--n", type=int, required=True, help="total number of questions")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--new-only", action="store_true", help="write only the added questions")
    args = ap.parse_args()

    usable = usable_questions(json.loads(args.locomo.read_text()))
    by_id = {r["id"]: r for r in usable}
    first = [json.loads(line)["id"] for line in args.cases.read_text().splitlines() if line.strip()]
    missing = [i for i in first if i not in by_id]
    if missing:
        raise SystemExit(f"{len(missing)} questions of --cases fail the filter, for example {missing[0]}")
    rest = [r for r in usable if r["id"] not in set(first)]
    extra = args.n - len(first)
    if not 0 <= extra <= len(rest):
        raise SystemExit(f"--n must lie between {len(first)} and {len(first) + len(rest)}")
    added = random.Random("extend:0").sample(rest, extra)
    rows = added if args.new_only else [by_id[i] for i in first] + added
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(usable)} usable questions; kept {len(first)}, added {extra}; wrote {len(rows)} to {args.out}")


if __name__ == "__main__":
    main()
