#!/usr/bin/env python3
"""Build answer-key audit input for LoCoMo questions that have no Lift oracle run.

The answer-key auditor reads each question's evidence from `source_passages`. For the
paper's first 120 LoCoMo questions, build_saved_answers.py takes the evidence turn from the
oracle cases. The 280 questions that extend the Mem0 audit to 400 have no oracle cases, so
this script looks up each question's cited evidence turn in LoCoMo and copies that turn's
text from the corpus, in the format of experiments/lift/build_locomo.py.

A question id has the form `<conversation>-q<k>`, where k is the question's position
(counted from 0) in that conversation's list of questions in LoCoMo. Each row of the output
contains id, question, answer, and source_passages, which is the input that
`provgauge grader-audit --keys-only` reads.

Usage:
  python3 experiments/memory_audit/build_key_audit_cases.py --locomo data/locomo10.json \
    --questions runs/mem0-400-2026-12-17/questions_new.jsonl \
    --corpus runs/preprint/locomo/corpus.jsonl --out runs/mem0-400-2026-12-17/key_audit_cases.jsonl
"""

import argparse
import json
import re
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--locomo", type=Path, required=True, help="locomo10.json")
ap.add_argument("--questions", type=Path, required=True, help="JSONL with id, question, answer per line")
ap.add_argument("--corpus", type=Path, required=True, help="corpus.jsonl from build_locomo.py")
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()

qa = {conv["sample_id"]: conv["qa"] for conv in json.loads(args.locomo.read_text(encoding="utf-8"))}
corpus = {r["id"]: r["text"] for r in map(json.loads, args.corpus.open(encoding="utf-8"))}

rows = []
for line in args.questions.open(encoding="utf-8"):
    case = json.loads(line)
    m = re.fullmatch(r"(.+)-q(\d+)", case["id"])
    if not m:
        raise SystemExit(f"unexpected question id: {case['id']}")
    cid, k = m.group(1), int(m.group(2))
    q = qa[cid][k]
    if q["question"] != case["question"] or str(q["answer"]).strip() != case["answer"]:
        raise SystemExit(f"{case['id']}: the question or answer differs from LoCoMo")
    if len(q.get("evidence", [])) != 1:
        raise SystemExit(f"{case['id']}: expected exactly one evidence turn")
    pid = f"{cid}:{q['evidence'][0]}"
    if pid not in corpus:
        raise SystemExit(f"{case['id']}: evidence turn {pid} is missing from the corpus")
    rows.append({"id": case["id"], "question": case["question"], "answer": case["answer"],
                 "source_passages": [{"id": pid, "text": corpus[pid]}]})

with args.out.open("w", encoding="utf-8") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"{len(rows)} questions with their evidence turns written to {args.out}")
