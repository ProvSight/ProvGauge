#!/usr/bin/env python3
"""Build planted-client inputs for the Lift calibration on PMC case reports.

Corpus: every paragraph of the 133 case reports, one passage each, doc_id = PMC id.
Questions: 120 sampled (seed 0) from those whose gold snippet lies inside one paragraph.
Three simulated client systems, each with a known correct verdict:

- oracle: retrieves the paragraph that holds the gold snippet. The client cannot lose to
  flat retrieval; a "flat retrieval beats the system" verdict is an error.
- distractor: retrieves two other paragraphs of the same case report, neither containing
  the answer. A verdict other than "flat retrieval beats the system" is an error.
- bm25: retrieves BM25's own top 3 paragraphs, so the baseline at the same budget receives
  nearly the same evidence. The true difference is zero; a significant verdict in either
  direction is a false positive.

Usage:
  python experiments/lift/build_pmc.py --raw data/pmc-case-reports/raw.jsonl \\
      --qa data/pmc-case-reports/qa.jsonl --out data/lift/pmc
"""

import argparse
import json
import random
import re
from pathlib import Path

from provgauge.retrieval import BM25, Passage

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--raw", type=Path, required=True, help="raw.jsonl from fetch_pmc_case_reports.py")
ap.add_argument("--qa", type=Path, required=True, help="qa.jsonl from build_pmc_qa.py")
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()
OUT = args.out
OUT.mkdir(parents=True, exist_ok=True)
N, SEED = 120, 0


def norm(t: str) -> str:
    """Lowercase the text, keep letters, digits, periods, percent signs, and spaces, and collapse whitespace."""
    return " ".join(re.sub(r"[^a-z0-9.% ]", " ", t.lower()).split())


passages: list[Passage] = []
by_doc: dict[str, list[Passage]] = {}
for line in args.raw.open():
    doc = json.loads(line)
    for i, para in enumerate(doc["body_paragraphs"]):
        if para.strip():
            p = Passage(f"{doc['pmcid']}-p{i}", para.strip(), doc["pmcid"], len(passages))
            passages.append(p)
            by_doc.setdefault(doc["pmcid"], []).append(p)

usable = []
for line in args.qa.open():
    q = json.loads(line)
    snippet = norm(q["snippets"][0]["text"]) if q.get("snippets") else ""
    paras = by_doc.get(q["pmcid"], [])
    gold = [p for p in paras if snippet and snippet in norm(p.text)]
    others = [p for p in paras if p not in gold and norm(q["answer"]) not in norm(p.text)]
    if len(gold) == 1 and len(others) >= 2 and q["answer"].strip():
        usable.append((q, gold[0], others))

rng = random.Random(SEED)
sample = rng.sample(usable, N)
index = BM25(passages)

with (OUT / "corpus.jsonl").open("w") as fh:
    for p in passages:
        fh.write(json.dumps({"id": p.id, "text": p.text, "doc_id": p.doc_id}) + "\n")


def chunk(p: Passage) -> dict:
    """Return the retrieved-chunk row for one passage."""
    return {"id": p.id, "text": p.text}


clients: dict[str, list[dict]] = {"oracle": [], "distractor": [], "bm25": []}
for q, gold_passage, others in sample:
    base = {"id": q["id"], "question": q["query"], "answer": q["answer"]}
    clients["oracle"].append({**base, "retrieved_chunks": [chunk(gold_passage)]})
    picks = random.Random(f"{SEED}:{q['id']}").sample(others, 2)
    clients["distractor"].append({**base, "retrieved_chunks": [chunk(p) for p in picks]})
    clients["bm25"].append({**base, "retrieved_chunks": [chunk(passages[i]) for i in index.search(q["query"], 3)]})

for name, rows in clients.items():
    with (OUT / f"cases_{name}.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

gold_in_bm25 = sum(1 for (q, gold, _), r in zip(sample, clients["bm25"], strict=True) if gold.id in {c["id"] for c in r["retrieved_chunks"]})
print(f"{len(passages)} passages, {len(usable)} usable questions, {N} sampled; "
      f"gold paragraph in BM25 top 3 for {gold_in_bm25}/{N}")
