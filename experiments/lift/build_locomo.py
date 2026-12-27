#!/usr/bin/env python3
"""Build planted-client Lift inputs from LoCoMo (conversational agent memory).

Corpus: every dialogue turn of the 10 LoCoMo conversations, one passage each, written as
"[session date] Speaker: text" (plus the image caption when the turn shares a photo), with
doc_id = the conversation id. Line order follows the conversation, so the document-order
baseline sees turns in the order they were spoken.

Questions: 120 sampled (seed 0) from the single-hop and temporal questions (LoCoMo
categories 4 and 2) that cite exactly one evidence turn. The same three simulated clients as
the PMC calibration:
- oracle: the evidence turn;
- distractor: two other turns of the same conversation that do not contain the answer;
- bm25: BM25's own top 3 turns within the question's conversation.

Every case carries corpus_scope = its conversation id, because a memory system searches
only the current user's history; the baselines then search the same scope.

LoCoMo: obtain locomo10.json from the authors' repository (github.com/snap-research/locomo).

Usage:
  python experiments/lift/build_locomo.py --locomo PATH/locomo10.json --out data/lift/locomo
"""

import argparse
import json
import random
import re
from pathlib import Path

from provgauge.retrieval import BM25, Passage

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--locomo", type=Path, required=True, help="locomo10.json")
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()
SRC, OUT = args.locomo, args.out
N, SEED = 120, 0
OUT.mkdir(parents=True, exist_ok=True)


def norm(t: str) -> str:
    """Lowercase the text, keep letters, digits, and spaces, and collapse whitespace."""
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(t).lower()).split())


data = json.loads(SRC.read_text())
passages: list[Passage] = []
turn: dict[tuple[str, str], Passage] = {}
by_conv: dict[str, list[Passage]] = {}
for conv in data:
    cid, c = conv["sample_id"], conv["conversation"]
    sessions = sorted(int(k.split("_")[1]) for k in c if re.fullmatch(r"session_\d+", k))
    for s in sessions:
        date = c.get(f"session_{s}_date_time", "")
        for t in c[f"session_{s}"]:
            text = f"[{date}] {t['speaker']}: {t['text']}"
            if t.get("blip_caption"):
                text += f" [shares a photo: {t['blip_caption']}]"
            p = Passage(f"{cid}:{t['dia_id']}", text, cid, len(passages))
            passages.append(p)
            turn[(cid, t["dia_id"])] = p
            by_conv.setdefault(cid, []).append(p)

usable = []
for conv in data:
    cid = conv["sample_id"]
    for k, q in enumerate(conv["qa"]):
        if q.get("category") not in (2, 4) or len(q.get("evidence", [])) != 1 or "answer" not in q:
            continue
        gold = turn.get((cid, q["evidence"][0]))
        answer = str(q["answer"]).strip()
        others = [p for p in by_conv[cid] if p is not gold and norm(answer) not in norm(p.text)]
        if gold and answer and len(others) >= 2:
            usable.append((f"{cid}-q{k}", q, answer, gold, others))

rng = random.Random(SEED)
sample = rng.sample(usable, N)
index = BM25(passages)
scope = {cid: {p.position for p in ps} for cid, ps in by_conv.items()}

with (OUT / "corpus.jsonl").open("w") as fh:
    for p in passages:
        fh.write(json.dumps({"id": p.id, "text": p.text, "doc_id": p.doc_id}, ensure_ascii=False) + "\n")


def chunk(p: Passage) -> dict:
    """Return the retrieved-chunk row for one passage."""
    return {"id": p.id, "text": p.text}


clients: dict[str, list[dict]] = {"oracle": [], "distractor": [], "bm25": []}
for qid, q, answer, gold, others in sample:
    cid = qid.split("-q")[0]
    base = {"id": qid, "question": q["question"], "answer": answer, "category": q["category"], "corpus_scope": cid}
    clients["oracle"].append({**base, "retrieved_chunks": [chunk(gold)]})
    picks = random.Random(f"{SEED}:{qid}").sample(others, 2)
    clients["distractor"].append({**base, "retrieved_chunks": [chunk(p) for p in picks]})
    clients["bm25"].append({**base, "retrieved_chunks": [chunk(passages[i]) for i in index.search(q["question"], 3, allowed=scope[cid])]})

for name, rows in clients.items():
    with (OUT / f"cases_{name}.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

hit = sum(1 for (_, _, _, gold, _), r in zip(sample, clients["bm25"], strict=True) if gold.id in {c["id"] for c in r["retrieved_chunks"]})
same_conv = sum(1 for (qid, *_), r in zip(sample, clients["bm25"], strict=True)
                for c in r["retrieved_chunks"] if c["id"].split(":")[0] == qid.split("-q")[0])
print(f"{len(passages)} turns, {len(usable)} usable questions, {N} sampled; evidence turn in BM25 top 3 for "
      f"{hit}/{N}; {same_conv}/{3 * N} BM25 turns come from the question's own conversation")
for name, rows in clients.items():
    chars = sum(len(c["text"]) for r in rows for c in r["retrieved_chunks"]) / len(rows)
    print(f"  {name}: about {chars / 4:.0f} tokens of evidence per question")
