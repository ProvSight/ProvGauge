#!/usr/bin/env python3
"""Plant answer-key errors in a copy of the saved-answer set, to measure auditor recall.

Candidates are the rows the first audit labeled OK (84 in the paper). 30 of them (seed 0)
get a wrong reference answer:
- numeric: a number in the key changed (years move by one, other numbers double plus one),
  for up to 10 keys that contain a number;
- swap: another question's reference answer (an unrelated, plainly wrong key), 10 rows;
- distractor: an entity-like term from the row's own evidence passages that is not the
  answer (a plausible wrong key); rows with no usable term become swaps.
The other unflagged rows stay unchanged and measure the auditor's false-flag rate on a
rerun; rows flagged in the first audit stay unchanged and are scored separately.

Usage:
  python experiments/grader_audit/build_planted_keys.py \\
      --saved-answers data/samples/bioasq_saved_answers.jsonl \\
      --audit-checkpoint results/grader_audit/grader_audit.checkpoint.jsonl \\
      --out data/planted
Writes planted_keys.jsonl (the cases to audit) and planted_keys_truth.jsonl (what was planted).
"""
import argparse
import json
import random
import re
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--saved-answers", type=Path, required=True)
ap.add_argument("--audit-checkpoint", type=Path, required=True, help="checkpoint of the first Grader Audit run")
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()
OUT = args.out
OUT.mkdir(parents=True, exist_ok=True)
rows = [json.loads(l) for l in args.saved_answers.read_text().splitlines() if l.strip()]
audit = {json.loads(l)["id"]: json.loads(l)["key_label"]
         for l in args.audit_checkpoint.read_text().splitlines() if l.strip()}
rng = random.Random(0)
unflagged = [r for r in rows if audit[r["id"]] == "OK"]
picked = rng.sample(unflagged, 30)


def low(t: str) -> str:
    """Lowercase the text, replace each non-alphanumeric character with a space, and collapse whitespace."""
    return " ".join(re.sub(r"[^a-z0-9]", " ", t.lower()).split())


def evidence_terms(row: dict) -> list[str]:
    """Entity-like terms from the evidence that the key does not contain.

    A term qualifies when it is not the first word of a sentence and carries at least two
    capitals or digits (gene and drug symbols such as TNFi or SGLT2, or acronyms), or is a
    run of two or three capitalized words inside a sentence (a named entity).
    """
    keys = {low(a) for a in row["answer"]}
    text = " ".join(c["text"] if isinstance(c, dict) else str(c) for c in row["retrieved_chunks"])
    out = set()
    for sent in re.split(r"(?<=[.!?])\s+", text):
        words = sent.split()
        for w in words[1:]:
            w = w.strip(",;:()[]\"'")
            if len(re.findall(r"[A-Z0-9]", w)) >= 2 and re.search(r"[A-Za-z]", w) and len(w) >= 3:
                out.add(w)
        for m in re.finditer(r"(?<=[a-z,;] )((?:[A-Z][a-z]+ ){1,2}[A-Z][a-z]+)", sent):
            out.add(m.group(1))
    good = []
    for t in sorted(out):
        lt = low(t)
        clean = re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 \-]*[A-Za-z0-9]", t)  # drops fragments such as "O(21C"
        if clean and lt and not any(lt in k or k in lt for k in keys) and lt not in low(row["question"]):
            good.append(t)
    return good


def bump(text: str) -> str:
    """Change the key's numbers: years move by one, other numbers double plus one."""
    def repl(m: re.Match[str]) -> str:
        """Return the changed form of one matched number."""
        v = m.group(0)
        if "." in v:
            return str(round(float(v) * 2 + 1, 2))
        n = int(v)
        return str(n + 1) if 1900 <= n <= 2100 else str(n * 2 + 1)
    if re.search(r"\b(19|20)\d\d\b", text):
        return re.sub(r"\b(?:19|20)\d\d\b", repl, text)
    return re.sub(r"\d+(?:\.\d+)?", repl, text, count=1)


numeric = [r for r in picked if any(re.search(r"\d", a) for a in r["answer"])]
plan = {}
for r in numeric[:10]:
    plan[r["id"]] = "numeric"
rest = [r for r in picked if r["id"] not in plan]
for r in rest[:10]:
    plan[r["id"]] = "swap"
for r in rest[10:]:
    plan[r["id"]] = "distractor" if evidence_terms(r) else "swap"

donors = [r for r in rows if r["id"] not in plan]
truth = []
with (OUT / "planted_keys.jsonl").open("w") as fh:
    for r in rows:
        kind = plan.get(r["id"])
        new = dict(r)
        if kind == "swap":
            donor = rng.choice([d for d in donors if low(d["answer"][0]) not in low(r["system_answer"] + r["question"])])
            new["answer"] = [donor["answer"][0]]
        elif kind == "distractor":
            new["answer"] = [rng.choice(evidence_terms(r))]
        elif kind == "numeric":
            new["answer"] = [bump(a) if re.search(r"\d", a) else a for a in r["answer"]]
        fh.write(json.dumps(new, ensure_ascii=False) + "\n")
        truth.append({"id": r["id"], "planted": kind, "first_audit": audit[r["id"]],
                      "original_answer": r["answer"], "planted_answer": new["answer"]})
(OUT / "planted_keys_truth.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in truth))
counts = {k: sum(1 for t in truth if t["planted"] == k) for k in ("swap", "distractor", "numeric", None)}
print("planted:", counts)
for t in truth:
    if t["planted"]:
        print(f"  {t['planted']:10s} {t['original_answer'][0][:40]!r:44s} -> {t['planted_answer'][0][:40]!r}")
