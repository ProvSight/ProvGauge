#!/usr/bin/env python3
"""Build and score a blind human review of the answer keys that the Grader Audit flagged.

The sheet mixes every key that the auditor flagged with an equal number of keys that it
labeled OK, shuffled, so that membership in the sheet does not reveal the auditor's label.
Each row shows the question, the reference answer, the cited evidence turn, and the turns
around it in the same conversation. The reviewer decides whether the whole conversation
supports the key; review_ui.py shows the whole conversation and searches it. The
auditor's labels and reasons go to a separate key file that the scoring step reads.

The sheet works with review_ui.py, which shows a sheet without an answer_to_grade column as
an answer-key review: "Key sound" is stored as correct, "Key defective" as incorrect, and
"Unsure" means the reviewer cannot decide. For a defective key,
the reviewer writes WRONG, AMBIGUOUS, or UNSUPPORTED in the key_problem field, with the
reason.

The sheet carries third-party benchmark text, so it stays in the local run folder.

Usage (from the ProvGauge root):
  python3 experiments/memory_audit/build_key_review.py \
    --audit runs/mem0-2026-12-06/all_grader_audit/report.json \
    --saved runs/mem0-2026-12-06/all/saved_answers.jsonl \
    --corpus runs/preprint/locomo/corpus.jsonl \
    --out runs/mem0-2026-12-06/key_review
  python3 experiments/memory_audit/review_ui.py --review runs/mem0-2026-12-06/key_review \
    --corpus runs/preprint/locomo/corpus.jsonl
  python3 experiments/memory_audit/build_key_review.py --score --out runs/mem0-2026-12-06/key_review
"""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--audit", type=Path, help="report.json of the Grader Audit run")
ap.add_argument("--saved", type=Path, help="saved_answers.jsonl that the Grader Audit read")
ap.add_argument("--corpus", type=Path, help="corpus.jsonl with one row per conversation turn")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--controls", type=int, default=0, help="OK keys to mix in (default: as many as flagged)")
ap.add_argument("--context", type=int, default=3, help="turns shown before and after the evidence turn")
ap.add_argument("--seed", type=int, default=20261218)
ap.add_argument("--score", action="store_true", help="score a completed sheet against the key file")
ap.add_argument("--instructions", action="store_true",
                help="rewrite only INSTRUCTIONS.md from the key file, leaving the sheet unchanged")
args = ap.parse_args()


def score() -> None:
    """Compares the reviewer's verdicts with the auditor's labels and writes key_review_score.json."""
    key = {r["item"]: r for r in map(json.loads, (args.out / "key_review_key.jsonl").open())}
    with (args.out / "review_sheet.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    blank = [r["item"] for r in rows if not r["human_verdict"]]
    if blank:
        raise SystemExit(f"{len(blank)} items lack a verdict: {', '.join(blank)}")
    tally: Counter = Counter()
    items = []
    for r in rows:
        k = key[r["item"]]
        flagged = k["auditor_label"] != "OK"
        tally[("flagged" if flagged else "control", r["human_verdict"])] += 1
        items.append({"item": r["item"], "id": k["id"], "auditor_label": k["auditor_label"],
                      "human_verdict": r["human_verdict"], "key_problem": r["key_problem"]})
    result = {
        "flagged": {"n": sum(v for (g, _), v in tally.items() if g == "flagged"),
                    "confirmed_defective": tally[("flagged", "incorrect")],
                    "judged_sound": tally[("flagged", "correct")],
                    "unsure": tally[("flagged", "unsure")]},
        "controls": {"n": sum(v for (g, _), v in tally.items() if g == "control"),
                     "judged_defective": tally[("control", "incorrect")],
                     "judged_sound": tally[("control", "correct")],
                     "unsure": tally[("control", "unsure")]},
        "items": items,
    }
    (args.out / "key_review_score.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "items"}, indent=2))


def build() -> None:
    """Writes review_sheet.csv, key_review_key.jsonl, and INSTRUCTIONS.md to the output folder."""
    report = json.load(args.audit.open())
    finding = next(f for f in report["findings"] if f["diagnostic"].endswith("(answer key)"))
    labels = {d["id"]: d for d in finding["details"]}
    saved = {r["id"]: r for r in map(json.loads, args.saved.open())}
    turns = [json.loads(line) for line in args.corpus.open() if line.strip()]
    index = {t["id"]: i for i, t in enumerate(turns)}

    flagged = sorted(i for i, d in labels.items() if d["label"] != "OK")
    ok = sorted(i for i, d in labels.items() if d["label"] == "OK")
    rng = random.Random(args.seed)
    picked = flagged + rng.sample(ok, min(args.controls or len(flagged), len(ok)))
    rng.shuffle(picked)

    def evidence(case_id: str) -> str:
        """Returns the cited turns, marked, with the turns around them in the same conversation."""
        cited = [c["id"] for c in saved[case_id]["source_passages"]]
        lines = []
        for cid in cited:
            i = index[cid]
            doc = turns[i]["doc_id"]
            for j in range(max(0, i - args.context), min(len(turns), i + args.context + 1)):
                if turns[j]["doc_id"] != doc:
                    continue
                mark = ">> " if turns[j]["id"] in cited else "   "
                lines.append(f"{mark}{turns[j]['text']}")
            lines.append("")
        return "\n".join(lines).rstrip()

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "review_sheet.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "question", "reference_answer", "evidence_turn",
                    "human_verdict", "key_problem", "note"])
        for n, case_id in enumerate(picked, start=1):
            s = saved[case_id]
            w.writerow([n, s["question"], s["answer"], evidence(case_id), "", "", ""])
    with (args.out / "key_review_key.jsonl").open("w", encoding="utf-8") as fh:
        for n, case_id in enumerate(picked, start=1):
            d = labels[case_id]
            fh.write(json.dumps({"item": str(n), "id": case_id, "auditor_label": d["label"],
                                 "auditor_reason": d.get("reason", "")}) + "\n")
    write_instructions(len(picked), len(flagged))
    print(f"wrote {len(picked)} items ({len(flagged)} flagged, {len(picked) - len(flagged)} controls) to {args.out}")


def write_instructions(n: int, f: int) -> None:
    """Writes INSTRUCTIONS.md for a sheet of `n` items, `f` of them flagged."""
    text = INSTRUCTIONS.format(n=n, f=f, c=n - f, out=args.out.as_posix())
    (args.out / "INSTRUCTIONS.md").write_text(text, encoding="utf-8")


INSTRUCTIONS = """# Human review of the LoCoMo answer keys

`review_sheet.csv` holds {n} LoCoMo questions from the Mem0 audit. A person judges whether
the whole conversation supports each reference answer (the key) as an answer to the question
as written. The result tells the paper how many of the auditor's flags on LoCoMo are real
key defects, and which defective keys to use in the bound on Lift's verdicts.

## The review judges the key against the whole conversation

Mem0 ingested the whole conversation, and the judges grade every answer against the key. A
wrong key therefore changes grades, and a sound key with a poor citation changes none. The
review asks whether the key is right for the conversation.

The auditor (Claude Opus 5.5) saw only the question, the key, and the turn that LoCoMo cites
as evidence. The review does not repeat that judgment: it decides whether each flag points
to a key that is actually defective.

## The sheet hides the auditor's labels

{f} items are keys that the auditor flagged as WRONG, AMBIGUOUS, or UNSUPPORTED. {c} items are
keys that it labeled OK. The rows are shuffled. The labels and the auditor's reasons are in
`key_review_key.jsonl`; leave that file closed until the sheet is complete.

## A local page shows the whole conversation and records the verdicts

From the ProvGauge root, run:

```
python3 experiments/memory_audit/review_ui.py --review {out} \\
  --corpus runs/preprint/locomo/corpus.jsonl
```

The conversation card first shows the cited turn, marked `>>`, with the three turns before
and after it. Two controls under the card cover the rest of the conversation:

- **Show the whole conversation** lists every turn of the conversation, in order, with the
  cited turn highlighted and scrolled into view.
- **Search the whole conversation** lists every turn that contains a word or phrase (press
  Enter). Search for the names, places, and dates in the question and the key.

## Each item follows the same steps

1. Read the question and the key.
2. Find the answer in the conversation: start at the cited turn, then use the whole
   conversation and the search as needed.
3. Record a verdict:
   - **Key sound (c):** the conversation supports the key as an answer to the question as
     written.
   - **Key defective (i):** write WRONG, AMBIGUOUS, or UNSUPPORTED in the defect field,
     followed by the reason.
   - **Unsure (u):** the conversation is not enough to decide.
4. If the key is sound but the cited turn fails to support it, mark the key sound and write
   in the note where the conversation supports it, for example "cited turn fails to support;
   key supported at D7:5". The paper counts these citation errors separately.

## Defect labels

- **WRONG:** the conversation contradicts the key for the question as asked. This includes a
  question that names the wrong speaker, where the key gives the other speaker's answer.
- **AMBIGUOUS:** the question admits several defensible answers that the key does not
  accept, or the key answers a different question, so a correct answer could be graded
  wrong. A key that gives only part of the answer the conversation supports (for example,
  one of two pieces of advice) is AMBIGUOUS; write "incomplete" and the missing part in the
  reason.
- **UNSUPPORTED:** no turn in the conversation contains or implies the key.

A difference in wording that leaves every grade unchanged is not a defect. The test is
whether the key would lead a judge to accept a wrong answer or reject a right one.

## Scoring

When every item has a verdict, run:

```
python3 experiments/memory_audit/build_key_review.py --score --out {out}
```

The score lists how many flagged keys the review confirmed as defective and how many control
keys the review found defective.
"""

if args.score:
    score()
elif args.instructions:
    rows = [json.loads(line) for line in (args.out / "key_review_key.jsonl").open() if line.strip()]
    write_instructions(len(rows), sum(1 for r in rows if r["auditor_label"] != "OK"))
    print(f"rewrote {args.out / 'INSTRUCTIONS.md'}")
else:
    if not (args.audit and args.saved and args.corpus):
        raise SystemExit("--audit, --saved, and --corpus are required to build the sheet")
    build()
