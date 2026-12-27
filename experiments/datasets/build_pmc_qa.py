#!/usr/bin/env python3
"""Build instance-specific question-answer pairs from PMC case reports with a Claude model.

Usage (from the ProvGauge root, with ANTHROPIC_API_KEY set):
  uv run python experiments/datasets/build_pmc_qa.py \\
      --in data/pmc-case-reports/raw.jsonl \\
      --out data/pmc-case-reports/qa.jsonl \\
      --n-per-report 2 --budget-usd 8

For each case report, the model proposes up to `--n-per-report` pairs. A pair is kept only
when its answer appears verbatim in the report body and its evidence text can be located in
the body; the evidence span is stored with character offsets. The paper's question set was
built with claude-opus-4-7 (the default here). Model output varies between runs, so a rebuild
produces a different question set.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from provgauge.cost import BudgetExceeded, CostGuard, MeteredProvider
from provgauge.providers.anthropic_provider import AnthropicProvider

SYSTEM = (
    "You are constructing controlled experimental stimuli for an "
    "interpretability study of language-model context-following on "
    "patient-specific clinical case reports.\n\n"
    "Your job is to extract Q&A pairs from a single PMC case report "
    "that are *instance-specific*: the answer should only be derivable "
    "from this case report, not from general clinical training data.\n\n"
    "Each Q&A pair must satisfy ALL of the following:\n"
    "1. The question is concise (≤25 words) and unambiguous.\n"
    "2. The answer is short (≤10 words; a specific value, name, dose, "
    "or finding).\n"
    "3. The answer text appears VERBATIM in the report body.\n"
    "4. You give the exact sentence (or short paragraph, ≤3 sentences) "
    "containing the answer.\n"
    "5. The fact is patient-specific or case-specific (e.g., this "
    "patient's WBC, the dose administered in this case, the specific "
    "imaging finding). NOT general medical knowledge.\n\n"
    "Avoid questions whose answers a model could derive from medical "
    "training (e.g. 'What enzyme does aspirin inhibit?' is BAD; "
    "'What dose of aspirin was administered to this patient on day 3?' "
    "is GOOD).\n\n"
    "Reply in JSON only, as a list of objects with keys: "
    "`question`, `answer`, `evidence_text`. Do not include any other "
    "text. If you cannot construct N high-quality instance-specific "
    "pairs from this report, return fewer."
)


def build_user(body: str, n: int) -> str:
    """Return the user prompt that requests up to n question-answer pairs from one report body."""
    return (
        f"Generate up to {n} instance-specific Q&A pairs for this "
        f"patient case report.\n\n"
        f"=== CASE REPORT ===\n{body}\n=== END REPORT ===\n\n"
        f"Return JSON only: a list of objects, each with `question`, "
        f"`answer`, `evidence_text`."
    )


JSON_LIST = re.compile(r"\[\s*\{.*?\}\s*\]", re.DOTALL)


def parse_response(text: str) -> list[dict] | None:
    """Extracts a JSON list from the reply, tolerating a preamble or code fences."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = JSON_LIST.search(text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


def locate_span(body: str, needle: str) -> tuple[int, int] | None:
    """(char_offset, char_end) of the first occurrence of `needle`, matching whitespace loosely."""
    idx = body.find(needle)
    if idx >= 0:
        return idx, idx + len(needle)
    needle_norm = re.sub(r"\s+", " ", needle).strip()
    if not needle_norm:
        return None
    idx_norm = re.sub(r"\s+", " ", body).find(needle_norm)
    if idx_norm < 0:
        return None
    seen, start = 0, None
    for i, ch in enumerate(body):
        if not ch.isspace():
            if seen == idx_norm:
                start = i
                break
            seen += 1
        elif start is not None:
            break
    if start is None:
        return None
    return start, start + len(needle)


def main() -> int:
    """Generate, check, and write question-answer pairs for each report, and return the exit code."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", type=Path, required=True, help="raw.jsonl from fetch_pmc_case_reports.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="claude-opus-4-7")
    ap.add_argument("--n-per-report", type=int, default=2)
    ap.add_argument("--budget-usd", type=float, default=8.0)
    ap.add_argument("--max-reports", type=int, default=None)
    ap.add_argument("--model-max-tokens", type=int, default=1200)
    args = ap.parse_args()

    raw = [json.loads(line) for line in args.inp.read_text().splitlines() if line.strip()]
    if args.max_reports is not None:
        raw = raw[: args.max_reports]
    print(f"[qa] loaded {len(raw)} case reports", file=sys.stderr)

    guard = CostGuard(args.budget_usd)
    provider = MeteredProvider(AnthropicProvider(model=args.model, max_tokens=args.model_max_tokens), guard)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    n_pairs = n_dropped = 0
    with args.out.open("w", encoding="utf-8") as fh:
        try:
            for i, rec in enumerate(raw):
                body = rec.get("body") or ""
                pmcid = rec.get("pmcid") or f"PMC-{i}"
                result = provider.generate([{"role": "user", "content": build_user(body, args.n_per_report)}],
                                           system=SYSTEM)
                if not result.ok:
                    print(f"  [skip] {pmcid}: provider error {result.error}", file=sys.stderr)
                    continue
                qa_list = parse_response(result.text)
                if qa_list is None:
                    print(f"  [skip] {pmcid}: could not parse the JSON reply", file=sys.stderr)
                    n_dropped += 1
                    continue
                kept = 0
                for qa in qa_list:
                    q = (qa.get("question") or "").strip()
                    a = (qa.get("answer") or "").strip()
                    ev = (qa.get("evidence_text") or "").strip()
                    if not q or not a or not ev:
                        continue
                    span = locate_span(body, ev) if a in body else None
                    if span is None:  # the answer must appear verbatim and the evidence must be found
                        n_dropped += 1
                        continue
                    fh.write(json.dumps({
                        "id": f"pmc-case-{pmcid}-q{kept}", "pmcid": pmcid, "title": rec.get("title") or "",
                        "query": q, "answer": a,
                        "snippets": [{"section": "body", "char_offset": span[0], "char_end": span[1], "text": ev}],
                    }) + "\n")
                    n_pairs += 1
                    kept += 1
                if (i + 1) % 10 == 0:
                    print(f"  [qa] {i + 1}/{len(raw)} reports; kept {n_pairs}, dropped {n_dropped}; "
                          f"spend ${guard.spent:.3f}", file=sys.stderr)
        except BudgetExceeded as exc:
            print(f"[qa] budget cap reached: {exc}", file=sys.stderr)
    print(f"[qa] wrote {n_pairs} pairs to {args.out} (dropped {n_dropped}); spend ${guard.spent:.4f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
