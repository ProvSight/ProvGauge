#!/usr/bin/env python3
"""Fetch PMC open-access case reports via NCBI E-Utilities.

Usage:
  python experiments/datasets/fetch_pmc_case_reports.py \\
      --out data/pmc-case-reports/raw.jsonl \\
      --n 150 \\
      --year-from 2024 --year-to 2026 \\
      --email <your-email>  # NCBI requires this for E-Utilities

PubMed Central keeps adding reports, so a fresh fetch returns a different set of reports
from the one in the paper. The esearch result order also depends on the date of the query.

The script:
1. esearch PMC for `case reports[Filter] AND open access[filter] AND <year range>[pdat]`
2. efetch each hit as JATS XML (full text)
3. Extract title + paragraph-level body text (skip references, tables, figures)
4. Filter by body length (500-15000 chars; too short = no signal, too long = expensive Q&A)
5. Write JSONL of `{pmcid, title, body, body_paragraphs}` to --out

This is the input for `build_pmc_qa.py`, which uses Claude to extract
Q&A pairs anchored to specific spans.

NCBI E-Utilities rate limit: 3 req/sec without an API key; 10/sec with.
The script throttles to 3/sec.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET

ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def esearch_pmc(term: str, retmax: int, email: str, api_key: str | None = None) -> list[str]:
    """Return up to retmax PMC ids that match the esearch term."""
    params = {
        "db": "pmc",
        "term": term,
        "retmax": str(retmax),
        "retmode": "json",
        "email": email,
    }
    if api_key:
        params["api_key"] = api_key
    url = f"{ESEARCH}?{urlencode(params)}"
    req = Request(url, headers={"User-Agent": "provgauge-experiments (research)"})
    with urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("esearchresult", {}).get("idlist", [])


def efetch_pmc_xml(pmcid: str, email: str, api_key: str | None = None) -> str:
    """Return the full-text JATS XML of one PMC article."""
    params = {
        "db": "pmc",
        "id": pmcid,
        "retmode": "xml",
        "email": email,
    }
    if api_key:
        params["api_key"] = api_key
    url = f"{EFETCH}?{urlencode(params)}"
    req = Request(url, headers={"User-Agent": "provgauge-experiments (research)"})
    with urlopen(req, timeout=60) as resp:
        return resp.read().decode("utf-8", errors="replace")


def extract_text(xml_str: str) -> tuple[str, str, list[str]]:
    """Extract (title, joined_body, paragraph_list) from a PMC JATS XML."""
    try:
        root = ET.fromstring(xml_str)
    except ET.ParseError:
        return "", "", []

    # Title
    title_el = root.find(".//article-meta/title-group/article-title")
    title = "".join(title_el.itertext()).strip() if title_el is not None else ""

    # Body — collect all <p> elements under <body>, skipping refs, tables,
    # figure captions, supplementary, etc.
    body = root.find(".//body")
    if body is None:
        return title, "", []

    paragraphs: list[str] = []
    for p in body.iter("p"):
        # Skip paragraphs inside tables, figures, supplementary material.
        parent_tags = {ancestor.tag for ancestor in _ancestors(body, p)}
        if parent_tags & {"table-wrap", "fig", "supplementary-material", "ref-list"}:
            continue
        text = "".join(p.itertext()).strip()
        text = re.sub(r"\s+", " ", text)
        if len(text) >= 30:
            paragraphs.append(text)

    joined = "\n\n".join(paragraphs)
    return title, joined, paragraphs


def _ancestors(root: ET.Element, target: ET.Element) -> list[ET.Element]:
    """Walk root's tree and return the ancestor chain of `target`."""
    parent_map = {child: parent for parent in root.iter() for child in parent}
    out: list[ET.Element] = []
    cur = target
    while cur in parent_map:
        cur = parent_map[cur]
        out.append(cur)
    return out


def build_term(year_from: int, year_to: int) -> str:
    """Return the esearch term for open-access English case reports published in the year range."""
    return (
        f'"case reports"[pt] AND "open access"[filter] '
        f"AND ({year_from}:{year_to}[pdat]) AND english[lang]"
    )


def main() -> int:
    """Fetch, filter, and write the case reports, and return the exit code."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=150, help="Number of reports to keep after filtering.")
    ap.add_argument("--year-from", type=int, default=2024)
    ap.add_argument("--year-to", type=int, default=2026)
    ap.add_argument("--email", required=True, help="NCBI requires an email for E-Utilities.")
    ap.add_argument("--api-key", default=None, help="Optional NCBI API key for higher rate limits.")
    ap.add_argument("--min-body", type=int, default=500, help="Min body char count.")
    ap.add_argument("--max-body", type=int, default=15000, help="Max body char count.")
    ap.add_argument("--overshoot", type=float, default=2.0, help="Fetch n*overshoot to allow filtering.")
    args = ap.parse_args()

    target = int(args.n * args.overshoot)
    term = build_term(args.year_from, args.year_to)
    print(f"[fetch] esearch term: {term!r}", file=sys.stderr)
    ids = esearch_pmc(term, retmax=target, email=args.email, api_key=args.api_key)
    print(f"[fetch] esearch returned {len(ids)} candidates", file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    skipped = 0
    with args.out.open("w", encoding="utf-8") as fh:
        for pmcid in ids:
            if kept >= args.n:
                break
            try:
                xml = efetch_pmc_xml(pmcid, email=args.email, api_key=args.api_key)
            except Exception as exc:  # noqa: BLE001 - skip any report whose fetch fails
                print(f"  [skip] {pmcid}: efetch failed: {exc}", file=sys.stderr)
                skipped += 1
                time.sleep(0.4)
                continue
            title, body, paragraphs = extract_text(xml)
            if not body or len(body) < args.min_body or len(body) > args.max_body:
                skipped += 1
            else:
                rec = {
                    "pmcid": f"PMC{pmcid}",
                    "title": title,
                    "body": body,
                    "body_paragraphs": paragraphs,
                }
                fh.write(json.dumps(rec) + "\n")
                kept += 1
                if kept % 10 == 0:
                    print(f"  [fetch] kept {kept}/{args.n} (skipped {skipped})", file=sys.stderr)
            # NCBI rate limit: 3/sec without key, 10/sec with key.
            time.sleep(0.4 if not args.api_key else 0.12)

    print(f"[fetch] DONE: kept {kept} reports, skipped {skipped}; wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
