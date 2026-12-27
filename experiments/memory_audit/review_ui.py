"""Serves a local page for grading the human review sheet and saves each grade to the CSV.

The page shows one item at a time: the question, the reference answer, the evidence turn,
and the answer under review. The reviewer records a verdict (correct, incorrect, or unsure),
an optional problem with the reference answer, and an optional note. Every change is
written back to `review_sheet.csv` at once, so `score_review.py` reads the same file. The
page never reads `review_key.jsonl`, so it does not show the judges' grades or the arm.

The server uses only the standard library and listens on 127.0.0.1, because the sheet
contains LoCoMo text that stays on this machine. Before the first save, the script copies
the sheet to `review_sheet.before_ui.csv`.

Keyboard: c, i, u record a verdict and move to the next item; left and right arrows move
between items.

A sheet without an `answer_to_grade` column reviews the reference answers themselves
(build_key_review.py writes one): the page hides the answer card and labels the verdicts
"Key sound" (stored as correct) and "Key defective" (stored as incorrect).

A key review judges each key against the whole conversation, so it requires `--corpus`. The
page then offers two controls under the conversation card: one shows every turn of the
item's conversation, with the cited turn highlighted and scrolled into view, and one searches
the conversation for a word or phrase. The server finds the conversation by matching the
cited turn (the line that starts with `>>`) against the corpus, so the sheet needs no extra
column.

Usage:
    python3 experiments/memory_audit/review_ui.py --review runs/mem0-2026-12-06/human_review
    python3 experiments/memory_audit/review_ui.py --review runs/mem0-400-2026-12-17/key_review \
        --corpus runs/preprint/locomo/corpus.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

FIELDS = ("human_verdict", "key_problem", "note")
VERDICTS = ("correct", "incorrect", "unsure", "")

PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Human review</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root { --bg:#fafaf9; --card:#fff; --ink:#1c1917; --muted:#78716c; --line:#e7e5e4;
  --ok:#15803d; --bad:#b91c1c; --unsure:#a16207; --accent:#1d4ed8; }
@media (prefers-color-scheme: dark) { :root { --bg:#1c1917; --card:#292524; --ink:#f5f5f4;
  --muted:#a8a29e; --line:#44403c; --ok:#4ade80; --bad:#f87171; --unsure:#facc15; --accent:#93c5fd; } }
* { box-sizing:border-box; }
body { margin:0; font:15px/1.5 system-ui, sans-serif; background:var(--bg); color:var(--ink); }
header { display:flex; align-items:center; gap:16px; padding:12px 24px; border-bottom:1px solid var(--line); }
header h1 { font-size:16px; margin:0; }
#progress { color:var(--muted); }
#bar { flex:1; height:6px; background:var(--line); border-radius:3px; overflow:hidden; }
#bar div { height:100%; background:var(--accent); width:0; }
main { display:grid; grid-template-columns: 1fr 220px; gap:24px; padding:24px; max-width:1200px; margin:auto; }
.card { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:16px 20px; margin-bottom:16px; }
.label { font-size:12px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); margin-bottom:4px; }
.text { white-space:pre-wrap; }
.answer { font-size:17px; }
.buttons { display:flex; gap:8px; margin:8px 0 16px; }
button { font:inherit; padding:8px 16px; border-radius:6px; border:1px solid var(--line);
  background:var(--card); color:var(--ink); cursor:pointer; }
button.sel.correct { border-color:var(--ok); color:var(--ok); font-weight:600; }
button.sel.incorrect { border-color:var(--bad); color:var(--bad); font-weight:600; }
button.sel.unsure { border-color:var(--unsure); color:var(--unsure); font-weight:600; }
kbd { font-size:12px; color:var(--muted); }
textarea { width:100%; font:inherit; padding:8px; border-radius:6px; border:1px solid var(--line);
  background:var(--card); color:var(--ink); min-height:56px; }
nav ol { list-style:none; padding:0; margin:0; display:grid; grid-template-columns:repeat(5,1fr); gap:4px; }
nav li button { width:100%; padding:4px 0; font-size:13px; }
nav li button.cur { outline:2px solid var(--accent); }
nav li button.correct { color:var(--ok); } nav li button.incorrect { color:var(--bad); }
nav li button.unsure { color:var(--unsure); }
#status { font-size:13px; color:var(--muted); min-height:20px; }
.tools { display:none; gap:8px; margin:-8px 0 16px; align-items:center; }
.tools input { flex:1; font:inherit; padding:7px 10px; border-radius:6px; border:1px solid var(--line);
  background:var(--card); color:var(--ink); }
#found { font-size:14px; }
#convo { max-height:65vh; overflow-y:auto; font-size:14px; }
#convo div { white-space:pre-wrap; padding:2px 6px; border-radius:4px; }
#convo div.cited { background:color-mix(in srgb, var(--accent) 18%, transparent); font-weight:600; }
#convo div.session { margin-top:10px; border-top:1px solid var(--line); padding-top:8px; }
.row { display:flex; gap:8px; justify-content:space-between; }
</style></head><body>
<header><h1 id="title">Human review</h1><div id="bar"><div></div></div><span id="progress"></span></header>
<main>
<section>
  <div class="card"><div class="label">Item</div><div id="item" class="text"></div></div>
  <div class="card"><div class="label">Question</div><div id="question" class="text"></div></div>
  <div class="card"><div class="label">Reference answer</div><div id="reference_answer" class="text"></div></div>
  <div class="card"><div class="label" id="evidence_label">Evidence turn</div><div id="evidence_turn" class="text"></div><div id="convo" style="display:none"></div></div>
  <div class="tools" id="tools">
    <button id="session">Show the whole conversation</button>
    <input id="q" placeholder="Search the whole conversation (Enter)">
  </div>
  <div class="card" id="found_card" style="display:none"><div class="label" id="found_label">Search results</div><div id="found" class="text"></div></div>
  <div class="card" id="answer_card"><div class="label">Answer to grade</div><div id="answer_to_grade" class="text answer"></div></div>
  <div class="buttons">
    <button data-v="correct"><span id="lc">Correct</span> <kbd>c</kbd></button>
    <button data-v="incorrect"><span id="li">Incorrect</span> <kbd>i</kbd></button>
    <button data-v="unsure">Unsure <kbd>u</kbd></button>
  </div>
  <div class="label" id="problem_label">Problem with the reference answer (optional)</div>
  <textarea id="key_problem"></textarea>
  <div class="label" style="margin-top:12px">Note (optional)</div>
  <textarea id="note"></textarea>
  <div class="row" style="margin-top:12px">
    <button id="prev">&larr; Previous</button><span id="status"></span><button id="next">Next &rarr;</button>
  </div>
</section>
<nav><div class="label">Items</div><ol id="list"></ol></nav>
</main>
<script>
let rows = [], cur = 0, hasCorpus = false;
const $ = id => document.getElementById(id);
async function load() {
  rows = await (await fetch('/api/items')).json();
  hasCorpus = (await (await fetch('/api/corpus')).json()).loaded;
  if (rows.length && !('answer_to_grade' in rows[0])) keyMode();
  const first = rows.findIndex(r => !r.human_verdict);
  show(first < 0 ? 0 : first);
}
function keyMode() {
  // A sheet without answer_to_grade reviews the reference answers themselves.
  $('title').textContent = 'Answer-key review'; document.title = 'Answer-key review';
  $('answer_card').style.display = 'none';
  $('evidence_label').textContent = 'Conversation (the cited evidence turn starts with >>)';
  $('lc').textContent = 'Key sound'; $('li').textContent = 'Key defective';
  $('problem_label').textContent = 'Defect: WRONG, AMBIGUOUS, or UNSUPPORTED, with the reason';
  if (hasCorpus) $('tools').style.display = 'flex';
}
async function wholeConversation() {
  const res = await fetch('/api/conversation?item=' + encodeURIComponent(rows[cur].item));
  if (!res.ok) { $('status').textContent = await res.text(); return; }
  const box = $('convo'); box.replaceChildren();
  let first = null, prev = '';
  for (const t of (await res.json()).turns) {
    const d = document.createElement('div'), sess = t.id.split(':').slice(0, -1).join(':');
    d.textContent = (t.cited ? '>> ' : '') + t.text;
    if (t.cited) { d.className = 'cited'; first = first || d; }
    if (prev && sess !== prev) d.classList.add('session');
    prev = sess; box.append(d);
  }
  $('evidence_turn').style.display = 'none'; box.style.display = 'block';
  $('evidence_label').textContent = 'Whole conversation (the cited evidence turn is highlighted)';
  if (first) box.scrollTop = first.offsetTop - box.offsetTop - box.clientHeight / 3;
}
async function search() {
  const q = $('q').value.trim();
  if (!q) { $('found_card').style.display = 'none'; return; }
  const res = await fetch('/api/search?item=' + encodeURIComponent(rows[cur].item) + '&q=' + encodeURIComponent(q));
  if (!res.ok) { $('status').textContent = await res.text(); return; }
  const hits = (await res.json()).hits;
  $('found_label').textContent = `Search results for "${q}" in the whole conversation: ${hits.length} turns`;
  $('found').textContent = hits.map(h => `[${h.id}] ${h.text}`).join('\n\n');
  $('found_card').style.display = 'block';
}
function show(i) {
  cur = Math.max(0, Math.min(rows.length - 1, i));
  const r = rows[cur];
  for (const k of ['item','question','reference_answer','evidence_turn','answer_to_grade']) $(k).textContent = r[k] ?? '';
  $('key_problem').value = r.key_problem; $('note').value = r.note;
  if (!('answer_to_grade' in r)) $('evidence_label').textContent = 'Conversation (the cited evidence turn starts with >>)';
  $('evidence_turn').style.display = ''; $('convo').style.display = 'none';
  $('q').value = ''; $('found_card').style.display = 'none';
  render();
}
function render() {
  const r = rows[cur];
  document.querySelectorAll('.buttons button').forEach(b =>
    b.className = (b.dataset.v === r.human_verdict ? 'sel ' + b.dataset.v : ''));
  const done = rows.filter(x => x.human_verdict).length;
  $('progress').textContent = `${done} of ${rows.length} graded`;
  document.querySelector('#bar div').style.width = (100 * done / rows.length) + '%';
  const ol = $('list'); ol.replaceChildren();
  rows.forEach((x, j) => {
    const li = document.createElement('li'), b = document.createElement('button');
    b.textContent = x.item; b.className = (x.human_verdict || '') + (j === cur ? ' cur' : '');
    b.title = x.human_verdict || 'not graded'; b.onclick = () => show(j);
    li.append(b); ol.append(li);
  });
}
async function save(fields) {
  const r = rows[cur]; Object.assign(r, fields);
  $('status').textContent = 'Saving…';
  const res = await fetch('/api/save', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({item: r.item, ...fields})});
  $('status').textContent = res.ok ? 'Saved to review_sheet.csv' : 'Save failed: ' + await res.text();
  render();
}
async function verdict(v) {
  await save({human_verdict: v});
  if (cur < rows.length - 1) show(cur + 1);
}
document.querySelectorAll('.buttons button').forEach(b => b.onclick = () => verdict(b.dataset.v));
for (const k of ['key_problem','note']) $(k).addEventListener('change', e => save({[k]: e.target.value}));
$('session').onclick = wholeConversation;
$('q').addEventListener('keydown', e => { if (e.key === 'Enter') search(); });
$('prev').onclick = () => show(cur - 1); $('next').onclick = () => show(cur + 1);
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'TEXTAREA' || e.target.tagName === 'INPUT' || e.metaKey || e.ctrlKey || e.altKey) return;
  const m = {c:'correct', i:'incorrect', u:'unsure'}[e.key];
  if (m) verdict(m);
  else if (e.key === 'ArrowRight') show(cur + 1);
  else if (e.key === 'ArrowLeft') show(cur - 1);
});
load();
</script></body></html>
"""


class Sheet:
    """The review sheet on disk, read and written under a lock."""

    def __init__(self, path: Path) -> None:
        """Reads the sheet at `path` and checks that it has the columns the page edits."""
        self.path = path
        self.lock = threading.Lock()
        self.backed_up = False
        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            self.columns = list(reader.fieldnames or [])
            self.rows = list(reader)
        missing = {"item", *FIELDS} - set(self.columns)
        if missing:
            raise SystemExit(f"{path} lacks columns: {', '.join(sorted(missing))}")

    def update(self, item: str, fields: dict[str, Any]) -> None:
        """Sets the given fields on one item and rewrites the CSV through a temporary file."""
        with self.lock:
            row = next((r for r in self.rows if r["item"] == item), None)
            if row is None:
                raise KeyError(item)
            for k, v in fields.items():
                if k not in FIELDS:
                    raise ValueError(f"field {k!r} is not editable")
                if k == "human_verdict" and v not in VERDICTS:
                    raise ValueError(f"verdict {v!r} is not one of {VERDICTS}")
                row[k] = str(v)
            if not self.backed_up:
                backup = self.path.with_name(self.path.stem + ".before_ui.csv")
                if not backup.exists():
                    shutil.copy2(self.path, backup)
                self.backed_up = True
            tmp = self.path.with_suffix(".tmp")
            with tmp.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=self.columns)
                writer.writeheader()
                writer.writerows(self.rows)
            tmp.replace(self.path)


class Corpus:
    """The conversation turns, used to show a whole session or search a whole conversation."""

    def __init__(self, path: Path | None) -> None:
        """Reads corpus.jsonl (one turn per row, with `id`, `text`, and `doc_id`) if given."""
        self.turns: list[dict[str, str]] = []
        if path is not None:
            self.turns = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
        # A turn's text can span lines, and the card marks only its first line with `>>`.
        self.by_line = {t["text"].split("\n", 1)[0]: t for t in self.turns}

    def cited(self, row: dict[str, str]) -> list[dict[str, str]]:
        """Returns the corpus turns that the row's card marks with `>>`."""
        found = []
        for line in row.get("evidence_turn", "").splitlines():
            if line.startswith(">> "):
                turn = self.by_line.get(line[3:])
                if turn is None:
                    raise KeyError("the cited turn of this item is missing from the corpus")
                found.append(turn)
        if not found:
            raise KeyError("this item marks no cited turn")
        return found

    def conversation(self, row: dict[str, str]) -> list[dict[str, Any]]:
        """Returns every turn of the item's conversation, in order, with the cited turns marked."""
        cited = self.cited(row)
        ids = {t["id"] for t in cited}
        docs = {t["doc_id"] for t in cited}
        return [{"id": t["id"], "text": t["text"], "cited": t["id"] in ids}
                for t in self.turns if t["doc_id"] in docs]

    def search(self, row: dict[str, str], query: str) -> list[dict[str, str]]:
        """Returns the turns of the item's conversation that contain `query`, ignoring case."""
        docs = {t["doc_id"] for t in self.cited(row)}
        q = query.casefold()
        return [{"id": t["id"], "text": t["text"]} for t in self.turns
                if t["doc_id"] in docs and q in t["text"].casefold()]


def handler(sheet: Sheet, corpus: Corpus) -> type[BaseHTTPRequestHandler]:
    """Returns a request handler bound to `sheet` and `corpus`."""

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _row(self, params: dict[str, list[str]]) -> dict[str, str]:
            item = params.get("item", [""])[0]
            row = next((r for r in sheet.rows if r["item"] == item), None)
            if row is None:
                raise KeyError(f"item {item!r} is not in the sheet")
            return row

        def do_GET(self) -> None:
            """Serves the page, the sheet's rows, and the corpus views."""
            url = urlparse(self.path)
            params = parse_qs(url.query)
            if url.path in ("/api/conversation", "/api/search"):
                try:
                    row = self._row(params)
                    if url.path == "/api/conversation":
                        data = {"turns": corpus.conversation(row)}
                    else:
                        data = {"hits": corpus.search(row, params.get("q", [""])[0])}
                except KeyError as exc:
                    self._send(400, str(exc).strip("'\"").encode(), "text/plain")
                    return
                self._send(200, json.dumps(data).encode(), "application/json")
            elif url.path == "/api/corpus":
                self._send(200, json.dumps({"loaded": bool(corpus.turns)}).encode(), "application/json")
            elif self.path == "/":
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/api/items":
                with sheet.lock:
                    body = json.dumps(sheet.rows).encode()
                self._send(200, body, "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            """Saves one item's edited fields."""
            if self.path != "/api/save":
                self._send(404, b"not found", "text/plain")
                return
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                item = str(data.pop("item"))
                sheet.update(item, data)
            except (KeyError, ValueError, json.JSONDecodeError) as exc:
                self._send(400, str(exc).encode(), "text/plain")
                return
            self._send(200, b"ok", "text/plain")

        def log_message(self, fmt: str, *args: Any) -> None:
            """Keeps the terminal quiet."""

    return Handler


def main() -> None:
    """Starts the server on 127.0.0.1 and opens the page in the default browser."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--review", type=Path, required=True, help="folder holding review_sheet.csv")
    ap.add_argument("--corpus", type=Path, help="corpus.jsonl, for the whole-session view and the search")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    sheet = Sheet(args.review / "review_sheet.csv")
    if "answer_to_grade" not in sheet.columns and args.corpus is None:
        raise SystemExit("a key review judges each key against the whole conversation: "
                         "add --corpus runs/preprint/locomo/corpus.jsonl")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(sheet, Corpus(args.corpus)))
    url = f"http://127.0.0.1:{args.port}/"
    graded = sum(1 for r in sheet.rows if r["human_verdict"].strip())
    print(f"{len(sheet.rows)} items, {graded} graded. Open {url} (Ctrl-C to stop).")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped; grades are saved in", sheet.path)


if __name__ == "__main__":
    main()
