#!/usr/bin/env python3
"""Build Lift inputs for Mem0 (open source) on the LoCoMo questions of the paper's Lift grid.

For each requested LoCoMo conversation, the script feeds every dialogue turn to Mem0's
`add()` under one user id per conversation, two turns per call, in the order of the
conversation. Each turn reaches Mem0 as a user message written the same way as the Lift
corpus: "[session date] Speaker: text" (plus the photo caption when the turn shares one).
Mem0's own model extracts facts from each call and stores them; the script then calls
`search()` once per question and writes the returned memories as the question's
`retrieved_chunks`.

Mem0 runs with its shipped defaults (OpenAI gpt-5-mini for extraction, OpenAI
text-embedding-3-small for embeddings, a local Qdrant store), with two changes: the store and
the history database live in the output folder, and gpt-5-mini is marked as a reasoning
model, because Mem0 2.2.1 otherwise sends it a temperature that the API rejects.

The script meters every OpenAI call Mem0 makes and writes a `trace` on each row:
- `aux_tokens`: chat-model tokens of Mem0's calls during `search()` (zero unless a reranker
  or another model call runs at query time);
- `ingest_tokens`: the chat-model tokens of the conversation's ingest, divided by the number
  of LoCoMo questions about that conversation (all categories), because one memory build
  serves every question about the conversation.
Embedding tokens are recorded separately under `mem0` on each row and in the run summary;
ProvGauge's tiers count model calls that generate text, and the flat baselines rank with
BM25.

The questions come from the Lift case file that build_locomo.py writes, so question ids,
texts, answers, and conversation scopes match the paper's LoCoMo cells.

Run it in its own environment so that Mem0's dependencies stay out of ProvGauge's:
  uv venv runs/mem0/.venv --python 3.12
  VIRTUAL_ENV=runs/mem0/.venv uv pip install mem0ai==2.2.1 "spacy>=3.7" "fastembed>=0.3.1" \
    "onnxruntime<1.21" "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
spaCy (entity extraction and lemmas) and fastembed (the BM25 half of Mem0's hybrid search) are
optional in Mem0; without them Mem0 searches by vector similarity alone. onnxruntime stays
below 1.21 because later releases have no Intel macOS wheels.
  OPENAI_API_KEY=... runs/mem0/.venv/bin/python experiments/memory_audit/mem0_locomo.py \
    --locomo PATH/locomo10.json --cases data/lift/locomo/cases_bm25.jsonl \
    --conversations conv-26 --out results/mem0 --budget-usd 5

--dry-run replaces every OpenAI call with a local stand-in (fixed fake extraction, hashed
vectors) to test the plumbing with no key and no spend. Rerunning with the same --out
resumes ingest after the last completed call.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

# USD per 1M tokens (input, output). OpenAI list prices as last checked; pass --price to correct.
PRICES = {"gpt-5-mini": (0.25, 2.00), "text-embedding-3-small": (0.02, 0.0)}


class Meter:
    """Counts the tokens and the priced spend of every OpenAI call, by phase, and stops at the cap."""

    def __init__(self, limit_usd: float, prices: dict[str, tuple[float, float]]) -> None:
        """Start with no spend; `prices` maps a model-name prefix to USD per 1M tokens (input, output)."""
        self.limit, self.prices = limit_usd, prices
        self.phase = "ingest"
        self.spent = 0.0
        self.tally: dict[str, dict[str, Any]] = {}
        self.models: set[str] = set()

    def record(self, kind: str, model: str, tokens_in: int, tokens_out: int) -> None:
        """Add one call's usage to the current phase and raise SystemExit past the spending cap."""
        self.models.add(model)
        t = self.tally.setdefault(self.phase, {"chat_calls": 0, "chat_in": 0, "chat_out": 0,
                                               "embed_calls": 0, "embed_tokens": 0})
        if kind == "chat":
            t["chat_calls"] += 1
            t["chat_in"] += tokens_in
            t["chat_out"] += tokens_out
        else:
            t["embed_calls"] += 1
            t["embed_tokens"] += tokens_in
        price = next((p for name, p in sorted(self.prices.items(), key=lambda kv: -len(kv[0]))
                      if model.startswith(name)), None)
        if price is None:
            raise SystemExit(f"no price for {model}; pass --price {model}=IN,OUT")
        self.spent += (tokens_in * price[0] + tokens_out * price[1]) / 1e6
        if self.spent > self.limit:
            raise SystemExit(f"spending cap reached: ${self.spent:.4f} > ${self.limit}")

    def snapshot(self, phase: str) -> dict[str, int]:
        """Return a copy of one phase's counts (zeros when the phase has no calls yet)."""
        return dict(self.tally.get(phase, {"chat_calls": 0, "chat_in": 0, "chat_out": 0,
                                           "embed_calls": 0, "embed_tokens": 0}))


def install_meter(meter: Meter, dry_run: bool) -> None:
    """Wrap the OpenAI client's chat and embedding calls so that the meter sees each response."""
    from openai.resources.chat.completions import Completions
    from openai.resources.embeddings import Embeddings
    from openai.types import CreateEmbeddingResponse
    from openai.types.chat import ChatCompletion

    real_chat, real_embed = Completions.create, Embeddings.create

    def fake_chat(**kw: Any) -> ChatCompletion:
        new = kw["messages"][-1]["content"]
        said = re.findall(r"\] ([^:\n]+): ([^\n\"]{1,120})", new)
        mems = [{"id": str(i), "text": f"{who} said: {what}"} for i, (who, what) in enumerate(said[-2:])]
        return ChatCompletion.model_validate({
            "id": "dry", "object": "chat.completion", "created": 0, "model": "gpt-5-mini-dry",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": json.dumps({"memory": mems})}}],
            "usage": {"prompt_tokens": len(str(kw["messages"])) // 4, "completion_tokens": 50,
                      "total_tokens": 0}})

    def fake_embed(**kw: Any) -> CreateEmbeddingResponse:
        texts = kw["input"] if isinstance(kw["input"], list) else [kw["input"]]
        data = []
        for i, t in enumerate(texts):  # hashed bag of words, so texts that share words score as similar
            vec = [0.0] * 1536
            for w in re.findall(r"[a-z0-9]+", str(t).lower()):
                vec[int(hashlib.md5(w.encode()).hexdigest(), 16) % 1536] += 1.0
            data.append({"object": "embedding", "index": i, "embedding": vec})
        n = sum(len(str(t)) // 4 for t in texts)
        return CreateEmbeddingResponse.model_validate({"object": "list", "data": data,
                                                      "model": "text-embedding-3-small-dry",
                                                      "usage": {"prompt_tokens": n, "total_tokens": n}})

    def chat(self: Any, *a: Any, **kw: Any) -> Any:
        r = fake_chat(**kw) if dry_run else real_chat(self, *a, **kw)
        u = r.usage
        meter.record("chat", r.model, u.prompt_tokens if u else 0, u.completion_tokens if u else 0)
        return r

    def embed(self: Any, *a: Any, **kw: Any) -> Any:
        r = fake_embed(**kw) if dry_run else real_embed(self, *a, **kw)
        meter.record("embed", r.model, r.usage.prompt_tokens if r.usage else 0, 0)
        return r

    Completions.create = chat  # type: ignore[method-assign]
    Embeddings.create = embed  # type: ignore[method-assign]


def turns(conv: dict[str, Any]) -> list[str]:
    """Return every dialogue turn of one LoCoMo conversation, in order, in the Lift corpus format."""
    c = conv["conversation"]
    out = []
    for s in sorted(int(k.split("_")[1]) for k in c if re.fullmatch(r"session_\d+", k)):
        date = c.get(f"session_{s}_date_time", "")
        for t in c[f"session_{s}"]:
            text = f"[{date}] {t['speaker']}: {t['text']}"
            if t.get("blip_caption"):
                text += f" [shares a photo: {t['blip_caption']}]"
            out.append(text)
    return out


def main() -> None:
    """Ingest the requested conversations into Mem0, search each question, and write the Lift cases."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--locomo", type=Path, required=True, help="locomo10.json")
    ap.add_argument("--cases", type=Path, required=True, help="a Lift case file from build_locomo.py (any client)")
    ap.add_argument("--conversations", nargs="+", required=True, help="LoCoMo sample ids, e.g. conv-26")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--top-k", type=int, default=10, help="memories returned per question (default 10)")
    ap.add_argument("--turns-per-add", type=int, default=2)
    ap.add_argument("--budget-usd", type=float, required=True, help="stop when priced OpenAI spend passes this")
    ap.add_argument("--price", action="append", default=[], metavar="MODEL=IN,OUT", help="USD per 1M tokens")
    ap.add_argument("--dry-run", action="store_true", help="local stand-ins for every OpenAI call")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    os.environ["MEM0_TELEMETRY"] = "False"
    os.environ["MEM0_DIR"] = str((args.out / "mem0_home").resolve())
    if args.dry_run:
        os.environ.setdefault("OPENAI_API_KEY", "dry-run")
    prices = dict(PRICES)
    for spec in args.price:
        name, vals = spec.split("=", 1)
        prices[name] = tuple(float(v) for v in vals.split(","))  # type: ignore[assignment]
    if args.dry_run:
        prices.update({"gpt-5-mini-dry": (0.25, 2.0), "text-embedding-3-small-dry": (0.02, 0.0)})
    meter = Meter(args.budget_usd, prices)
    install_meter(meter, args.dry_run)

    from mem0 import Memory

    memory = Memory.from_config({
        "vector_store": {"provider": "qdrant", "config": {"collection_name": "locomo", "on_disk": True,
                                                          "path": str((args.out / "qdrant").resolve())}},
        "history_db_path": str((args.out / "history.db").resolve()),
        # Mem0 2.2.1's default model is gpt-5-mini, but its reasoning-model list omits that name, so
        # it sends temperature 0.1, which the API rejects. The flag makes Mem0 send only the messages
        # and the response format, leaving every sampling and length setting at the API default.
        "llm": {"provider": "openai", "config": {"model": "gpt-5-mini", "is_reasoning_model": True}},
    })
    data = {c["sample_id"]: c for c in json.loads(args.locomo.read_text())}
    cases = [json.loads(line) for line in args.cases.read_text().splitlines() if line.strip()]
    progress_path = args.out / "ingest_progress.jsonl"
    done = {json.loads(line)["key"]: json.loads(line) for line in progress_path.open()} if progress_path.exists() else {}
    summary: dict[str, Any] = {"mem0_version": __import__("importlib.metadata").metadata.version("mem0ai"),
                               "llm": memory.config.llm.config.get("model") or "gpt-5-mini (default)",
                               "embedder": memory.config.embedder.config.get("model") or "text-embedding-3-small (default)",
                               "top_k": args.top_k, "turns_per_add": args.turns_per_add,
                               "dry_run": args.dry_run, "conversations": {}}
    rows_out = []
    for cid in args.conversations:
        lines = turns(data[cid])
        meter.phase = "ingest"
        start = time.time()
        with progress_path.open("a") as prog:
            for b in range(0, len(lines), args.turns_per_add):
                key = f"{cid}:{b}"
                if key in done:
                    continue
                before = meter.snapshot("ingest")
                t0 = time.time()
                memory.add([{"role": "user", "content": t} for t in lines[b:b + args.turns_per_add]], user_id=cid)
                after = meter.snapshot("ingest")
                rec = {"key": key, "seconds": round(time.time() - t0, 2),
                       **{k: after[k] - before[k] for k in after}}
                done[key] = rec
                prog.write(json.dumps(rec) + "\n")
                prog.flush()
                n_done = sum(1 for k in done if k.startswith(f"{cid}:"))
                if n_done % 10 == 0:
                    print(f"[mem0] {cid}: {n_done} of {-(-len(lines) // args.turns_per_add)} add calls, "
                          f"spend ${meter.spent:.4f}", file=sys.stderr)
        conv_recs = [r for k, r in done.items() if k.startswith(f"{cid}:")]
        ingest = {k: sum(r[k] for r in conv_recs) for k in ("chat_calls", "chat_in", "chat_out", "embed_calls", "embed_tokens")}
        n_questions = len(data[cid]["qa"])
        share = round((ingest["chat_in"] + ingest["chat_out"]) / n_questions)
        stored = memory.get_all(filters={"user_id": cid}, top_k=100000)["results"]

        meter.phase = "query"
        for case in (c for c in cases if c["corpus_scope"] == cid):
            before = meter.snapshot("query")
            found = memory.search(case["question"], filters={"user_id": cid}, top_k=args.top_k)["results"]
            after = meter.snapshot("query")
            row = {k: case[k] for k in ("id", "question", "answer", "category", "corpus_scope")}
            row["retrieved_chunks"] = [{"id": m["id"], "text": m["memory"]} for m in found]
            row["trace"] = {"aux_tokens": (after["chat_in"] - before["chat_in"]) + (after["chat_out"] - before["chat_out"]),
                            "ingest_tokens": share}
            row["mem0"] = {"query_embed_tokens": after["embed_tokens"] - before["embed_tokens"],
                           "scores": [round(m.get("score", 0.0), 4) for m in found]}
            rows_out.append(row)
        q_rows = [r for r in rows_out if r["corpus_scope"] == cid]
        summary["conversations"][cid] = {
            "turns": len(lines), "locomo_questions": n_questions, "sampled_questions": len(q_rows),
            "ingest": ingest, "ingest_seconds_this_session": round(time.time() - start, 1),
            "ingest_seconds_total": round(sum(r["seconds"] for r in conv_recs), 1),
            "ingest_tokens_per_question": share, "memories_stored": len(stored),
            "mean_evidence_chars": round(sum(len(c["text"]) for r in q_rows for c in r["retrieved_chunks"]) / max(1, len(q_rows))),
        }

    with (args.out / "cases_mem0.jsonl").open("w") as fh:
        for r in rows_out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary["spend_usd_this_session"] = round(meter.spent, 4)
    summary["models_returned"] = sorted(meter.models)
    summary["phases_this_session"] = meter.tally
    total_turns = sum(len(turns(c)) for c in data.values())
    done_turns = sum(v["turns"] for v in summary["conversations"].values())
    spent_ingest = sum(
        sum((r["chat_in"] * prices.get("gpt-5-mini", (0, 0))[0] + r["chat_out"] * prices.get("gpt-5-mini", (0, 0))[1]) / 1e6
            + r["embed_tokens"] * prices.get("text-embedding-3-small", (0, 0))[0] / 1e6
            for r in done.values() if r["key"].split(":")[0] == cid)
        for cid in summary["conversations"])
    summary["ingest_usd_requested_conversations"] = round(spent_ingest, 4)
    summary["ingest_usd_all_ten_estimate"] = round(spent_ingest * total_turns / max(1, done_turns), 2)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
