"""Findings and the report files a run writes.

Every finding carries the measured numbers, a plain-language reading, the
method, its limitations, and the command that reproduces it. A finding with
status `no_action` states that result explicitly, so a clean result is as
visible as a failing one.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import __version__

STATUS_TEXT = {
    "action": "Action recommended",
    "no_action": "No action needed",
    "inconclusive": "Inconclusive",
}


@dataclass
class Finding:
    """One diagnostic result: status, headline, metrics, reading, method, limitations, and reproduce command."""

    diagnostic: str
    status: str  # "action" | "no_action" | "inconclusive"
    headline: str
    metrics: dict[str, Any]
    reading: list[str]
    method: str
    limitations: list[str]
    reproduce: str = ""
    details: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Rejects a status outside `STATUS_TEXT`."""
        if self.status not in STATUS_TEXT:
            raise ValueError(f"unknown status {self.status!r}")


@dataclass
class RunInfo:
    """Run provenance: input hashes, models, metered spend, and the ProvGauge version."""

    inputs: dict[str, str]  # file path -> sha256
    models: dict[str, str]  # role -> provider and model
    spend_usd: float = 0.0
    model_calls: int = 0
    unpriced_models: list[str] = field(default_factory=list)
    prices: dict[str, list[float]] = field(default_factory=dict)  # supplied for this run, USD per 1M tokens
    sessions: int = 1  # resumed runs total the spend of every session
    tool_version: str = __version__
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))


def _fmt(value: Any) -> str:
    """Formats a metric value for a Markdown table cell."""
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, dict):
        return ", ".join(f"{k}={_fmt(v)}" for k, v in value.items())
    return str(value)


def _is_table(value: Any) -> bool:
    """A metric shaped as {row: {column: value}} renders as its own table."""
    return isinstance(value, dict) and bool(value) and all(isinstance(v, dict) for v in value.values())


def render_markdown(run: RunInfo, findings: list[Finding]) -> str:
    """Renders the run header and every finding as a Markdown report."""
    lines = [
        "# ProvGauge report",
        "",
        f"- ProvGauge version: {run.tool_version}",
        f"- Created (UTC): {run.created_at}",
    ]
    for role, desc in run.models.items():
        lines.append(f"- {role}: `{desc}`")
    for path, digest in run.inputs.items():
        lines.append(f"- Input `{path}` (sha256 `{digest[:16]}...`)")
    spend = f"- Metered spend: ${run.spend_usd:.4f} across {run.model_calls} model calls"
    if run.sessions > 1:
        spend += f" in {run.sessions} sessions (resumed run; totals include every session)"
    if run.unpriced_models:
        spend += f"; not metered for {', '.join(sorted(run.unpriced_models))}"
    lines.append(spend)
    if run.prices:
        supplied = "; ".join(f"{m} {'/'.join(f'{v:g}' for v in vals)}" for m, vals in sorted(run.prices.items()))
        lines.append(f"- Prices supplied for this run (USD per 1M tokens, input/output/cache read/cache write): {supplied}")
    lines.append("")

    for f in findings:
        lines += [
            f"## {f.diagnostic}: {f.headline}",
            "",
            f"**Status: {STATUS_TEXT[f.status]}**",
            "",
            "| Metric | Value |",
            "|---|---|",
        ]
        tables = {k: v for k, v in f.metrics.items() if _is_table(v)}
        lines += [f"| {k} | {_fmt(v)} |" for k, v in f.metrics.items() if k not in tables]
        for name, table in tables.items():
            cols = list(next(iter(table.values())).keys())
            lines += ["", f"**{name}**", "", "| | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
            lines += [f"| {row} | " + " | ".join(_fmt(vals.get(c)) for c in cols) + " |" for row, vals in table.items()]
        lines += ["", "### Reading", ""]
        lines += [f"- {r}" for r in f.reading]
        lines += ["", "### Method", "", f.method, "", "### Limitations", ""]
        lines += [f"- {lim}" for lim in f.limitations]
        if f.reproduce:
            lines += ["", "### Reproduce", "", "```", f.reproduce, "```"]
        lines.append("")
    return "\n".join(lines)


def write_report(out_dir: str | Path, run: RunInfo, findings: list[Finding]) -> tuple[Path, Path]:
    """Writes report.json and report.md to `out_dir` and returns their paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "report.json"
    md_path = out / "report.md"
    payload = {"run": asdict(run), "findings": [asdict(f) for f in findings]}
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    md_path.write_text(render_markdown(run, findings))
    return json_path, md_path
