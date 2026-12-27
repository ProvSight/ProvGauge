"""Copies run outputs, run parameters, inputs, and the source code into a local archive.

The archive lets a later reader reproduce or re-score a run after a provider retires
or changes a model. For each run folder under `--runs-root`, the script:

- copies every file except virtual environments, bytecode, and `.env` files into
  `<archive>/<run>/files/`, preserving the folder layout;
- before it replaces a changed file, moves the archived copy to
  `<archive>/<run>/superseded/<timestamp>/`, so the archive never loses a version;
- records the package versions of any virtual environment in the run folder
  (`pip freeze` output) in place of the environment itself;
- copies the input files that reports and run scripts reference outside the run
  folder (datasets, case files, corpora) into `<archive>/_inputs/`, named by content
  hash;
- writes `<archive>/<run>/manifests/<timestamp>.json` with the SHA-256 and size of
  every archived file, the text of every run script, and the models, prices, inputs,
  spend, and tool version that each `report.json` records.

Each invocation also stores the ProvGauge source (`src/`, `experiments/`, `paper/*.py`,
`pyproject.toml`, `uv.lock`) as `<archive>/_source/<timestamp>.tar.gz`, together with the
Python version.

The script refuses to archive a file that contains an API key pattern, and it names the
file without printing the key. Archived files are made read-only. The archive holds
third-party dataset text and stays local; it is not for redistribution.

Usage:
    uv run python experiments/archive_runs.py --archive ~/Documents/Code/ProvGauge-archive
    uv run python experiments/archive_runs.py --archive DIR --run mem0-2026-12-06
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
KEY_PATTERNS = re.compile(rb"(sk-ant-[A-Za-z0-9_-]{20,}|sk-proj-[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9]{40,}|AIza[0-9A-Za-z_-]{35})")
TEXT_SUFFIXES = {".json", ".jsonl", ".log", ".md", ".sh", ".py", ".txt", ".csv", ".yaml", ".yml", ".toml"}
PATH_IN_SCRIPT = re.compile(r"(/[\w./-]+\.(?:jsonl?|csv|tsv|txt|parquet))")


def sha256(path: Path) -> str:
    """Returns the SHA-256 hex digest of the file at `path`."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def walk_files(root: Path) -> list[Path]:
    """Returns every file under `root`, without descending into skipped folders."""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        out += [Path(dirpath) / f for f in sorted(filenames)]
    return [p for p in out if not skipped(p.relative_to(root))]


def skipped(rel: Path) -> bool:
    """Returns True for files the archive leaves out: environments, bytecode, and `.env` files."""
    if any(part in SKIP_DIRS for part in rel.parts):
        return True
    return rel.name.startswith(".env") or rel.suffix in {".pyc", ".pyo"}


def has_key(path: Path) -> bool:
    """Returns True when a text file contains a string shaped like an API key."""
    if path.suffix not in TEXT_SUFFIXES:
        return False
    with path.open("rb") as fh:
        return bool(KEY_PATTERNS.search(fh.read()))


def read_only(path: Path) -> None:
    """Removes write permission from an archived file."""
    path.chmod(path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def freeze(venv: Path) -> str:
    """Returns `pip freeze` output for the environment at `venv`, or the error text."""
    python = venv / "bin" / "python"
    for cmd in ([str(python), "-m", "pip", "freeze"], ["uv", "pip", "freeze", "--python", str(python)]):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=True)
            version = subprocess.run(
                [str(python), "--version"], capture_output=True, text=True, timeout=30, check=False
            )
            return f"# {version.stdout.strip()}\n# {' '.join(cmd[:3])}\n{out.stdout}"
        except (OSError, subprocess.SubprocessError):
            continue
    return f"# could not run pip freeze for {venv}\n"


def external_inputs(run_dir: Path, run_root: Path) -> set[Path]:
    """Returns existing input files outside `run_dir` that reports or run scripts reference."""
    found: set[Path] = set()
    for report in (p for p in walk_files(run_dir) if p.name == "report.json"):
        try:
            inputs = json.loads(report.read_text()).get("run", {}).get("inputs", {})
        except (OSError, json.JSONDecodeError):
            continue
        for name in inputs:
            p = Path(name)
            p = p if p.is_absolute() else REPO / p
            found.add(p.resolve())
    for script in run_dir.glob("*.sh"):
        for name in PATH_IN_SCRIPT.findall(script.read_text(errors="replace")):
            found.add(Path(name).resolve())
    return {p for p in found if p.is_file() and not p.is_relative_to(run_dir.resolve()) and ".env" not in p.name}


def report_parameters(run_dir: Path) -> dict[str, Any]:
    """Returns the `run` block (models, prices, inputs, spend, tool version) of every report in the run."""
    out: dict[str, Any] = {}
    for report in (p for p in walk_files(run_dir) if p.name == "report.json"):
        rel = report.relative_to(run_dir)
        try:
            out[str(rel)] = json.loads(report.read_text()).get("run")
        except (OSError, json.JSONDecodeError) as exc:
            out[str(rel)] = f"unreadable: {exc}"
    return out


def archive_run(run_dir: Path, archive: Path, stamp: str, inputs_dir: Path) -> dict[str, Any]:
    """Archives one run folder and returns its manifest."""
    dest = archive / run_dir.name
    files_dir = dest / "files"
    files: dict[str, Any] = {}
    counts = {"new": 0, "unchanged": 0, "superseded": 0}
    sources = walk_files(run_dir)
    flagged = [str(p) for p in sources if has_key(p)]
    if flagged:
        sys.exit("refusing to archive files that contain an API key pattern:\n  " + "\n  ".join(flagged))
    for src in sources:
        rel = src.relative_to(run_dir)
        digest = sha256(src)
        target = files_dir / rel
        if target.exists():
            if sha256(target) == digest:
                counts["unchanged"] += 1
                files[str(rel)] = {"sha256": digest, "bytes": src.stat().st_size}
                continue
            old = dest / "superseded" / stamp / rel
            old.parent.mkdir(parents=True, exist_ok=True)
            target.rename(old)
            counts["superseded"] += 1
        else:
            counts["new"] += 1
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
        read_only(target)
        files[str(rel)] = {"sha256": digest, "bytes": src.stat().st_size}

    environments = {}
    venvs = set()
    for d, dirnames, _ in os.walk(run_dir):
        venvs |= {Path(d) / n for n in dirnames if (Path(d) / n / "pyvenv.cfg").exists()}
        dirnames[:] = [n for n in dirnames if n not in SKIP_DIRS]
    for venv in sorted(venvs):
        if (venv / "bin" / "python").exists():
            text = freeze(venv)
            name = f"environment-{venv.relative_to(run_dir).as_posix().replace('/', '_')}.txt"
            (dest / name).write_text(text)
            environments[str(venv.relative_to(run_dir))] = name

    ext = {}
    for p in sorted(external_inputs(run_dir, run_dir.parent)):
        digest = sha256(p)
        stored = inputs_dir / f"{digest[:16]}-{p.name}"
        if not stored.exists():
            shutil.copy2(p, stored)
            read_only(stored)
        ext[str(p)] = {"sha256": digest, "bytes": p.stat().st_size, "stored_as": stored.name}

    manifest = {
        "run": run_dir.name,
        "source_path": str(run_dir),
        "archived_at": stamp,
        "source_snapshot": f"_source/{stamp}.tar.gz",
        "counts": counts,
        "scripts": {p.name: p.read_text(errors="replace") for p in sorted(run_dir.glob("*.sh"))},
        "report_parameters": report_parameters(run_dir),
        "environments": environments,
        "external_inputs": ext,
        "files": files,
    }
    (dest / "manifests").mkdir(parents=True, exist_ok=True)
    (dest / "manifests" / f"{stamp}.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def snapshot_source(archive: Path, stamp: str) -> Path:
    """Writes the ProvGauge source tree and environment description to `_source/<stamp>.tar.gz`."""
    out = archive / "_source" / f"{stamp}.tar.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    members = [REPO / "src", REPO / "experiments", REPO / "tests", REPO / "pyproject.toml", REPO / "uv.lock"]
    members += sorted((REPO / "paper").glob("*.py")) + sorted((REPO / "paper").glob("*.tex"))
    members += sorted((REPO / "paper").glob("*.bib"))

    def keep(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = Path(info.name).parts
        return None if any(p in SKIP_DIRS for p in parts) or info.name.endswith(".pyc") else info

    with tarfile.open(out, "w:gz") as tar:
        for m in members:
            if m.exists():
                tar.add(m, arcname=str(m.relative_to(REPO)), filter=keep)
    info = {"python": sys.version, "platform": platform.platform(), "repo": str(REPO), "sha256": sha256(out)}
    out.with_suffix("").with_suffix(".json").write_text(json.dumps(info, indent=1))
    read_only(out)
    return out


def main() -> None:
    """Archives the selected runs and prints one summary line per run."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--archive", required=True, type=Path, help="archive folder (created if missing)")
    ap.add_argument("--runs-root", type=Path, default=REPO / "runs")
    ap.add_argument("--run", action="append", help="run folder name; repeat; default every folder")
    args = ap.parse_args()

    archive = args.archive.expanduser().resolve()
    if archive.is_relative_to(REPO):
        sys.exit("the archive must sit outside the repository")
    base = time.strftime("%Y%m%dT%H%M%S")
    stamp, n = base, 1
    while (archive / "_source" / f"{stamp}.tar.gz").exists():
        n += 1
        stamp = f"{base}-{n}"
    inputs_dir = archive / "_inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    snapshot_source(archive, stamp)
    runs = [args.runs_root / r for r in args.run] if args.run else sorted(
        p for p in args.runs_root.iterdir() if p.is_dir() and p.name not in SKIP_DIRS
    )
    for run_dir in runs:
        m = archive_run(run_dir, archive, stamp, inputs_dir)
        size = sum(f["bytes"] for f in m["files"].values())
        c = m["counts"]
        print(
            f"{run_dir.name}: {len(m['files'])} files, {size / 1e6:.1f} MB "
            f"(new {c['new']}, unchanged {c['unchanged']}, superseded {c['superseded']}); "
            f"external inputs {len(m['external_inputs'])}; environments {len(m['environments'])}"
        )
    os.sync()
    print(f"archive: {archive} (snapshot {stamp})")


if __name__ == "__main__":
    main()
