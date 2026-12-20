"""I009: scan the project for iCloud conflict copies, evicted (dataless) files and checkpoints whose stored epoch
disagrees with their run's record.

For every run folder runs/<experiment>/<run> (folders starting with "_" are caches and are skipped) that is not
running, the epoch stored in each checkpoint is compared with summary.json:
- checkpoints/last.pt   state.epoch   against summary.json epochs_completed
- checkpoints/best.pt   epoch         against summary.json best.epoch
- checkpoints/ema<k>_best.pt epoch    against summary.json ema.best.ema<k>.epoch
A conflict copy is any file named "<stem> <n>.<ext>" (iCloud's naming) anywhere under the project, outside .git and the
virtual environment; for a copy of a checked checkpoint its stored epoch is printed too. Dataless files are those iCloud
has evicted to the cloud (st_flags SF_DATALESS). Checkpoints are opened with mmap, so tensors are not read. Nothing is
written outside reports/I009-icloud-sync-leaves-stale-checkpoints-and/tables/.

Issue metric `stale_or_copied_checkpoints` (minimize): the number of checked checkpoints whose stored epoch disagrees
with their record, plus the number of conflict copies under runs/ and data/.

usage: python analysis/i009_checkpoint_scan.py
"""
from __future__ import annotations

import json
import os
import re
import stat
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "I009-icloud-sync-leaves-stale-checkpoints-and" / "tables"
COPY = re.compile(r"^(?P<stem>.+) (?P<n>\d+)(?P<ext>\.[^.]+)?$")
SKIP_DIRS = {".git", ".venv.nosync", "__pycache__", ".pytest_cache", ".ruff_cache"}
SF_DATALESS = getattr(stat, "SF_DATALESS", 0x40000000)


def stored_epoch(path: Path) -> int | None:
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if not isinstance(ck, dict):
        return None
    if isinstance(ck.get("state"), dict) and "epoch" in ck["state"]:
        return int(ck["state"]["epoch"])
    return int(ck["epoch"]) if "epoch" in ck else None


def expected_epochs(summary: dict) -> dict[str, int]:
    out = {}
    if summary.get("epochs_completed") is not None:
        out["last.pt"] = int(summary["epochs_completed"])
    if isinstance(summary.get("best"), dict) and summary["best"].get("epoch") is not None:
        out["best.pt"] = int(summary["best"]["epoch"])
    for k, rec in ((summary.get("ema") or {}).get("best") or {}).items():
        if isinstance(rec, dict) and rec.get("epoch") is not None:
            out[f"{k}_best.pt"] = int(rec["epoch"])
    return out


def run_state(run: Path) -> str:
    for name in ("status.json", "summary.json"):
        p = run / name
        if p.exists():
            try:
                d = json.loads(p.read_text())
            except json.JSONDecodeError:
                return "unreadable"
            if d.get("state") or d.get("status"):
                return str(d.get("state") or d.get("status"))
    return "unknown"


def main() -> int:
    copies, dataless = [], []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames + dirnames:
            p = Path(dirpath) / name
            rel = p.relative_to(ROOT).as_posix()
            if COPY.match(name) and (name in filenames or p.is_dir()):
                copies.append(rel)
            try:
                if os.lstat(p).st_flags & SF_DATALESS:
                    dataless.append(rel)
            except OSError:
                pass

    rows, mismatches, skipped, n_runs, n_checked = [], [], [], 0, 0
    for run in sorted((ROOT / "runs").glob("*/*")):
        if not run.is_dir() or run.parent.name.startswith("_") or not (run / "checkpoints").is_dir():
            continue
        n_runs += 1
        state = run_state(run)
        rel_run = run.relative_to(ROOT / "runs").as_posix()
        if state == "running":
            skipped.append(f"{rel_run} (running)")
            continue
        summary_path = run / "summary.json"
        if not summary_path.exists():
            skipped.append(f"{rel_run} (no summary.json, state {state})")
            continue
        expected = expected_epochs(json.loads(summary_path.read_text()))
        for fname, want in sorted(expected.items()):
            ck = run / "checkpoints" / fname
            if not ck.exists():
                continue
            got = stored_epoch(ck)
            n_checked += 1
            row = {"run": rel_run, "file": fname, "summary_epoch": want, "stored_epoch": got}
            rows.append(row)
            if got != want:
                mismatches.append(row)

    copy_epochs = {}
    for rel in copies:
        p = ROOT / rel
        if p.suffix == ".pt" and p.is_file():
            copy_epochs[rel] = stored_epoch(p)

    # runs/ and data/ may be symlinks to runs.nosync/ and data.nosync/ (I009's candidate fix); os.walk does not follow
    # the symlinks, so the copies are then found under the .nosync folders, once.
    in_runs_data = [c for c in copies if c.startswith(("runs/", "data/", "runs.nosync/", "data.nosync/"))]
    metric = len(mismatches) + len(in_runs_data)
    lines = [
        "# analysis/i009_checkpoint_scan.py",
        f"run folders with checkpoints: {n_runs}; not checked: {len(skipped)}; checkpoints checked: {n_checked}",
        f"stored epoch differs from the run record: {len(mismatches)}",
    ]
    lines += [f"  {m['run']}/checkpoints/{m['file']}: stored epoch {m['stored_epoch']}, record {m['summary_epoch']}"
              for m in mismatches]
    lines.append(f"conflict copies (name '<stem> <n>.<ext>'): {len(copies)} ({len(in_runs_data)} under runs/ or data/)")
    lines += [f"  {c}" + (f"  (stored epoch {copy_epochs[c]})" if c in copy_epochs else "") for c in copies]
    lines.append(f"dataless (evicted) files: {len(dataless)}")
    lines += [f"  {d}" for d in dataless[:50]]
    lines.append(f"not checked: {', '.join(skipped) if skipped else 'none'}")
    lines.append(f"stale_or_copied_checkpoints = {metric}")
    text = "\n".join(lines)
    print(text)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checkpoint_scan.txt").write_text(text + "\n")
    (OUT / "checkpoint_scan.json").write_text(json.dumps({
        "runs_with_checkpoints": n_runs, "checkpoints_checked": n_checked, "skipped": skipped,
        "mismatches": mismatches, "copies": copies, "copy_epochs": copy_epochs, "dataless": dataless,
        "stale_or_copied_checkpoints": metric}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
