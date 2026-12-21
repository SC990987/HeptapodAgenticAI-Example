"""Does q007's seed 5 train on the same computation as seed 4? (E004, Setup; asked on 2026-12-20.)

Seed 4 (`baldi2014-dn6-all-published/0e71ceec0f-s4`) started at one commit and seed 5 (`-s5`) at another, with one
commit that changes src/ between them (3f3e5ff: the transformer, TabM, distillation and I007's readouts, each behind
a switch this config does not set). This script trains seed 5's first epoch (100,000 steps) on the CPU under each
start commit's src/, with seed 5's stored config.yaml, and compares every value the two runs log in that epoch (the
training loss every 2,000 steps; the val AUC, loss and objective, the three EMA readouts and the six weight norms at
epoch 1), timings excluded. Equal values mean the code change leaves this network's training unchanged.

The commits come from each run's meta.json (`env.git.commit`); a run started with uncommitted changes under src/ is
refused, since the archive would not be the code that ran. Each version runs in its own project folder under a
temporary directory (its own labmind.yaml, so labmind writes its run there; the data folder is a symlink, read only),
so nothing in this repository changes except the --out file. The CPU's arithmetic differs from the GPU's, so the
numbers are not the real run's; the test is that the two versions agree.

    python analysis/e004_seed5_code_check.py [--out reports/<E004>/tables/seed5_code_check.txt] [--threads 3]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "baldi2014-dn6-all-published"
STEPS_PER_EPOCH = 100_000  # 10M training rows at batch 100
TIMING = {"t", "samples_per_s"}


def start_commit(run: Path) -> str:
    git = json.loads((run / "meta.json").read_text())["env"]["git"]
    src = [f for f in git.get("modified", []) + git.get("untracked", []) if f.startswith("src/")]
    if src:
        raise SystemExit(f"{run.name} started with uncommitted changes under src/: {src}")
    return git["commit"]


def build_project(tmp: Path, name: str, commit: str, config: Path) -> Path:
    d = tmp / name
    d.mkdir()
    archive = subprocess.run(["git", "-C", str(ROOT), "archive", commit, "src"], check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(d)], input=archive, check=True)
    shutil.copy(ROOT / "labmind.yaml", d / "labmind.yaml")
    (d / "data").mkdir()
    (d / "data" / "processed").symlink_to((ROOT / "data" / "processed").resolve())
    shutil.copy(config, d / "config.yaml")
    return d


def train_epoch1(d: Path, threads: int, log) -> list[dict]:
    env = dict(os.environ, PYTHONPATH=str(d / "src"), OMP_NUM_THREADS=str(threads))
    who = subprocess.run([sys.executable, "-c", "import higgs; print(higgs.__file__)"], cwd=d, env=env,
                         capture_output=True, text=True, check=True).stdout.strip()
    if not who.startswith(str(d / "src")):
        raise SystemExit(f"{d.name}: higgs imported from {who}, not from {d / 'src'}")
    t0 = time.time()
    with open(d / "train.log", "w") as out:
        p = subprocess.Popen([sys.executable, "-m", "higgs.train", "--config", "config.yaml", "--seed", "5",
                              "runtime.device=cpu"], cwd=d, env=env, stdout=out, stderr=subprocess.STDOUT)
        metrics = None
        while p.poll() is None:
            time.sleep(2)
            found = list((d / "runs").glob("*/*/metrics.jsonl"))
            if found and any('"kind":"eval"' in ln and '"epoch":1,' in ln for ln in found[0].read_text().splitlines()):
                metrics = found[0]
                p.send_signal(signal.SIGINT)  # labmind's GracefulInterrupt: checkpoint and exit 3
                break
            if time.time() - t0 > 3600:
                p.send_signal(signal.SIGINT)
                raise SystemExit(f"{d.name}: no epoch-1 validation record after an hour")
        rc = p.wait()
    if metrics is None:
        raise SystemExit(f"{d.name}: the run ended (exit {rc}) before its epoch-1 validation record; see {d}/train.log")
    log(f"{d.name}: higgs from {who}; epoch 1 in {time.time() - t0:.0f} s, exit {rc}")
    recs = [json.loads(ln) for ln in metrics.read_text().splitlines()]
    return [r for r in recs if (r.get("kind") == "train" and r["step"] <= STEPS_PER_EPOCH)
            or (r.get("kind") == "eval" and r["epoch"] == 1)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    lines: list[str] = []

    def log(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    s4, s5 = RUNS / "0e71ceec0f-s4", RUNS / "0e71ceec0f-s5"
    c4, c5 = start_commit(s4), start_commit(s5)
    changed = subprocess.run(["git", "-C", str(ROOT), "diff", "--stat", c4, c5, "--", "src/"], check=True,
                             capture_output=True, text=True).stdout.strip().splitlines()
    log("E004: does seed 5 train on the same computation as seed 4? (analysis/e004_seed5_code_check.py)")
    log(f"seed 4 started at {c4[:7]}, seed 5 at {c5[:7]}; src/ between them: {changed[-1].strip() if changed else 'none'}")
    log(f"config: {s5.relative_to(ROOT)}/config.yaml with runtime.device=cpu; {args.threads} CPU threads per run")
    with tempfile.TemporaryDirectory(prefix="e004_code_check_") as t:
        tmp = Path(t)
        recs = {}
        for name, commit in (("seed4_code", c4), ("seed5_code", c5)):
            d = build_project(tmp, name, commit, s5 / "config.yaml")
            recs[name] = train_epoch1(d, args.threads, log)
    a, b = recs["seed4_code"], recs["seed5_code"]
    same, diff = 0, []
    if len(a) != len(b):
        diff.append(("record count", len(a), len(b)))
    for ra, rb in zip(a, b):
        for k in sorted((set(ra) | set(rb)) - TIMING):
            if ra.get(k) == rb.get(k):
                same += 1
            else:
                diff.append((ra.get("kind"), ra.get("step"), k, ra.get(k), rb.get(k)))
    ea = next(r for r in a if r["kind"] == "eval")
    log(f"records of epoch 1: {len(a)} and {len(b)} ({sum(r['kind'] == 'train' for r in a)} training records and "
        f"{sum(r['kind'] == 'eval' for r in a)} validation record each)")
    log(f"values compared (timings excluded): {same + len(diff)}; equal: {same}; different: {len(diff)}")
    for x in diff[:20]:
        log(f"  DIFFERENT: {x}")
    log("epoch 1 under both versions: " + ", ".join(f"{k} {ea[k]!r}" for k in ("auc", "loss", "auc_ema1",
                                                                              "weight_norm_h1", "weight_norm_out")))
    log("verdict: " + ("identical: the code change leaves seed 5's training unchanged over its first epoch"
                       if not diff else "DIFFERENT: the two versions train differently"))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(lines) + "\n")
    return 0 if not diff else 1


if __name__ == "__main__":
    raise SystemExit(main())
