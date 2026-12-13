"""E003: is the `dn_all_200` training path the same at b9f1fdf (seeds 1-2's epochs 1-200) and f19504a (seeds 3-5)?

    python analysis/e003_codepath_check.py [--old b9f1fdf] [--new f19504a] [--seeds 1 2] [--keep DIR]

Seeds 1-2 of E003 trained epochs 1-200 at commit b9f1fdf (E001) and seeds 3-5 at f19504a; E002's code (stopping,
continuation, EMA) arrived in between, at 74ec760. This check exports `src/higgs` of both commits with `git
archive`, trains each on the same 2,000-row synthetic project (tests/conftest.py) with the `dn_all_200` shape (the
default MonitorBased rule deferred to min_epochs = max_epochs; patience 2 so a deferred first trigger, es_trigger,
happens before the end, as in E001's seeds) on the CPU, and compares the results bit for bit: every tensor and
state field of checkpoints last / best / es_trigger (the saved random states one by one), eval/val.json and every
per-epoch validation record. A control trains the new commit a second time: a field that differs there too (the
saved Python `random` state, which nothing in src/higgs seeds or draws from) is run-to-run noise, not code.

Written 2026-12-12 from the rigor review of E003's validation part, which ran the same check by hand (scripts in a
temporary folder); it reads no run directory and no data of the project. Exit 0 if all identical, 1 otherwise.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import textwrap
from io import BytesIO
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]

CONFIG = """\
experiment:
  name: tiny200
seed: 1
data:
  root: data/processed
  protocol: ranges
  ranges: {train: [0, 1200], val: [1200, 1600], test: [1600, 2000]}
  features: all
model:
  widths: [16, 16]
  activation: tanh
  init: paper
  init_std: {first: 0.1, hidden: 0.05, output: 0.001}
optim: {name: sgd, lr: 0.05, momentum: 0.9, l2_coeff: 1.0e-5}
schedule:
  lr: {kind: exp_decay_per_step, factor: 1.0000002, min_lr: 1.0e-6}
  momentum: {kind: linear_epochs, end: 0.99, saturate_epochs: 200, offset: 1}
train:
  batch_size: 50
  max_epochs: 12
  early_stopping: {monitor: val_objective, patience: 2, min_rel_improvement: 1.0e-5, min_epochs: 12}
  select: final
eval:
  significance: {n_signal: 100, n_background: 1000, rel_background_uncertainty: 0.05, min_background_mc: 20}
runtime: {device: cpu, log_every_steps: 5, checkpoint_every_minutes: 10}
"""

LABMIND_YAML = """\
name: tiny
train_command: "{python} -m higgs.train --config {config} --seed {seed} {overrides}"
primary_metric: auc
primary_split: val
metric_mode: max
global_memory: false
"""


def export_src(commit: str, dest: Path) -> Path:
    """`git archive <commit> src/higgs` into dest; returns the folder to put on PYTHONPATH."""
    blob = subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar", commit, "src/higgs"], check=True,
                          capture_output=True).stdout
    with tarfile.open(fileobj=BytesIO(blob)) as tar:
        tar.extractall(dest, filter="data")
    return dest / "src"


def make_project(root: Path) -> None:
    """A tiny labmind project with the synthetic HIGGS-shaped data of tests/conftest.py."""
    sys.path.insert(0, str(ROOT / "tests"))
    from conftest import N_ROWS, write_synthetic_csv  # noqa: E402  (test helper: synthetic rows only)
    from higgs.data import prepare

    (root / "data" / "raw").mkdir(parents=True)
    (root / "configs").mkdir()
    (root / "labmind.yaml").write_text(LABMIND_YAML)
    write_synthetic_csv(root / "data" / "raw" / "HIGGS.csv.gz")
    prepare(root / "data" / "raw" / "HIGGS.csv.gz", root / "data" / "processed", expected_rows=N_ROWS, chunk_rows=700,
            verbose=False)
    (root / "configs" / "tiny200.yaml").write_text(CONFIG)


def train(project: Path, src: Path, seed: int) -> str:
    """Train one seed with the given src/higgs; returns the higgs module path the subprocess imported."""
    code = textwrap.dedent(f"""\
        import sys, higgs
        print("HIGGS_FROM", higgs.__file__, flush=True)
        from higgs import train
        sys.exit(train.main(["--config", "configs/tiny200.yaml", "--seed", "{seed}"]))
        """)
    env = {**os.environ, "PYTHONPATH": str(src)}
    out = subprocess.run([sys.executable, "-c", code], cwd=project, env=env, capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"training failed ({src}, seed {seed}):\n{out.stdout}\n{out.stderr}")
    return next(line.split(" ", 1)[1] for line in out.stdout.splitlines() if line.startswith("HIGGS_FROM"))


def eq(x, y) -> bool:
    if isinstance(x, torch.Tensor):
        return isinstance(y, torch.Tensor) and x.dtype == y.dtype and torch.equal(x, y)
    if isinstance(x, dict):
        return isinstance(y, dict) and x.keys() == y.keys() and all(eq(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)):
        return isinstance(y, (list, tuple)) and len(x) == len(y) and all(eq(i, j) for i, j in zip(x, y))
    return x == y


def compare(a: Path, b: Path, seed: int, label: str = "old vs new") -> tuple[bool, set]:
    """Bit-for-bit comparison of one seed's run in two projects; returns (all equal except rng, differing rng keys)."""
    (ra,) = glob.glob(str(a / "runs" / "tiny200" / f"*-s{seed}"))
    (rb,) = glob.glob(str(b / "runs" / "tiny200" / f"*-s{seed}"))
    A, B = Path(ra), Path(rb)
    ok = A.name == B.name
    rng_diff: set = set()
    print(f"{label}, seed {seed}: runs {A.name} / {B.name} (config hash equal: {A.name == B.name})")
    for name in ("last", "best", "es_trigger"):
        pa, pb = A / "checkpoints" / f"{name}.pt", B / "checkpoints" / f"{name}.pt"
        if not (pa.exists() and pb.exists()):
            print(f"  {name}.pt exists old / new: {pa.exists()} / {pb.exists()}")
            ok &= pa.exists() == pb.exists()
            continue
        ca, cb = torch.load(pa, weights_only=False), torch.load(pb, weights_only=False)
        for k in ca:
            if k == "rng":  # compare each generator's saved state separately
                ra_, rb_ = dict(ca[k]), dict(cb.get(k) or {})
                diff = sorted(g for g in set(ra_) | set(rb_) if not eq(ra_.get(g), rb_.get(g)))
                rng_diff |= {f"{name}.pt:{g}" for g in diff}
                print(f"  {name}.pt rng: " + ", ".join(f"{g} {'DIFFERENT' if g in diff else 'identical'}"
                                                       for g in sorted(set(ra_) | set(rb_))))
                continue
            if k == "state":  # throughput is wall-clock dependent
                sa = {kk: v for kk, v in dict(ca[k]).items() if kk != "samples_per_s"}
                sb = {kk: v for kk, v in dict(cb.get(k, {})).items() if kk != "samples_per_s"}
                same = eq(sa, sb)
                if not same:
                    print("    state differs in:", sorted(kk for kk in set(sa) | set(sb) if not eq(sa.get(kk), sb.get(kk))))
            else:
                same = eq(ca[k], cb.get(k))
            print(f"  {name}.pt {k}: {'identical' if same else 'DIFFERENT'}")
            ok &= same
        extra = sorted(set(cb) - set(ca))
        if extra:
            print(f"  {name}.pt keys only in the new commit: {extra}")
    ja, jb = (json.loads((d / "eval" / "val.json").read_text()) for d in (A, B))
    ja.pop("evaluated_at", None)
    jb.pop("evaluated_at", None)
    print(f"  eval/val.json identical: {ja == jb} (auc {ja['auc']:.6f} / {jb['auc']:.6f}, epoch {ja['epoch']} / {jb['epoch']})")
    ok &= ja == jb

    def evals(d: Path) -> list[dict]:
        rows = (json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines() if x.strip())
        return [{k: r.get(k) for k in ("epoch", "step", "loss", "auc", "objective", "lr", "momentum")}
                for r in rows if r.get("split") == "val" or r.get("kind") == "eval"]

    ea, eb = evals(A), evals(B)
    print(f"  per-epoch validation records identical: {ea == eb} ({len(ea)} / {len(eb)})")
    ok &= ea == eb and len(ea) > 0
    sa, sb = (json.loads((d / "summary.json").read_text()) for d in (A, B))
    print(f"  stop reason {sa.get('stop_reason')} / {sb.get('stop_reason')}; es_trigger equal: "
          f"{sa.get('es_trigger') == sb.get('es_trigger')} ({sa.get('es_trigger')})")
    ok &= sa.get("stop_reason") == sb.get("stop_reason") and sa.get("es_trigger") == sb.get("es_trigger")
    return ok, rng_diff


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--old", default="b9f1fdf")
    ap.add_argument("--new", default="f19504a")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--keep", help="work in this folder and keep it (default: a temporary folder)")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as td:
        work = Path(args.keep) if args.keep else Path(td)
        work.mkdir(parents=True, exist_ok=True)
        ok = True
        projects = {}
        srcs = {}
        for tag, commit in (("old", args.old), ("new", args.new), ("new_again", args.new)):
            if tag not in ("new_again",):
                srcs[tag] = export_src(commit, work / tag)
            src = srcs["new" if tag == "new_again" else tag]
            proj = work / f"proj_{tag}"
            make_project(proj)
            for s in args.seeds:
                imported = train(proj, src, s)
                good = Path(imported).resolve().is_relative_to(src.resolve())
                print(f"{tag} ({commit}) seed {s}: trained with {imported}{'' if good else '  <-- NOT the exported src'}")
                ok &= good
            projects[tag] = proj
        rng_code, rng_noise = set(), set()
        for s in args.seeds:
            same, d = compare(projects["old"], projects["new"], s, f"old {args.old} vs new {args.new}")
            ok &= same
            rng_code |= d
            same2, d2 = compare(projects["new"], projects["new_again"], s, f"control: {args.new} twice")
            ok &= same2
            rng_noise |= d2
        print(f"random states differing between commits: {sorted(rng_code) or 'none'}; between two runs of the same "
              f"commit: {sorted(rng_noise) or 'none'}")
        explained = rng_code <= rng_noise and all(k.endswith(":python") for k in rng_code)
        ok &= explained
        print("ALL IDENTICAL (apart from the unseeded Python random state, which differs between two runs of the same "
              "code too)" if ok and rng_code else "ALL IDENTICAL" if ok else "DIFFERENCES FOUND")
        return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
