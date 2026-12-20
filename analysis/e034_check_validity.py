"""E034's learning-rate check: is the object transformer's 0.9026 (10 epochs, seed 1) a real val AUC? (validation only)

    python analysis/e034_check_validity.py [--threads 3] [--json OUT]

CPU only (--threads, default 3; q007 trains on the GPU). Nothing is written in the run directories and the test split is
never read. For each of the three checks (and, where cheap, a student of E032 and TabM's run as BatchNorm networks):
  1. an independent readout of checkpoints/ema1_best.pt: the network rebuilt from the run's config.yaml, the 500,000
     validation rows read from data/processed/X.npy and y.npy by their row range (10,000,000-10,500,000), the AUC from
     sklearn's roc_auc_score on the float64 logits, against summary.json (ema.best.ema1.auc, MPS, at training) and the
     CPU readout eval/val@ema1_best.json and its saved scores;
  2. batch independence: 4,096 validation rows (a seeded random draw) scored all at once, one row at a time, in batches
     of 7 and 64, in reverse order, and embedded at random places in a batch of 65,536 other validation rows; the
     largest |logit difference| against the all-at-once scores; and the AUC of all 500,000 rows at batch 1,024 and
     65,536;
  3. inputs and splits: each run's data keys (protocol, features, limits) and model keys, the training log's row counts,
     the manifest (rows, source sha256), the labels of every saved validation score file against y[10M:10.5M] and
     against E028's, the network's parameters and buffers (no stored data), and how strongly the logit depends on each
     of the 28 columns (mean |d logit / d x_j| over 8,192 validation rows): the model can read nothing else;
  4. learning curves from metrics.jsonl (live, EMA-1, val BCE and the running training BCE per epoch).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from labmind.config import load_yaml

from higgs.data import FEATURE_NAMES, PAPER_RANGES
from higgs.model import build_model

ROOT = Path(__file__).resolve().parents[1]
CHECKS = {"1e-3": "e034-lrcheck-1e-3/2c65c63894-s1", "2e-3": "e034-lrcheck-2e-3/8e71e8f048-s1",
          "4e-3": "e034-lrcheck-4e-3/1190a6fccd-s1"}
OTHERS = {"E032 s1": "e032-distill/00eeef66c9-s1", "E040 s1": "e040-tabm/f0893afa0a-s1"}
E028 = [f"i003-final/1732524321-s{s}" for s in (4, 5, 6, 7, 8)]
E035_CFG = "i006-control/92e932d6a4-s1"
SOURCE_SHA256 = "ea302c18164d4e3d916a1e2e83a9a8d07069fa6ebc7771e4c0540d54e593b698"  # TASK.md


def load_val() -> tuple[np.ndarray, np.ndarray]:
    a, b = PAPER_RANGES["val"]
    X = np.load(ROOT / "data/processed/X.npy", mmap_mode="r")
    y = np.load(ROOT / "data/processed/y.npy", mmap_mode="r")
    return np.ascontiguousarray(X[a:b], dtype=np.float32), np.asarray(y[a:b]).astype(np.uint8)


def model_of(run: str, ckpt: str = "ema1_best"):
    d = ROOT / "runs" / run
    cfg = load_yaml(d / "config.yaml")
    m = build_model(28, cfg["model"])
    saved = torch.load(d / "checkpoints" / f"{ckpt}.pt", map_location="cpu", weights_only=True)
    m.load_state_dict(saved["model"])
    return m.eval(), saved


@torch.no_grad()
def logits(m, X: np.ndarray, bs: int) -> np.ndarray:
    Xt = torch.from_numpy(X)
    return np.concatenate([m(Xt[i:i + bs]).double().numpy() for i in range(0, len(X), bs)])


def curves(run: str) -> list[dict]:
    recs = [json.loads(line) for line in (ROOT / "runs" / run / "metrics.jsonl").read_text().splitlines()]
    train = {}
    for r in recs:
        if r.get("kind") == "train":
            train.setdefault(r["epoch"], []).append(r["loss"])
    out = []
    for r in recs:
        if r.get("kind") == "eval" and r.get("split") == "val":
            e = r["epoch"]
            out.append({"epoch": e, "auc": r["auc"], "loss": r["loss"], "auc_ema1": r.get("auc_ema1"),
                        "loss_ema1": r.get("loss_ema1"), "lr": r["lr"],
                        "train_loss": float(np.mean(train[e - 1])) if e - 1 in train else None})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out: dict = {}
    X, y = load_val()
    print(f"validation rows {PAPER_RANGES['val']}: X {X.shape}, positives {y.mean():.6f}")

    print("\n== 1. independent readout of ema1_best (sklearn AUC on float64 logits, CPU)")
    for name, run in {**CHECKS, **OTHERS}.items():
        m, saved = model_of(run)
        z = logits(m, X, 65536)
        auc = roc_auc_score(y, z)
        s = json.loads((ROOT / "runs" / run / "summary.json").read_text())["ema"]["best"]["ema1"]
        ev = json.loads((ROOT / "runs" / run / "eval" / "val@ema1_best.json").read_text())
        npz = np.load(ROOT / "runs" / run / "eval" / "val@ema1_best_scores.npz")
        p = 1.0 / (1.0 + np.exp(-z))
        print(f"  {name:8s} {run:34s} epoch {saved.get('epoch')}: sklearn {auc:.6f}; summary.json {s['auc']:.6f} "
              f"({auc - s['auc']:+.1e}); val@ema1_best.json {ev['auc']:.6f} ({auc - ev['auc']:+.1e}); saved scores: "
              f"labels equal {bool(np.array_equal(npz['y'], y))}, max |p - saved| {np.abs(p - npz['score']).max():.1e}")
        out.setdefault("readout", {})[name] = {"sklearn": auc, "summary": s["auc"], "cpu_eval": ev["auc"]}

    print("\n== 2. batch independence (4,096 validation rows; largest |logit difference| against all at once)")
    rng = np.random.default_rng(20261219)
    idx = np.sort(rng.choice(len(X), 4096, replace=False))
    Xs = X[idx]
    for name, run in {**CHECKS, **OTHERS}.items():
        m, _ = model_of(run)
        ref = logits(m, Xs, 4096)
        res = {}
        res["one at a time"] = np.abs(logits(m, Xs, 1) - ref).max()
        res["batches of 7"] = np.abs(logits(m, Xs, 7) - ref).max()
        res["batches of 64"] = np.abs(logits(m, Xs, 64) - ref).max()
        res["reversed order"] = np.abs(logits(m, Xs[::-1].copy(), 4096)[::-1] - ref).max()
        others = rng.choice(np.setdiff1d(np.arange(len(X)), idx), 65536 - 4096, replace=False)
        big = np.concatenate([X[others], Xs])
        perm = rng.permutation(len(big))
        zb = logits(m, big[perm], 65536)
        inv = np.empty_like(perm)
        inv[perm] = np.arange(len(perm))
        res["inside 65,536 other rows"] = np.abs(zb[inv][-4096:] - ref).max()
        print(f"  {name:8s}: " + "; ".join(f"{k} {v:.1e}" for k, v in res.items()))
        out.setdefault("batch", {})[name] = {k: float(v) for k, v in res.items()}
        if name in CHECKS:
            a1 = roc_auc_score(y, logits(m, X, 1024))
            a2 = roc_auc_score(y, logits(m, X, 65536))
            print(f"           all 500,000 rows: AUC at batch 1,024 {a1:.7f}, at 65,536 {a2:.7f} ({a1 - a2:+.1e})")

    print("\n== 3. inputs and splits")
    man = json.loads((ROOT / "data/processed/manifest.json").read_text())
    Xall = np.load(ROOT / "data/processed/X.npy", mmap_mode="r")
    print(f"  manifest: rows {man['rows']}, source sha256 matches TASK.md: {man['source_sha256'] == SOURCE_SHA256}; "
          f"X.npy {Xall.shape}; features {len(man['features'])} == higgs.data.FEATURE_NAMES: "
          f"{man['features'] == list(FEATURE_NAMES)}; paper ranges {PAPER_RANGES}")
    for name, run in {**CHECKS, **OTHERS, "E028 s4": E028[0], "E035 s1": E035_CFG}.items():
        d = ROOT / "runs" / run
        cfg = load_yaml(d / "config.yaml")
        log = next((ln for ln in (d / "stdout.log").read_text().splitlines() if "train 10,000,000" in ln
                    or ": train " in ln), "").split(": ", 1)[-1]
        dd = cfg["data"]
        print(f"  {name:8s} data protocol {dd.get('protocol')}, features {dd.get('features')}, train_limit "
              f"{dd.get('train_limit')}, val_limit {dd.get('val_limit')}; log '{log.strip()}'")
    yref = np.load(ROOT / "runs" / E028[0] / "eval" / "val@ema1_best_scores.npz")["y"]
    same = {r: bool(np.array_equal(np.load(ROOT / "runs" / r / "eval" / "val@ema1_best_scores.npz")["y"], yref))
            for r in list(CHECKS.values()) + list(OTHERS.values()) + E028[1:]}
    print(f"  saved validation labels equal E028 s4's and y[10M:10.5M] ({bool(np.array_equal(yref, y))}): "
          f"{all(same.values())} ({sum(same.values())} files)")
    m, _ = model_of(CHECKS["2e-3"])
    print(f"  transformer parameters {sum(p.numel() for p in m.parameters()):,}; buffers "
          f"{[n for n, _ in m.named_buffers()] or 'none'}; parameter names: "
          f"{sorted({n.split('.')[0] for n, _ in m.named_parameters()})}")
    rows = torch.from_numpy(X[rng.choice(len(X), 8192, replace=False)]).requires_grad_(True)
    m(rows).sum().backward()
    sens = rows.grad.abs().mean(0).numpy()
    order = np.argsort(-sens)
    print("  mean |d logit / d x_j| (8,192 rows), largest first: "
          + ", ".join(f"{FEATURE_NAMES[j]} {sens[j]:.3f}" for j in order))
    print(f"  columns with zero sensitivity: {[FEATURE_NAMES[j] for j in range(28) if sens[j] == 0] or 'none'}")
    out["sensitivity"] = {FEATURE_NAMES[j]: float(sens[j]) for j in range(28)}

    print("\n== 4. learning curves (live val AUC, EMA-1 val AUC, val BCE live, running training BCE, lr)")
    for name, run in CHECKS.items():
        c = curves(run)
        print(f"  {name}: " + " | ".join(f"{r['epoch']}: {r['auc']:.5f} {r['auc_ema1']:.5f} {r['loss']:.4f} "
                                          f"{r['train_loss']:.4f}" for r in c))
        last = c[-1]
        prev = c[-2]
        print(f"        epoch 9 -> 10: live {last['auc'] - prev['auc']:+.5f}, EMA-1 {last['auc_ema1'] - prev['auc_ema1']:+.5f}"
              f"; training BCE {last['train_loss']:.4f} against val BCE {last['loss']:.4f} (gap "
              f"{last['loss'] - last['train_loss']:+.4f}); lr at epoch 10 {last['lr']:.1e}")
        out.setdefault("curves", {})[name] = c
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
