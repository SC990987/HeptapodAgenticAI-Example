"""E032 (q015): how closely the distilled students fit their training rows, against E028's networks.

Analysis of 2026-12-19, validation and training rows only (no test rows). For E032's three students and E028's five
seeds, at the kept 1-epoch EMA (ema1_best, BatchNorm statistics re-estimated at training) and at the final weights
(last.pt, BatchNorm running statistics of training), in evaluation mode on the CPU:
  1. BCE against the 0/1 labels and AUC on training rows [0, 500k) and on the 500,000 validation rows; the fixed-weight
     gap is validation BCE minus training BCE (as in analysis/i003_final_diagnosis.py and I006's Symptom);
  2. for the students, the distance to their teachers: mean Bernoulli KL(teacher || student) and mean |logit difference|
     on the same training rows (teacher = the targets file the students trained on) and on the validation rows
     (teacher = the mean probability of E028's five ema1_best networks, i.e. E031's ensemble, from the saved
     val@ema1_best scores), and the teachers' own BCE and AUC on both sets of rows.

Usage: OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 nice -n 10 .venv.nosync/bin/python analysis/e032_fit_gap.py [--json out.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from labmind.config import load_yaml

from higgs.data import PAPER_RANGES
from higgs.model import build_model

ROOT = Path(__file__).resolve().parents[1]
E032 = [f"e032-distill/00eeef66c9-s{s}" for s in (1, 2, 3)]
E028 = [f"i003-final/1732524321-s{s}" for s in (4, 5, 6, 7, 8)]
TRAIN_ROWS = 500_000
TARGETS = ROOT / "data/processed/distill/e028_ema1_best_mean.npy"
EPS = 1e-7


def load_rows(a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
    X = np.load(ROOT / "data/processed/X.npy", mmap_mode="r")
    y = np.load(ROOT / "data/processed/y.npy", mmap_mode="r")
    return np.ascontiguousarray(X[a:b], dtype=np.float32), np.asarray(y[a:b]).astype(np.uint8)


def model_of(run: str, ckpt: str):
    d = ROOT / "runs" / run
    m = build_model(28, load_yaml(d / "config.yaml")["model"])
    saved = torch.load(d / "checkpoints" / f"{ckpt}.pt", map_location="cpu", weights_only=True)
    m.load_state_dict(saved["model"])
    ep = saved.get("epoch") if saved.get("epoch") is not None else (saved.get("state") or {}).get("epoch")
    return m.eval(), ep


@torch.no_grad()
def logits(m, X: np.ndarray, bs: int = 65536) -> np.ndarray:
    Xt = torch.from_numpy(X)
    return np.concatenate([m(Xt[i:i + bs]).double().numpy().reshape(-1) for i in range(0, len(X), bs)])


def bce_z(y: np.ndarray, z: np.ndarray) -> float:
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def bce_p(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def kl(t: np.ndarray, z: np.ndarray) -> float:
    """Mean Bernoulli KL(t || sigmoid(z)) in nats, computed from the student's logit."""
    t = np.clip(t.astype(np.float64), EPS, 1 - EPS)
    log_s = -np.logaddexp(0.0, -z)
    log_1s = -np.logaddexp(0.0, z)
    return float(np.mean(t * (np.log(t) - log_s) + (1 - t) * (np.log1p(-t) - log_1s)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(3)

    v0, v1 = PAPER_RANGES["val"]
    Xtr, ytr = load_rows(0, TRAIN_ROWS)
    Xva, yva = load_rows(v0, v1)
    t_tr = np.load(TARGETS, mmap_mode="r")[:TRAIN_ROWS].astype(np.float64)
    # teachers on validation rows: the mean probability of E028's five ema1_best networks (E031's ensemble)
    pv = []
    for r in E028:
        s = np.load(ROOT / "runs" / r / "eval" / "val@ema1_best_scores.npz")
        assert np.array_equal(s["y"].astype(np.uint8), yva), r
        pv.append(s["score"].astype(np.float64))
    t_va = np.mean(pv, axis=0)

    out: dict = {"teachers": {
        "train": {"bce": bce_p(ytr, t_tr), "auc": float(roc_auc_score(ytr, t_tr)),
                  "entropy": float(np.mean(-(np.clip(t_tr, EPS, 1 - EPS) * np.log(np.clip(t_tr, EPS, 1 - EPS))
                                            + (1 - np.clip(t_tr, EPS, 1 - EPS)) * np.log1p(-np.clip(t_tr, EPS, 1 - EPS)))))},
        "val": {"bce": bce_p(yva, t_va), "auc": float(roc_auc_score(yva, t_va))}}}
    tt, tv = out["teachers"]["train"], out["teachers"]["val"]
    print(f"teachers' mean probability: training rows [0, {TRAIN_ROWS:,}) BCE {tt['bce']:.5f} AUC {tt['auc']:.5f} "
          f"(entropy {tt['entropy']:.5f}); validation BCE {tv['bce']:.5f} AUC {tv['auc']:.5f}; "
          f"gap {tv['bce'] - tt['bce']:+.5f}")
    print("\nrun                              ckpt       epoch | train BCE  train AUC | val BCE    val AUC  | gap BCE  "
          "| KL(t||s) train  val | mean |dz| train  val")
    for r in E032 + E028:
        out[r] = {}
        for ck in ("ema1_best", "last"):
            m, ep = model_of(r, ck)
            ztr, zva = logits(m, Xtr), logits(m, Xva)
            rec = {"epoch": ep, "train_bce": bce_z(ytr, ztr), "train_auc": float(roc_auc_score(ytr, ztr)),
                   "val_bce": bce_z(yva, zva), "val_auc": float(roc_auc_score(yva, zva))}
            rec["gap"] = rec["val_bce"] - rec["train_bce"]
            rec["kl_train"], rec["kl_val"] = kl(t_tr, ztr), kl(t_va, zva)
            rec["dz_train"] = float(np.mean(np.abs(ztr - logit(t_tr))))
            rec["dz_val"] = float(np.mean(np.abs(zva - logit(t_va))))
            out[r][ck] = rec
            print(f"{r:32s} {ck:10s} {str(ep):>5s} | {rec['train_bce']:.5f}  {rec['train_auc']:.5f} | "
                  f"{rec['val_bce']:.5f}  {rec['val_auc']:.5f} | {rec['gap']:+.5f} | {rec['kl_train']:.5f}  "
                  f"{rec['kl_val']:.5f} | {rec['dz_train']:.4f}  {rec['dz_val']:.4f}")

    for grp, runs in (("E032", E032), ("E028", E028)):
        for ck in ("ema1_best", "last"):
            g = np.array([out[r][ck]["gap"] for r in runs])
            ta = np.array([out[r][ck]["train_auc"] for r in runs])
            va = np.array([out[r][ck]["val_auc"] for r in runs])
            print(f"{grp} {ck:10s}: gap {g.mean():+.5f} ± {g.std(ddof=1):.5f}; train AUC {ta.mean():.5f}, "
                  f"val AUC {va.mean():.5f}, train - val {ta.mean() - va.mean():+.5f}")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
