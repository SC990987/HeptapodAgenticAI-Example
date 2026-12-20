"""q018: how closely the object transformers (E034, E041) fit their training rows, against the MLP control E035 and
E034's 10-epoch check at lr 2e-3. Validation and training rows only; no test row or test@ file is read.

    OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 nice -n 10 .venv.nosync/bin/python analysis/q018_fit_gap.py [--json OUT]

Written 2026-12-19, after q018. On the CPU (3 threads; the GPU trains q019 and is never touched), in evaluation mode,
for each run's kept 1-epoch EMA (checkpoints/ema1_best.pt) and final weights (checkpoints/last.pt, epoch 40; epoch 10
for the check):
  - BCE and AUC on the 500,000 training rows of the registered readouts (numpy default_rng(20261213), drawn without
    replacement from [0, 10M), sorted: analysis/i003_final_diagnosis.py, I006's Symptom) and on the 500,000 validation
    rows; the fixed-weight gap is validation BCE minus training BCE, as in I006 and E032;
  - the logit SD on validation (a scale measure), and the change of each quantity from the kept EMA-1 to the final
    weights, per run and as the mean ± SD over seeds.
E035's BatchNorm networks are read with each checkpoint's stored statistics (ema1_best: re-estimated at training for its
own weights; last: the running statistics), as I006's diagnosis did (it reports +0.0216 and +0.0829 for E035).
The validation AUC of each checkpoint is compared with the run's own record (summary.json ema.best.ema1 or eval/val.json)
as a check of the readout. Nothing is written into the run directories.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import time
from pathlib import Path

import numpy as np
import torch

from labmind.config import load_yaml
from labmind.metrics import roc_auc

from higgs.data import PAPER_RANGES
from higgs.model import build_model

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1, 2, 3)
GROUPS = {
    "E034": [f"e034-objformer/b3446b2f12-s{s}" for s in SEEDS],
    "E041": [f"e041-objformer-pairs/da6f2828b5-s{s}" for s in SEEDS],
    "E035": [f"i006-control/92e932d6a4-s{s}" for s in SEEDS],
    "check 2e-3": ["e034-lrcheck-2e-3/8e71e8f048-s1"],
}
CKPTS = ("ema1_best", "last")
SUBSET_SEED, SUBSET_N = 20261213, 500_000


def rows_train() -> tuple[np.ndarray, np.ndarray]:
    X = np.load(ROOT / "data/processed/X.npy", mmap_mode="r")
    y = np.load(ROOT / "data/processed/y.npy", mmap_mode="r")
    a, b = PAPER_RANGES["train"]
    idx = np.sort(np.random.default_rng(SUBSET_SEED).choice(np.arange(a, b), SUBSET_N, replace=False))
    return np.array(X[idx], dtype=np.float32), np.asarray(y[idx]).astype(np.float64)


def rows_val() -> tuple[np.ndarray, np.ndarray]:
    X = np.load(ROOT / "data/processed/X.npy", mmap_mode="r")
    y = np.load(ROOT / "data/processed/y.npy", mmap_mode="r")
    a, b = PAPER_RANGES["val"]
    return np.array(X[a:b], dtype=np.float32), np.asarray(y[a:b]).astype(np.float64)


def load(run: str, ckpt: str):
    d = ROOT / "runs" / run
    m = build_model(28, load_yaml(d / "config.yaml")["model"])
    saved = torch.load(d / "checkpoints" / f"{ckpt}.pt", map_location="cpu", weights_only=True)
    m.load_state_dict(saved["model"])
    ep = saved.get("epoch") if saved.get("epoch") is not None else (saved.get("state") or {}).get("epoch")
    return m.eval(), ep


@torch.no_grad()
def logits(m, X: np.ndarray, bs: int = 16384) -> np.ndarray:
    Xt = torch.from_numpy(X)
    return np.concatenate([m(Xt[i:i + bs]).double().numpy().reshape(-1) for i in range(0, len(X), bs)])


def bce(y: np.ndarray, z: np.ndarray) -> float:
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path)
    ap.add_argument("--groups", default=",".join(GROUPS), help="comma-separated subset of " + ", ".join(GROUPS))
    args = ap.parse_args()
    torch.set_num_threads(3)
    Xt, yt = rows_train()
    Xv, yv = rows_val()
    print(f"training rows: {len(yt):,} (default_rng({SUBSET_SEED}), sorted; signal share {yt.mean():.6f}); validation "
          f"rows: {len(yv):,} (signal share {yv.mean():.6f})")
    out: dict = {}
    print("\nrun                                  ckpt       epoch | train BCE  train AUC | val BCE    val AUC   "
          "(record)   | gap BCE   gap AUC  | val logit SD | s")
    for g in args.groups.split(","):
        for r in GROUPS[g]:
            out[r] = {}
            d = ROOT / "runs" / r
            sm = json.loads((d / "summary.json").read_text())
            for ck in CKPTS:
                t0 = time.time()
                m, ep = load(r, ck)
                zt, zv = logits(m, Xt), logits(m, Xv)
                rec = {"epoch": ep, "train_bce": bce(yt, zt), "train_auc": roc_auc(yt, zt), "val_bce": bce(yv, zv),
                       "val_auc": roc_auc(yv, zv), "val_logit_sd": float(zv.std()),
                       "train_logit_sd": float(zt.std())}
                rec["gap"] = rec["val_bce"] - rec["train_bce"]
                rec["auc_gap"] = rec["train_auc"] - rec["val_auc"]
                if ck == "ema1_best":
                    rec["recorded_val_auc"] = sm["ema"]["best"]["ema1"]["auc"]
                else:
                    rec["recorded_val_auc"] = json.loads((d / "eval" / "val.json").read_text())["auc"]
                rec["seconds"] = time.time() - t0
                out[r][ck] = rec
                print(f"{r:36s} {ck:10s} {str(ep):>5s} | {rec['train_bce']:.5f}  {rec['train_auc']:.5f} | "
                      f"{rec['val_bce']:.5f}  {rec['val_auc']:.5f} ({rec['recorded_val_auc'] - rec['val_auc']:+.0e}) | "
                      f"{rec['gap']:+.5f}  {rec['auc_gap']:+.5f} | {rec['val_logit_sd']:.3f} | {rec['seconds']:.0f}",
                      flush=True)
    print("\nper group, mean ± SD over seeds (one run for the check)")
    summary: dict = {}
    for g in args.groups.split(","):
        runs = GROUPS[g]
        summary[g] = {}
        for ck in CKPTS:
            vals = {k: [out[r][ck][k] for r in runs] for k in ("train_bce", "val_bce", "gap", "train_auc", "val_auc",
                                                               "auc_gap", "val_logit_sd")}
            summary[g][ck] = {k: (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0) for k, v in vals.items()}
            s = summary[g][ck]
            print(f"  {g:10s} {ck:10s}: gap {s['gap'][0]:+.5f} ± {s['gap'][1]:.5f}; train BCE {s['train_bce'][0]:.5f}, "
                  f"val BCE {s['val_bce'][0]:.5f}; train AUC {s['train_auc'][0]:.5f}, val AUC {s['val_auc'][0]:.5f} "
                  f"(train - val {s['auc_gap'][0]:+.5f}); val logit SD {s['val_logit_sd'][0]:.3f}")
        if len(CKPTS) == 2:
            dd = {k: [out[r]["last"][k] - out[r]["ema1_best"][k] for r in runs]
                  for k in ("train_bce", "val_bce", "gap", "train_auc", "val_auc", "val_logit_sd")}
            summary[g]["change"] = {k: (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0) for k, v in dd.items()}
            c = summary[g]["change"]
            print(f"  {g:10s} kept EMA-1 -> final weights: train BCE {c['train_bce'][0]:+.5f} ± {c['train_bce'][1]:.5f}, "
                  f"val BCE {c['val_bce'][0]:+.5f} ± {c['val_bce'][1]:.5f}, gap {c['gap'][0]:+.5f} ± {c['gap'][1]:.5f}; "
                  f"train AUC {c['train_auc'][0]:+.5f}, val AUC {c['val_auc'][0]:+.5f}; val logit SD "
                  f"{c['val_logit_sd'][0]:+.3f}")
    if args.json:
        args.json.write_text(json.dumps({"runs": out, "summary": summary}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
