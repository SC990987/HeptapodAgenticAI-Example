"""Two-checkpoint weight-average probe in the noisy and the annealed state (lesson
late-checkpoint-weight-average-probes-sgd-noise-floor). Validation split only; reads checkpoints, writes nothing.

The lesson's probe was measured with two checkpoints only at epoch 200 (E001, seeds 1-2); at the 2014-rule stop
only its EMA variant was read (E002, E003). This script runs the probe itself in both states.

Predictions, written 2026-12-12 before this script was first run:
A. Noisy state, epoch 200 (`baldi2014-dn-all-200/e5ba492053-s3..s5`, the E001 measurement repeated on three new
   seeds): the weight average of `best.pt` and `last.pt` beats the val-selected `best.pt` by more than +0.001 val
   AUC and by more than 3 paired DeLong SE in each seed (E001: +0.0020 and +0.0025).
B. Annealed state, the 2014-rule stop (`baldi2014-dn-all-published/21642f2c1e-s1..s5`): the weight average of
   `last.pt` and the latest snapshot before it (9-19 epochs earlier) beats the better of the two by less than
   +0.0002 val AUC in each seed (the 1-epoch EMA's gap there was +0.00005 to +0.00007).
The probe is confirmed in both directions if A and B hold in every seed.

Run: python analysis/consolidation_probe.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from labmind.metrics import roc_auc
from labmind.stats import delong_test

from e001_val_slices import load_val, scores_from_state

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "runs/baldi2014-dn-all-200"
FINAL = ROOT / "runs/baldi2014-dn-all-published"


def model_state(path: Path) -> tuple[dict, int | None]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    epoch = ck.get("epoch") if "epoch" in ck else ck.get("state", {}).get("epoch")
    return ck["model"], epoch


def probe(run: Path, a: Path, b: Path, X: np.ndarray, y: np.ndarray) -> dict:
    sa, ea = model_state(a)
    sb, eb = model_state(b)
    avg = {k: (sa[k] + sb[k]) / 2 for k in sa}
    pa, pb, pv = (scores_from_state(run, s, X) for s in (sa, sb, avg))
    auc_a, auc_b, auc_v = roc_auc(y, pa), roc_auc(y, pb), roc_auc(y, pv)
    better = pa if auc_a >= auc_b else pb
    t = delong_test(y, better, pv)
    return {"epochs": (ea, eb), "auc_a": auc_a, "auc_b": auc_b, "auc_avg": auc_v, "auc_pred_avg": roc_auc(y, (pa + pb) / 2),
            "diff": t["diff"], "se": t["se"], "z": t["z"]}


def show(tag: str, r: dict) -> None:
    ea, eb = r["epochs"]
    print(f"  {tag}: epochs {ea} and {eb}: {r['auc_a']:.5f} / {r['auc_b']:.5f}; weight average {r['auc_avg']:.5f}, "
          f"{r['diff']:+.5f} ± {r['se']:.5f} (z {r['z']:.1f}) vs the better; prediction average "
          f"{r['auc_pred_avg']:.5f} (weight minus prediction average {r['auc_avg'] - r['auc_pred_avg']:+.6f})")


def main() -> int:
    X, y = load_val()
    print(f"validation rows {len(y)}")
    ok_a = ok_b = True
    print("\nA. noisy state: best.pt and last.pt (epoch 200) of the 200-epoch runs; 'better' is the val-selected best")
    for seed in (3, 4, 5):
        run = STAGE / f"e5ba492053-s{seed}"
        r = probe(run, run / "checkpoints/best.pt", run / "checkpoints/last.pt", X, y)
        show(f"s{seed}", r)
        ok_a &= r["diff"] > 0.001 and r["z"] > 3
    print(f"  prediction A holds in every seed: {ok_a}")
    print("\nB. annealed state: last.pt at the 2014-rule stop and the latest snapshot before it")
    for seed in range(1, 6):
        run = FINAL / f"21642f2c1e-s{seed}"
        snaps = sorted((run / "checkpoints").glob("epoch_*.pt"))
        r = probe(run, snaps[-1], run / "checkpoints/last.pt", X, y)
        show(f"s{seed}", r)
        ok_b &= r["diff"] < 0.0002
    print(f"  prediction B holds in every seed: {ok_b}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
