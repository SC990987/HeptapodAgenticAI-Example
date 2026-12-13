"""Post hoc companion to analysis/consolidation_probe.py (lesson late-checkpoint-weight-average-probes-sgd-noise-floor).
Validation split only; reads checkpoints, writes nothing.

Not registered: written after consolidation_probe.py had run and after the rigor review of 2026-12-12, which ran the
same checks from the scratchpad. It describes; it decides nothing. consolidation_probe.py stays as it was at its
first run.

A. Noisy state, seeds 1-5 (`baldi2014-dn-all-200/e5ba492053-sN`, `best.pt` and `last.pt` at epoch 200, as in E001):
   how far apart the two checkpoints are, the weight average and the prediction average (mean of the two
   checkpoints' probabilities) against the val-selected best, and the weight average minus the prediction average
   (paired DeLong). The lesson said the two agreed to 5e-5 AUC (E001, seeds 1-2).
B. Start of the anneal, seeds 1-5 (`baldi2014-dn-all-published/21642f2c1e-sN`): the probe on two snapshots that no
   selection touched, `epoch_0200.pt` and `epoch_0225.pt`, against the better of the two.

Run: python analysis/consolidation_probe_posthoc.py
"""

from __future__ import annotations

from pathlib import Path

import torch

from labmind.metrics import roc_auc
from labmind.stats import delong_test

from e001_val_slices import load_val, scores_from_state

ROOT = Path(__file__).resolve().parents[1]


def model_state(path: Path) -> tuple[dict, int | None]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    epoch = ck.get("epoch") if "epoch" in ck else ck.get("state", {}).get("epoch")
    return ck["model"], epoch


def main() -> int:
    X, y = load_val()
    print("A. noisy state: best.pt and last.pt of the 200-epoch runs")
    for seed in range(1, 6):
        run = ROOT / f"runs/baldi2014-dn-all-200/e5ba492053-s{seed}"
        sa, ea = model_state(run / "checkpoints/best.pt")
        sb, eb = model_state(run / "checkpoints/last.pt")
        avg = {k: (sa[k] + sb[k]) / 2 for k in sa}
        pa, pb, pw = (scores_from_state(run, s, X) for s in (sa, sb, avg))
        pp = (pa + pb) / 2
        a_best, a_w, a_p = roc_auc(y, pa), roc_auc(y, pw), roc_auc(y, pp)
        t_w = delong_test(y, pa, pw)
        t_wp = delong_test(y, pp, pw)
        print(f"  s{seed}: epochs {ea} and {eb} ({eb - ea} apart); weight average {a_w - a_best:+.5f} vs the val-selected "
              f"best (z {t_w['z']:.1f}); prediction average {a_p - a_best:+.5f}; weight minus prediction average "
              f"{t_wp['diff']:+.6f} ± {t_wp['se']:.6f} (z {t_wp['z']:.1f})")
    print("\nB. start of the anneal: unselected snapshots epoch_0200.pt and epoch_0225.pt")
    for seed in range(1, 6):
        run = ROOT / f"runs/baldi2014-dn-all-published/21642f2c1e-s{seed}"
        sa, ea = model_state(run / "checkpoints/epoch_0200.pt")
        sb, eb = model_state(run / "checkpoints/epoch_0225.pt")
        avg = {k: (sa[k] + sb[k]) / 2 for k in sa}
        pa, pb, pw = (scores_from_state(run, s, X) for s in (sa, sb, avg))
        aa, ab, aw = roc_auc(y, pa), roc_auc(y, pb), roc_auc(y, pw)
        t = delong_test(y, pa if aa >= ab else pb, pw)
        print(f"  s{seed}: epochs {ea} and {eb}: {aa:.5f} / {ab:.5f}; weight average {aw:.5f}, {t['diff']:+.5f} ± "
              f"{t['se']:.5f} (z {t['z']:.1f}) vs the better; prediction average {roc_auc(y, (pa + pb) / 2):.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
