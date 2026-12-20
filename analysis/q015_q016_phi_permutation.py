"""How much each model's validation AUC rests on the azimuthal angles (and, as a control, on the pseudorapidities).

    python analysis/q015_q016_phi_permutation.py [--threads 3] [--json OUT]

CPU only (--threads, default 3). Reads checkpoints/ema1_best.pt of each run (nothing is written in the run directories;
the test split is never read). For the 500,000 validation rows, the six azimuthal columns (lepton, missing energy, jets
1-4) of every row are replaced by those of another validation row (one fixed permutation of the rows, the same for the
six columns, so the angles between the objects come from another event); likewise the five pseudorapidity columns. The
AUC lost is the share of the model's ranking that needs the angles of the event itself (a permutation importance).
Models: E035 (i006-control, seeds 1-3), E040's TabM (seed 1; its four members and their mean probability), E028
(i003-final seeds 4-8), E032's students (seeds 1-3) and E034's three learning-rate checks (seed 1).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from labmind.config import load_yaml
from labmind.metrics import roc_auc

from higgs.data import FEATURE_NAMES, PAPER_RANGES
from higgs.model import build_model
from higgs.tabm import TabM

ROOT = Path(__file__).resolve().parents[1]
RUNS = {**{f"E035 s{s}": f"i006-control/92e932d6a4-s{s}" for s in (1, 2, 3)},
        "E040 TabM s1": "e040-tabm/f0893afa0a-s1",
        **{f"E028 s{s}": f"i003-final/1732524321-s{s}" for s in (4, 5, 6, 7, 8)},
        **{f"E032 s{s}": f"e032-distill/00eeef66c9-s{s}" for s in (1, 2, 3)},
        "check 1e-3": "e034-lrcheck-1e-3/2c65c63894-s1", "check 2e-3": "e034-lrcheck-2e-3/8e71e8f048-s1",
        "check 4e-3": "e034-lrcheck-4e-3/1190a6fccd-s1"}
PHI = [j for j, n in enumerate(FEATURE_NAMES) if n.endswith("_phi")]
ETA = [j for j, n in enumerate(FEATURE_NAMES) if n.endswith("_eta")]


@torch.no_grad()
def scores(m, X: np.ndarray, bs: int = 32768) -> np.ndarray:
    Xt = torch.from_numpy(X)
    if isinstance(m, TabM):
        return np.concatenate([m.member_logits(Xt[i:i + bs]).double().numpy() for i in range(0, len(X), bs)])
    return np.concatenate([m(Xt[i:i + bs]).double().numpy() for i in range(0, len(X), bs)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    a, b = PAPER_RANGES["val"]
    X = np.ascontiguousarray(np.load(ROOT / "data/processed/X.npy", mmap_mode="r")[a:b], dtype=np.float32).copy()
    y = np.asarray(np.load(ROOT / "data/processed/y.npy", mmap_mode="r")[a:b]).astype(np.uint8)
    perm = np.random.default_rng(20261219).permutation(len(X))
    Xphi, Xeta = X.copy(), X.copy()
    Xphi[:, PHI] = X[perm][:, PHI]
    Xeta[:, ETA] = X[perm][:, ETA]
    print(f"validation rows {a:,}-{b:,}; azimuthal columns {[FEATURE_NAMES[j] for j in PHI]}; pseudorapidity columns "
          f"{[FEATURE_NAMES[j] for j in ETA]}; one permutation (seed 20261219)")
    print(f"  {'model':14s} {'AUC':>8s} {'phi permuted':>13s} {'drop':>8s} {'eta permuted':>13s} {'drop':>8s}")
    out = {}
    for name, run in RUNS.items():
        d = ROOT / "runs" / run
        m = build_model(28, load_yaml(d / "config.yaml")["model"])
        m.load_state_dict(torch.load(d / "checkpoints" / "ema1_best.pt", map_location="cpu", weights_only=True)["model"])
        m.eval()
        z, zp, ze = scores(m, X), scores(m, Xphi), scores(m, Xeta)
        if isinstance(m, TabM):
            for i in range(z.shape[1]):
                r = [roc_auc(y, z[:, i]), roc_auc(y, zp[:, i]), roc_auc(y, ze[:, i])]
                print(f"  {'  member ' + str(i + 1):14s} {r[0]:.5f} {r[1]:13.5f} {r[0] - r[1]:+8.5f} {r[2]:13.5f} "
                      f"{r[0] - r[2]:+8.5f}")
                out[f"{name} member {i + 1}"] = r
            mean_p = lambda zz: (0.5 * (1 + np.tanh(0.5 * zz))).mean(1)  # noqa: E731
            z, zp, ze = mean_p(z), mean_p(zp), mean_p(ze)
        r = [roc_auc(y, z), roc_auc(y, zp), roc_auc(y, ze)]
        out[name] = r
        print(f"  {name:14s} {r[0]:.5f} {r[1]:13.5f} {r[0] - r[1]:+8.5f} {r[2]:13.5f} {r[0] - r[2]:+8.5f}", flush=True)
    groups = {"E035": [k for k in out if k.startswith("E035")], "E028": [k for k in out if k.startswith("E028")],
              "E032": [k for k in out if k.startswith("E032")], "checks": [k for k in out if k.startswith("check")]}
    for g, ks in groups.items():
        dp = [out[k][0] - out[k][1] for k in ks]
        de = [out[k][0] - out[k][2] for k in ks]
        print(f"  {g:7s} drop with the angles permuted {np.mean(dp):.5f} (range {min(dp):.5f}-{max(dp):.5f}); with the "
              f"pseudorapidities permuted {np.mean(de):.5f} ({min(de):.5f}-{max(de):.5f})")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
