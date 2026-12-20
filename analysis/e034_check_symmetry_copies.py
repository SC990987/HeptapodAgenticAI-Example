"""Exploratory: E034's 10-epoch transformer check (lr 2e-3, seed 1) scored on E033's eight symmetry copies.

Question (candidate 0 of the literature search of 2026-12-19 on set models and transformer recipes): is the object
transformer close to invariant under E033's group, or does averaging its eight copies at evaluation gain about as much
as it did for E028's MLPs (+0.00094 over five seeds, E033)? A clear gain says that a canonical lepton frame
(candidate 1) has room to help; a gain near zero does not rule the frame out.

Information only: no decision rule is applied, and nothing here feeds E045, whose transformer members come from q018.
Reads only runs/e034-lrcheck-2e-3/8e71e8f048-s1 (config.yaml, checkpoints/ema1_best.pt and the stored validation
scores of that checkpoint), the training rows [0, 10M) for the group's ranges (as training and E033 do) and the
validation rows [10M, 10.5M). It opens no q018 run and no test row (E033's _guard refuses any file named "test").
CPU only, 3 threads. Writes nothing unless --json is given.

Usage: OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 nice -n 10 .venv.nosync/bin/python analysis/e034_check_symmetry_copies.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "3")  # before numpy and torch: the GPU is training q018

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import e033_symmetry_average as e033  # noqa: E402
from labmind.metrics import roc_auc  # noqa: E402
from labmind.stats import delong_test  # noqa: E402
from higgs.data import FEATURE_NAMES, PAPER_RANGES  # noqa: E402
from higgs.symmetry import N_ELEMENTS, ROTATE, SymmetryGroup  # noqa: E402
from higgs.train import predict  # noqa: E402

RUN = "e034-lrcheck-2e-3/8e71e8f048-s1"  # E034's learning-rate check at the selected rate (E034, Results, stage 1)
KEPT_AUC = 0.9025523228515819  # its eval/val@ema1_best.json (CPU readout of the kept 1-epoch EMA)
E028_GAIN = 0.00094  # E033: mean gain of the eight-copy average over E028's five seeds (E033, Results)
SCORE_TOL = 1e-5  # the events as given against the stored readout (E030's precondition, as in E033)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--json", type=Path, default=None, help="also write every number to this JSON file")
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    t0 = time.time()

    proc = ROOT / "data" / "processed"
    X = np.load(proc / "X.npy", mmap_mode="r")
    Y = np.load(proc / "y.npy", mmap_mode="r")
    manifest = json.loads((proc / "manifest.json").read_text())
    if manifest["features"] != FEATURE_NAMES:
        raise SystemExit("manifest.json's feature names differ from higgs.data.FEATURE_NAMES")
    train_rows, val_rows = slice(*PAPER_RANGES["train"]), slice(*PAPER_RANGES["val"])
    if not train_rows.stop <= val_rows.start < val_rows.stop <= PAPER_RANGES["test"][0]:
        raise SystemExit("the validation rows overlap the test rows")
    print(f"E034 check {RUN} at ema1_best on E033's eight copies of validation rows [{val_rows.start:,}, "
          f"{val_rows.stop:,}); torch {torch.__version__} on the CPU, {torch.get_num_threads()} threads")

    # The group, from the training rows' ranges as in training and E033.
    group = SymmetryGroup.from_data(X[train_rows], 0, len(FEATURE_NAMES))
    hp = {FEATURE_NAMES[j]: float(group.half_period[j]) for j in group.azimuthal}
    same = set(hp) == set(e033.I002_HALF_PERIODS) and all(
        abs(hp[n] - v) <= 5.01e-8 for n, v in e033.I002_HALF_PERIODS.items())
    if not same:
        raise SystemExit(f"half-periods {hp} differ from I002's {e033.I002_HALF_PERIODS}")
    print(f"group: half-periods equal to I002's to 7 decimals ({time.time() - t0:.0f} s)")

    XV = torch.from_numpy(np.array(X[val_rows], dtype=np.float32))
    yv = np.asarray(Y[val_rows]).astype(np.float32)
    YV = torch.from_numpy(yv)
    yd = yv.astype(np.float64)

    d = ROOT / "runs" / RUN
    model, _, cfg = e033.load_network(d)
    if (cfg.get("model") or {}).get("kind") != "objformer":
        raise SystemExit(f"{RUN} is not an objformer run")
    stored = np.load(e033._guard(d / "eval" / "val@ema1_best_scores.npz"))
    if not np.array_equal(stored["y"].astype(np.float32), yv):
        raise SystemExit("the stored labels differ from the validation rows")
    bs = int((cfg.get("runtime") or {}).get("eval_batch_size") or 65536)

    S = np.zeros((N_ELEMENTS, len(yv)), dtype=np.float64)
    with torch.no_grad():
        for k in range(N_ELEMENTS):
            _, s = predict(model, group.apply(XV, k), YV, bs)
            S[k] = s
            print(f"  copy {k} ({e033.LABELS[k]}): AUC {roc_auc(yv, S[k]):.6f} ({time.time() - t0:.0f} s)")

    gap = float(np.max(np.abs(S[0] - stored["score"].astype(np.float64))))
    auc0 = roc_auc(yv, S[0])
    print(f"\nevents as given: AUC {auc0:.6f} (stored readout {KEPT_AUC:.6f}); largest score difference from the "
          f"stored readout {gap:.2e} (tolerance {SCORE_TOL:g})")
    if gap > SCORE_TOL or abs(auc0 - KEPT_AUC) > SCORE_TOL:
        raise SystemExit("the events as given do not reproduce the stored readout")

    def avg(ks):
        return S[list(ks)].mean(0)

    no_rot = [k for k in range(N_ELEMENTS) if not k & ROTATE]  # as given, Fphi, Feta, Fphi Feta
    sets = {"all eight": range(N_ELEMENTS), "four reflections (no rotation)": no_rot,
            "rotation pair (as given, R)": [0, ROTATE]}
    out: dict = {"script": "analysis/e034_check_symmetry_copies.py", "run": RUN, "checkpoint": "ema1_best",
                 "torch": torch.__version__, "threads": torch.get_num_threads(), "auc_as_given": auc0,
                 "stored_gap": gap, "copies": {e033.LABELS[k]: roc_auc(yv, S[k]) for k in range(N_ELEMENTS)},
                 "averages": {}}
    print("\n| average | AUC | gain over as given | paired DeLong SE | z |")
    print("|---|--:|--:|--:|--:|")
    for name, ks in sets.items():
        m = avg(ks)
        dl = delong_test(yd, S[0], m)
        out["averages"][name] = dl
        print(f"| {name} | {dl['auc_b']:.6f} | {dl['diff']:+.6f} | {dl['se']:.6f} | {dl['z']:.1f} |")
    print(f"\nE028 for comparison (E033, five seeds): mean gain of the eight-copy average +{E028_GAIN:.5f}")

    # Invariance: how far each copy's scores move, as the SD of the logit change over events.
    lg = np.log(np.clip(S, 1e-7, 1 - 1e-7)) - np.log(np.clip(1 - S, 1e-7, 1 - 1e-7))
    sd = {e033.LABELS[k]: float(np.std(lg[k] - lg[0])) for k in range(1, N_ELEMENTS)}
    out["logit_change_sd"] = sd
    print("SD over events of the logit change from the events as given: "
          + ", ".join(f"{n} {v:.4f}" for n, v in sd.items()))
    print(f"done in {time.time() - t0:.0f} s")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
