"""E040's ensemble baselines: E035's seeds at ema1_best and their two- and three-seed ensembles (validation, CPU).

Experiment record: memory/experiments/E040-tabm-with-four-weight-sharing-members-on.md (Rule: Ens2 and Ens3, to be
scored on the CPU before any TabM result exists). E035: memory/experiments/E035-i006-screen-control-batchnorm-mlp-weight.md.

    python analysis/e040_e035_ensembles.py --self-test       # the ensemble arithmetic on made-up numbers
    OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 nice -n 10 python analysis/e040_e035_ensembles.py --threads 3 --json out.json

For E035's three seeds (runs/i006-control/92e932d6a4-s1, -s2, -s3) at checkpoints/ema1_best.pt (the 1-epoch weight EMA
at its best val AUC, BatchNorm statistics re-estimated for the averaged weights on 262,144 training rows, issue I005),
loaded on the CPU and read with the statistics stored in the checkpoint:
0. checks: every BatchNorm layer's num_batches_tracked equals the re-estimation's batch count (bn_reestimate in the
   payload: 262,144 rows / 1,024 = 256), and the payload's epoch and val AUC equal summary.json ema.best.ema1;
1. each seed's val AUC on the 500,000 validation rows against its stored kept EMA-1 val AUC (summary.json
   ema.best.ema1; E035, Results: 0.89662, 0.89660, 0.89681), within 1e-5;
2. Ens2 = the mean over the three pairs of seeds of the val AUC of the pair's mean probability (each pair reported),
   and Ens3 = the val AUC of the mean probability of the three seeds (E040's rule);
information: the DeLong SE of each ensemble's AUC, its gain over the mean of its members (E031's measure; E028's
seeds: +0.00148 for two, +0.00197 for three), and Ens3 against the best seed (paired DeLong).

The runs saved no validation scores at ema1_best (the training readout logs AUC and BCE only), so the seeds are scored
again here. Validation only: reads validation rows [10M, 10.5M) of data/processed and, in each run directory,
config.yaml, summary.json and checkpoints/ema1_best.pt, through _guard, which refuses a file whose name contains
"test". Writes nothing unless --json is given (never in the run directories).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "3")  # before numpy and torch: the GPU is training q007

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from labmind.config import load_yaml  # noqa: E402
from labmind.metrics import roc_auc  # noqa: E402
from labmind.stats import auc_ci, delong_test  # noqa: E402

from higgs.data import FEATURE_NAMES, PAPER_RANGES  # noqa: E402
from higgs.ema import batchnorm_layers  # noqa: E402
from higgs.model import build_model  # noqa: E402
from higgs.train import predict  # noqa: E402

RUNS = [f"i006-control/92e932d6a4-s{s}" for s in (1, 2, 3)]  # E035
CHECKPOINT = "ema1_best"
CHECK_TOL = 1e-5  # the CPU readout against the stored one (E030's precondition)
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.0f} s] {msg}", file=sys.stderr, flush=True)


def _guard(path: Path) -> Path:
    if "test" in path.name:
        raise SystemExit(f"refusing to read {path}: validation only")
    return path


def ensembles(y: np.ndarray, scores: list[np.ndarray]) -> dict:
    """Ens2 (each pair's AUC of the mean probability, and their mean) and Ens3 (all three), with the members' AUCs."""
    auc = [roc_auc(y, s) for s in scores]
    pairs = {f"{i + 1}+{j + 1}": roc_auc(y, 0.5 * (scores[i] + scores[j]))
             for i, j in itertools.combinations(range(len(scores)), 2)}
    ens3 = roc_auc(y, np.mean(scores, axis=0))
    return {"members": auc, "pairs": pairs, "ens2": float(np.mean(list(pairs.values()))), "ens3": ens3}


def self_test() -> int:
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.5).astype(np.float64)
    base = 0.6 * (y - 0.5) + 0.3 * rng.standard_normal(4000)
    s = [1 / (1 + np.exp(-(base + 0.3 * rng.standard_normal(4000)))) for _ in range(3)]
    e = ensembles(y, s)
    assert len(e["pairs"]) == 3 and set(e["pairs"]) == {"1+2", "1+3", "2+3"}
    assert abs(e["ens2"] - np.mean([roc_auc(y, (s[0] + s[1]) / 2), roc_auc(y, (s[0] + s[2]) / 2),
                                    roc_auc(y, (s[1] + s[2]) / 2)])) < 1e-15
    assert abs(e["ens3"] - roc_auc(y, (s[0] + s[1] + s[2]) / 3)) < 1e-12
    assert e["ens3"] > e["ens2"] > np.mean(e["members"])  # independent noise: more members, higher AUC
    same = ensembles(y, [s[0]] * 3)  # identical members: every ensemble equals the member
    assert abs(same["ens2"] - same["members"][0]) < 1e-12 and abs(same["ens3"] - same["members"][0]) < 1e-12
    print("self-test passed: Ens2 and Ens3 on made-up numbers")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--threads", type=int, default=3, help="CPU threads for torch")
    ap.add_argument("--json", type=Path, default=None, help="also write every number to this JSON file")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    torch.set_num_threads(args.threads)

    proc = ROOT / "data" / "processed"
    X = np.load(proc / "X.npy", mmap_mode="r")
    Y = np.load(proc / "y.npy", mmap_mode="r")
    manifest = json.loads((proc / "manifest.json").read_text())
    if manifest["features"] != FEATURE_NAMES:
        raise SystemExit("manifest.json's feature names differ from higgs.data.FEATURE_NAMES")
    val_rows = slice(*PAPER_RANGES["val"])
    if not val_rows.stop <= PAPER_RANGES["test"][0]:
        raise SystemExit("the validation rows overlap the test rows")
    XV = torch.from_numpy(np.array(X[val_rows], dtype=np.float32))
    yv = np.asarray(Y[val_rows]).astype(np.float32)
    YV = torch.from_numpy(yv)
    yd = yv.astype(np.float64)
    print(f"E040 baselines: E035's seeds at {CHECKPOINT} and their ensembles (validation only): {proc} "
          f"(sha256 {manifest['source_sha256'][:12]}), validation rows [{val_rows.start:,}, {val_rows.stop:,}); "
          f"torch {torch.__version__} on the CPU, {torch.get_num_threads()} threads")

    rows, scores, checks_ok = [], [], True
    for run_id in RUNS:
        t0 = time.time()
        d = ROOT / "runs" / run_id
        cfg = load_yaml(_guard(d / "config.yaml"))
        kept = json.loads(_guard(d / "summary.json").read_text())["ema"]["best"]["ema1"]
        saved = torch.load(_guard(d / "checkpoints" / f"{CHECKPOINT}.pt"), map_location="cpu", weights_only=True)
        model = build_model(len(FEATURE_NAMES), cfg["model"])
        model.load_state_dict(saved["model"])
        model.eval()
        if any(t.device.type != "cpu" for t in list(model.parameters()) + list(model.buffers())):
            raise SystemExit("the network is not on the CPU")
        layers = batchnorm_layers(model)
        nbt = [int(m.num_batches_tracked) for m in layers]
        bn = saved.get("bn_reestimate")
        expected = (int(bn["rows"]) // int(bn["batch_size"])) if bn else None
        with torch.no_grad():
            loss, s = predict(model, XV, YV, int((cfg.get("runtime") or {}).get("eval_batch_size", 65536)))
        auc = roc_auc(yv, s)
        c = {"bn": bn is not None and len(layers) == 5 and expected == int(bn["batches"])
                   and all(n == expected for n in nbt),
             "epoch": int(saved["epoch"]) == int(kept["epoch"]),
             "payload_auc": float(saved["val_auc"]) == float(kept["auc"]),
             "auc": abs(auc - float(kept["auc"])) <= CHECK_TOL}
        checks_ok = checks_ok and all(c.values())
        scores.append(s)
        rows.append({"run": run_id, "seed": int(cfg["seed"]), "epoch": int(saved["epoch"]), "num_batches_tracked": nbt,
                     "bn_reestimate": bn, "auc_cpu": auc, "bce_cpu": float(loss), "stored_auc": float(kept["auc"]),
                     "stored_bce": float(kept["loss"]), "auc_minus_stored": auc - float(kept["auc"]), "checks": c})
        log(f"{run_id}: {auc:.6f} ({time.time() - t0:.0f} s)")

    print("\n== 1. E035's seeds at ema1_best, read again on the CPU ==")
    print("| seed | run | epoch | num_batches_tracked (5 BatchNorm layers) | val AUC, CPU | stored kept EMA-1 "
          "(summary.json) | CPU - stored | val BCE, CPU (stored) |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['seed']} | `{r['run']}` | {r['epoch']} | {', '.join(map(str, r['num_batches_tracked']))} | "
              f"{r['auc_cpu']:.8f} | {r['stored_auc']:.8f} | {r['auc_minus_stored']:+.1e} | "
              f"{r['bce_cpu']:.6f} ({r['stored_bce']:.6f}) |")
    print("checks: " + "; ".join(f"s{r['seed']} " + ", ".join(f"{k} {'ok' if v else 'FAILED'}"
                                                               for k, v in r["checks"].items()) for r in rows))
    print(f"ALL CHECKS {'PASSED' if checks_ok else 'FAILED'} (AUC tolerance {CHECK_TOL:g}; bn_reestimate "
          f"{rows[0]['bn_reestimate']})")

    e = ensembles(yv, scores)
    m = e["members"]
    print("\n== 2. Ensembles (mean probability), E040's rule ==")
    print("| ensemble | val AUC | DeLong SE | over the mean of its members |")
    print("|---|---|---|---|")
    info = {}
    for i, a in enumerate(m):
        print(f"| seed {rows[i]['seed']} | {a:.6f} | {auc_ci(yd, scores[i])['se']:.6f} | - |")
    for (key, a), (i, j) in zip(e["pairs"].items(), itertools.combinations(range(3), 2)):
        se = auc_ci(yd, 0.5 * (scores[i] + scores[j]))["se"]
        gain = a - 0.5 * (m[i] + m[j])
        info[key] = {"auc": a, "se": se, "gain_over_members": gain}
        print(f"| seeds {key} | {a:.6f} | {se:.6f} | {gain:+.6f} |")
    ens3_scores = np.mean(scores, axis=0)
    se3 = auc_ci(yd, ens3_scores)["se"]
    print(f"| seeds 1+2+3 | {e['ens3']:.6f} | {se3:.6f} | {e['ens3'] - np.mean(m):+.6f} |")
    best = int(np.argmax(m))
    dl = delong_test(yd, scores[best], ens3_scores)
    mean_pair_gain = float(np.mean([v["gain_over_members"] for v in info.values()]))
    print(f"\nEns2 (mean over the three pairs) = {e['ens2']:.6f} (pairs {', '.join(f'{v:.6f}' for v in e['pairs'].values())}; "
          f"mean gain over the pair's members {mean_pair_gain:+.6f})")
    print(f"Ens3 (three seeds) = {e['ens3']:.6f} (over the mean member {e['ens3'] - np.mean(m):+.6f}; over the best seed, "
          f"s{rows[best]['seed']}, {dl['diff']:+.6f}, paired DeLong SE {dl['se']:.6f})")
    print(f"members: mean {np.mean(m):.6f} ± {np.std(m, ddof=1):.6f} (SD over seeds)")
    print(f"\ndone in {time.time() - T0:.0f} s")
    if args.json:
        args.json.write_text(json.dumps({"script": "analysis/e040_e035_ensembles.py", "torch": torch.__version__,
                                         "threads": torch.get_num_threads(), "checkpoint": CHECKPOINT,
                                         "checks_ok": checks_ok, "seeds": rows, "pairs": info, "ens2": e["ens2"],
                                         "ens3": e["ens3"], "ens3_se": se3, "ens3_minus_best": dl["diff"],
                                         "ens3_minus_best_se": dl["se"], "members_mean": float(np.mean(m)),
                                         "members_sd": float(np.std(m, ddof=1))}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
