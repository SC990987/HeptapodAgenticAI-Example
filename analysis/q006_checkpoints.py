"""q006 (E006-E010): overfitting, overconfidence, weight norms and the 8x512 collapse, from the saved checkpoints.

    python analysis/q006_checkpoints.py [--json OUT] [--threads 3] [--device cpu]

Each run keeps three weight sets: checkpoints/best.pt (the epoch with the highest val AUC, the peak), es_trigger.pt
(the first MonitorBased signal, deferred to min_epochs) and last.pt (the final weights, the registered checkpoint;
it also holds the AdamW state). For every run and weight set:
  1. BCE and AUC on validation (all 500k rows) and on a fixed training subset (500,000 rows drawn once from
     [0, 10M) with numpy's default_rng(20261213), sorted): the generalization gap at fixed weights;
  2. the logit scale on validation (SD of the logits, mean |logit|, share of |logit| > 5, 99.9th percentile of
     |logit|), calibration (ECE over 20 equal-count bins) and the mean BCE of misclassified events; because a few
     extreme logits drive the SD at the final weights, also a robust spread (interquartile range / 1.349, which equals
     the SD for a normal distribution) and the largest |logit|, with a per-run summary from the peak (best.pt) to
     the final weights (last.pt) (added 2026-12-14 after the q006 rigor review);
  3. weight norms: Frobenius norm of every weight matrix and their root sum of squares (torch's default init gives a
     fan_out x fan_in matrix the expected norm sqrt(fan_out / 3): 13.1 for width 512, 18.5 for 1024, 0.58 for the
     output row);
  4. per hidden layer, on the first 20,000 validation rows, at the peak and the final weights of every run: the share
     of dead SiLU units (largest pre-activation over the rows below -10, so the output stays within 4.5e-4 of zero
     and its gradient vanishes), of silent units (dead, or constant over the rows: output SD < 1e-6), the share of
     units positive on more than 1% of rows, and the median |pre-activation|;
  5. the 8x512 runs: the score spread, the constant logit against the training base rate, per-layer pre-activation
     and output statistics, and the AdamW second-moment estimates at the end (median sqrt(v) per layer: the gradient
     scale), with a healthy run's for reference;
  6. reference: E003's five DN seeds at the 2014-rule stop (runs/baldi2014-dn-all-published/21642f2c1e-sN, last.pt) on
     the same training subset and on validation.
Runs on the CPU by default so that q007's GPU queue is untouched. Checkpoints are only read; nothing is written into
run directories; the test split is never read.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from labmind.config import load_yaml
from labmind.metrics import roc_auc

from higgs.data import PAPER_RANGES
from higgs.model import build_model

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ("s1", "s2")
ARMS = {
    "control 5x512 lr 2e-3": "modern-mlp-adamw/2e42d05b76",
    "lr 1e-3": "modern-mlp-adamw-lr1e-3/f036f28c2c",
    "lr 4e-3": "modern-mlp-adamw-lr4e-3/b3b31322e2",
    "8x512": "modern-mlp-adamw-8x512/313046bbf4",
    "120 epochs": "modern-mlp-adamw-120ep/6f10c8bd25",
    "5x1024 lr 1e-3": "modern-mlp-adamw-5x1024-lr1e-3/da618b206c",
}
CKPTS = ("best", "es_trigger", "last")
SUBSET_SEED, SUBSET_N = 20261213, 500_000


def load_xy(rows: np.ndarray | tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    X = np.load(ROOT / "data/processed/X.npy", mmap_mode="r")
    y = np.load(ROOT / "data/processed/y.npy", mmap_mode="r")
    if isinstance(rows, tuple):
        a, b = rows
        return np.array(X[a:b], dtype=np.float32), np.asarray(y[a:b]).astype(np.uint8)
    return np.array(X[rows], dtype=np.float32), np.asarray(y[rows]).astype(np.uint8)


@torch.no_grad()
def logits_of(model, X: np.ndarray, device: str, bs: int = 65536) -> np.ndarray:
    Xt = torch.from_numpy(X)
    return np.concatenate([model(Xt[i:i + bs].to(device)).float().cpu().numpy() for i in range(0, len(X), bs)]
                          ).astype(np.float64)


def bce(y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Per-event BCE from logits (stable)."""
    return np.logaddexp(0.0, z) - y * z


def ece(y: np.ndarray, p: np.ndarray, nb: int = 20) -> float:
    edges = np.quantile(p, np.linspace(0, 1, nb + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, nb - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).sum() for b in range(nb)
                     if (idx == b).any()) / len(y))


def model_from(run: Path, state: dict, device: str):
    m = build_model(28, load_yaml(run / "config.yaml")["model"])
    m.load_state_dict(state)
    return m.to(device).eval()


def logit_spread(z: np.ndarray) -> dict:
    """SD of the logits, a robust spread (IQR / 1.349: the SD for a normal distribution) and the largest |logit|."""
    q25, q75 = np.percentile(z, [25, 75])
    return {"logit_sd": float(z.std()), "logit_robust_sd": float((q75 - q25) / 1.349),
            "max_abs_logit": float(np.abs(z).max())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="write the numbers to this file")
    ap.add_argument("--threads", type=int, default=3, help="CPU threads (q007 keeps a performance core)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out: dict = {"subset": {"seed": SUBSET_SEED, "n": SUBSET_N}, "runs": {}}
    Xv, yv = load_xy(PAPER_RANGES["val"])
    a, b = PAPER_RANGES["train"]
    rows = np.sort(np.random.default_rng(SUBSET_SEED).choice(np.arange(a, b), SUBSET_N, replace=False))
    Xt, yt = load_xy(rows)
    H = lambda q: -(q * math.log(q) + (1 - q) * math.log(1 - q))  # noqa: E731
    print(f"validation {len(yv):,} rows (positive {yv.mean():.6f}); training subset {len(yt):,} rows (positive "
          f"{yt.mean():.6f}); binary entropy at the validation base rate {H(yv.mean()):.5f}")

    print("\n1-3. Fixed weights: training subset against validation; logit scale and calibration on validation; norms")
    print("| run | weights (epoch) | train BCE | val BCE | gap | train AUC | val AUC | AUC gap | logit SD | "
          "logit IQR/1.349 | share abs(logit)>5 | p99.9 abs(logit) | max abs(logit) | ECE | BCE of errors | "
          "weight norm |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for label, g in ARMS.items():
        for s in SEEDS:
            run = ROOT / "runs" / f"{g}-{s}"
            for ck in CKPTS:
                saved = torch.load(run / "checkpoints" / f"{ck}.pt", map_location="cpu", weights_only=True)
                ep = saved.get("epoch") if ck != "last" else saved["state"]["epoch"]
                m = model_from(run, saved["model"], args.device)
                zv, zt = logits_of(m, Xv, args.device), logits_of(m, Xt, args.device)
                lv, lt = bce(yv, zv), bce(yt, zt)
                pv = 1 / (1 + np.exp(-zv))
                wrong = (pv > 0.5) != yv.astype(bool)
                norms = {k: float(v.norm()) for k, v in saved["model"].items() if k.endswith("weight")}
                r = {"epoch": ep, "train_bce": float(lt.mean()), "val_bce": float(lv.mean()),
                     "gap": float(lv.mean() - lt.mean()), "train_auc": roc_auc(yt, zt), "val_auc": roc_auc(yv, zv),
                     **logit_spread(zv), "mean_abs_logit": float(np.abs(zv).mean()),
                     "share_abs_gt5": float((np.abs(zv) > 5).mean()), "p999_abs": float(np.percentile(np.abs(zv), 99.9)),
                     "ece": ece(yv.astype(float), pv), "bce_errors": float(lv[wrong].mean()) if wrong.any() else None,
                     "error_rate": float(wrong.mean()), "weight_norms": norms,
                     "weight_norm_total": float(math.sqrt(sum(v * v for v in norms.values())))}
                r["auc_gap"] = r["train_auc"] - r["val_auc"]
                out["runs"].setdefault(f"{g}-{s}", {})[ck] = r
                print(f"| `{g}-{s}` | {ck} ({ep}) | {r['train_bce']:.4f} | {r['val_bce']:.4f} | {r['gap']:+.4f} | "
                      f"{r['train_auc']:.4f} | {r['val_auc']:.4f} | {r['auc_gap']:+.4f} | {r['logit_sd']:.2f} | "
                      f"{r['logit_robust_sd']:.2f} | {r['share_abs_gt5']:.3f} | {r['p999_abs']:.1f} | "
                      f"{r['max_abs_logit']:.1f} | {r['ece']:.4f} | "
                      f"{r['bce_errors'] if r['bce_errors'] is None else round(r['bce_errors'], 3)} | "
                      f"{r['weight_norm_total']:.1f} |")

    print("\n   logit spread on validation, peak (best.pt) -> final weights (last.pt), every run: SD; IQR / 1.349; "
          "max |logit|")
    for label, g in ARMS.items():
        for s in SEEDS:
            pk, fi = out["runs"][f"{g}-{s}"]["best"], out["runs"][f"{g}-{s}"]["last"]
            print(f"   {label:22s} {s}: SD {pk['logit_sd']:.2f} -> {fi['logit_sd']:.2f}; IQR/1.349 "
                  f"{pk['logit_robust_sd']:.2f} -> {fi['logit_robust_sd']:.2f}; max |logit| {pk['max_abs_logit']:.1f} -> "
                  f"{fi['max_abs_logit']:.1f}")

    print("\n   per-layer weight norms (best -> last), first seed of each arm:")
    for label, g in ARMS.items():
        rr = out["runs"][f"{g}-s1"]
        keys = list(rr["last"]["weight_norms"])
        print(f"   {label}: " + ", ".join(f"{k.replace('blocks.', 'L').replace('.linear.weight', '').replace('.weight', '')}"
                                     f" {rr['best']['weight_norms'][k]:.1f}->{rr['last']['weight_norms'][k]:.1f}"
                                     for k in keys))

    print("\n4. Dead SiLU units and activation scale per hidden layer (first 20,000 validation rows)")
    Xs = torch.from_numpy(Xv[:20_000])
    out["layers"] = {}
    for label, g in ARMS.items():
        for s in SEEDS:
            run = ROOT / "runs" / f"{g}-{s}"
            for ck in ("best", "last"):
                saved = torch.load(run / "checkpoints" / f"{ck}.pt", map_location="cpu", weights_only=True)
                m = model_from(run, saved["model"], "cpu")
                ep = saved.get("epoch") if ck != "last" else saved["state"]["epoch"]
                dead, silent, active, scale = [], [], [], []
                with torch.no_grad():
                    h = Xs
                    for blk in m.blocks:
                        pre = blk.linear(h)
                        h = blk.act(pre)
                        d = pre.max(dim=0).values < -10
                        dead.append(d.float().mean().item())
                        silent.append((d | (h.std(dim=0) < 1e-6)).float().mean().item())
                        active.append(((pre > 0).float().mean(dim=0) > 0.01).float().mean().item())
                        scale.append(pre.abs().median().item())
                out["layers"][f"{g}-{s} {ck}"] = {"epoch": ep, "dead": dead, "silent": silent, "active": active,
                                                  "median_abs_pre": scale}
                print(f"   {label:22s} {s} {ck:4s} (epoch {ep:3d}): dead % " + " ".join(f"{100 * x:3.0f}" for x in dead)
                      + " | silent (dead or constant) % " + " ".join(f"{100 * x:3.0f}" for x in silent)
                      + " | positive on >1% of rows % " + " ".join(f"{100 * x:3.0f}" for x in active)
                      + " | median |pre-act| " + " ".join(f"{x:.3g}" for x in scale))

    print("\n5. The 8x512 collapse")
    yb = float(np.load(ROOT / "data/processed/y.npy", mmap_mode="r")[a:b].mean())
    print(f"   training base rate {yb:.6f}: logit {math.log(yb / (1 - yb)):+.5f}, binary entropy {H(yb):.5f}")
    for s in SEEDS:
        run = ROOT / "runs" / f"modern-mlp-adamw-8x512/313046bbf4-{s}"
        z = np.load(run / "eval/val_scores.npz")["score"]
        print(f"   {s}: eval/val_scores.npz holds {np.unique(z).size} distinct score(s): {np.unique(z)[:3]} "
              f"(logit {math.log(float(z[0]) / (1 - float(z[0]))):+.5f})")
        rec = {"distinct_scores": int(np.unique(z).size), "score": float(z[0])}
        for ck in CKPTS:
            saved = torch.load(run / "checkpoints" / f"{ck}.pt", map_location="cpu", weights_only=True)
            m = model_from(run, saved["model"], "cpu")
            h = Xs
            layers = []
            with torch.no_grad():
                for i, blk in enumerate(m.blocks):
                    pre = blk.linear(h)
                    h = blk.act(pre)
                    dead = (pre.max(dim=0).values < -10).float().mean().item()
                    flat = (h.std(dim=0) < 1e-6).float().mean().item()
                    layers.append({"layer": i, "pre_mean": pre.mean().item(), "pre_max": pre.max().item(),
                                   "dead_share": dead, "flat_share": flat, "out_sd": h.std(dim=0).mean().item(),
                                   "out_abs_mean": h.abs().mean().item()})
                zl = m.out(h).squeeze(-1)
            ep = saved.get("epoch") if ck != "last" else saved["state"]["epoch"]
            rec[ck] = {"epoch": ep, "layers": layers, "logit_sd": zl.std().item(), "logit_mean": zl.mean().item()}
            print(f"   {s} {ck} (epoch {ep}): logit mean {zl.mean().item():+.5f}, SD over 20k rows {zl.std().item():.2e}")
            for L in layers:
                print(f"      layer {L['layer'] + 1}: pre-activation mean {L['pre_mean']:+9.2f}, max {L['pre_max']:+9.2f}; dead "
                      f"units (max pre-act < -10) {L['dead_share']:.0%}; units with output SD < 1e-6 "
                      f"{L['flat_share']:.0%}; mean output SD {L['out_sd']:.2e}, mean |output| {L['out_abs_mean']:.2e}")
        saved = torch.load(run / "checkpoints/last.pt", map_location="cpu", weights_only=True)
        opt = saved["optimizer"]
        names_w = [k for k in saved["model"] if k.endswith("weight")]
        names_b = [k for k in saved["model"] if k.endswith("bias")]
        order = opt["param_groups"][0]["params"] + opt["param_groups"][1]["params"]
        names = dict(zip(order, names_w + names_b))
        gs = {names[i]: float(torch.sqrt(st["exp_avg_sq"]).median()) for i, st in opt["state"].items()}
        rec["adam_sqrt_v_median"] = gs
        print(f"   {s} last.pt AdamW median sqrt(v) (gradient scale) per weight matrix: " + ", ".join(
            f"{k.split('.')[1] if k.startswith('blocks') else 'out'} {v:.1e}" for k, v in gs.items() if k.endswith("weight"))
              + f"; output bias {gs['out.bias']:.1e}")
        out.setdefault("collapse", {})[s] = rec
    # the same AdamW scale in a healthy run, for reference
    saved = torch.load(ROOT / "runs/modern-mlp-adamw/2e42d05b76-s1/checkpoints/last.pt", map_location="cpu",
                       weights_only=True)
    v = [float(torch.sqrt(st["exp_avg_sq"]).median()) for i, st in saved["optimizer"]["state"].items()
         if i in saved["optimizer"]["param_groups"][0]["params"]]
    print(f"   reference, control s1 last.pt: median sqrt(v) per weight matrix " + ", ".join(f"{x:.1e}" for x in v))
    out["adam_sqrt_v_control_s1"] = v
    print("\n6. Reference: E003's DN at the 2014-rule stop on the same training subset")
    for k in range(1, 6):
        run = ROOT / f"runs/baldi2014-dn-all-published/21642f2c1e-s{k}"
        saved = torch.load(run / "checkpoints/last.pt", map_location="cpu", weights_only=True)
        m = model_from(run, saved["model"], args.device)
        zv, zt = logits_of(m, Xv, args.device), logits_of(m, Xt, args.device)
        r = {"epoch": saved["state"]["epoch"], "train_bce": float(bce(yt, zt).mean()), "val_bce": float(bce(yv, zv).mean()),
             "train_auc": roc_auc(yt, zt), "val_auc": roc_auc(yv, zv), **logit_spread(zv),
             "share_abs_gt5": float((np.abs(zv) > 5).mean()), "p999_abs": float(np.percentile(np.abs(zv), 99.9))}
        r["gap"], r["auc_gap"] = r["val_bce"] - r["train_bce"], r["train_auc"] - r["val_auc"]
        out.setdefault("dn", {})[f"s{k}"] = r
        print(f"   DN s{k} (epoch {r['epoch']}): train BCE {r['train_bce']:.4f}, val BCE {r['val_bce']:.4f} (gap "
              f"{r['gap']:+.4f}); train AUC {r['train_auc']:.4f}, val AUC {r['val_auc']:.4f} (gap {r['auc_gap']:+.4f}); "
              f"logit SD {r['logit_sd']:.2f}, IQR/1.349 {r['logit_robust_sd']:.2f}, max |logit| "
              f"{r['max_abs_logit']:.1f}, share |logit| > 5 {r['share_abs_gt5']:.3f}, p99.9 |logit| {r['p999_abs']:.1f}")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
