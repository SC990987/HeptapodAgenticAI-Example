"""E040: why TabM (k = 4, seed 1) reads 0.0168 below its MLP control E035 on the same recipe (validation and training rows).

    python analysis/e040_tabm_diagnosis.py [--threads 3] [--json OUT]

CPU only (--threads, default 3; q007 trains on the GPU). Reads run directories without writing to them; never reads the
test split. Runs: TabM e040-tabm/f0893afa0a-s1 (E040) and E035's control i006-control/92e932d6a4-s1..s3, both 40 epochs
of the same recipe (5x512 SiLU, BatchNorm before each SiLU, AdamW lr 4e-3, weight decay 2e-2, cosine with one warm-up
epoch, batch 1024).
  1. curves from metrics.jsonl, epoch by epoch: live and EMA-1 val AUC, live val BCE, the running training BCE (TabM: the
     mean of the members' BCEs, the loss it trains on), the weight norms of the five hidden matrices and the output;
  2. what the code computes: each member rebuilt by hand from the checkpoint (W_l diag(r_{l,i}), member i's BatchNorm
     channels [i*512, (i+1)*512), member i's output row) against TabM.member_logits; the readout against the float64
     logit of the members' mean probability; the optimizer's weight-decay groups in last.pt, by parameter name;
  3. the per-member parameters at ema1_best (epoch 35) and last (epoch 40): the input adapters (signs of the first one,
     size of all), BatchNorm gains (units switched off: |gamma| < 1e-3) and how the members share units, output rows;
  4. fit: BCE and AUC on 500,000 training rows (rows [0, 500k), evaluation mode) and on the 500,000 validation rows,
     per member and for the mean probability, at ema1_best and at the final weights, against E035 at its ema1_best and
     final weights: underfitting (training close to validation) or memorization (training far above);
  5. diversity: correlation of the members' logits against that of E035's independent seeds, and the gain of their
     mean probability; agreement of the members' gradients on the shared matrices (|mean_i g_i|^2 / mean_i |g_i|^2: 1
     if the members pull the shared weights the same way, 1/k if their pulls are orthogonal) on training batches;
  6. inputs: mean |d logit / d x_j| of each member and of E035 s1 over 8,192 validation rows, low-level (21) against
     high-level (7) columns.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from labmind.config import load_yaml

from higgs.data import FEATURE_NAMES, PAPER_RANGES
from higgs.model import build_model
from higgs.tabm import TabM, ensemble_logit

ROOT = Path(__file__).resolve().parents[1]
TABM = "e040-tabm/f0893afa0a-s1"
E035 = [f"i006-control/92e932d6a4-s{s}" for s in (1, 2, 3)]
EPOCHS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 27, 30, 35, 38, 40)
TRAIN_ROWS = 500_000
OFF = 1e-3  # BatchNorm gain below which a unit counts as switched off (I006's analysis used the same threshold)


def load_rows(a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
    X = np.load(ROOT / "data/processed/X.npy", mmap_mode="r")
    y = np.load(ROOT / "data/processed/y.npy", mmap_mode="r")
    return np.ascontiguousarray(X[a:b], dtype=np.float32), np.asarray(y[a:b]).astype(np.uint8)


def model_of(run: str, ckpt: str):
    d = ROOT / "runs" / run
    m = build_model(28, load_yaml(d / "config.yaml")["model"])
    saved = torch.load(d / "checkpoints" / f"{ckpt}.pt", map_location="cpu", weights_only=True)
    m.load_state_dict(saved["model"])
    return m.eval(), saved


def curves(run: str) -> dict[int, dict]:
    recs = [json.loads(line) for line in (ROOT / "runs" / run / "metrics.jsonl").read_text().splitlines()]
    train: dict[int, list] = {}
    for r in recs:
        if r.get("kind") == "train":
            train.setdefault(r["epoch"], []).append(r["loss"])
    out = {}
    for r in recs:
        if r.get("kind") == "eval" and r.get("split") == "val":
            e = r["epoch"]
            out[e] = {k: r.get(k) for k in ("auc", "loss", "auc_ema1", "loss_ema1", "lr", "weight_norm_h1",
                                             "weight_norm_h2", "weight_norm_h3", "weight_norm_h4", "weight_norm_h5",
                                             "weight_norm_out")}
            out[e]["train_loss"] = float(np.mean(train[e - 1])) if e - 1 in train else None
    return out


@torch.no_grad()
def member_z(m: TabM, X: np.ndarray, bs: int = 16384) -> np.ndarray:
    Xt = torch.from_numpy(X)
    return np.concatenate([m.member_logits(Xt[i:i + bs]).double().numpy() for i in range(0, len(X), bs)])


@torch.no_grad()
def net_z(m, X: np.ndarray, bs: int = 65536) -> np.ndarray:
    Xt = torch.from_numpy(X)
    return np.concatenate([m(Xt[i:i + bs]).double().numpy() for i in range(0, len(X), bs)])


def bce(y: np.ndarray, z: np.ndarray) -> float:
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def logit_of_mean_prob(z: np.ndarray) -> np.ndarray:
    p = (0.5 * (1.0 + np.tanh(0.5 * z))).mean(1)
    return np.log(p) - np.log1p(-p)


@torch.no_grad()
def by_hand(m: TabM, x: torch.Tensor) -> torch.Tensor:
    """Each member as its own MLP, from the shared and per-member parameters (evaluation-mode BatchNorm)."""
    zs = []
    d = m.blocks[0].linear.out_features
    for i in range(m.k):
        h = x.double()
        for blk in m.blocks:
            W, b = blk.linear.weight.double(), blk.linear.bias.double()
            h = (h * blk.adapter[i].double()) @ W.T + b
            sl = slice(i * d, (i + 1) * d)
            nm = blk.norm
            h = (h - nm.running_mean[sl].double()) / torch.sqrt(nm.running_var[sl].double() + nm.eps)
            h = h * nm.weight[sl].double() + nm.bias[sl].double()
            h = torch.nn.functional.silu(h)
        zs.append(h @ m.out_weight[i].double() + m.out_bias[i].double())
    return torch.stack(zs, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out: dict = {}
    Xv, yv = load_rows(*PAPER_RANGES["val"])
    Xt, yt = load_rows(0, TRAIN_ROWS)

    print("== 1. curves, TabM seed 1 | E035 mean of seeds 1-3 (live val AUC, EMA-1 val AUC, live val BCE, running "
          "training BCE, weight norms h1..h5, out)")
    ct = curves(TABM)
    cc = [curves(r) for r in E035]
    out["curves"] = {"tabm": ct, "e035": cc}
    keys = ("auc", "auc_ema1", "loss", "train_loss")
    nk = ("weight_norm_h1", "weight_norm_h2", "weight_norm_h3", "weight_norm_h4", "weight_norm_h5", "weight_norm_out")
    for e in EPOCHS:
        t = ct[e]
        c = {k: float(np.mean([s[e][k] for s in cc])) for k in keys + nk}
        print(f"  ep {e:2d} lr {t['lr']:.2e}: TabM " + " ".join(f"{t[k]:.5f}" for k in keys)
              + " | E035 " + " ".join(f"{c[k]:.5f}" for k in keys)
              + f" | norms TabM {' '.join(f'{t[k]:.1f}' for k in nk)} | E035 {' '.join(f'{c[k]:.1f}' for k in nk)}")
    for name, k in (("live val AUC", "auc"), ("EMA-1 val AUC", "auc_ema1")):
        gaps = [(e, ct[e][k] - np.mean([s[e][k] for s in cc])) for e in range(1, 41)]
        print(f"  {name}, TabM - E035: " + ", ".join(f"{e}: {g:+.4f}" for e, g in gaps if e in EPOCHS))
    best_t = max(range(1, 41), key=lambda e: ct[e]["auc"])
    print(f"  live best: TabM {ct[best_t]['auc']:.5f} at epoch {best_t}; E035 "
          + ", ".join(f"{max(s[e]['auc'] for e in s):.5f} at {max(s, key=lambda e: s[e]['auc'])}" for s in cc))
    gain_last10 = ct[40]["auc"] - ct[30]["auc"]
    print(f"  TabM live val AUC gained {gain_last10:+.5f} over epochs 30-40 and {ct[40]['auc'] - ct[20]['auc']:+.5f} "
          f"over 20-40; its EMA-1 gained {ct[35]['auc_ema1'] - ct[25]['auc_ema1']:+.5f} over 25-35")

    print("\n== 2. what the code computes")
    m, saved = model_of(TABM, "ema1_best")
    x = torch.from_numpy(Xv[:4096])
    zh = by_hand(m, x).numpy()
    with torch.no_grad():
        zm = m.member_logits(x).double().numpy()
        zf = m(x).double().numpy()
    print(f"  members by hand (float64) against TabM.member_logits: max |difference| {np.abs(zh - zm).max():.1e}")
    print(f"  readout against logit(mean_i sigmoid(z_i)) in float64: max |difference| "
          f"{np.abs(zf - logit_of_mean_prob(zh)).max():.1e}; ensemble_logit of the float64 members "
          f"{np.abs(ensemble_logit(torch.from_numpy(zh)).numpy() - logit_of_mean_prob(zh)).max():.1e}")
    last = torch.load(ROOT / "runs" / TABM / "checkpoints" / "last.pt", map_location="cpu", weights_only=True)
    names = [n for n, _ in m.named_parameters()]
    wm_ids = {id(p) for p in m.weight_matrices()}
    decay_names = [n for n, p in m.named_parameters() if id(p) in wm_ids]
    other_names = [n for n, p in m.named_parameters() if id(p) not in wm_ids]
    groups = last["optimizer"]["param_groups"]
    print(f"  last.pt optimizer groups: " + "; ".join(f"weight_decay {g['weight_decay']}, lr {g['lr']:.1e}, "
                                                    f"{len(g['params'])} tensors" for g in groups))
    print(f"  decayed (by make_optimizer's rule, in the group order): {decay_names}")
    print(f"  not decayed: {other_names}")
    sizes = {n: p.numel() for n, p in m.named_parameters()}
    print(f"  decayed parameters {sum(sizes[n] for n in decay_names):,} of {sum(sizes.values()):,}")
    state = last["optimizer"]["state"]
    opt_names = decay_names + other_names  # the optimizer's parameter indices follow its groups (make_optimizer)
    print("  AdamW second moment (sqrt of mean v) per tensor at the end: " + ", ".join(
        f"{n} {float(state[i]['exp_avg_sq'].mean().sqrt()):.2e}" for i, n in enumerate(opt_names)
        if i in state and ("adapter" in n or n in ("out_weight", "blocks.0.linear.weight", "blocks.2.linear.weight"))))
    del names

    print("\n== 3. per-member parameters")
    res3 = {}
    for ck in ("ema1_best", "last"):
        mm, sv = model_of(TABM, ck)
        k = mm.k
        r0 = mm.blocks[0].adapter.detach().numpy()
        agree = np.all(np.sign(r0) == np.sign(r0[0:1]), axis=0)
        print(f"  [{ck}, epoch {sv.get('epoch', 40)}] first adapter (members x 28): columns with the same sign in all "
              f"members {agree.sum()} of 28; |r| median {np.median(np.abs(r0)):.3f}, range {np.abs(r0).min():.3f}-"
              f"{np.abs(r0).max():.3f}; negative entries per member {[int((r0[i] < 0).sum()) for i in range(k)]}")
        signs = "".join("+" if a else "." for a in agree)
        print(f"     columns where all members agree in sign ('+'), in FEATURE_NAMES order: {signs}")
        for li, blk in enumerate(mm.blocks):
            r = blk.adapter.detach().numpy()
            g = blk.norm.weight.detach().numpy().reshape(k, -1)
            off = np.abs(g) < OFF
            on = ~off
            inter = np.logical_and.reduce(on, axis=0).sum()
            union = np.logical_or.reduce(on, axis=0).sum()
            pair_j = np.mean([(on[i] & on[j]).sum() / max((on[i] | on[j]).sum(), 1)
                              for i in range(k) for j in range(i + 1, k)])
            res3[f"{ck}_l{li + 1}"] = {"off_share": off.mean(1).tolist(), "on_all": int(inter), "on_any": int(union)}
            if li > 0 or True:
                print(f"     layer {li + 1}: adapter r mean {r.mean():.3f}, SD over channels per member "
                      f"{', '.join(f'{r[i].std():.3f}' for i in range(k))}, min {r.min():.3f}, max {r.max():.3f}, "
                      f"negative {(r < 0).mean():.3f}; BatchNorm gains off (|g| < 1e-3) per member "
                      f"{', '.join(f'{v:.2f}' for v in off.mean(1))}; units on in every member {inter}, in any {union}"
                      f" of 512; mean pairwise Jaccard of the on-sets {pair_j:.2f}")
        ow = mm.out_weight.detach().numpy()
        print(f"     output rows |w_i| {', '.join(f'{np.linalg.norm(ow[i]):.3f}' for i in range(k))}; biases "
              f"{', '.join(f'{v:.3f}' for v in mm.out_bias.detach().numpy())}")
    for ck in ("ema1_best", "last"):
        e0, _ = model_of(E035[0], ck)
        bns = [mod for mod in e0.modules() if isinstance(mod, torch.nn.BatchNorm1d)]
        print(f"  E035 s1 [{ck}] BatchNorm gains off (|g| < 1e-3) per layer: "
              + ", ".join(f"{(np.abs(b.weight.detach().numpy()) < OFF).mean():.2f}" for b in bns))
    out["params"] = res3

    print("\n== 4. fit: training rows [0, 500k) against validation, evaluation mode (BCE, AUC)")
    res4 = {}
    for ck in ("ema1_best", "last"):
        mm, sv = model_of(TABM, ck)
        for split, (X, y) in (("train", (Xt, yt)), ("val", (Xv, yv))):
            z = member_z(mm, X)
            ze = logit_of_mean_prob(z)
            mb = [bce(y, z[:, i]) for i in range(z.shape[1])]
            ma = [roc_auc_score(y, z[:, i]) for i in range(z.shape[1])]
            res4[f"tabm_{ck}_{split}"] = {"member_bce": mb, "member_auc": ma, "ens_bce": bce(y, ze),
                                          "ens_auc": roc_auc_score(y, ze)}
            print(f"  TabM [{ck}] {split:5s}: members BCE {', '.join(f'{v:.4f}' for v in mb)}, AUC "
                  f"{', '.join(f'{v:.5f}' for v in ma)}; mean probability BCE {bce(y, ze):.4f}, AUC "
                  f"{roc_auc_score(y, ze):.5f}")
        for split in ("member", "ens"):
            tr, va = res4[f"tabm_{ck}_train"], res4[f"tabm_{ck}_val"]
            if split == "member":
                print(f"  TabM [{ck}] member gap val - train: BCE {np.mean(va['member_bce']) - np.mean(tr['member_bce']):+.4f}, "
                      f"AUC train - val {np.mean(tr['member_auc']) - np.mean(va['member_auc']):+.5f}")
            else:
                print(f"  TabM [{ck}] mean-probability gap: BCE {va['ens_bce'] - tr['ens_bce']:+.4f}, AUC train - val "
                      f"{tr['ens_auc'] - va['ens_auc']:+.5f}")
    for run in E035:
        for ck in ("ema1_best", "last"):
            e0, sv = model_of(run, ck)
            zt, zv = net_z(e0, Xt), net_z(e0, Xv)
            r = {"train_bce": bce(yt, zt), "train_auc": roc_auc_score(yt, zt), "val_bce": bce(yv, zv),
                 "val_auc": roc_auc_score(yv, zv), "epoch": sv.get("epoch", 40)}
            res4[f"e035_{run[-2:]}_{ck}"] = r
            print(f"  E035 {run[-2:]} [{ck}, epoch {r['epoch']}]: train BCE {r['train_bce']:.4f} AUC "
                  f"{r['train_auc']:.5f}; val BCE {r['val_bce']:.4f} AUC {r['val_auc']:.5f}; gap BCE "
                  f"{r['val_bce'] - r['train_bce']:+.4f}, AUC {r['train_auc'] - r['val_auc']:+.5f}")
    out["fit"] = res4

    print("\n== 5. diversity and gradient agreement")
    mm, _ = model_of(TABM, "ema1_best")
    zv = member_z(mm, Xv)
    c = np.corrcoef(zv.T)
    from scipy.stats import spearmanr
    rho = spearmanr(zv).correlation
    iu = np.triu_indices(4, 1)
    print(f"  TabM members at ema1_best, logits on validation: Pearson {c[iu].min():.4f}-{c[iu].max():.4f}, "
          f"Spearman {rho[iu].min():.4f}-{rho[iu].max():.4f}")
    ze = []
    for run in E035:
        e0, _ = model_of(run, "ema1_best")
        ze.append(net_z(e0, Xv))
    ze = np.stack(ze, 1)
    c2 = np.corrcoef(ze.T)
    rho2 = spearmanr(ze).correlation
    iu3 = np.triu_indices(3, 1)
    pe = (0.5 * (1 + np.tanh(0.5 * ze))).mean(1)
    print(f"  E035 seeds 1-3 at ema1_best: Pearson {c2[iu3].min():.4f}-{c2[iu3].max():.4f}, Spearman "
          f"{rho2[iu3].min():.4f}-{rho2[iu3].max():.4f}; seed AUCs "
          f"{', '.join(f'{roc_auc_score(yv, ze[:, i]):.5f}' for i in range(3))}, mean probability "
          f"{roc_auc_score(yv, pe):.5f}")
    out["diversity"] = {"tabm_pearson": c[iu].tolist(), "e035_pearson": c2[iu3].tolist()}
    for ck in ("ema1_best", "last"):
        mm, _ = model_of(TABM, ck)
        mm.train()
        shared = [b.linear.weight for b in mm.blocks]
        rng = np.random.default_rng(20261219)
        agree = np.zeros((4, len(shared)))
        for t in range(4):
            idx = rng.choice(10_000_000 // 20, 8192, replace=False)
            xb, yb = torch.from_numpy(Xt[idx]), torch.from_numpy(yt[idx].astype(np.float32))
            gs = []
            for i in range(mm.k):
                mm.zero_grad(set_to_none=True)
                z = mm.member_logits(xb)[:, i]
                torch.nn.functional.binary_cross_entropy_with_logits(z, yb).backward()
                gs.append([w.grad.detach().clone() for w in shared])
            for li in range(len(shared)):
                g = torch.stack([gs[i][li] for i in range(mm.k)])
                agree[t, li] = float((g.mean(0) ** 2).sum() / (g ** 2).sum(dim=(1, 2)).mean())
        mm.eval()
        print(f"  [{ck}] gradient agreement on the shared matrices h1..h5 (8,192 training rows, 4 batches; 1 = the "
              f"members pull alike, 0.25 = orthogonal): " + ", ".join(f"{a:.3f}" for a in agree.mean(0))
              + f" (batch range {agree.min():.3f}-{agree.max():.3f})")
        out[f"grad_agreement_{ck}"] = agree.mean(0).tolist()

    print("\n== 6. inputs: mean |d logit / d x_j| over 8,192 validation rows")
    rng = np.random.default_rng(7)
    rows = Xv[rng.choice(len(Xv), 8192, replace=False)]
    mm, _ = model_of(TABM, "ema1_best")
    sens_t = []
    for i in range(mm.k):
        xr = torch.from_numpy(rows).requires_grad_(True)
        mm.member_logits(xr)[:, i].sum().backward()
        sens_t.append(xr.grad.abs().mean(0).numpy())
    sens_t = np.array(sens_t)
    e0, _ = model_of(E035[0], "ema1_best")
    xr = torch.from_numpy(rows).requires_grad_(True)
    e0(xr).sum().backward()
    sens_c = xr.grad.abs().mean(0).numpy()
    for j in range(28):
        print(f"  {FEATURE_NAMES[j]:26s} E035 s1 {sens_c[j]:.3f} | TabM members "
              f"{' '.join(f'{v:.3f}' for v in sens_t[:, j])} | ratio of the member mean {sens_t[:, j].mean() / sens_c[j]:.2f}")
    lo, hi = slice(0, 21), slice(21, 28)
    print(f"  share of total sensitivity on the 7 high-level columns: E035 s1 {sens_c[hi].sum() / sens_c.sum():.3f}; "
          f"TabM members {', '.join(f'{s[hi].sum() / s.sum():.3f}' for s in sens_t)}")
    out["sensitivity"] = {"e035": sens_c.tolist(), "tabm": sens_t.tolist()}
    phi = [j for j, n in enumerate(FEATURE_NAMES) if n.endswith("_phi")]
    print(f"  share of total sensitivity on the six azimuthal columns: E035 s1 {sens_c[phi].sum() / sens_c.sum():.4f}; "
          f"TabM members {', '.join(f'{s[phi].sum() / s.sum():.4f}' for s in sens_t)}")

    print("\n== 7. the azimuthal angles in TabM's first layer (initial weights rebuilt with torch.manual_seed(1), as "
          "higgs.train seeds before build_model)")
    cfg_t = load_yaml(ROOT / "runs" / TABM / "config.yaml")["model"]
    torch.manual_seed(1)
    init = build_model(28, cfg_t)
    r_init = init.blocks[0].adapter.detach().numpy()
    w_init = init.blocks[0].linear.weight.detach().numpy()
    mm, _ = model_of(TABM, "ema1_best")
    r_end = mm.blocks[0].adapter.detach().numpy()
    w_end = mm.blocks[0].linear.weight.detach().numpy()
    e0, _ = model_of(E035[0], "ema1_best")
    w_c = [mod for mod in e0.modules() if isinstance(mod, torch.nn.Linear)][0].weight.detach().numpy()
    torch.manual_seed(1)
    c_init = build_model(28, load_yaml(ROOT / "runs" / E035[0] / "config.yaml")["model"])
    w_c0 = [mod for mod in c_init.modules() if isinstance(mod, torch.nn.Linear)][0].weight.detach().numpy()
    same_sign = np.mean(np.sign(r_end) == np.sign(r_init))
    print(f"  first adapter: share of entries with their initial sign at epoch 35 {same_sign:.3f}")
    print(f"  {'column':26s} {'r at init (members)':>22s} {'r at epoch 35 (members)':>34s} | |W1 col| init -> 35 | "
          f"E035 s1 |W1 col| init -> 27")
    for j, n in enumerate(FEATURE_NAMES):
        print(f"  {n:26s} {' '.join(f'{v:+.0f}' for v in r_init[:, j]):>22s} {' '.join(f'{v:+.3f}' for v in r_end[:, j]):>34s}"
              f" | {np.linalg.norm(w_init[:, j]):.3f} -> {np.linalg.norm(w_end[:, j]):.3f} | "
              f"{np.linalg.norm(w_c0[:, j]):.3f} -> {np.linalg.norm(w_c[:, j]):.3f}")
    eff = np.abs(r_end) * np.linalg.norm(w_end, axis=0)[None, :]
    print(f"  effective first-layer weight |r_ij| x |W1[:, j]| at epoch 35, mean over members: phi columns "
          f"{eff[:, phi].mean():.4f}, other columns {np.delete(eff, phi, axis=1).mean():.4f}; E035 s1 |W1[:, j]|: phi "
          f"{np.linalg.norm(w_c, axis=0)[phi].mean():.3f}, other {np.delete(np.linalg.norm(w_c, axis=0), phi).mean():.3f}")
    signs_agree = [bool(np.all(np.sign(r_init[:, j]) == np.sign(r_init[0, j]))) for j in phi]
    print(f"  azimuthal columns whose initial adapter signs agree in all four members: "
          f"{[FEATURE_NAMES[j] for j, a in zip(phi, signs_agree) if a]}")
    out["phi"] = {"r_init": r_init.tolist(), "r_end": r_end.tolist(), "w1_col_end": np.linalg.norm(w_end, axis=0).tolist(),
                  "w1_col_e035": np.linalg.norm(w_c, axis=0).tolist()}
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
