"""I003, step 1 (problem and evidence): every modern-recipe run of q006 and of the I002 study (50 runs) in I003's
measures, by one code path, and the evidence figures of the I003 report. Validation only, on the CPU (at most 3
threads: q007 trains on the GPU); nothing here decides a rule.

    python analysis/i003_evidence.py [--json OUT] [--threads 3] [--no-figures]

Runs. Every run is an MLP of SiLU units without normalization or residual connections, trained by AdamW with batch
1024 and a cosine schedule with one warm-up epoch, decoupled weight decay on the weight matrices only (the biases are
in a group with decay 0, `make_optimizer` in src/higgs/train.py), on the paper protocol's 10M training rows. The
settings (record: what differs; run group; seeds) are read from each run's config.yaml and printed in section 0:
  q006 (5x512, lr 2e-3, wd 1e-4, 40 epochs unless stated): E006 control (modern-mlp-adamw/2e42d05b76), E007 lr 1e-3
  (modern-mlp-adamw-lr1e-3/f036f28c2c) and lr 4e-3 (modern-mlp-adamw-lr4e-3/b3b31322e2), E008 8x512
  (modern-mlp-adamw-8x512/313046bbf4), E009 120 epochs (modern-mlp-adamw-120ep/6f10c8bd25), E010 5x1024 at lr 1e-3
  (modern-mlp-adamw-5x1024-lr1e-3/da618b206c); seeds 1-2.
  I002 screen, q008 and q009 (5x512, lr 4e-3, wd 1e-4, 40 epochs unless stated): E011 control, E012 wd 1e-3, E013 wd
  1e-2, E014 wd 2e-2, E015 dropout 0.1, E016 dropout 0.2, E017 symmetry copies, E018 cut-out; seeds 1-3.
  I002 confirmation, q010: E019 wd 2e-2 over 120 epochs, E020 wd 4e-2, E021 wd 2e-2 with symmetry copies; seeds 1-3.
  I002 final model, q011: E022, E019's configuration with seeds 4-8.
Arms of one seed share the initialization of a given architecture (torch.manual_seed(seed) before the model is
built) and the order of the training rows (each epoch's permutation comes from its own generator seeded with
seed x 1,000,003 + epoch, src/higgs/train.py l.370); dropout and the augmentations draw from other streams.

Epochs follow analysis/i002_confirm_diagnosis.py: the 'eval' record of epoch e is the readout after e completed epochs,
and a 'train' record's 0-based epoch + 1 is the epoch being trained.

  0. Inputs: each run's setting from its config; run health (status, stop reason); every parameter of last.pt finite.
     0b. The 28 input features as the networks see them (no normalization is applied, src/higgs/data.py): mean and
     standard deviation of each over the 10M training rows (data/processed/X.npy rows [0, 10M), the paper split),
     and how many have a mean further than 0.5 from zero (for the input-centring remark of arxiv:2402.18762, l.1090).
  1. Per run, from metrics.jsonl (live weights): auc_fall_max, the largest fall of the val AUC between two consecutive
     validation evaluations (one per epoch) over the whole run, and the epoch it falls into (I003's issue metric, lower
     is better; a slow decline spread over many epochs, as in I002, adds little to it); the largest fall below the
     running maximum (max drawdown, for comparison); auc_min, the lowest val AUC over the evaluations of epochs 2 to
     the last, and its epoch; the evaluations with val AUC below 0.6 (a near-constant output; a constant output gives
     0.5); whether the last one is below 0.6 (the run ends collapsed); the running training BCE records (2,000-step means, train mode) at or above
     0.68 after epoch 1 (the entropy of the 53% base rate is 0.6913); the largest rise between two consecutive
     records within an epoch and across an epoch boundary (the last 1,765 steps of an epoch are not logged); the lr
     at the first validation evaluation below 0.6, as a fraction of the run's peak lr; the best and final val AUC.
     A run collapses at least once when auc_min < 0.6 or a training record reaches 0.68 after epoch 1. E011's seeds 1
     and 2 repeat E007's lr-4e-3 runs bit for bit (configs differ in the name and the EMA logging only), so the 50 runs
     are 48 distinct trainings; section 3 counts both.
  2. Per run, at checkpoints/last.pt on the first 20,000 validation rows in eval mode: the share of dead units per
     hidden layer (largest pre-activation over the rows below -10, as analysis/q006_checkpoints.py and
     analysis/i002_screen_diagnosis.py define it) and, of the dead units, the share whose bias alone is below -10.
  3. Per setting: runs, runs that collapse at least once, runs that end collapsed; the collapse rate of the
     configuration of I002's final model (E019 and E022, eight runs) with its Clopper-Pearson 95% interval.
  4. Figures in reports/I003-deep-modern-mlp-collapses-to-constant/figures (PNG and PDF): i003-collapse-curves (live
     val AUC per epoch of the settings that collapse, beside their controls, one line per seed), i003-auc-fall
     (auc_fall_max per run, by setting, on a log scale), i003-dead-units (dead share per hidden layer at the final
     weights, by setting) and i003-dead-bias (biases of the dead and the live units of hidden layers 3-5 at the final
     weights: E019 and E022 at weight decay 2e-2, E011 at 1e-4).

Run directories are only read; nothing is written there; no test file is opened and no test row is read.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "3")  # before numpy and torch: q007 trains on the GPU

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import i002_confirm_diagnosis as cd  # noqa: E402
from q006_checkpoints import model_from  # noqa: E402

from labmind import plots  # noqa: E402
from labmind.config import load_yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports/I003-deep-modern-mlp-collapses-to-constant/figures"
N_ROWS_LAYERS = 20_000
DEAD = -10.0  # a unit is dead when its largest pre-activation over the rows is below this (SiLU output < 4.6e-4)
LOW_AUC = 0.6  # a validation evaluation below this is a near-constant output
HIGH_BCE = 0.68  # a running training BCE record at or above this after epoch 1 is at the base-rate entropy (0.6913)

SETTINGS = [  # key, record, label, run group, seeds, block of the figures
    ("E006", "E006", "q006 control: 5x512, lr 2e-3", "modern-mlp-adamw/2e42d05b76", (1, 2), "q006"),
    ("E007-1e-3", "E007", "q006: lr 1e-3", "modern-mlp-adamw-lr1e-3/f036f28c2c", (1, 2), "q006"),
    ("E007-4e-3", "E007", "q006: lr 4e-3", "modern-mlp-adamw-lr4e-3/b3b31322e2", (1, 2), "q006"),
    ("E008", "E008", "q006: 8x512 (depth 8)", "modern-mlp-adamw-8x512/313046bbf4", (1, 2), "q006"),
    ("E009", "E009", "q006: 120 epochs", "modern-mlp-adamw-120ep/6f10c8bd25", (1, 2), "q006"),
    ("E010", "E010", "q006: 5x1024, lr 1e-3", "modern-mlp-adamw-5x1024-lr1e-3/da618b206c", (1, 2), "q006"),
    ("E011", "E011", "I002 control: lr 4e-3, wd 1e-4", "i002-control/427d380b5e", (1, 2, 3), "screen"),
    ("E012", "E012", "wd 1e-3", "i002-wd1e-3/5684e72559", (1, 2, 3), "screen"),
    ("E013", "E013", "wd 1e-2", "i002-wd1e-2/352ab05af7", (1, 2, 3), "screen"),
    ("E014", "E014", "wd 2e-2", "i002-wd2e-2/87a97516e5", (1, 2, 3), "screen"),
    ("E015", "E015", "dropout 0.1", "i002-dropout01/8ee4930a6d", (1, 2, 3), "screen"),
    ("E016", "E016", "dropout 0.2", "i002-dropout02/ead20ff4ea", (1, 2, 3), "screen"),
    ("E017", "E017", "symmetry copies", "i002-symmetry/94f061ec2c", (1, 2, 3), "screen"),
    ("E018", "E018", "cut-out", "i002-cutout/c388524511", (1, 2, 3), "screen"),
    ("E020", "E020", "wd 4e-2", "i002-wd4e-2/c7116377e7", (1, 2, 3), "screen"),
    ("E021", "E021", "wd 2e-2 + symmetry copies", "i002-wd2e-2-symmetry/5d777b19e9", (1, 2, 3), "screen"),
    ("E019", "E019", "wd 2e-2, 120 epochs (E019)", "i002-wd2e-2-120ep/e436bf34ef", (1, 2, 3), "final"),
    ("E022", "E022", "wd 2e-2, 120 epochs (E022, final model)", "i002-final/e436bf34ef", (4, 5, 6, 7, 8), "final"),
]
BY_KEY = {s[0]: s for s in SETTINGS}


def rdir(key: str, s: int) -> Path:
    return ROOT / "runs" / f"{BY_KEY[key][3]}-s{s}"


def runs():
    for key, rec, label, group, seeds, block in SETTINGS:
        for s in seeds:
            yield key, s


def setting_of(d: Path) -> dict:
    c = load_yaml(d / "config.yaml")
    m, o, t = c["model"], c["optim"], c["train"]
    return {"widths": list(m["widths"]), "norm": m.get("norm", "none"), "dropout": float(m.get("dropout", 0.0)),
            "residual": bool(m.get("residual", False)), "activation": m["activation"], "optim": o["name"],
            "lr": float(o["lr"]), "wd": float(o.get("weight_decay", 0.0)), "epochs": int(t["max_epochs"]),
            "batch": int(t["batch_size"]), "grad_clip": t.get("grad_clip"), "select": t.get("select"),
            "augment": t.get("augment"), "seed": int(c["seed"])}


# ---------------------------------------------------------------- 1. collapse measures from the logs
def collapse(R: dict) -> dict:
    ep, auc = R["epoch"], R["auc"]
    peak_lr = float(R["tr_lr"].max())
    after = ep >= 2
    i_min = int(np.argmin(np.where(after, auc, np.inf)))
    low = [int(e) for e, v in zip(ep, auc) if e >= 2 and v < LOW_AUC]
    first_low_lr = None
    if low:
        i = int(np.where(ep == low[0])[0][0])
        first_low_lr = float(R["lr"][i] / peak_lr)
    hi = (R["tr_loss"] >= HIGH_BCE) & (R["tr_epoch"] > 1)
    first_hi = None
    if hi.any():
        j = int(np.argmax(hi))
        first_hi = {"epoch": int(R["tr_epoch"][j]), "step": int(R["tr_step"][j]), "loss": float(R["tr_loss"][j]),
                    "lr_frac": float(R["tr_lr"][j] / peak_lr)}
    falls = auc[:-1] - auc[1:]
    i_fall = int(np.argmax(falls))
    within = cd.within_epoch_rises(R)
    across = np.where(R["tr_epoch"][1:] != R["tr_epoch"][:-1], np.diff(R["tr_loss"]), np.nan)
    return {"auc_fall_max": float(falls[i_fall]), "auc_fall_epoch": int(ep[i_fall + 1]),
            "max_drawdown": float((np.maximum.accumulate(auc) - auc).max()),
            "auc_min": float(auc[i_min]), "auc_min_epoch": int(ep[i_min]), "low_auc_epochs": low,
            "ends_collapsed": bool(auc[-1] < LOW_AUC), "first_low_lr_frac": first_low_lr,
            "n_train_records_ge_068": int(hi.sum()), "first_train_record_ge_068": first_hi,
            "largest_rise_within": float(np.nanmax(within)), "largest_rise_across": float(np.nanmax(across)),
            "collapsed": bool(auc[i_min] < LOW_AUC or hi.any()),
            "best_auc": float(auc.max()), "best_epoch": int(ep[int(np.argmax(auc))]),
            "final_auc": float(R["val"]["auc"]), "final_epoch": int(R["val"]["epoch"]),
            "epochs_logged": int(len(ep)), "status": R["status"].get("state"),
            "stop_reason": R["summary"].get("stop_reason") or R["status"].get("stop_reason")}


# ---------------------------------------------------------------- 2. hidden layers at the final weights
@torch.no_grad()
def hidden_layers(d: Path, Xs: torch.Tensor) -> dict:
    saved = torch.load(d / "checkpoints/last.pt", map_location="cpu", weights_only=True)
    finite = all(bool(torch.isfinite(v).all()) for v in saved["model"].values() if torch.is_floating_point(v))
    m = model_from(d, saved["model"], "cpu")  # eval mode: dropout off; no normalization in these runs
    h, layers, units = Xs, [], []
    for li, blk in enumerate(m.blocks):
        assert blk.norm is None and not blk.residual
        pre = blk.linear(h)
        h = blk.act(pre)
        dead = pre.max(dim=0).values < DEAD
        b = blk.linear.bias
        w_norm = blk.linear.weight.norm(dim=1)
        layers.append({"dead": float(dead.float().mean()), "n_dead": int(dead.sum()), "n": int(dead.numel()),
                       "dead_bias_lt_10": float((b[dead] < DEAD).float().mean()) if dead.any() else None,
                       "pre_max": float(pre.max())})
        if li >= 2:  # hidden layers 3 and deeper: per-unit bias, incoming weight-row norm, dead or not
            units.append({"layer": li + 1, "bias": b.tolist(), "w_norm": w_norm.tolist(), "dead": dead.tolist()})
    return {"epoch": int(saved["state"]["epoch"]), "finite": finite, "layers": layers, "units": units}


# ---------------------------------------------------------------- report
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out: dict = {"runs": {}, "settings": {}}
    with threadpool_limits(a.threads):
        Xv, _ = cd.val_data()
        Xs = torch.from_numpy(np.ascontiguousarray(Xv[:N_ROWS_LAYERS], dtype=np.float32))

        print("0. Settings (from config.yaml) and run health")
        for key, rec, label, group, seeds, block in SETTINGS:
            cfgs = [setting_of(rdir(key, s)) for s in seeds]
            c0 = {k: v for k, v in cfgs[0].items() if k != "seed"}
            assert all({k: v for k, v in c.items() if k != "seed"} == c0 for c in cfgs), key
            assert [c["seed"] for c in cfgs] == list(seeds), key
            out["settings"][key] = {"record": rec, "label": label, "group": group, "seeds": list(seeds), "config": c0}
            w = c0["widths"]
            print(f"   {key:10s} {len(w)}x{w[0]} {c0['activation']} norm {c0['norm']} dropout {c0['dropout']:g} "
                  f"{c0['optim']} lr {c0['lr']:g} wd {c0['wd']:g} epochs {c0['epochs']} batch {c0['batch']} "
                  f"clip {c0['grad_clip']} augment {c0['augment']} select {c0['select']}  seeds {list(seeds)}")

        print("\n0b. Input features over the 10M training rows (as the networks see them; no normalization)")
        X = np.load(ROOT / "data/processed/X.npy", mmap_mode="r")
        n_tr, s1, s2 = 10_000_000, np.zeros(X.shape[1]), np.zeros(X.shape[1])
        for i in range(0, n_tr, 1_000_000):
            blk = np.asarray(X[i:i + 1_000_000], dtype=np.float64)
            s1 += blk.sum(0)
            s2 += (blk * blk).sum(0)
        mu = s1 / n_tr
        sd = np.sqrt(s2 / n_tr - mu * mu)
        off = np.abs(mu) > 0.5
        print("   means " + " ".join(f"{v:.3f}" for v in mu))
        print("   SDs   " + " ".join(f"{v:.3f}" for v in sd))
        print(f"   {int(off.sum())} of {len(mu)} features have |mean| > 0.5 (means {mu[off].min():.3f} to "
              f"{mu[off].max():.3f}; exactly {mu[off].min():.5f} to {mu[off].max():.5f}); the other {int((~off).sum())} "
              f"have |mean| <= {np.abs(mu[~off]).max():.6f}")
        out["inputs"] = {"rows": n_tr, "mean": mu.tolist(), "sd": sd.tolist(), "n_offcentre": int(off.sum()),
                         "offcentre_mean_range": [float(mu[off].min()), float(mu[off].max())],
                         "centred_abs_mean_max": float(np.abs(mu[~off]).max())}

        print("\n1-2. Per run: collapse measures (live weights) and hidden layers at last.pt (first 20,000 val rows)")
        print("   run            fall_max (into ep) drawdown  auc_min (ep)  <0.6 at epochs          ends  train>=0.68 (first ep, lr) "
              " rise in/across  best (ep)      final   | dead % per hidden layer [share of dead with bias < -10]")
        for key, s in runs():
            d = rdir(key, s)
            R = cd.read(d)
            c = collapse(R)
            L = hidden_layers(d, Xs)
            out["runs"][f"{key}-s{s}"] = {"key": key, "seed": s, "run": str(d.relative_to(ROOT / "runs")), **c,
                                          "final_layers": L}
            fh = c["first_train_record_ge_068"]
            hi = f"{c['n_train_records_ge_068']:3d} ({fh['epoch']:3d}, {fh['lr_frac']:.2f})" if fh else "  0"
            low = ",".join(map(str, c["low_auc_epochs"][:8])) + ("..." if len(c["low_auc_epochs"]) > 8 else "")
            dl = " ".join(f"{100 * x['dead']:3.0f}" + (f"[{100 * x['dead_bias_lt_10']:.0f}]"
                                                       if x["dead_bias_lt_10"] is not None else "[-]")
                          for x in L["layers"])
            print(f"   {key:10s} s{s}  {c['auc_fall_max']:.4f} ({c['auc_fall_epoch']:3d})  {c['max_drawdown']:.4f}  "
                  f"{c['auc_min']:.5f} ({c['auc_min_epoch']:3d})  {low:22s} "
                  f"{'yes' if c['ends_collapsed'] else 'no ':4s} {hi:28s} {c['largest_rise_within']:+.4f} "
                  f"{c['largest_rise_across']:+.4f}  {c['best_auc']:.5f} ({c['best_epoch']:3d}) {c['final_auc']:.5f} "
                  f"| {dl}" + ("" if L["finite"] else "  NON-FINITE PARAMETERS"))
            assert c["status"] == "completed", (key, s, c["status"])

        print("\n3. Per setting: runs that collapse at least once (auc_min < 0.6 or a training record >= 0.68 after "
              "epoch 1) / that end collapsed / runs; auc_min mean and range")
        for key, rec, label, group, seeds, block in SETTINGS:
            rr = [out["runs"][f"{key}-s{s}"] for s in seeds]
            n_c = sum(r["collapsed"] for r in rr)
            n_e = sum(r["ends_collapsed"] for r in rr)
            am = np.array([r["auc_min"] for r in rr])
            af = np.array([r["auc_fall_max"] for r in rr])
            out["settings"][key].update({"n": len(rr), "n_collapsed": n_c, "n_ends_collapsed": n_e,
                                         "auc_min": am.tolist(), "auc_fall_max": af.tolist()})
            print(f"   {key:10s} {label:40s} collapsed {n_c}/{len(rr)}, ends collapsed {n_e}/{len(rr)}; auc_fall_max "
                  f"{af.min():.4f} to {af.max():.4f}; auc_min {am.min():.4f} to {am.max():.4f}")
        fm = [out["runs"][f"{k}-s{s}"] for k in ("E019", "E022") for s in BY_KEY[k][4]]
        k_c, n = sum(r["collapsed"] for r in fm), len(fm)
        ci = stats.binomtest(k_c, n).proportion_ci(confidence_level=0.95, method="exact")
        out["final_config_rate"] = {"k": k_c, "n": n, "ci95": [ci.low, ci.high]}
        print(f"   I002's final configuration (E019 + E022): {k_c} of {n} runs collapse at least once; Clopper-Pearson "
              f"95% interval {ci.low:.3f} to {ci.high:.3f}")
        tot = [r for r in out["runs"].values()]
        distinct = [r for k, r in out["runs"].items() if k not in ("E011-s1", "E011-s2")]
        for lab, rr in (("collapsed runs", [r for r in distinct if r["collapsed"]]),
                        ("runs without a collapse", [r for r in distinct if not r["collapsed"]])):
            af = np.array([r["auc_fall_max"] for r in rr])
            print(f"   {lab} (48 distinct trainings): {len(rr)}, auc_fall_max {af.min():.4f} to {af.max():.4f}")
        print(f"   distinct trainings: {len(distinct)}; collapse at least once: {sum(r['collapsed'] for r in distinct)};"
              f" end collapsed: {sum(r['ends_collapsed'] for r in distinct)}")
        print(f"   all settings: {sum(r['collapsed'] for r in tot)} of {len(tot)} runs collapse at least once, "
              f"{sum(r['ends_collapsed'] for r in tot)} end collapsed; parameters finite in "
              f"{sum(r['final_layers']['finite'] for r in tot)} of {len(tot)}")

        pooled = {"dead": [], "live": []}
        for r in fm:
            for u in r["final_layers"]["units"]:
                for b, dd in zip(u["bias"], u["dead"]):
                    pooled["dead" if dd else "live"].append(b)
        for k in ("dead", "live"):
            v = np.array(pooled[k])
            print(f"   E019 + E022, hidden layers 3-5 at last.pt: {k} units {v.size}, bias median {np.median(v):+.2f}, "
                  f"share below -10 {np.mean(v < DEAD):.3f}")

    if not a.no_figures:
        figures(out)
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))
    return 0


# ---------------------------------------------------------------- 4. figures
def curve(key: str, s: int) -> tuple[np.ndarray, np.ndarray]:
    R = cd.read(rdir(key, s))
    return R["epoch"], R["auc"]


def figures(out: dict) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    grey, P = plots.BASELINE_COLOR, plots.PALETTE
    hl_col = P[7]  # E022 seed 7
    panels = [  # title, [(key, colour, legend label)]
        ("(a) depth 8 against 5, lr 2e-3, wd 1e-4 (q006)", [("E006", grey, "5x512 (E006)"), ("E008", P[0], "8x512 (E008)")]),
        ("(b) dropout, lr 4e-3, wd 1e-4 (I002 screen)", [("E011", grey, "no dropout (E011)"),
                                                          ("E015", P[0], "dropout 0.1 (E015)"),
                                                          ("E016", P[1], "dropout 0.2 (E016)")]),
        ("(c) weight decay 4e-2, lr 4e-3, 40 epochs", [("E014", grey, "wd 2e-2 (E014)"), ("E020", P[0], "wd 4e-2 (E020)")]),
        ("(d) wd 2e-2, lr 4e-3, 120 epochs (E019, E022)", [("E019", grey, "E019 s1-3, E022 s4-6, s8"),
                                                            ("E022", grey, None)]),
    ]
    with plots.style() as Figure:
        fig = Figure(figsize=(9.6, 6.6), layout="constrained")
        axs = fig.subplots(2, 2).ravel()
        for ax, (title, items) in zip(axs, panels):
            for key, col, lab in items:
                for i, s in enumerate(BY_KEY[key][4]):
                    ep, auc = curve(key, s)
                    hl = key == "E022" and s == 7
                    ax.plot(ep, auc, color=hl_col if hl else col, lw=1.5 if hl else 1.0, alpha=1.0 if hl else 0.85,
                            label="E022 s7" if hl else (lab if i == 0 else None), zorder=3 if hl else 2)
            ax.axhline(LOW_AUC, color="0.6", lw=0.8, ls=":")
            ax.set_ylim(0.4, 0.92)
            ax.set_title(title, fontsize=9.5)
            ax.set_xlabel("epoch")
            ax.set_ylabel("val AUC, live weights")
            ax.legend(fontsize=8, loc="center right" if title.startswith(("(a)", "(b)")) else "lower right")
        plots.save(fig, FIG / "i003-collapse-curves")

        keys = [k for k, *_ in SETTINGS]
        fig = Figure(figsize=(7.2, 6.2), layout="constrained")
        ax = fig.subplots()
        for yi, k in enumerate(keys):
            seeds = BY_KEY[k][4]
            for s in seeds:
                r = out["runs"][f"{k}-s{s}"]
                col = P[0] if r["collapsed"] else grey
                ax.plot(r["auc_fall_max"], yi + (s - np.mean(seeds)) * 0.09, "o", ms=4.5, color=col,
                        mec="none", alpha=0.9)
        ax.set_xscale("log")
        ax.set_yticks(range(len(keys)), [BY_KEY[k][2] for k in keys], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("auc_fall_max: largest fall of the val AUC between two epochs (log scale)")
        ax.plot([], [], "o", color=P[0], label="collapses at least once")
        ax.plot([], [], "o", color=grey, label="no collapse")
        ax.legend(fontsize=8, loc="upper right")
        plots.save(fig, FIG / "i003-auc-fall")

        LEGEND = {"E011": "wd 1e-4 (E011)", "E013": "wd 1e-2 (E013)", "E014": "wd 2e-2 (E014)", "E020": "wd 4e-2 (E020)",
                  "E015": "dropout 0.1 (E015)", "E016": "dropout 0.2 (E016)", "E019": "E019 s1-3, E022 s4-6, s8",
                  "E006": "5x512 (E006)", "E008": "8x512 (E008)"}
        groups = [("(a) lr 4e-3, 40 epochs (I002 study)", ["E011", "E013", "E014", "E020", "E015", "E016"]),
                  ("(b) wd 2e-2, lr 4e-3, 120 epochs", ["E019", "E022"]),
                  ("(c) lr 2e-3, wd 1e-4, 40 epochs (q006)", ["E006", "E008"])]
        fig = Figure(figsize=(10.8, 3.8), layout="constrained")
        axs = fig.subplots(1, 3)
        for ax, (title, ks) in zip(axs, groups):
            for ci, k in enumerate(ks):
                col = grey if (ci == 0 or k == "E022") else P[ci - 1]
                for i, s in enumerate(BY_KEY[k][4]):
                    L = out["runs"][f"{k}-s{s}"]["final_layers"]["layers"]
                    x = np.arange(1, len(L) + 1) + (ci - (len(ks) - 1) / 2) * 0.1
                    hl = k == "E022" and s == 7
                    lab = "E022 s7" if hl else (LEGEND[k] if i == 0 and k != "E022" else None)
                    ax.plot(x, [100 * v["dead"] for v in L], "o", ms=3.5, color=hl_col if hl else col, label=lab,
                            mec="none")
            ax.set_title(title, fontsize=9.5)
            ax.set_xlabel("hidden layer")
            ax.set_ylabel("dead units at the final weights (%)")
            ax.set_ylim(-3, 103)
            ax.legend(fontsize=7.5, loc="upper left")
        plots.save(fig, FIG / "i003-dead-units")

        fig = Figure(figsize=(9.6, 3.6), layout="constrained")
        axs = fig.subplots(1, 2, sharey=False)
        for ax, (title, ks) in zip(axs, [("(a) wd 2e-2, 120 epochs (E019, E022; 8 runs)", ("E019", "E022")),
                                         ("(b) wd 1e-4, 40 epochs (E011; 3 runs)", ("E011",))]):
            dead, live = [], []
            for k in ks:
                for s in BY_KEY[k][4]:
                    for u in out["runs"][f"{k}-s{s}"]["final_layers"]["units"]:
                        for b, dd in zip(u["bias"], u["dead"]):
                            (dead if dd else live).append(b)
            lo, hi = min(min(dead), min(live)), max(max(dead), max(live))
            bins = np.linspace(lo, hi, 61)
            ax.hist(live, bins=bins, color=grey, alpha=0.75, label=f"live units ({len(live):,})")
            ax.hist(dead, bins=bins, color=P[0], alpha=0.75, label=f"dead units ({len(dead):,})")
            ax.axvline(DEAD, color="0.6", lw=0.8, ls=":")
            ax.set_title(title, fontsize=9.5)
            ax.set_xlabel("bias of the unit (hidden layers 3-5, final weights)")
            ax.set_ylabel("units")
            ax.legend(fontsize=8)
        plots.save(fig, FIG / "i003-dead-bias")


if __name__ == "__main__":
    raise SystemExit(main())
