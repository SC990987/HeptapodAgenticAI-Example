"""q020: where E049's larger object transformers (width 128 with 8 heads; 8 blocks) gain or lose against E041's five
seeds: learning curves, the train/validation gap, the stop reason, and slices of the validation rows. Validation rows
only; single networks only; information only (no rule reads anything from here).

    OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 nice -n 10 .venv.nosync/bin/python analysis/q020_diagnosis.py \
        > reports/E049-capacity-of-the-object-transformer-at-10/tables/q020_diagnosis.txt   # JSON beside it (--json)
    .venv.nosync/bin/python analysis/q020_diagnosis.py --figures-from <the JSON>   # redraw the figures only

Written 2026-12-21 after q020's CPU readouts and after the registered readout (analysis/q020_readout.py) had read
E049's stage 1 and E050. analysis/q018_curves.py and analysis/q018_slices.py are the models: the same curve conventions
(the running training BCE of an epoch is the mean of its training records, the live weights in training mode, which
for these networks, without dropout or BatchNorm, compute the same function as in evaluation mode) and the same slice
definitions (rebuilt here; every slice's row count is checked against q018_slices.json).

Reads (nothing is written in a run directory; no file whose name contains "test" is opened):
  - metrics.jsonl, summary.json and config.yaml of the two arms and of E041's seeds 1-5;
  - eval/val@ema1_best_scores.npz (the kept 1-epoch EMA; CPU readouts of 2026-12-19 and 2026-12-21);
  - eval/val_scores.npz (the live weights at epoch 40) and eval/val@ema1_scores.npz (the 1-epoch EMA at epoch 40),
    written by training on MPS;
  - reports/E041-object-transformer-with-part-pair-featur/tables/q018_slices.json, for E031's slice AUCs (E031: the mean
    probability of E028's five MLPs; E041's 2026-12-19 reference).
No ensemble or mixture is scored here. T, T5 and E041's k-seed ensembles are E050's registered readout's; an ensemble
containing an E049 arm is E049 rule 3's (after stage 2) and a candidate of the next final model, whose registration is
written before its validation values are read.

Sections
  1. curves from the logs, per run: the epochs of the live val BCE minimum, the live val AUC best and the kept EMA-1, and
     what changes from there to epoch 40; the running gap (live val BCE minus running training BCE); the live val BCE,
     live val AUC and EMA-1 val AUC at equal running training BCE; the EMA-1's lead over the live weights at the same
     epoch, and the kept EMA-1 split into the live val AUC at the kept epoch plus that lead;
  2. the stop reason: higgs.stopping.replay of the live val BCE (the configs' monitor val_loss, patience 10, 1e-5)
     against summary.json es_trigger and stop_reason, with the configs' stopping keys;
  3. slices at the kept EMA-1: each arm's slice AUC minus the mean of E041's five seeds, E041's seed range and SD, the
     number of E041 seeds above the arm, the paired DeLong z against E041's seed 1;
  4. the late decline by slice: slice AUC at epoch 40 (live weights; the 1-epoch EMA) minus at the kept EMA-1;
  5. patterns across the slices of at least 40,000 rows (Pearson r);
  6. by target: signal efficiency at background efficiency 0.001-0.5, BCE, calibration;
  7. rank correlations between single networks (Spearman);
  8. figures (PNG and PDF) in E049's report folder: q020-learning-curves, q020-slice-gains.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "3")  # before numpy and torch

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import pearsonr, rankdata  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

import q018_slices as Q  # noqa: E402  (helpers and constants only; its main() is not run)
from labmind.metrics import roc_auc  # noqa: E402
from labmind.stats import delong_test  # noqa: E402

from higgs.objformer import OBJECTS, PAIRS, PT_UNIT, PairFeatures  # noqa: E402
from higgs.stopping import replay  # noqa: E402

ARMS = {"width": "e049-objformer-w128/4f3d0b421f-s1", "depth": "e049-objformer-d8/405d818676-s1"}
LABEL = {"width": "width 128, 8 heads", "depth": "8 blocks", "E041": "E041 (5 seeds)"}
E041 = [f"e041-objformer-pairs/da6f2828b5-s{s}" for s in (1, 2, 3, 4, 5)]
RUNS = {**ARMS, **{f"E041 s{s}": r for s, r in zip((1, 2, 3, 4, 5), E041)}}
REPORT = ROOT / "reports/E049-capacity-of-the-object-transformer-at-10"
Q018_JSON = ROOT / "reports/E041-object-transformer-with-part-pair-featur/tables/q018_slices.json"
MIN_ROWS = Q.MIN_ROWS_PATTERN  # 40,000, as q018
GAP_EPOCHS = (10, 20, 25, 30, 35, 40)
COLOR = {"width": "#257de0", "E041": "#f47230", "depth": "#00b894"}  # palette slots 1-3 (dataviz reference palette)
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


# ---------------------------------------------------------------------------------------------- 1-2. the logs
def read(run: str) -> dict:
    d = ROOT / "runs" / run
    ev, tr = {}, {}
    for line in (d / "metrics.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("kind") == "eval" and r.get("split") == "val":
            ev[r["epoch"]] = r
        elif r.get("kind") == "train":
            tr.setdefault(r["epoch"] + 1, []).append(r)
    E = sorted(ev)
    assert E == list(range(1, len(E) + 1)), run
    out = {k: np.array([ev[e][k] for e in E], dtype=float)
           for k in ("auc", "loss", "objective", "auc_ema1", "loss_ema1", "auc_ema5", "loss_ema5", "lr")}
    out["train"] = np.array([np.mean([x["loss"] for x in tr[e]]) for e in E])
    out["n_train_records"] = sorted({len(tr[e]) for e in E})
    out["gap"] = out["loss"] - out["train"]
    out["summary"] = json.loads((d / "summary.json").read_text())
    out["config"] = yaml.safe_load((d / "config.yaml").read_text())
    out["events"] = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines()
                     if json.loads(x).get("kind") == "event"]
    return out


def crossing(train: np.ndarray, other: np.ndarray, level: float) -> tuple[float, float] | None:
    """Epoch (1-based, interpolated) where the running training BCE first falls to `level`, and `other` there."""
    k = int(np.argmax(train <= level)) if np.any(train <= level) else None
    if k is None:
        return None
    if k == 0:
        return 1.0, float(other[0])
    f = (train[k - 1] - level) / (train[k - 1] - train[k])
    return float(k + f), float(other[k - 1] + f * (other[k] - other[k - 1]))


def curves(R: dict[str, dict]) -> dict:
    out: dict = {"runs": {}, "levels": {}}
    print("== 1. curves from the logs (metrics.jsonl; live = the training weights; EMA-1 = the 1-epoch weight EMA)")
    print(f"  {'run':10s} {'kept EMA-1 (ep)':>17s} {'EMA-1@40':>9s} {'drop':>8s} | {'live AUC best (ep)':>19s} "
          f"{'live@40':>8s} | {'lead@kept':>9s} {'lead@40':>8s} | {'val BCE min (ep)':>17s} {'rise to 40':>10s} | "
          f"{'train BCE kept':>14s} {'@40':>7s} | gap@kept gap@40  first ep gap>0.002 for good")
    for name, r in R.items():
        s = r["summary"]
        kept = s["ema"]["best"]["ema1"]
        ke = int(kept["epoch"])
        assert ke == int(np.argmax(r["auc_ema1"])) + 1 and abs(r["auc_ema1"][ke - 1] - kept["auc"]) < 1e-12, name
        ib, ia = int(np.argmin(r["loss"])), int(np.argmax(r["auc"]))
        above = r["gap"] > 0.002
        tail = next((e + 1 for e in range(len(above)) if above[e:].all()), None)
        row = {"kept_epoch": ke, "kept_auc": kept["auc"], "ema1_40": float(r["auc_ema1"][-1]),
               "ema1_drop": float(kept["auc"] - r["auc_ema1"][-1]),
               "live_best_epoch": ia + 1, "live_best_auc": float(r["auc"][ia]), "live_40": float(r["auc"][-1]),
               "lead_kept": float(r["auc_ema1"][ke - 1] - r["auc"][ke - 1]), "lead_40": float(r["auc_ema1"][-1] - r["auc"][-1]),
               "lead_max": float(np.max(r["auc_ema1"][9:] - r["auc"][9:])),
               "val_bce_min_epoch": ib + 1, "val_bce_min": float(r["loss"][ib]),
               "val_bce_rise": float(r["loss"][-1] - r["loss"][ib]),
               "val_bce_kept": float(r["loss"][ke - 1]), "val_bce_40": float(r["loss"][-1]),
               "ema1_bce_kept": float(r["loss_ema1"][ke - 1]), "ema1_bce_40": float(r["loss_ema1"][-1]),
               "train_kept": float(r["train"][ke - 1]), "train_40": float(r["train"][-1]),
               "train_min": float(r["train"].min()),
               "gap": {e: float(r["gap"][e - 1]) for e in GAP_EPOCHS}, "gap_kept": float(r["gap"][ke - 1]),
               "gap_tail_epoch": tail, "lr_kept": float(r["lr"][ke - 1]),
               "objective_minus_loss_max": float(np.max(np.abs(r["objective"] - r["loss"])))}
        out["runs"][name] = row
        print(f"  {name:10s} {kept['auc']:.6f} ({ke:2d}) {row['ema1_40']:.6f} {row['ema1_drop']:+.5f} | "
              f"{row['live_best_auc']:.6f} ({ia + 1:2d})    {row['live_40']:.5f} | {row['lead_kept']:+.5f} "
              f"{row['lead_40']:+.5f} | {row['val_bce_min']:.5f} ({ib + 1:2d})   {row['val_bce_rise']:+.5f} | "
              f"{row['train_kept']:.5f}  {row['train_40']:.5f} | {row['gap_kept']:+.4f} {row['gap'][40]:+.4f}  {tail}")
    e41 = [out["runs"][f"E041 s{s}"] for s in (1, 2, 3, 4, 5)]
    print("  E041 mean ± SD over seeds 1-5: " + ", ".join(
        f"{k} {np.mean([x[k] for x in e41]):.5f} ± {np.std([x[k] for x in e41], ddof=1):.5f}"
        for k in ("kept_auc", "ema1_drop", "live_best_auc", "live_40", "lead_kept", "val_bce_rise", "train_kept",
                  "train_40", "gap_kept")))
    print("  running gap (live val BCE - running training BCE) at epochs " + ", ".join(map(str, GAP_EPOCHS)) + ":")
    for name in R:
        print(f"    {name:10s} " + " ".join(f"{out['runs'][name]['gap'][e]:+.4f}" for e in GAP_EPOCHS))
    print("  the running gap over epochs 30-40 (change) and the running training BCE's fall over the same epochs:")
    for name, r in R.items():
        out["runs"][name]["gap_change_30_40"] = float(r["gap"][39] - r["gap"][29])
        out["runs"][name]["train_fall_30_40"] = float(r["train"][29] - r["train"][39])
        out["runs"][name]["val_change_30_40"] = float(r["loss"][39] - r["loss"][29])
        print(f"    {name:10s} gap {r['gap'][39] - r['gap'][29]:+.4f}; training BCE {r['train'][39] - r['train'][29]:+.4f}; "
              f"live val BCE {r['loss'][39] - r['loss'][29]:+.4f}")
    lo = max(min(r["train"].min() for r in R.values()), 0.3)
    levels = [round(x, 3) for x in np.arange(0.395, lo - 1e-9, -0.005)]
    print("  at equal running training BCE (first crossing, interpolated): epoch / live val BCE / live val AUC / "
          "EMA-1 val AUC")
    print("    level   " + " ".join(f"{n:>35s}" for n in R))
    for L in levels:
        cells, rec = [], {}
        for name, r in R.items():
            c = crossing(r["train"], r["loss"], L)
            a = crossing(r["train"], r["auc_ema1"], L)
            v = crossing(r["train"], r["auc"], L)
            rec[name] = None if c is None else {"epoch": c[0], "val_bce": c[1], "live_auc": v[1], "ema1_auc": a[1]}
            cells.append(f"{'-':>35s}" if c is None else f"{c[0]:5.1f} {c[1]:.5f} {v[1]:.5f} {a[1]:.5f}".rjust(35))
        out["levels"][str(L)] = rec
        print(f"    {L:.3f}  " + " ".join(cells))

    # the EMA-1's lead over the live weights, epoch by epoch, and the kept EMA-1 split into the two
    lead = {n: r["auc_ema1"] - r["auc"] for n, r in R.items()}
    L41 = np.array([lead[f"E041 s{s}"] for s in (1, 2, 3, 4, 5)])
    print("  the EMA-1's lead over the live weights (EMA-1 val AUC minus live val AUC) at the same epoch:")
    for e in (10, 15, 20, 24, 25, 27, 30, 31, 35, 40):
        i = e - 1
        print(f"    epoch {e:2d} (lr {R['width']['lr'][i]:.3g}): width {lead['width'][i]:+.5f}, depth {lead['depth'][i]:+.5f}, "
              f"E041 {L41[:, i].mean():+.5f} [{L41[:, i].min():+.5f}, {L41[:, i].max():+.5f}]")
    out["lead_by_epoch"] = {n: v.tolist() for n, v in lead.items()}
    for arm in ARMS:
        d = lead[arm][9:] - L41[:, 9:].mean(0)
        inside = int(((lead[arm][9:] >= L41[:, 9:].min(0)) & (lead[arm][9:] <= L41[:, 9:].max(0))).sum())
        out["runs"][arm]["lead_minus_e041_mean_10_40"] = float(d.mean())
        out["runs"][arm]["lead_inside_e041_range_10_40"] = inside
        print(f"    {arm}: lead minus E041's mean lead, mean over epochs 10-40 {d.mean():+.5f}; inside E041's seed range "
              f"in {inside} of {len(d)} epochs")
    print("  the kept EMA-1 = the live val AUC at the kept epoch + the lead there; the live weights' best and the gap "
          "from it to the kept EMA-1; the lr at the kept epoch and the share of the schedule's lr integral left after it "
          "(analysis/q018_curves.py lr_share_after)")
    sys.path.insert(0, str(ROOT / "analysis"))
    import q018_curves as QC  # noqa: E402

    for name, r in R.items():
        k = out["runs"][name]
        ke = k["kept_epoch"]
        share = QC.lr_share_after({"base_lr": float(r["config"]["optim"]["lr"]), "sched": r["config"]["schedule"]["lr"],
                                   "max_epochs": int(r["config"]["train"]["max_epochs"])})
        k["live_at_kept"] = float(r["auc"][ke - 1])
        k["lr_share_left_after_kept"] = float(share[ke - 1])
        k["kept_minus_live_best"] = float(k["kept_auc"] - k["live_best_auc"])
        print(f"    {name:10s} kept epoch {ke:2d}: live {r['auc'][ke - 1]:.5f} + lead {k['lead_kept']:+.5f} = "
              f"{k['kept_auc']:.5f}; lr {r['lr'][ke - 1]:.3g} ({r['lr'][ke - 1] / float(r['config']['optim']['lr']):.2f} "
              f"of the peak), {100 * share[ke - 1]:.1f}% of the lr integral left; live best {k['live_best_auc']:.5f} at "
              f"epoch {k['live_best_epoch']}, {k['kept_minus_live_best']:+.5f} below the kept EMA-1")
    return out


def stop_reasons(R: dict[str, dict]) -> dict:
    print("\n== 2. the stop reason: MonitorBased replayed on the live val BCE (higgs.stopping.replay) against summary.json")
    out = {}
    for name, r in R.items():
        es = r["config"]["train"]["early_stopping"]
        mon = es.get("monitor")
        vals = r["loss"] if mon == "val_loss" else r["objective"]
        rep = replay(vals, patience=int(es["patience"]), rel=float(es["min_rel_improvement"]))
        s = r["summary"]
        trig = (s.get("es_trigger") or {}).get("epoch")
        last_best = rep["bests"][-1] if rep["bests"] else None
        row = {"monitor": mon, "patience": es["patience"], "min_rel_improvement": es["min_rel_improvement"],
               "min_epochs": es.get("min_epochs"), "max_epochs": r["config"]["train"]["max_epochs"],
               "last_improvement_epoch": last_best, "replay_first_trigger": rep["first_trigger"],
               "countdown_40": rep["countdowns"][-1], "summary_es_trigger": trig, "stop_reason": s["stop_reason"],
               "epochs_completed": s["epochs_completed"], "steps": s["steps"],
               "events": [e["event"] + f"@{e.get('epoch')}" for e in r["events"]]}
        # train.py keeps es_trigger only for a first signal before min_epochs (defer = done < min_epochs)
        ft = rep["first_trigger"]
        assert (ft if ft is not None and ft < int(es.get("min_epochs") or 0) else None) == trig, (name, ft, trig)
        # at epoch 40 the patience test comes before the max_epochs test (train.py): countdown <= 0 there
        # means stop_reason early_stopping although training ran its max_epochs
        assert (s["stop_reason"] == "early_stopping") == (rep["countdowns"][-1] <= 0), name
        out[name] = row
        print(f"  {name:10s} monitor {mon}, patience {es['patience']}, min_epochs {es.get('min_epochs')}, max_epochs "
              f"{row['max_epochs']}: last improvement epoch {last_best}, first trigger {rep['first_trigger']} "
              f"(summary.json {trig}), countdown at 40 {rep['countdowns'][-1]}, stop_reason {s['stop_reason']}, "
              f"{s['epochs_completed']} epochs, {s['steps']} steps; events {row['events']}")
    return out


# ---------------------------------------------------------------------------------------------- 3-7. the scores
def slice_groups(X: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """q018_slices.py's slices, rebuilt with the same code (section numbers as there)."""
    F = Q.F
    G: dict[str, dict[str, np.ndarray]] = {}
    lv = np.zeros((len(X), 4), int)
    for j in range(4):
        col = X[:, F[f"jet{j + 1}_btag"]]
        mid = np.unique(col)[1]
        lv[:, j] = np.where(col <= 0.5 * mid, 0, np.where(col <= 1.5 * mid, 1, 2))
    n_any, n_top = (lv > 0).sum(1), (lv == 2).sum(1)
    G["jets with any b-tag"] = {f"{k} b-tagged": n_any == k for k in range(5)}
    G["jets at the top b-tag level"] = {f"{k} at top level": n_top == k for k in range(5)}
    clean = (n_top == 2) & (n_any == 2)
    G["b-pair class (two top-level b-tags, two untagged jets)"] = {
        f"b-jets {a + 1}{b + 1}" + (" (m_jj = untagged)" if a == 0 else ""): clean & (lv[:, a] == 2) & (lv[:, b] == 2)
        for a, b in itertools.combinations(range(4), 2)}
    for m in Q.MASSES:
        idx = Q.deciles(X[:, F[m]])
        G[f"{m} deciles"] = {f"{m} d{d}": idx == d for d in range(10)}
    ht = sum(X[:, F[f"jet{j}_pt"]] * PT_UNIT[f"jet{j}_pt"] for j in range(1, 5))
    for name, v in (("jet1_pt", X[:, F["jet1_pt"]]), ("sum of jet pT", ht), ("lepton_pt", X[:, F["lepton_pt"]]),
                    ("missing energy", X[:, F["missing_energy_magnitude"]]), ("|lepton eta|", np.abs(X[:, F["lepton_eta"]]))):
        idx = Q.deciles(v)
        G[f"{name} deciles"] = {f"{name[:14]} d{d}": idx == d for d in range(10)}
    import torch

    with torch.no_grad():
        pf = PairFeatures(standardize=False)(torch.from_numpy(X)).double().numpy()
    dr = np.exp(pf[:, :, 0])
    jets = [i for i, o in enumerate(OBJECTS) if o.startswith("jet")]
    lep = OBJECTS.index("lepton")
    jj = [p for p, (a, b) in enumerate(PAIRS) if a in jets and b in jets]
    lj = [p for p, (a, b) in enumerate(PAIRS) if lep in (a, b) and (a in jets or b in jets)]
    for name, v in (("min dR(jet, jet)", dr[:, jj].min(1)), ("min dR(lep, jet)", dr[:, lj].min(1))):
        idx = Q.deciles(v)
        G[f"{name} deciles"] = {f"{name[:16]} d{d}": idx == d for d in range(10)}
    pts = np.stack([X[:, F[f"jet{j}_pt"]] * PT_UNIT[f"jet{j}_pt"] for j in range(1, 5)], 1)
    ordered = np.all(np.diff(pts, axis=1) <= 0, axis=1)
    lead = np.argmax(pts, 1)
    G["jet pT order"] = {"jets in pT order": ordered, "jets not in pT order": ~ordered}
    G["slot of the leading jet"] = {f"leading jet in slot {k + 1}": lead == k for k in range(4)}
    return G


def slices(X, y, S, END) -> dict:
    q018 = json.loads(Q018_JSON.read_text())["slices"]
    G = slice_groups(X)
    out: dict = {}
    print("\n== 3-4. slices at the kept EMA-1 (single networks; E041 = the mean of its five seeds' slice AUCs) and the "
          "late decline (AUC at epoch 40 minus at the kept EMA-1)")
    for title, groups in G.items():
        print(f"\n  {title}")
        print(f"  {'slice':26s} {'rows':>6s} {'sig':>5s} | {'E031':>7s} {'E041':>7s} [{'lo':>7s}, {'hi':>7s}] {'SD':>7s} | "
              f"{'width':>7s} {'gain':>8s} {'#>':>2s} {'z(s1)':>5s} | {'depth':>7s} {'gain':>8s} {'#>':>2s} {'z(s1)':>5s} | "
              f"late decline, live weights: {'E041':>8s} {'width':>8s} {'depth':>8s} | EMA-1 at 40: {'E041':>8s} "
              f"{'width':>8s} {'depth':>8s}")
        res = {}
        for name, mask in groups.items():
            yy = y[mask]
            ref = q018.get(title, {}).get(name)
            if mask.sum() < 1000 or yy.min() == yy.max():
                assert ref is None, (title, name)
                continue
            assert ref is not None and ref["n"] == int(mask.sum()), (title, name, int(mask.sum()), ref and ref["n"])
            a41 = [roc_auc(yy, S[r][mask]) for r in E041]
            m41, sd41 = float(np.mean(a41)), float(np.std(a41, ddof=1))
            row = {"n": int(mask.sum()), "signal": float(yy.mean()), "e031": ref["e031"], "e041": a41, "e041_mean": m41,
                   "e041_sd": sd41}
            d41_live = [roc_auc(yy, END[r]["live40"][mask]) - a for r, a in zip(E041, a41)]
            d41_ema = [roc_auc(yy, END[r]["ema1_40"][mask]) - a for r, a in zip(E041, a41)]
            row["e041_decline_live"], row["e041_decline_ema1"] = float(np.mean(d41_live)), float(np.mean(d41_ema))
            cells = []
            for arm, run in ARMS.items():
                a = roc_auc(yy, S[run][mask])
                z = delong_test(yy, S[E041[0]][mask], S[run][mask])["z"]
                row[arm] = {"auc": a, "gain": a - m41, "n_e041_above": int(sum(v > a for v in a41)), "z_vs_s1": z,
                            "decline_live": roc_auc(yy, END[run]["live40"][mask]) - a,
                            "decline_ema1": roc_auc(yy, END[run]["ema1_40"][mask]) - a}
                cells.append(f"{a:.5f} {a - m41:+.5f} {row[arm]['n_e041_above']:2d} {z:5.1f}")
            res[name] = row
            print(f"  {name:26s} {row['n']:6d} {row['signal']:5.3f} | {ref['e031']:.5f} {m41:.5f} [{min(a41):.5f}, "
                  f"{max(a41):.5f}] {sd41:.5f} | {cells[0]} | {cells[1]} | {row['e041_decline_live']:+.5f} "
                  f"{row['width']['decline_live']:+.5f} {row['depth']['decline_live']:+.5f} | "
                  f"{row['e041_decline_ema1']:+.5f} {row['width']['decline_ema1']:+.5f} {row['depth']['decline_ema1']:+.5f}")
        out[title] = res
    return out


def patterns(out_slices: dict, overall: dict) -> dict:
    rows = [(t, n, r) for t, g in out_slices.items() for n, r in g.items() if r["n"] >= MIN_ROWS]
    print(f"\n== 5. patterns across the {len(rows)} slices of at least {MIN_ROWS:,} rows (Pearson r)")
    gw = np.array([r["width"]["gain"] for _, _, r in rows])
    gd = np.array([r["depth"]["gain"] for _, _, r in rows])
    e41 = np.array([r["e041_mean"] for _, _, r in rows])
    g41_31 = np.array([r["e041_mean"] - r["e031"] for _, _, r in rows])
    out: dict = {"n_slices": len(rows)}
    pairs = {"width gain vs depth gain": (gw, gd),
             "width gain vs E041 minus E031": (gw, g41_31), "depth gain vs E041 minus E031": (gd, g41_31),
             "width gain vs E041's slice AUC": (gw, e41), "depth gain vs E041's slice AUC": (gd, e41)}
    for arm, g in (("width", gw), ("depth", gd)):
        pairs[f"{arm} gain vs its late decline (live)"] = (g, np.array([r[arm]["decline_live"] for _, _, r in rows]))
        pairs[f"{arm} late decline vs E041's (live)"] = (np.array([r[arm]["decline_live"] for _, _, r in rows]),
                                                         np.array([r["e041_decline_live"] for _, _, r in rows]))
    for k, (a, b) in pairs.items():
        rr, p = pearsonr(a, b)
        out[k] = {"r": float(rr), "p": float(p)}
        print(f"  {k:40s} r {rr:+.3f} (p {p:.1e})")
    for arm, g in (("width", gw), ("depth", gd)):
        n_hi = sum(r[arm]["n_e041_above"] == 0 for _, _, r in rows)
        n_lo = sum(r[arm]["n_e041_above"] == 5 for _, _, r in rows)
        o = overall[arm] - overall["E041 mean"]
        out[arm] = {"gain_min": float(g.min()), "gain_max": float(g.max()), "gain_median": float(np.median(g)),
                    "n_above_all_e041": int(n_hi), "n_below_all_e041": int(n_lo), "n_negative": int((g < 0).sum()),
                    "overall_gain": float(o)}
        print(f"  {arm}: slice gains {g.min():+.5f} to {g.max():+.5f} (median {np.median(g):+.5f}; overall {o:+.5f}); "
              f"above all five E041 seeds in {n_hi} of {len(rows)} slices, below all five in {n_lo}, gain < 0 in "
              f"{int((g < 0).sum())}")
        order = np.argsort(g)
        lo_ = [f"{rows[i][1]} {g[i]:+.5f}" for i in order[:6]]
        hi_ = [f"{rows[i][1]} {g[i]:+.5f}" for i in order[::-1][:6]]
        out[arm]["smallest"], out[arm]["largest"] = lo_, hi_
        print(f"    largest gains: {'; '.join(hi_)}")
        print(f"    smallest gains: {'; '.join(lo_)}")
    return out


def by_target(y, S) -> dict:
    print("\n== 6. by target (kept EMA-1): signal efficiency at background efficiency " + ", ".join(map(str, Q.FPRS))
          + " | BCE | ECE, logistic slope, intercept")
    yf = y.astype(np.float64)
    out = {}
    for name, run in RUNS.items():
        p = S[run]
        t = Q.tpr_at(y, p, Q.FPRS)
        bce = float(np.mean(-(yf * np.log(np.clip(p, 1e-7, 1)) + (1 - yf) * np.log(np.clip(1 - p, 1e-7, 1)))))
        c = Q.calib(yf, p)
        out[name] = {"tpr": t.tolist(), "bce": bce, **c}
        print(f"  {name:10s} " + " ".join(f"{v:.4f}" for v in t) + f" | {bce:.5f} | {c['ece']:.4f} {c['slope']:.3f} "
              f"{c['intercept']:+.3f}")
    m = np.mean([out[f"E041 s{s}"]["tpr"] for s in (1, 2, 3, 4, 5)], 0)
    for arm in ARMS:
        d = np.array(out[arm]["tpr"]) - m
        out[arm]["tpr_minus_e041"] = d.tolist()
        print(f"  {arm} minus E041's mean, signal efficiency: " + " ".join(f"{v:+.4f}" for v in d))
    return out


def rank_corr(S) -> dict:
    print("\n== 7. Spearman rank correlations between single networks (kept EMA-1, validation rows)")
    names = list(RUNS)
    Rk = {n: rankdata(S[RUNS[n]]) for n in names}
    M = np.eye(len(names))
    for i, j in itertools.combinations(range(len(names)), 2):
        M[i, j] = M[j, i] = float(np.corrcoef(Rk[names[i]], Rk[names[j]])[0, 1])
    print("  " + " " * 10 + " ".join(f"{n:>9s}" for n in names))
    for i, n in enumerate(names):
        print(f"  {n:10s}" + " ".join(f"{M[i, j]:9.4f}" for j in range(len(names))))
    e = [M[i, j] for i, j in itertools.combinations(range(2, 7), 2)]
    w = [M[0, j] for j in range(2, 7)]
    d = [M[1, j] for j in range(2, 7)]
    print(f"  E041 seed pairs {min(e):.4f}-{max(e):.4f} (mean {np.mean(e):.4f}); width with E041 {min(w):.4f}-{max(w):.4f}; "
          f"depth with E041 {min(d):.4f}-{max(d):.4f}; width with depth {M[0, 1]:.4f}")
    return {"names": names, "matrix": M.tolist(), "e041_pairs": [min(e), max(e), float(np.mean(e))],
            "width_e041": [min(w), max(w)], "depth_e041": [min(d), max(d)], "width_depth": M[0, 1]}


# ---------------------------------------------------------------------------------------------- 8. figures
def figures(out: dict, R: dict[str, dict] | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": "#c2c2c2",
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6})
    C = out["curves_arrays"]
    ep = np.arange(1, len(C["width"]["auc"]) + 1)

    def e41(key):
        V = np.array([C[f"E041 s{s}"][key] for s in (1, 2, 3, 4, 5)])
        return V.mean(0), V.min(0), V.max(0)

    fig, ax = plt.subplots(2, 2, figsize=(10.0, 7.2))
    # (a) EMA-1 val AUC
    a = ax[0, 0]
    m, lo, hi = e41("auc_ema1")
    a.fill_between(ep, lo, hi, color=COLOR["E041"], alpha=0.25, lw=0)
    a.plot(ep, m, color=COLOR["E041"], lw=2, label=LABEL["E041"] + ", mean and range")
    for arm in ARMS:
        a.plot(ep, C[arm]["auc_ema1"], color=COLOR[arm], lw=2, label=LABEL[arm] + ", seed 1")
    for name in out["curves"]["runs"]:
        k = out["curves"]["runs"][name]
        col = COLOR[name] if name in ARMS else COLOR["E041"]
        a.plot(k["kept_epoch"], k["kept_auc"], "o", ms=5, color=col, mec="white", mew=1.0, zorder=5)
    a.set_ylim(0.900, 0.9120)
    a.set_title("(a) 1-epoch weight EMA, val AUC (dots: kept peaks)", loc="left", fontsize=10)
    a.set_xlabel("epoch")
    a.set_ylabel("validation AUC")
    a.legend(frameon=False, loc="lower center", fontsize=8)
    # (b) EMA-1 minus live weights
    a = ax[0, 1]
    V = np.array([np.array(C[f"E041 s{s}"]["auc_ema1"]) - np.array(C[f"E041 s{s}"]["auc"]) for s in (1, 2, 3, 4, 5)])
    a.fill_between(ep, V.min(0), V.max(0), color=COLOR["E041"], alpha=0.25, lw=0)
    a.plot(ep, V.mean(0), color=COLOR["E041"], lw=2, label=LABEL["E041"])
    for arm in ARMS:
        a.plot(ep, np.array(C[arm]["auc_ema1"]) - np.array(C[arm]["auc"]), color=COLOR[arm], lw=2, label=LABEL[arm])
    a.axhline(0, color=INK2, lw=0.8, ls=":")
    a.set_xlim(10, 40.5)
    top = max(V[:, 9:].max(), *(np.max(np.array(C[arm]["auc_ema1"][9:]) - np.array(C[arm]["auc"][9:])) for arm in ARMS))
    a.set_ylim(-0.0005, top + 0.0005)
    a.set_title("(b) val AUC of the 1-epoch EMA minus the live weights", loc="left", fontsize=10)
    a.set_xlabel("epoch")
    a.set_ylabel("AUC difference")
    a.legend(frameon=False, loc="upper right", fontsize=8)
    # (c) training and validation BCE
    a = ax[1, 0]
    for key, ls in (("train", "-"), ("loss", "--")):
        m, lo, hi = e41(key)
        a.fill_between(ep, lo, hi, color=COLOR["E041"], alpha=0.25, lw=0)
        a.plot(ep, m, color=COLOR["E041"], lw=1.8, ls=ls, label=LABEL["E041"] if key == "train" else None)
        for arm in ARMS:
            a.plot(ep, C[arm][key], color=COLOR[arm], lw=1.8, ls=ls, label=LABEL[arm] if key == "train" else None)
    lo_bce = min(min(C[n]["train"]) for n in C)
    a.set_ylim(lo_bce - 0.003, 0.410)
    a.set_xlim(0, 40.5)
    a.set_title("(c) training and validation BCE", loc="left", fontsize=10)
    a.set_xlabel("epoch")
    a.set_ylabel("BCE (nats)")
    a.text(0.03, 0.04, "solid: running training BCE; dashed: live val BCE", transform=a.transAxes, color=INK2, fontsize=8)
    a.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.08), fontsize=8)
    # (d) the gap
    a = ax[1, 1]
    m, lo, hi = e41("gap")
    a.fill_between(ep, lo, hi, color=COLOR["E041"], alpha=0.25, lw=0)
    a.plot(ep, m, color=COLOR["E041"], lw=2, label=LABEL["E041"])
    ends = {"E041": m[-1]}
    for arm in ARMS:
        a.plot(ep, C[arm]["gap"], color=COLOR[arm], lw=2, label=LABEL[arm])
        ends[arm] = C[arm]["gap"][-1]
    for k, v in ends.items():
        a.annotate(f"{v:+.3f}", (40, v), xytext=(4, 0), textcoords="offset points", va="center", color=INK, fontsize=8)
    a.axhline(0, color=INK2, lw=0.8, ls=":")
    a.set_xlim(0, 43.5)
    a.set_ylim(-0.012, max(max(C[n]["gap"]) for n in C) + 0.004)
    a.set_title("(d) gap: live val BCE minus running training BCE", loc="left", fontsize=10)
    a.set_xlabel("epoch")
    a.set_ylabel("BCE gap (nats; > 0: training rows fitted better)")
    a.legend(frameon=False, loc="upper left", fontsize=8)
    fig.tight_layout()
    REPORT.joinpath("figures").mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(REPORT / "figures" / f"q020-learning-curves.{ext}", dpi=160)
    plt.close(fig)

    # slice gains: arm minus E041's five-seed mean; E041's seeds minus their mean as the band; late decline below
    fams = ["m_jj deciles", "m_bb deciles", "m_wwbb deciles", "jet1_pt deciles", "jets at the top b-tag level"]
    fig, ax = plt.subplots(2, len(fams), figsize=(13.0, 6.0), sharey="row")
    for c, fam in enumerate(fams):
        g = out["slices"][fam]
        names = list(g)
        x = np.arange(len(names))
        E = np.array([np.array(g[n]["e041"]) - g[n]["e041_mean"] for n in names])
        a = ax[0, c]
        a.fill_between(x, E.min(1), E.max(1), color=COLOR["E041"], alpha=0.25, lw=0, label="E041 seeds minus their mean")
        a.axhline(0, color=COLOR["E041"], lw=1.2)
        for arm in ARMS:
            a.plot(x, [g[n][arm]["gain"] for n in names], "o-", color=COLOR[arm], lw=1.6, ms=4,
                   label=f"{LABEL[arm]} minus E041's mean")
        a.set_title(fam.replace(" deciles", ", deciles"), loc="left", fontsize=9.5)
        a.set_xticks(x)
        a.set_xticklabels([n.split()[-1] if "deciles" in fam else n.split()[0] for n in names], fontsize=7.5)
        if c == 0:
            a.set_ylabel("slice AUC minus E041's mean\n(kept EMA-1)")
        a = ax[1, c]
        a.plot(x, [g[n]["e041_decline_live"] for n in names], "o-", color=COLOR["E041"], lw=1.6, ms=4, label=LABEL["E041"])
        for arm in ARMS:
            a.plot(x, [g[n][arm]["decline_live"] for n in names], "o-", color=COLOR[arm], lw=1.6, ms=4, label=LABEL[arm])
        a.axhline(0, color=INK2, lw=0.8, ls=":")
        a.set_xticks(x)
        a.set_xticklabels([n.split()[-1] if "deciles" in fam else n.split()[0] for n in names], fontsize=7.5)
        a.set_xlabel("decile (d0 lowest)" if "deciles" in fam else "jets at the top b-tag level")
        if c == 0:
            a.set_ylabel("slice AUC at epoch 40 (live weights)\nminus at the kept EMA-1")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [Line2D([], [], color=COLOR["width"], marker="o", ms=4, lw=1.6, label="width 128, 8 heads (seed 1)"),
               Line2D([], [], color=COLOR["depth"], marker="o", ms=4, lw=1.6, label="8 blocks (seed 1)"),
               Line2D([], [], color=COLOR["E041"], marker="o", ms=4, lw=1.6, label="E041, mean of 5 seeds"),
               Patch(color=COLOR["E041"], alpha=0.25, lw=0, label="E041 seeds minus their mean (range)")]
    fig.suptitle("Validation slices: gain at the kept EMA-1 (top) and loss by epoch 40 (bottom); single networks",
                 x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=4, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    for ext in ("png", "pdf"):
        fig.savefig(REPORT / "figures" / f"q020-slice-gains.{ext}", dpi=160)
    plt.close(fig)
    print(f"\nfigures: {REPORT / 'figures'}/q020-learning-curves.(png|pdf), q020-slice-gains.(png|pdf)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=REPORT / "tables/q020_diagnosis.json")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--figures-from", type=Path)
    args = ap.parse_args()
    if args.figures_from:
        figures(json.loads(args.figures_from.read_text()))
        return 0
    R = {name: read(run) for name, run in RUNS.items()}
    out: dict = {"script": "analysis/q020_diagnosis.py", "runs": RUNS}
    out["curves"] = curves(R)
    out["stop"] = stop_reasons(R)
    out["curves_arrays"] = {n: {k: r[k].tolist() for k in ("auc", "loss", "auc_ema1", "loss_ema1", "train", "gap", "lr")}
                            for n, r in R.items()}
    X, y = Q.load_val()
    S = {run: Q.scores(run, y) for run in RUNS.values()}
    END = {run: {"live40": Q.scores(run, y, "val_scores.npz"), "ema1_40": Q.scores(run, y, "val@ema1_scores.npz")}
           for run in RUNS.values()}
    print("\n== 0. overall validation AUC (single networks, CPU readouts of ema1_best; epoch 40 from training)")
    overall = {}
    for name, run in RUNS.items():
        a, l40, e40 = roc_auc(y, S[run]), roc_auc(y, END[run]["live40"]), roc_auc(y, END[run]["ema1_40"])
        ref = R[name]["summary"]["ema"]["best"]["ema1"]["auc"]
        assert abs(a - ref) < 1e-6, (name, a, ref)
        overall[name] = a
        print(f"  {name:10s} kept EMA-1 {a:.6f} (summary.json {ref:.6f}); live weights at 40 {l40:.6f}; EMA-1 at 40 "
              f"{e40:.6f}")
    overall["E041 mean"] = float(np.mean([overall[f"E041 s{s}"] for s in (1, 2, 3, 4, 5)]))
    for arm, run in ARMS.items():
        dl = [delong_test(y, S[r], S[run]) for r in E041]
        print(f"  {arm} minus each E041 seed (paired DeLong on the validation rows, row sampling only): " + ", ".join(
            f"s{i + 1} {d['diff']:+.6f} ± {d['se']:.6f} (z {d['z']:.1f})" for i, d in enumerate(dl)))
        out.setdefault("delong", {})[arm] = [{"diff": d["diff"], "se": d["se"], "z": d["z"]} for d in dl]
    d = delong_test(y, S[ARMS["depth"]], S[ARMS["width"]])
    print(f"  width minus depth: {d['diff']:+.6f} ± {d['se']:.6f} (z {d['z']:.1f})")
    out["delong"]["width_minus_depth"] = {"diff": d["diff"], "se": d["se"], "z": d["z"]}
    out["overall"] = overall
    out["slices"] = slices(X, y, S, END)
    out["patterns"] = patterns(out["slices"], overall)
    out["scores"] = by_target(y, S)
    out["rank_corr"] = rank_corr(S)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(out, indent=1, default=float))
    print(f"\njson: {args.json}")
    if not args.no_figures:
        figures(out, R)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
