"""I002's final model (E022, queue q011), after its registered validation readout: seed 7's collapse in I003's measures,
and where the models fail on validation. Validation only, on the CPU (at most 3 threads); nothing here decides a rule.

    python analysis/i002_final_diagnosis.py [--json OUT] [--threads 3] [--only 0,1,2]

Runs. E022, I002's final model: i002-final/e436bf34ef-s4 to -s8 (5x512 SiLU, no normalization, AdamW peak lr 4e-3,
weight decay 2e-2, batch 1024, cosine over 120 epochs with 1 warm-up epoch; weight EMAs of 1 and 5 epochs read on the
full validation split at every epoch; the 1-epoch EMA kept at its best val AUC: checkpoints/ema1_best.pt,
eval/val@ema1_best.json, eval/val@ema1_best_scores.npz). E019, the same training configuration (hash e436bf34ef) with
seeds 1-3 (EMAs read every 5 epochs and at new bests): i002-wd2e-2-120ep/e436bf34ef-s1..s3. References for the collapse
count at weight decay 2e-2, 40 epochs: E014 (i002-wd2e-2/87a97516e5-s1..s3) and E021 with symmetry copies
(i002-wd2e-2-symmetry/5d777b19e9-s1..s3). E003's DN, the paper reproduction, at its final weights (2014-rule stop):
baldi2014-dn-all-published/21642f2c1e-s1..s5, eval/val_scores.npz.

Code paths reused for comparability: analysis/i002_confirm_diagnosis.py (`read`, `within_epoch_rises`, `adam_sqrt_v`,
`slices`, `roc_bands`, `platt`, `isotonic_bce`, `val_data`; I003's E019 and E020 numbers come from its sections 2f
and 3), analysis/i002_screen_diagnosis.py (`collapse_timing`, `layer_stats`: dead units, largest pre-activation below
-10 on the first 20,000 validation rows, and constant units, output SD below 1e-6; I003's dropout numbers come from its
section 1), analysis/q006_checkpoints.py (`ece`: 20 equal-count bins; `model_from`, `logits_of`). Epochs follow those
scripts: a 'train' record's 0-based epoch + 1 is the epoch being trained, and the 'eval' record of epoch e is the
readout after e completed epochs; so the 'train' records that metrics.jsonl labels "epoch": 40 belong to epoch 41.

  0. Inputs: the paper protocol's validation rows [10,000,000, 10,500,000) of data/processed (manifest) in file
     order; every run's config (protocol paper, all features, no val_limit); the stored labels of every score file
     against y.npy; the stored scores' AUC against the run's eval json; a CPU recompute of the checkpoint on the first
     20,000 validation rows against the stored (MPS) scores; run health and the no-verdict conditions of E022 (a
     failed or diverged run; final weights or kept EMA with one score for every row or val AUC 0.5000 at four
     decimals). Spot checks of the registered readout (analysis/i002_final_readout.py --validation, output of
     2026-12-15) against the raw files, with no code from the readout: a rule-4 difference, a rule-3 EMA peak and
     lowest, a rule-1 BCE and mean, the rule-2 Welch test, and seed 7's optimism.
  1. Seed 7's collapse in I003's measures, beside the other runs at weight decay 2e-2: (a) per run, the live val AUC
     below 0.6, the EMA readouts below 0.6, the running-training-BCE records at or above 0.68 after epoch 1, the
     largest rise between two records of one epoch, the rises above 0.05 within an epoch with the lr as a fraction of
     its peak (all as i002_confirm_diagnosis.py section 3a), and the rises above 0.05 between the last record of an
     epoch and the first of the next (3,765 steps apart; not part of I003's within-epoch definition); (b) seed 7's
     epochs 36-66: lr, the four 'train' records, the live, EMA-1 and EMA-5 readouts, against the other four seeds;
     (c) the collapse timing of i002_screen_diagnosis.py section 1a, with each other E022 seed as the noise reference
     over the same records, and when seed 7 regains its pre-collapse values; (d) the within-epoch rises above 0.005
     and above 0.05 of the eight runs at weight decay 2e-2 and 120 epochs (E019 s1-3, E022 s4-8), I003's definition
     for E019; (e) hidden layers on the first 20,000 validation rows at last.pt (eight runs), ema1_best.pt (E022) and
     seed 7's es_trigger.pt (epoch 49) and best.pt; AdamW's median sqrt(exp_avg_sq) per weight matrix at last.pt;
     (f) seed 7 against the other four seeds over the run, and the epoch lag of its EMA-1 after the collapse; (g) what
     holds the dead units of hidden layers 3-5 dead: their biases, incoming weight-row norms and largest weight terms
     against the live units', at last.pt (eight runs) and seed 7's es_trigger.pt and ema1_best.pt, with AdamW's decay
     groups read from the checkpoint.
  2. Where the models fail (stored validation scores only): the kept EMA against the final weights (E022, paired by
     seed) and the kept EMA against E003's DN (unpaired, five seeds each; Welch). (a) overall, with a paired DeLong
     test per seed; (b) val AUC in 93 slices (deciles of the 7 high-level masses, lepton pT and the missing energy;
     0, 1, 2 b-tagged jets; i002_confirm_diagnosis.py `slices`), with a paired DeLong test per slice and seed and
     Cochran's Q of the kept - final differences across the bins of each variable; (c) the score region: the AUC
     split by background-efficiency band, the signal efficiency at fixed background efficiency, the background
     rejection at fixed signal efficiency, and the signal purity of the highest-scored events; (d) calibration:
     reliability in 20 equal-count bins, ECE, logistic recalibration (Platt) slope, and the BCE split into a ranking
     part (isotonic, in-sample) and a calibration part; (e) the BCE and AUC change kept - final by decile of the DN's
     five-seed mean score (a difficulty axis independent of both E022 checkpoints); (f) whether the kept - final
     per-event loss changes repeat across seeds.
Per-event BCE comes from the stored float32 probabilities clipped to [1e-7, 1 - 1e-7]: for the final weights of seeds
4-6 it is 0.000005-0.00011 below the json 'loss' (logits beyond the clip, at most 719 events per run); AUCs are the
registered ones. The kept EMA is a maximum over 120 readouts of these validation rows (optimism 0.00000-0.00008,
readout), so its slice values carry a small selection bias.

Results (run 2026-12-15; validation only; CPU, 3 threads; sections 0-2 take about 55 s):
  0. All 15 score files carry the paper protocol's validation labels in file order and reproduce their json AUC exactly;
     the CPU recomputes agree with the stored MPS scores to 3.6e-5. The five E022 runs completed 120 epochs without a
     resume or a diverged event, and none meets a no-verdict condition (486,290-489,078 distinct scores per file, val
     AUC 0.8873-0.8930). 13 of 13 spot checks of the readout match at its printed precision.
  1. Seed 7 starts to collapse in the 1,765 unlogged steps that end epoch 40 (val AUC 0.7756, BCE 0.6002) and gives a
     near-constant output after epoch 41 (val AUC 0.5046, BCE 0.6913; EMA-1 0.4118): 6 running-BCE records at or above
     0.68 (0.6841-0.6914, epochs 41-42), after a rise of +0.2319 across the epoch 40/41 boundary at lr 0.76 of the
     peak, with no build-up (the record before it +0.0016 above the run's minimum); I003's within-epoch measure misses
     the jump and finds one later rise above 0.05 (+0.0605, epoch 48, lr 0.67). It recovers within epoch 42 (val AUC
     0.8427) and regains its pre-collapse bests at epochs 54 (live), 59 (EMA-1) and 65 (EMA-5), but keeps 5% of hidden
     layer 3, 53% of layer 4 and 66% of layer 5 dead at the final weights (kept EMA, epoch 99: 5, 53, 53%), against 0-9%
     of layer 4 and 12-26% of layer 5 in seeds 4, 5, 6, 8; AdamW's sqrt(v) exceeds 1e-8 in 45% of W4 and 16% of W5
     (others 82-100% and 63-74%). Its EMA-1 peaks at 0.88839 (epoch 99), 0.00375 below the other four; the five-seed SD
     of the kept EMA's val AUC is 0.00180, 0.00075 without seed 7. One of 14 runs at weight decay 2e-2 (E014, E019,
     E021, E022) has a record at or above 0.68. Three other 120-epoch runs lose 0.013-0.076 live val AUC for one
     epoch at lr 0.78-0.83 of the peak (E019 s3 epoch 35, E022 s6 epoch 38, s8 epoch 33) and recover by the next.
     Within-epoch rises above 0.005: E019 2, 7, 4 per seed (I003's count reproduced; epochs 32-60, largest +0.0184),
     E022 4, 1, 5, 7, 6 at epochs 26-61; above 0.05 only in E022 s7 (epoch 48) and s8 (+0.0870, epoch 45). At
     last.pt in the eight runs, 1,559 of the 1,560 dead units of layers 3-5 have a bias below -10 (medians -11.5 to
     -15.1 per layer) and incoming weights 16-56x smaller in norm than the live units' (medians): AdamW's decoupled
     decay acts on the weight matrices only, so it shrinks a dead unit's weights but not the bias that keeps it dead.
     In seed 7 this holds from epoch 49 (layer 4: 232 of 232 dead units, bias -12.4, weight norm 1.17 against 5.33);
     213 of those 232 are still dead at epoch 120 and 19 are back above -10 with biases near -11, while layer 5 goes
     from 99 dead units at epoch 49 to 339 at epoch 120 (252 newly dead).
  2. Kept EMA - final weights +0.00364 +- 0.00153 val AUC (paired DeLong z 16.5-35.4 per seed), positive in all 93
     slices in all five seeds, largest in sparse regions: events without a b-tagged jet +0.0195 (0.9% of rows), the top
     deciles of m_wwbb +0.0082, m_wbb +0.0078, m_jlv +0.0078, m_jjj +0.0073 and the missing energy +0.0069, the lowest
     decile of m_bb +0.0077; central deciles +0.0020 to +0.0030. The slice profile repeats across seeds (r +0.89 to
     +0.94) and varies across bins beyond noise (Cochran's Q, p < 0.013 for every variable and seed). Signal efficiency
     at background efficiency 1e-3 rises from 0.0869 to 0.1045 (+0.0175), at 1e-2 by +0.0165. The final weights are
     overconfident (ECE 0.0165, Platt slope 0.881; kept EMA 0.0050, 0.966): of the kept EMA's val BCE gain of 0.0094,
     0.0070 is ranking and 0.0023 calibration. Kept EMA - E003's DN +0.00832, above the DN in all 93 slices (+0.0054 to
     +0.0147, most where the DN is weakest, r -0.76) and at every background efficiency read (+0.0084 signal efficiency
     at 1e-3); the final weights are below the DN without a b-tagged jet (-0.0134) and at background efficiency 1e-3
     (-0.0091), and level with it in the top deciles of m_wwbb, m_wbb, the missing energy and lepton pT. The DN is the
     better calibrated (ECE 0.0034, slope 0.985).

Run directories are only read; nothing is written there; no test file is opened and no test row is read.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "3")  # before numpy and torch: q007 trains on the GPU

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.special import expit  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import i002_confirm_diagnosis as cd  # noqa: E402
import i002_screen_diagnosis as sdg  # noqa: E402
from q006_checkpoints import ece, logits_of, model_from  # noqa: E402

from labmind.config import load_yaml  # noqa: E402
from labmind.metrics import background_rejection_at, log_loss, roc_auc, signal_efficiency_at  # noqa: E402
from labmind.stats import delong_test, welch_test  # noqa: E402

from higgs.data import FEATURE_NAMES, PAPER_RANGES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = {  # record: (run group, seeds)
    "E022": ("i002-final/e436bf34ef", (4, 5, 6, 7, 8)),
    "E019": ("i002-wd2e-2-120ep/e436bf34ef", (1, 2, 3)),
    "E014": ("i002-wd2e-2/87a97516e5", (1, 2, 3)),
    "E021": ("i002-wd2e-2-symmetry/5d777b19e9", (1, 2, 3)),
    "DN": ("baldi2014-dn-all-published/21642f2c1e", (1, 2, 3, 4, 5)),
}
# the confirm script's helpers address runs by record; E022 has the same training hash as E019, in its own folder
cd.ARMS.setdefault("E022", ("wd 2e-2, 120 epochs, seeds 4-8 (I002's final model)", RUNS["E022"][0], 2e-2, 120))
S22 = RUNS["E022"][1]
SDN = RUNS["DN"][1]
WD2_120 = [("E019", s) for s in RUNS["E019"][1]] + [("E022", s) for s in S22]
WD2_40 = [("E014", s) for s in RUNS["E014"][1]] + [("E021", s) for s in RUNS["E021"][1]]
PEAK_LR = cd.PEAK_LR  # 4e-3
N_VAL = cd.N_VAL
N_ROWS_LAYERS = 20_000
SCORE_FILES = {"final": "val_scores.npz", "kept": "val@ema1_best_scores.npz"}
JSON_FILES = {"final": "val.json", "kept": "val@ema1_best.json"}
CKPT = {"final": "last", "kept": "ema1_best"}
MODELS = {"final": [("E022", s, "final") for s in S22], "kept": [("E022", s, "kept") for s in S22],
          "DN": [("DN", s, "final") for s in SDN]}
LABEL = {"final": "E022 final weights", "kept": "E022 kept EMA", "DN": "E003 DN"}


def rdir(rec: str, s: int) -> Path:
    return ROOT / "runs" / f"{RUNS[rec][0]}-s{s}"


def rid(rec: str, s: int) -> str:
    return f"{RUNS[rec][0]}-s{s}"


def val_file(d: Path, name: str) -> Path:
    """A run's validation file; anything else in eval/ is refused, so no test file is ever opened."""
    if not name.startswith("val"):
        raise ValueError(f"refused to open eval/{name}: validation files only")
    return d / "eval" / name


def msd(v) -> tuple[float, float]:
    v = np.asarray(v, dtype=np.float64)
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else float("nan")


def paired(diffs) -> dict:
    """Mean, SD and paired t 95% interval of per-seed differences."""
    d = np.asarray(diffs, dtype=np.float64)
    m, sd = msd(d)
    h = float(stats.t.ppf(0.975, len(d) - 1)) * sd / math.sqrt(len(d))
    return {"diffs": d.tolist(), "mean": m, "sd": sd, "lo": m - h, "hi": m + h,
            "p": float(stats.ttest_1samp(d, 0.0).pvalue)}


def welch_ci(a, b) -> dict:
    """Welch's t of mean(b) - mean(a), two-sided, with its 95% interval (labmind.stats.welch_test)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    w = welch_test(a.mean(), a.std(ddof=1), len(a), b.mean(), b.std(ddof=1), len(b))
    h = float(stats.t.ppf(0.975, w["df"])) * w["se"]
    return {**w, "lo": w["diff"] - h, "hi": w["diff"] + h}


_SC: dict[tuple, np.ndarray] = {}


def scores(rec: str, s: int, which: str) -> np.ndarray:
    """Stored validation probabilities (float32 -> float64); their labels must equal the paper protocol's."""
    key = (rec, s, which)
    if key not in _SC:
        z = np.load(val_file(rdir(rec, s), SCORE_FILES[which]))
        assert z["score"].shape == (N_VAL,), f"{rid(rec, s)} {which}: {z['score'].shape}"
        assert np.array_equal(z["y"].astype(np.float64), cd.val_data()[1]), f"{rid(rec, s)} {which}: labels differ"
        _SC[key] = z["score"].astype(np.float64)
    return _SC[key]


def per_event_bce(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Per-event BCE of stored probabilities clipped to [1e-7, 1 - 1e-7], as labmind.metrics.log_loss."""
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p) - np.log1p(-p)


def ema_series(R: dict, key: str) -> tuple[np.ndarray, np.ndarray]:
    e = R["ema"][key]
    ep = np.array(sorted(e))
    return ep, np.array([e[k] for k in ep])


# ---------------------------------------------------------------- 0. inputs, alignment, health, spot checks
def section0(out: dict) -> None:
    print("0. Inputs and row alignment; run health and E022's no-verdict conditions; spot checks of the readout")
    man = json.loads((ROOT / "data/processed/manifest.json").read_text())
    a, b = PAPER_RANGES["val"]
    X, y = cd.val_data()  # higgs.data.load_split, paper protocol, all features
    y_file = np.asarray(np.load(ROOT / "data/processed/y.npy", mmap_mode="r")[a:b]).astype(np.float64)
    assert np.array_equal(y, y_file) and X.shape == (N_VAL, 28)
    out["inputs"] = {"rows": man["rows"], "source_sha256": man["source_sha256"], "val_rows": [a, b],
                     "val_signal_fraction": float(y.mean())}
    print(f"   data/processed/manifest.json: {man['rows']:,} rows, {len(man['features'])} features, source sha256 "
          f"{man['source_sha256'][:16]}...; paper protocol validation rows [{a:,}, {b:,}) in file order, "
          f"{b - a:,} rows, signal fraction {y.mean():.6f}. higgs.train and higgs.evaluate store y and the score in this "
          "row order (eval/<name>_scores.npz).")
    print("| run | scores | config data | labels = y.npy | AUC from stored scores - json AUC | distinct scores | "
          "CPU recompute on 20,000 rows: max |dp| | AUC (4 decimals) |")
    print("|---|---|---|---|---|---|---|---|")
    out["alignment"] = {}
    for kind, items in MODELS.items():
        for rec, s, which in items:
            d = rdir(rec, s)
            dc = load_yaml(d / "config.yaml")["data"]
            ok_cfg = dc.get("protocol") == "paper" and dc.get("features") == "all" and not dc.get("val_limit")
            assert ok_cfg, f"{rid(rec, s)}: data config {dc}"
            sc = scores(rec, s, which)
            js = json.loads(val_file(d, JSON_FILES[which]).read_text())
            assert js.get("n") == N_VAL and js.get("split", "val") == "val"
            auc = roc_auc(y, sc)
            saved = torch.load(d / "checkpoints" / f"{CKPT[which]}.pt", map_location="cpu", weights_only=True)
            z = logits_of(model_from(d, saved["model"], "cpu"), X[:N_ROWS_LAYERS], "cpu")
            dp = float(np.abs(expit(z) - sc[:N_ROWS_LAYERS]).max())
            n_distinct = int(np.unique(sc).size)
            rec_ = {"auc_stored": auc, "auc_json": float(js["auc"]), "distinct": n_distinct, "cpu_max_dp": dp,
                    "loss_json": float(js["loss"]), "logloss_stored": log_loss(y, sc)}
            out["alignment"][f"{rid(rec, s)} {which}"] = rec_
            assert abs(auc - js["auc"]) < 1e-9 and dp < 1e-4 and n_distinct > 1
            print(f"| `{rid(rec, s)}` | {SCORE_FILES[which]} | paper, all, no limit | yes | {auc - js['auc']:+.1e} | "
                  f"{n_distinct:,} | {dp:.1e} | {auc:.4f} |")
    print("   The stored log-loss (float32 probabilities clipped to [1e-7, 1 - 1e-7], so a logit beyond +-16.1 loses its "
          "excess) against the json 'loss' (from logits): "
          + ", ".join(f"{k.split('/')[-1]} {v['logloss_stored'] - v['loss_json']:+.1e}" for k, v in out["alignment"].items()))

    print("   E022 run health (status.json, metrics.jsonl events, stdout.log) and the no-verdict conditions")
    out["health"] = {}
    for s in S22:
        d = rdir("E022", s)
        st = json.loads((d / "status.json").read_text())
        sm = json.loads((d / "summary.json").read_text())
        ev = [json.loads(ln) for ln in open(d / "metrics.jsonl") if '"kind":"event"' in ln]
        log = (d / "stdout.log").read_text().splitlines()
        other = [ln for ln in log if not ln.startswith("[higgs] epoch") and ln.strip()]
        bad = [ln for ln in log if any(w in ln.lower() for w in ("nan", "diverg", "error", "traceback", "resum"))]
        rec_ = {"state": st["state"], "reason": st.get("reason"), "resumes": st.get("resumes"),
                "events": [f"{e['event']}@{e['epoch']}" for e in ev], "es_trigger_epoch": sm["es_trigger"]["epoch"],
                "active_h": st["active_seconds"] / 3600, "suspicious_log_lines": bad}
        out["health"][rid("E022", s)] = rec_
        print(f"   s{s}: {st['state']}, stop reason {st.get('reason')}, resumes {st.get('resumes')}, events "
              f"{', '.join(rec_['events'])}, active {rec_['active_h']:.2f} h; log lines with nan/diverg/error/traceback/"
              f"resum: {len(bad)}; other log lines: " + " || ".join(ln[:110] for ln in other[1:]))
    nv = []
    for s in S22:
        for which in ("final", "kept"):
            r = out["alignment"][f"{rid('E022', s)} {which}"]
            nv.append(r["distinct"] == 1 or f"{r['auc_json']:.4f}" == "0.5000")
    nv += [out["health"][rid("E022", s)]["state"] != "completed" for s in S22]
    out["no_verdict"] = bool(any(nv))
    al = [out["alignment"][f"{rid('E022', s)} {w}"] for s in S22 for w in ("final", "kept")]
    print(f"   no-verdict conditions met by any E022 run: {'yes' if any(nv) else 'no'} (states: "
          + ", ".join(out["health"][rid("E022", s)]["state"] for s in S22) + "; final weights and kept EMA give "
          f"{min(r['distinct'] for r in al):,}-{max(r['distinct'] for r in al):,} distinct scores and val AUC "
          f"{min(r['auc_json'] for r in al):.4f}-{max(r['auc_json'] for r in al):.4f})")

    # spot checks, recomputed from the raw files (no code from the readout), against the readout's printed values
    print("   Spot checks of the registered readout (its printed value | recomputed here from the raw files)")
    chk = []

    def check(what: str, printed: str, value: float, fmt: str) -> None:
        got = format(value, fmt)
        chk.append({"what": what, "printed": printed, "recomputed": got, "match": got == printed})
        print(f"   {what}: readout {printed} | raw files {got} -> {'match' if got == printed else 'MISMATCH'}")

    d7 = rdir("E022", 7)
    f7 = json.loads(val_file(d7, "val.json").read_text())["auc"]
    k7 = json.loads(val_file(d7, "val@ema1_best.json").read_text())["auc"]
    check("rule 4, seed 7, kept EMA - final val AUC (eval/val@ema1_best.json - eval/val.json)", "+0.00106", k7 - f7,
          "+.5f")
    check("   the same from the stored score files (roc_auc on the 500,000 validation rows)", "+0.00106",
          roc_auc(y, scores("E022", 7, "kept")) - roc_auc(y, scores("E022", 7, "final")), "+.5f")
    R5 = cd.read(rdir("E022", 5))
    ep, au = ema_series(R5, "auc_ema1")
    _, lo = ema_series(R5, "loss_ema1")
    ipk, ilo = int(np.argmax(au)), int(np.argmin(lo))
    fin5 = json.loads(val_file(rdir("E022", 5), "val@ema1.json").read_text())
    check("rule 3, seed 5, peak EMA-1 val AUC (metrics.jsonl auc_ema1, epochs 1-120)", "0.89251", au[ipk], ".5f")
    check("   its epoch", "88", float(ep[ipk]), ".0f")
    check("rule 3, seed 5, lowest EMA-1 val BCE (loss_ema1)", "0.41021", lo[ilo], ".5f")
    check("   its epoch", "87", float(ep[ilo]), ".0f")
    check("rule 3, seed 5, final EMA-1 val BCE - lowest (eval/val@ema1.json 'loss')", "+0.01315",
          fin5["loss"] - lo[ilo], "+.5f")
    bce22 = [json.loads(val_file(rdir("E022", s), "val.json").read_text())["loss"] for s in S22]
    check("rule 1, seed 6, final val BCE (eval/val.json 'loss')", "0.42061", bce22[S22.index(6)], ".5f")
    check("rule 1, five-seed mean final val BCE", "0.42154", float(np.mean(bce22)), ".5f")
    e011 = [json.loads(val_file(ROOT / f"runs/i002-control/427d380b5e-s{s}", "val.json").read_text())["loss"]
            for s in (1, 2, 3)]
    check("rule 1, E011's mean - 2 SD (eval/val.json of i002-control/427d380b5e-s1..s3)", "0.44739",
          msd(e011)[0] - 2 * msd(e011)[1], ".5f")
    e014 = [json.loads(val_file(rdir("E014", s), "val.json").read_text())["loss"] for s in (1, 2, 3)]
    w = stats.ttest_ind(bce22, e014, equal_var=False)
    check("rule 2, Welch two-sided p, five final val BCEs against E014's three (scipy)", "0.00134", float(w.pvalue), ".5f")
    check("rule 2, the difference of means", "-0.00470", float(np.mean(bce22) - np.mean(e014)), "+.5f")
    # seed 7's optimism: an independent quartic least-squares fit (numpy.polyfit on centred epochs, not the readout's
    # numpy.polynomial.Polynomial.fit), its maximum on a 0.01-epoch grid over [61, 120]
    R7 = cd.read(d7)
    ep7, au7 = ema_series(R7, "auc_ema1")
    win = (ep7 >= 61) & (ep7 <= 120)
    c = np.polyfit(ep7[win] - 90.5, au7[win], 4)
    grid = np.arange(6100, 12001) / 100.0
    fit = np.polyval(c, grid - 90.5)
    check("rule 4 optimism, seed 7 (raw maximum - quartic-fit maximum)", "+0.000080", float(au7.max() - fit.max()),
          "+.6f")
    out["spot_checks"] = chk
    print(f"   {sum(c_['match'] for c_ in chk)} of {len(chk)} spot checks match at the readout's printed precision")


# ---------------------------------------------------------------- 1. seed 7's collapse in I003's measures
def collapse_measures(R: dict) -> dict:
    """I003's measures, as i002_confirm_diagnosis.py section 3a, plus the EMA readouts and the cross-epoch rises."""
    rises = cd.within_epoch_rises(R)
    spikes = [(int(R["tr_epoch"][i + 1]), float(rises[i]), float(R["tr_lr"][i + 1] / PEAK_LR))
              for i in np.where(rises > 0.05)[0]]
    high = [(int(R["tr_epoch"][i]), float(R["tr_loss"][i])) for i in np.where(R["tr_loss"] >= 0.68)[0]
            if R["tr_epoch"][i] > 1]
    low_auc = [int(e) for e, v in zip(R["epoch"], R["auc"]) if v < 0.6]
    ema_low = {k: sorted(int(e) for e, v in R["ema"][f"auc_{k}"].items() if v < 0.6) for k in ("ema1", "ema5")}
    across = np.where(R["tr_epoch"][1:] != R["tr_epoch"][:-1], np.diff(R["tr_loss"]), np.nan)
    cross = [(int(R["tr_epoch"][i + 1]), float(across[i]), float(R["tr_lr"][i + 1] / PEAK_LR))
             for i in np.where(across > 0.05)[0]]
    j005 = [(int(R["tr_epoch"][j + 1]), float(rises[j]), float(R["tr_lr"][j + 1] / PEAK_LR))
            for j in np.where(rises > 0.005)[0]]
    imax = int(np.nanargmax(rises))
    drops = [(int(R["epoch"][i]), float(R["auc"][i] - R["auc"][i - 1]), float(R["auc"][i]))
             for i in range(1, len(R["auc"])) if R["auc"][i] - R["auc"][i - 1] < -0.01]
    return {"low_auc_epochs": low_auc, "min_auc": float(R["auc"].min()), "ema_below_06": ema_low, "auc_drops": drops,
            "n_ema_readouts": len(R["ema"]["auc_ema1"]), "records_ge_068": high,
            "largest_rise": float(rises[imax]), "largest_rise_epoch": int(R["tr_epoch"][imax + 1]),
            "spikes_gt_005": spikes, "cross_gt_005": cross, "rises_gt_0005": j005}


def section1(out: dict) -> None:
    print("\n1. Seed 7's collapse in I003's measures, beside the other runs at weight decay 2e-2")
    a, _ = PAPER_RANGES["val"]
    Xs = torch.from_numpy(np.array(np.load(ROOT / "data/processed/X.npy", mmap_mode="r")[a:a + N_ROWS_LAYERS],
                                   dtype=np.float32))
    out["collapse"] = {}
    R = {(rec, s): cd.read(rdir(rec, s)) for rec, s in WD2_120 + WD2_40}

    print("   (a) per run (2000-step running training BCE in train mode, 4 records per epoch, the last 1,765 steps of an "
          "epoch unlogged; live val AUC after each epoch; EMA readouts on the full validation split)")
    print("| record | run | epochs | live val AUC < 0.6 (lowest) | EMA-1 / EMA-5 val AUC < 0.6 (readouts) | records >= "
          "0.68 after epoch 1 (epochs) | largest rise within an epoch (epoch) | rises > 0.05 within an epoch (epoch, "
          "rise, lr/peak) | rises > 0.05 across an epoch boundary (epoch, rise, lr/peak) | live val AUC falls by more "
          "than 0.01 in one epoch (epoch, change) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for rec, s in WD2_120 + WD2_40:
        m = collapse_measures(R[(rec, s)])
        out["collapse"][f"{rec} s{s}"] = {"run": rid(rec, s), "measures": m}
        hi_ep = sorted(set(e for e, _ in m["records_ge_068"]))
        print(f"| {rec} | `{rid(rec, s)}` | {int(R[(rec, s)]['epoch'][-1])} | {m['low_auc_epochs'] or '-'} "
              f"({m['min_auc']:.4f}) | {m['ema_below_06']['ema1'] or '-'} / {m['ema_below_06']['ema5'] or '-'} "
              f"({m['n_ema_readouts']}) | {len(m['records_ge_068'])} ({hi_ep or '-'}) | {m['largest_rise']:+.4f} "
              f"({m['largest_rise_epoch']}) | "
              + (", ".join(f"({e}, {r:+.4f}, {f:.2f})" for e, r, f in m["spikes_gt_005"]) or "-") + " | "
              + (", ".join(f"({e}, {r:+.4f}, {f:.2f})" for e, r, f in m["cross_gt_005"]) or "-") + " | "
              + (", ".join(f"({e}, {d:+.4f})" for e, d, _ in m["auc_drops"]) or "-") + " |")
    n_coll = [f"{rec} s{s}" for rec, s in WD2_120 + WD2_40
              if out["collapse"][f"{rec} s{s}"]["measures"]["records_ge_068"]]
    print(f"   runs at weight decay 2e-2 with a record >= 0.68 after epoch 1: {n_coll or 'none'} of "
          f"{len(WD2_120 + WD2_40)} (E014, E019, E021, E022)")

    print("   (b) seed 7, epochs 36-66: lr/peak (end of the epoch) | the epoch's 'train' records | live val AUC / BCE | "
          "EMA-1 val AUC / BCE | EMA-5 val AUC / BCE | other four seeds: live val AUC, EMA-1 val AUC, EMA-5 val AUC "
          "(mean)")
    print("| epoch | lr/peak | running training BCE records | live | EMA-1 | EMA-5 | others live | others EMA-1 | "
          "others EMA-5 |")
    print("|---|---|---|---|---|---|---|---|---|")
    R7 = R[("E022", 7)]
    O = [R[("E022", s)] for s in S22 if s != 7]
    e1a, e1l, e5a, e5l = (R7["ema"][k] for k in ("auc_ema1", "loss_ema1", "auc_ema5", "loss_ema5"))
    tl = {}
    for e in range(36, 67):
        i = e - 1
        recs = R7["tr_loss"][R7["tr_epoch"] == e]
        oa = np.mean([r["auc"][i] for r in O])
        o1 = np.mean([r["ema"]["auc_ema1"][e] for r in O])
        o5 = np.mean([r["ema"]["auc_ema5"][e] for r in O])
        tl[e] = {"lr_frac": float(R7["lr"][i] / PEAK_LR), "train": recs.tolist(), "live": (float(R7["auc"][i]),
                 float(R7["loss"][i])), "ema1": (e1a[e], e1l[e]), "ema5": (e5a[e], e5l[e]), "others_live": float(oa),
                 "others_ema1": float(o1), "others_ema5": float(o5)}
        print(f"| {e} | {R7['lr'][i] / PEAK_LR:.3f} | " + " ".join(f"{x:.4f}" for x in recs)
              + f" | {R7['auc'][i]:.4f} / {R7['loss'][i]:.4f} | {e1a[e]:.4f} / {e1l[e]:.4f} | {e5a[e]:.4f} / "
              f"{e5l[e]:.4f} | {oa:.4f} | {o1:.4f} | {o5:.4f} |")
    out["collapse"]["s7_timeline"] = tl
    print("   (b2) the other falls of the live val AUC by more than 0.01 in one epoch (runs at weight decay 2e-2): live val "
          "AUC at epochs e-1, e, e+1 | EMA-1 val AUC at e-1, e, e+1 (where logged) | lr/peak | 'train' records of epochs "
          "e and e+1")
    out["collapse"]["other_drops"] = []
    for rec, s in WD2_120 + WD2_40:
        if (rec, s) == ("E022", 7):
            continue
        Rr = R[(rec, s)]
        for e, d, _ in out["collapse"][f"{rec} s{s}"]["measures"]["auc_drops"]:
            a3 = [float(Rr["auc"][k - 1]) for k in (e - 1, e, e + 1)]
            e1 = [Rr["ema"]["auc_ema1"].get(k) for k in (e - 1, e, e + 1)]
            recs = [Rr["tr_loss"][Rr["tr_epoch"] == k].tolist() for k in (e, e + 1)]
            out["collapse"]["other_drops"].append({"run": rid(rec, s), "epoch": e, "change": d, "auc": a3, "ema1": e1,
                                                   "records": recs})
            print(f"   {rec} s{s} epoch {e} ({d:+.4f}): live " + " / ".join(f"{x:.4f}" for x in a3) + " | EMA-1 "
                  + " / ".join(f"{x:.4f}" if x is not None else "-" for x in e1)
                  + f" | lr {Rr['lr'][e - 1] / PEAK_LR:.3f} | records e{e} " + " ".join(f"{x:.4f}" for x in recs[0])
                  + f"; e{e + 1} " + " ".join(f"{x:.4f}" for x in recs[1]))

    print("   (c) collapse timing by i002_screen_diagnosis.py `collapse_timing` (consecutive records, across epoch "
          "boundaries too; the jump is the first record above 0.60 after the first below 0.52), each other E022 seed "
          "as the noise reference over the same records")
    d7 = rdir("E022", 7)
    tims = {s: sdg.collapse_timing(d7, rdir("E022", s)) for s in S22 if s != 7}
    t = tims[4]
    i_jump = int(np.where(R7["tr_step"] == t["jump_step"])[0][0])
    jump_rise = float(R7["tr_loss"][i_jump] - R7["tr_loss"][i_jump - 1])
    pre = {"live": (float(R7["auc"][:40].max()), int(R7["auc"][:40].argmax()) + 1)}
    for k in ("auc_ema1", "auc_ema5"):
        ep, v = ema_series(R7, k)
        msk = ep <= 40
        pre[k] = (float(v[msk].max()), int(ep[msk][v[msk].argmax()]))
    print(f"   running-loss minimum before the jump {t['min_loss']:.4f} (step {t['min_step']:,}, epoch {t['min_epoch']}, "
          f"lr {t['min_lr_frac']:.2f} of the peak); the record before the jump {t['pre_jump_loss']:.4f}, "
          f"{t['rise_from_min']:+.4f} above the minimum ({t['records_min_to_jump']} records); largest rise between two "
          f"records before the jump {t['largest_rise']:+.4f} (step {t['largest_rise_step']:,}, epoch "
          f"{t['largest_rise_epoch']}); the jump: step {t['jump_step']:,} (epoch {t['jump_epoch']}), running BCE "
          f"{t['jump_loss']:.4f}, lr {t['jump_lr_frac']:.3f} of the peak, {jump_rise:+.4f} from the record before it "
          f"(step {int(R7['tr_step'][i_jump - 1]):,}, the last logged step of epoch {int(R7['tr_epoch'][i_jump - 1])}; "
          f"3,765 steps apart); first epoch with val AUC < 0.51: {t['first_dead_epoch']}")
    print("   noise reference, the largest rise between consecutive records over the same records (first record below "
          "0.52 to the jump) in the other seeds: " + ", ".join(f"s{s} {tims[s]['ctrl_largest_rise']:+.4f}" for s in tims)
          + "; their running BCE at the jump's step: " + ", ".join(f"s{s} {tims[s]['ctrl_loss_at_jump']:.4f}"
                                                                   for s in tims))
    rec_ = {}
    for name, cur, base, higher in (("live val AUC", R7["auc"], pre["live"][0], True),
                                    ("EMA-1 val AUC", None, pre["auc_ema1"][0], True),
                                    ("EMA-5 val AUC", None, pre["auc_ema5"][0], True)):
        if cur is None:
            key = "auc_ema1" if name.startswith("EMA-1") else "auc_ema5"
            ep, v = ema_series(R7, key)
        else:
            ep, v = R7["epoch"], cur
        after = [(int(e), float(x)) for e, x in zip(ep, v) if e > 41 and x >= base]
        rec_[name] = {"pre_collapse_best": base, "regained_at": after[0][0] if after else None}
    first_below = next((int(R7["tr_epoch"][i]) for i in range(i_jump, len(R7["tr_loss"]))
                        if R7["tr_loss"][i] <= t["min_loss"]), None)
    rec_["running BCE"] = {"pre_collapse_min": t["min_loss"], "regained_at": first_below}
    print("   pre-collapse bests (epochs 1-40) and the first epoch after 41 that reaches them again: "
          f"live val AUC {pre['live'][0]:.4f} (epoch {pre['live'][1]}) -> {rec_['live val AUC']['regained_at']}; EMA-1 "
          f"{pre['auc_ema1'][0]:.4f} ({pre['auc_ema1'][1]}) -> {rec_['EMA-1 val AUC']['regained_at']}; EMA-5 "
          f"{pre['auc_ema5'][0]:.4f} ({pre['auc_ema5'][1]}) -> {rec_['EMA-5 val AUC']['regained_at']}; running "
          f"training BCE {t['min_loss']:.4f} -> epoch {first_below}")
    out["collapse"]["s7_timing"] = {"screen_collapse_timing": {s: {k: v for k, v in tims[s].items() if k != "records"}
                                                               for s in tims},
                                    "jump_rise_across_boundary": jump_rise, "pre_collapse": pre, "recovery": rec_}

    print("   (d) rises of the running training BCE between two records of one epoch (cd.within_epoch_rises; I003's "
          "definition for E019): runs at weight decay 2e-2 and 120 epochs")
    print("| record | run | rises > 0.005 | their epochs | rises > 0.05 (epochs) | largest (epoch, lr/peak) |")
    print("|---|---|---|---|---|---|")
    cnt = {}
    for rec, s in WD2_120:
        m = out["collapse"][f"{rec} s{s}"]["measures"]
        j = m["rises_gt_0005"]
        big = [e for e, r, _ in j if r > 0.05]
        imax = max(j, key=lambda x: x[1]) if j else None
        cnt[f"{rec} s{s}"] = {"n_gt_0005": len(j), "epochs_gt_0005": [e for e, _, _ in j], "n_gt_005": len(big),
                              "largest": m["largest_rise"]}
        print(f"| {rec} | `{rid(rec, s)}` | {len(j)} | {[e for e, _, _ in j] or '-'} | {len(big)} ({big or '-'}) | "
              f"{m['largest_rise']:+.4f} (epoch {m['largest_rise_epoch']}"
              + (f", lr {imax[2]:.2f}" if imax and abs(imax[1] - m['largest_rise']) < 1e-12 else "") + ") |")
    out["collapse"]["rise_counts"] = cnt
    e19 = [cnt[f"E019 s{s}"] for s in (1, 2, 3)]
    eps = [e for c in e19 for e in c["epochs_gt_0005"]]
    print(f"   E019 reproduces I003's text (2, 7 and 4 per seed, at epochs 32-60, largest +0.0184): "
          f"{[c['n_gt_0005'] for c in e19]}, epochs {min(eps)}-{max(eps)}, largest {max(c['largest'] for c in e19):+.4f}")
    e22 = [cnt[f"E022 s{s}"] for s in S22]
    eps22 = [e for c in e22 for e in c["epochs_gt_0005"]]
    print(f"   E022: {[c['n_gt_0005'] for c in e22]} rises > 0.005 per seed (s4-s8), at epochs {min(eps22)}-{max(eps22)}; "
          f"rises > 0.05: {[c['n_gt_005'] for c in e22]}; largest per seed "
          + ", ".join(f"{c['largest']:+.4f}" for c in e22))

    print("   (e) hidden layers 1-5 on the first 20,000 validation rows (i002_screen_diagnosis.py `layer_stats`, eval mode): "
          "dead % (largest pre-activation < -10) / constant % (output SD < 1e-6); largest pre-activation; median "
          "|pre-activation|; logit SD; total weight norm")
    out["collapse"]["layers"] = {}
    todo = [(rec, s, "last") for rec, s in WD2_120] + [("E022", s, "ema1_best") for s in S22] + \
           [("E022", 7, "es_trigger"), ("E022", 7, "best")]
    for rec, s, ck in todo:
        L = sdg.layer_stats(rdir(rec, s), ck, Xs)
        out["collapse"]["layers"][f"{rec} s{s} {ck}"] = L
        print(f"   {rec} s{s} {ck:10s} (epoch {int(L['epoch']):3d}): dead/const % "
              + " ".join(f"{100 * x['dead']:.0f}/{100 * x['flat']:.0f}" for x in L["layers"])
              + " | max pre " + " ".join(f"{x['pre_max']:+.1f}" for x in L["layers"])
              + " | med |pre| " + " ".join(f"{x['med_abs_pre']:.2f}" for x in L["layers"])
              + f" | logit SD {L['logit_sd']:.3f} | weight norm {L['weight_norm_total']:.1f}")
    print("   AdamW at last.pt: median sqrt(exp_avg_sq) per weight matrix (cd.adam_sqrt_v)")
    out["collapse"]["adam"] = {}
    for rec, s in WD2_120:
        v = cd.adam_sqrt_v(rec, s)
        out["collapse"]["adam"][f"{rec} s{s}"] = v
        print(f"   {rec} s{s}: " + ", ".join(f"{cd.short(k)} {x:.2e}" for k, x in v.items()))

    print("   AdamW at last.pt, share of entries with sqrt(exp_avg_sq) > 1e-8 per weight matrix (i002_screen_diagnosis.py "
          "`adam_v`)")
    out["collapse"]["adam_share"] = {}
    for rec, s in WD2_120:
        v = sdg.adam_v(rdir(rec, s))
        sh = {k: x["share_gt_1e-8"] for k, x in v.items() if k.endswith("weight")}
        out["collapse"]["adam_share"][f"{rec} s{s}"] = sh
        print(f"   {rec} s{s}: " + ", ".join(f"{sdg.short(k)} {x:.0%}" for k, x in sh.items()))

    print("   (f) seed 7 minus the mean of seeds 4, 5, 6, 8 (their range in brackets): live val AUC, EMA-1 val AUC, "
          "running training BCE (epoch mean)")
    out["collapse"]["s7_vs_others"] = {}
    for e in (10, 20, 30, 39, 40, 41, 42, 45, 50, 60, 70, 80, 90, 99, 100, 110, 120):
        i = e - 1
        row = {}
        for key, get in (("live", lambda r: r["auc"][i]), ("ema1", lambda r: r["ema"]["auc_ema1"][e]),
                         ("train", lambda r: r["train"][i])):
            o = np.array([get(r) for r in O])
            row[key] = (float(get(R7) - o.mean()), float(o.min()), float(o.max()))
        out["collapse"]["s7_vs_others"][e] = row
        print(f"   epoch {e:3d}: live {row['live'][0]:+.4f} [{row['live'][1]:.4f}-{row['live'][2]:.4f}], EMA-1 "
              f"{row['ema1'][0]:+.4f} [{row['ema1'][1]:.4f}-{row['ema1'][2]:.4f}], running training BCE "
              f"{row['train'][0]:+.4f} [{row['train'][1]:.4f}-{row['train'][2]:.4f}]")
    om = np.mean([[r["ema"]["auc_ema1"][e] for e in range(1, 121)] for r in O], axis=0)
    lag = {}
    for e in (45, 50, 60, 70, 80, 90, 99, 110, 120):
        v = R7["ema"]["auc_ema1"][e]
        first = next((k + 1 for k in range(120) if om[k] >= v), None)
        lag[e] = first
    out["collapse"]["s7_ema1_lag"] = lag
    print("   seed 7's EMA-1 val AUC at epoch e, and the first epoch at which the mean EMA-1 of the other four seeds "
          "reached it (a gap that widens with e points to a lower ceiling, not a fixed delay): "
          + ", ".join(f"e{e} {R7['ema']['auc_ema1'][e]:.4f} -> {f if f else 'never'}" for e, f in lag.items()))
    best = {s: json.loads((rdir("E022", s) / "summary.json").read_text())["ema"]["best"]["ema1"] for s in S22}
    print("   EMA-1 at its best (summary.json ema.best.ema1): " + ", ".join(
        f"s{s} {b['auc']:.5f} at epoch {b['epoch']}" for s, b in best.items())
          + f"; seed 7 minus the mean of the other four {best[7]['auc'] - np.mean([best[s]['auc'] for s in S22 if s != 7]):+.5f}"
          + f"; five-seed SD {msd([b['auc'] for b in best.values()])[1]:.5f}, without seed 7 "
          f"{msd([best[s]['auc'] for s in S22 if s != 7])[1]:.5f}")
    gap = {s: float(best[s]["auc"] - R[("E022", s)]["auc"][best[s]["epoch"] - 1]) for s in S22}
    trig = {s: json.loads((rdir("E022", s) / "summary.json").read_text())["es_trigger"]["epoch"] for s in S22}
    low = {s: int(R[("E022", s)]["loss"].argmin()) + 1 for s in S22}
    out["collapse"]["ema1_best_minus_live"] = gap
    out["collapse"]["es_trigger_vs_live_min"] = {s: (trig[s], low[s]) for s in S22}
    print("   EMA-1 at its best minus the live weights at the same epoch (val AUC): " + ", ".join(
        f"s{s} {g:+.4f}" for s, g in gap.items()) + "; first patience-10 signal on val BCE (summary.json es_trigger) "
          "against the live weights' lowest val BCE: " + ", ".join(f"s{s} {trig[s]} / {low[s]}" for s in S22))

    print("   (g) what holds the dead units dead (hidden layers 3-5, first 20,000 validation rows, eval mode; dead as in "
          "(e)): per layer, dead units whose bias alone is below -10 / dead units; median incoming weight-row norm |w| of "
          "the dead and of the live units; median bias b and median largest weight term max(w.h) of the dead units")
    pg = torch.load(rdir("E022", 7) / "checkpoints/last.pt", map_location="cpu",
                    weights_only=True)["optimizer"]["param_groups"]
    print(f"   AdamW groups in the checkpoint: weight_decay {pg[0]['weight_decay']} on {len(pg[0]['params'])} tensors "
          f"(src/higgs/train.py make_optimizer: the Linear weight matrices), {pg[1]['weight_decay']} on "
          f"{len(pg[1]['params'])} tensors (the biases)")
    out["collapse"]["dead_held"] = {}
    tot = held = 0
    ratio = []
    todo = [("E022", 7, "es_trigger"), ("E022", 7, "ema1_best")] + [(rec, s, "last") for rec, s in WD2_120]
    for rec, s, ck in todo:
        d = rdir(rec, s)
        saved = torch.load(d / "checkpoints" / f"{ck}.pt", map_location="cpu", weights_only=True)
        m = model_from(d, saved["model"], "cpu")
        h, res, txt = Xs, {}, []
        with torch.no_grad():
            for i, blk in enumerate(m.blocks):
                W, b = blk.linear.weight, blk.linear.bias
                wh = h @ W.T
                pre = wh + b
                h = blk.act(pre)
                if i < 2:
                    continue
                dead = pre.max(dim=0).values < -10
                rn = W.norm(dim=1)
                r = {"n": int(dead.numel()), "dead": int(dead.sum()), "bias_below_m10": int(((b < -10) & dead).sum()),
                     "w_live": float(rn[~dead].median())}
                if dead.any():
                    r.update(w_dead=float(rn[dead].median()), b_dead=float(b[dead].median()),
                             whmax_dead=float(wh.max(dim=0).values[dead].median()))
                    txt.append(f"L{i + 1} {r['bias_below_m10']}/{r['dead']}, |w| {r['w_dead']:.3f} vs {r['w_live']:.2f}, "
                               f"b {r['b_dead']:+.1f}, max(w.h) {r['whmax_dead']:+.2f}")
                    if ck == "last":
                        tot += r["dead"]
                        held += r["bias_below_m10"]
                        ratio.append(r["w_live"] / r["w_dead"])
                else:
                    txt.append(f"L{i + 1} 0/0, live |w| {r['w_live']:.2f}")
                res[f"L{i + 1}"] = r
        out["collapse"]["dead_held"][f"{rec} s{s} {ck}"] = res
        ep = saved.get("epoch") if ck != "last" else saved["state"]["epoch"]  # as sdg.layer_stats
        print(f"   {rec} s{s} {ck:10s} (epoch {int(ep):3d}): " + "; ".join(txt))
    out["collapse"]["dead_held_summary"] = {"dead_last": tot, "bias_below_m10_last": held,
                                            "live_over_dead_norm": (min(ratio), max(ratio))}
    sets = {}
    for ck in ("es_trigger", "last"):  # two sets of live weights of one run: the same unit indices
        d = rdir("E022", 7)
        saved = torch.load(d / "checkpoints" / f"{ck}.pt", map_location="cpu", weights_only=True)
        m = model_from(d, saved["model"], "cpu")
        h, sets[ck] = Xs, []
        with torch.no_grad():
            for blk in m.blocks:
                pre = blk.linear(h)
                h = blk.act(pre)
                sets[ck].append(((pre.max(dim=0).values < -10).numpy(), blk.linear.bias.numpy().copy()))
    txt, res = [], {}
    for i in range(2, 5):
        (d0, b0), (d1, b1) = sets["es_trigger"][i], sets["last"][i]
        back = d0 & ~d1
        res[f"L{i + 1}"] = {"dead_49": int(d0.sum()), "dead_120": int(d1.sum()), "stayed": int((d0 & d1).sum()),
                            "back": int(back.sum()), "new": int((~d0 & d1).sum()),
                            "back_bias": (float(np.median(b0[back])), float(np.median(b1[back]))) if back.any() else None}
        r = res[f"L{i + 1}"]
        txt.append(f"L{i + 1} {r['dead_49']} -> {r['dead_120']}: {r['stayed']} stay dead, {r['back']} back above -10"
                   + (f" (median bias {r['back_bias'][0]:+.1f} -> {r['back_bias'][1]:+.1f})" if back.any() else "")
                   + f", {r['new']} newly dead")
    out["collapse"]["s7_dead_49_to_120"] = res
    print("   seed 7, dead units at es_trigger.pt (epoch 49) and last.pt (epoch 120), unit by unit: " + "; ".join(txt))
    print(f"   at last.pt in the eight runs: {held} of {tot} dead units in layers 3-5 have a bias below -10, so their bias "
          f"alone keeps them dead; the live units' median incoming weight norm is {min(ratio):.0f}-{max(ratio):.0f}x the "
          "dead units' (decoupled decay shrinks the weights of a unit that gets no gradient, and is not applied to its "
          "bias)")


# ---------------------------------------------------------------- 2. where the models fail
def section2(out: dict) -> None:
    print("\n2. Where the models fail: the kept EMA against the final weights (E022, paired by seed) and against E003's "
          "DN (unpaired, five seeds each); stored validation scores")
    X, y = cd.val_data()
    P = {k: [scores(rec, s, w) for rec, s, w in items] for k, items in MODELS.items()}
    L = {k: [per_event_bce(y, p) for p in v] for k, v in P.items()}
    out["fail"] = {}

    print("   (a) overall: val AUC and log-loss (stored probabilities) per seed; kept - final with a paired DeLong test")
    ov = {"final": [], "kept": [], "DN": []}
    for k in ov:
        for p, l_ in zip(P[k], L[k]):
            ov[k].append({"auc": roc_auc(y, p), "bce": float(l_.mean())})
    dl = [delong_test(y, P["final"][i], P["kept"][i]) for i in range(5)]
    for i, s in enumerate(S22):
        print(f"   s{s}: final {ov['final'][i]['auc']:.5f} / {ov['final'][i]['bce']:.5f}, kept {ov['kept'][i]['auc']:.5f} / "
              f"{ov['kept'][i]['bce']:.5f} (val AUC / BCE); kept - final {dl[i]['diff']:+.5f} (DeLong SE "
              f"{dl[i]['se']:.5f}, z {dl[i]['z']:+.1f}, p {dl[i]['p']:.1g}), BCE "
              f"{ov['kept'][i]['bce'] - ov['final'][i]['bce']:+.5f}")
    print("   DN s1-s5: " + ", ".join(f"{r['auc']:.5f} / {r['bce']:.5f}" for r in ov["DN"]))
    pk = paired([dl[i]["diff"] for i in range(5)])
    wk = welch_ci([r["auc"] for r in ov["DN"]], [r["auc"] for r in ov["kept"]])
    wf = welch_ci([r["auc"] for r in ov["DN"]], [r["auc"] for r in ov["final"]])
    print(f"   kept - final val AUC {pk['mean']:+.5f} +- {pk['sd']:.5f} (paired t 95% [{pk['lo']:+.5f}, {pk['hi']:+.5f}]); "
          f"kept - DN {wk['diff']:+.5f} [{wk['lo']:+.5f}, {wk['hi']:+.5f}] (Welch p {wk['p']:.1g}); final - DN "
          f"{wf['diff']:+.5f} [{wf['lo']:+.5f}, {wf['hi']:+.5f}] (p {wf['p']:.1g})")
    out["fail"]["overall"] = {"per_model": ov, "delong_kept_vs_final": dl, "kept_minus_final": pk,
                              "kept_minus_dn": wk, "final_minus_dn": wf}

    # ---------- (b) slices
    sl = cd.slices()
    rows = []
    for name, idx in sl.items():
        for b in np.unique(idx):
            m = idx == b
            r = {"slice": name, "bin": int(b), "n": int(m.sum()), "pos": float(y[m].mean())}
            if name != "n_btag":
                f = FEATURE_NAMES.index(name)
                r["range"] = (float(X[m, f].min()), float(X[m, f].max()))
            for k in ("final", "kept", "DN"):
                r[f"auc_{k}"] = [roc_auc(y[m], p[m]) for p in P[k]]
                r[f"bce_{k}"] = [float(l_[m].mean()) for l_ in L[k]]
            t = [delong_test(y[m], P["final"][i][m], P["kept"][i][m]) for i in range(5)]
            r["kf"] = [x["diff"] for x in t]
            r["kf_se"] = [x["se"] for x in t]
            r["kf_z"] = [x["z"] for x in t]
            r["kd"] = welch_ci(r["auc_DN"], r["auc_kept"])
            r["fd"] = welch_ci(r["auc_DN"], r["auc_final"])
            rows.append(r)
    out["fail"]["slices"] = rows

    def lab(r: dict) -> str:
        return f"{r['bin'] + 1} ({r['range'][0]:.3g}-{r['range'][1]:.3g})" if "range" in r else f"{r['bin']}"

    print(f"   (b) val AUC in {len(rows)} slices (deciles of each variable on validation; b-tagged jets 0, 1, 2): final "
          "AUC (mean of 5 seeds); kept - final, mean of the 5 seed pairs (min / max), seeds above 0, mean paired DeLong "
          "z; kept - final val BCE; DN AUC (mean of 5); kept - DN with its Welch 95% interval; final - DN")
    print("| slice | bin (range) | n | signal | final AUC | kept - final (min / max) | seeds > 0 | mean z | kept - final "
          "BCE | DN AUC | kept - DN [95%] | final - DN |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        d = np.array(r["kf"])
        print(f"| {r['slice']} | {lab(r)} | {r['n']} | {r['pos']:.3f} | {np.mean(r['auc_final']):.4f} | {d.mean():+.4f} "
              f"({d.min():+.4f} / {d.max():+.4f}) | {(d > 0).sum()} | {np.mean(r['kf_z']):+.1f} | "
              f"{np.mean(np.array(r['bce_kept']) - np.array(r['bce_final'])):+.4f} | {np.mean(r['auc_DN']):.4f} | "
              f"{r['kd']['diff']:+.4f} [{r['kd']['lo']:+.4f}, {r['kd']['hi']:+.4f}] | {r['fd']['diff']:+.4f} |")
    kf = np.array([np.mean(r["kf"]) for r in rows])
    kd = np.array([r["kd"]["diff"] for r in rows])
    fd = np.array([r["fd"]["diff"] for r in rows])
    fin = np.array([np.mean(r["auc_final"]) for r in rows])
    dna = np.array([np.mean(r["auc_DN"]) for r in rows])
    outer = np.array([r["slice"] != "n_btag" and r["bin"] in (0, 9) for r in rows])
    inner = np.array([r["slice"] != "n_btag" and r["bin"] not in (0, 9) for r in rows])
    allpos = sum(all(x > 0 for x in r["kf"]) for r in rows)
    kd_pos = sum(r["kd"]["lo"] > 0 for r in rows)
    kd_neg = sum(r["kd"]["hi"] < 0 for r in rows)
    fd_pos = sum(r["fd"]["lo"] > 0 for r in rows)
    fd_neg = sum(r["fd"]["hi"] < 0 for r in rows)
    i0, i1 = int(kf.argmin()), int(kf.argmax())
    j0, j1 = int(kd.argmin()), int(kd.argmax())
    summ = {"kf": {"min": float(kf.min()), "median": float(np.median(kf)), "max": float(kf.max()),
                   "all_seeds_positive": int(allpos), "outer": float(kf[outer].mean()), "inner": float(kf[inner].mean()),
                   "corr_with_final_auc": float(np.corrcoef(kf, fin)[0, 1])},
            "kd": {"min": float(kd.min()), "median": float(np.median(kd)), "max": float(kd.max()), "ci_above_0": kd_pos,
                   "ci_below_0": kd_neg, "outer": float(kd[outer].mean()), "inner": float(kd[inner].mean()),
                   "corr_with_dn_auc": float(np.corrcoef(kd, dna)[0, 1])},
            "fd": {"min": float(fd.min()), "median": float(np.median(fd)), "max": float(fd.max()), "ci_above_0": fd_pos,
                   "ci_below_0": fd_neg}}
    print(f"   kept - final per slice (mean of 5 pairs): {kf.min():+.4f} ({rows[i0]['slice']} bin {lab(rows[i0])}) to "
          f"{kf.max():+.4f} ({rows[i1]['slice']} bin {lab(rows[i1])}), median {np.median(kf):+.4f}; all 5 seeds above 0 "
          f"in {allpos} of {len(rows)} slices; outer deciles (1 and 10) {summ['kf']['outer']:+.4f}, inner (2-9) "
          f"{summ['kf']['inner']:+.4f}; correlation over slices with the final weights' slice AUC "
          f"{summ['kf']['corr_with_final_auc']:+.2f}")
    print(f"   kept - DN per slice: {kd.min():+.4f} ({rows[j0]['slice']} bin {lab(rows[j0])}) to {kd.max():+.4f} "
          f"({rows[j1]['slice']} bin {lab(rows[j1])}), median {np.median(kd):+.4f}; Welch 95% interval above 0 in "
          f"{kd_pos} and below 0 in {kd_neg} of {len(rows)} slices; outer deciles {summ['kd']['outer']:+.4f}, inner "
          f"{summ['kd']['inner']:+.4f}; correlation over slices with the DN's slice AUC {summ['kd']['corr_with_dn_auc']:+.2f}")
    print(f"   final - DN per slice: {fd.min():+.4f} to {fd.max():+.4f}, median {np.median(fd):+.4f}; interval above 0 in "
          f"{fd_pos}, below 0 in {fd_neg}")
    # per variable: decile profiles and Cochran's Q of the paired kept - final differences across the bins, per seed
    print("   per variable, by bin: kept - final (mean of 5 pairs) | kept - DN | Cochran's Q of kept - final across the "
          "bins, per seed (df = bins - 1; p), and summed over seeds")
    het = {}
    for name in sl:
        sel = [r for r in rows if r["slice"] == name]
        qs, ps = [], []
        for i in range(5):
            dd = np.array([r["kf"][i] for r in sel])
            se = np.array([r["kf_se"][i] for r in sel])
            w_ = 1.0 / se ** 2
            mu = float((w_ * dd).sum() / w_.sum())
            q = float((w_ * (dd - mu) ** 2).sum())
            qs.append(q)
            ps.append(float(stats.chi2.sf(q, len(sel) - 1)))
        qsum = float(sum(qs))
        psum = float(stats.chi2.sf(qsum, 5 * (len(sel) - 1)))
        het[name] = {"Q": qs, "p": ps, "Q_sum": qsum, "p_sum": psum, "df": len(sel) - 1}
        print(f"   {name}: kept - final " + " ".join(f"{np.mean(r['kf']):+.4f}" for r in sel) + " | kept - DN "
              + " ".join(f"{r['kd']['diff']:+.4f}" for r in sel) + " | Q " + ", ".join(
                  f"s{s} {q:.1f} (p {p:.2g})" for s, q, p in zip(S22, qs, ps)) + f"; summed {qsum:.1f} (df "
              f"{5 * (len(sel) - 1)}, p {psum:.2g})")
    summ["heterogeneity"] = het
    # does the slice pattern of kept - final repeat across seeds? correlation of the 90 decile gains between seeds
    dec_rows = [r for r in rows if r["slice"] != "n_btag"]
    G = np.array([[r["kf"][i] for r in dec_rows] for i in range(5)])
    cc = [float(np.corrcoef(G[i], G[j])[0, 1]) for i in range(5) for j in range(i + 1, 5)]
    summ["seed_profile_corr"] = cc
    print(f"   correlation between seeds of the kept - final gains over the 90 decile slices (10 seed pairs): "
          f"{min(cc):+.2f} to {max(cc):+.2f}, mean {np.mean(cc):+.2f}")
    out["fail"]["slices_summary"] = summ

    print("   (b2) per seed, slices of the variables named in the request: kept - final val AUC (s4-s8) | kept - DN mean "
          "(each E022 seed's kept EMA minus the DN's five-seed mean)")
    named = [("n_btag", 0), ("n_btag", 1), ("n_btag", 2), ("m_bb", 0), ("m_bb", 4), ("m_bb", 9), ("m_wwbb", 0),
             ("m_wwbb", 4), ("m_wwbb", 9), ("m_jjj", 0), ("m_jjj", 4), ("m_jjj", 9), ("lepton_pt", 0), ("lepton_pt", 4),
             ("lepton_pt", 9)]
    for name, b in named:
        r = next(r_ for r_ in rows if r_["slice"] == name and r_["bin"] == b)
        kdn = np.array(r["auc_kept"]) - np.mean(r["auc_DN"])
        print(f"   {name} {lab(r)}: kept - final " + " ".join(f"{x:+.4f}" for x in r["kf"]) + " | kept - DN mean "
              + " ".join(f"{x:+.4f}" for x in kdn) + f" | final - DN mean "
              + " ".join(f"{x:+.4f}" for x in np.array(r["auc_final"]) - np.mean(r["auc_DN"])))

    # ---------- (c) the score region
    print("   (c) score region: the AUC split by background-efficiency (FPR) band [0, 0.001, 0.01, 0.1, 0.3, 1]; signal "
          "efficiency (TPR) at background efficiency 0.001, 0.01, 0.1, 0.3; background rejection (1 - FPR) at signal "
          "efficiency 0.3, 0.5, 0.7, 0.9; signal fraction among the 0.1%, 1% and 10% highest-scored events")
    edges = (0.0, 0.001, 0.01, 0.1, 0.3, 1.0)
    fprs, tprs, tops = (0.001, 0.01, 0.1, 0.3), (0.3, 0.5, 0.7, 0.9), (0.001, 0.01, 0.1)
    reg = {}
    for k in ("final", "kept", "DN"):
        reg[k] = []
        for p in P[k]:
            order = np.argsort(-p, kind="mergesort")
            reg[k].append({"bands": cd.roc_bands(y, p, edges),
                           "tpr": [signal_efficiency_at(y, p, f) for f in fprs],
                           "rej": [background_rejection_at(y, p, t_) for t_ in tprs],
                           "purity": [float(y[order[:int(q * N_VAL)]].mean()) for q in tops]})
    out["fail"]["region"] = reg
    names = ([f"band {lo}-{hi}" for lo, hi in zip(edges[:-1], edges[1:])] + [f"TPR at FPR {f}" for f in fprs]
             + [f"rejection at TPR {t_}" for t_ in tprs] + [f"purity top {100 * q:g}%" for q in tops])

    def flat(rec: dict) -> list[float]:
        return rec["bands"] + rec["tpr"] + rec["rej"] + rec["purity"]

    V = {k: np.array([flat(r) for r in reg[k]]) for k in reg}
    print("| quantity | final (mean +- SD) | kept (mean +- SD) | DN (mean +- SD) | kept - final per seed (s4-s8) | "
          "kept - final mean [paired 95%] | kept - DN [Welch 95%] | final - DN |")
    print("|---|---|---|---|---|---|---|---|")
    reg_s = {}
    for j, nm in enumerate(names):
        pf = paired(V["kept"][:, j] - V["final"][:, j])
        kd_ = welch_ci(V["DN"][:, j], V["kept"][:, j])
        fd_ = welch_ci(V["DN"][:, j], V["final"][:, j])
        reg_s[nm] = {"kf": pf, "kd": kd_, "fd": fd_}
        fmt = ".5f" if nm.startswith("band") else ".4f"
        print(f"| {nm} | {V['final'][:, j].mean():{fmt}} +- {V['final'][:, j].std(ddof=1):{fmt}} | "
              f"{V['kept'][:, j].mean():{fmt}} +- {V['kept'][:, j].std(ddof=1):{fmt}} | {V['DN'][:, j].mean():{fmt}} +- "
              f"{V['DN'][:, j].std(ddof=1):{fmt}} | " + " ".join(f"{x:+{fmt}}" for x in pf["diffs"])
              + f" | {pf['mean']:+{fmt}} [{pf['lo']:+{fmt}}, {pf['hi']:+{fmt}}] | {kd_['diff']:+{fmt}} "
              f"[{kd_['lo']:+{fmt}}, {kd_['hi']:+{fmt}}] | {fd_['diff']:+{fmt}} |")
    kb = V["kept"][:, :5] - V["final"][:, :5]
    tot = kb.sum(axis=1)
    kdb = V["kept"][:, :5].mean(0) - V["DN"][:, :5].mean(0)
    print("   share of the AUC gain from each FPR band, kept - final, per seed: " + "; ".join(
        f"s{s} " + " ".join(f"{x / t_:.2f}" for x in kb[i]) for i, (s, t_) in enumerate(zip(S22, tot)))
          + "; kept - DN (means): " + " ".join(f"{x / kdb.sum():.2f}" for x in kdb))
    out["fail"]["region_summary"] = {"names": names, "stats": reg_s,
                                     "band_share_kf": (kb / tot[:, None]).tolist(),
                                     "band_share_kd": (kdb / kdb.sum()).tolist()}

    # ---------- (d) calibration
    print("   (d) calibration: ECE (20 equal-count bins, q006_checkpoints.ece), largest |observed - predicted| over the "
          "bins, Platt slope b and intercept a (logit of the stored score), val BCE = ranking part (isotonic, in-sample) "
          "+ calibration part")
    cal = {}
    for k in ("final", "kept", "DN"):
        cal[k] = []
        for p in P[k]:
            z = logit(p)
            edges_q = np.quantile(p, np.linspace(0, 1, 21))
            bi = np.clip(np.searchsorted(edges_q, p, side="right") - 1, 0, 19)
            rel = [(float(p[bi == b].mean()), float(y[bi == b].mean())) for b in range(20)]
            a_, b_, _ = cd.platt(y, z)
            raw = log_loss(y, p)
            iso = cd.isotonic_bce(y, z)
            cal[k].append({"ece": ece(y, p, 20), "max_gap": float(max(abs(o - q) for q, o in rel)), "rel": rel,
                           "platt_a": a_, "platt_b": b_, "bce": raw, "iso": iso, "cal_part": raw - iso})
    out["fail"]["calibration"] = cal
    print("| model | seed | ECE | max gap | Platt b | Platt a | val BCE | isotonic | calibration part |")
    print("|---|---|---|---|---|---|---|---|---|")
    for k, items in MODELS.items():
        for (rec, s, _), c in zip(items, cal[k]):
            print(f"| {LABEL[k]} | s{s} | {c['ece']:.4f} | {c['max_gap']:.4f} | {c['platt_b']:.3f} | {c['platt_a']:+.3f} | "
                  f"{c['bce']:.5f} | {c['iso']:.5f} | {c['cal_part']:.5f} |")
    for key, nm in (("ece", "ECE"), ("platt_b", "Platt b"), ("cal_part", "calibration part"), ("iso", "isotonic BCE")):
        vals = {k: [c[key] for c in cal[k]] for k in cal}
        pf = paired(np.array(vals["kept"]) - np.array(vals["final"]))
        kd_ = welch_ci(vals["DN"], vals["kept"])
        print(f"   {nm}: final {msd(vals['final'])[0]:.5f} +- {msd(vals['final'])[1]:.5f}, kept {msd(vals['kept'])[0]:.5f} "
              f"+- {msd(vals['kept'])[1]:.5f}, DN {msd(vals['DN'])[0]:.5f} +- {msd(vals['DN'])[1]:.5f}; kept - final "
              f"{pf['mean']:+.5f} [{pf['lo']:+.5f}, {pf['hi']:+.5f}]; kept - DN {kd_['diff']:+.5f} [{kd_['lo']:+.5f}, "
              f"{kd_['hi']:+.5f}]")
    print("   reliability, 20 equal-count bins of each model's own score: mean predicted | observed - predicted (mean over "
          "seeds +- SD)")
    print("| bin | final: predicted | final: obs - pred | kept: predicted | kept: obs - pred | DN: predicted | DN: obs - pred |")
    print("|---|---|---|---|---|---|---|")
    for b in range(20):
        cells = []
        for k in ("final", "kept", "DN"):
            pr = np.array([c["rel"][b][0] for c in cal[k]])
            gp = np.array([c["rel"][b][1] - c["rel"][b][0] for c in cal[k]])
            cells += [f"{pr.mean():.4f}", f"{gp.mean():+.4f} +- {gp.std(ddof=1):.4f}"]
        print(f"| {b + 1} | " + " | ".join(cells) + " |")

    # ---------- (e) difficulty axis: deciles of the DN's five-seed mean score
    print("   (e) kept - final by decile of E003's DN five-seed mean score (independent of both E022 checkpoints): val BCE "
          "change (mean of 5 seed pairs, min / max), share of the total BCE change, AUC change within the decile")
    dn = np.mean(P["DN"], axis=0)
    dec = np.clip(np.searchsorted(np.quantile(dn, np.linspace(0, 1, 11)), dn, side="right") - 1, 0, 9)
    tot_b = np.array([L["kept"][i].mean() - L["final"][i].mean() for i in range(5)])
    diff_rows = []
    for b in range(10):
        m = dec == b
        db = np.array([L["kept"][i][m].mean() - L["final"][i][m].mean() for i in range(5)])
        share = db * m.mean() / tot_b
        da = np.array([roc_auc(y[m], P["kept"][i][m]) - roc_auc(y[m], P["final"][i][m]) for i in range(5)])
        diff_rows.append({"bin": b + 1, "pos": float(y[m].mean()), "dbce": db.tolist(), "share": share.tolist(),
                          "dauc": da.tolist()})
        print(f"   DN-score decile {b + 1} (signal fraction {y[m].mean():.3f}): BCE {db.mean():+.5f} ({db.min():+.5f} / "
              f"{db.max():+.5f}), share of the gain {share.mean():.2f} ({share.min():.2f} / {share.max():.2f}); AUC "
              f"within {da.mean():+.4f} ({da.min():+.4f} / {da.max():+.4f})")
    for cls, nm in ((1, "signal"), (0, "background")):
        m = y == cls
        db = np.array([L["kept"][i][m].mean() - L["final"][i][m].mean() for i in range(5)])
        print(f"   {nm}: kept - final val BCE {db.mean():+.5f} (seeds " + ", ".join(f"{x:+.5f}" for x in db) + ")")
    out["fail"]["dn_deciles"] = diff_rows

    # ---------- (f) per-event loss changes across seeds
    print("   (f) per-event loss change kept - final (stored scores): per seed, the net change = mean decrease part + mean "
          "increase part, the share of events whose loss falls, and the share of the decrease part from the 1% of "
          "events with the largest decrease; the correlation of the per-event changes between seeds (10 pairs)")
    D = [L["kept"][i] - L["final"][i] for i in range(5)]
    Rk = [stats.rankdata(d) for d in D]
    pear = [float(np.corrcoef(D[i], D[j])[0, 1]) for i in range(5) for j in range(i + 1, 5)]
    spear = [float(np.corrcoef(Rk[i], Rk[j])[0, 1]) for i in range(5) for j in range(i + 1, 5)]
    ev = []
    for s, d in zip(S22, D):
        down, up = float(d[d < 0].sum() / N_VAL), float(d[d > 0].sum() / N_VAL)
        top1 = float(np.sort(d)[:N_VAL // 100].sum() / N_VAL / down)
        ev.append({"net": float(d.mean()), "down": down, "up": up, "share_down": float((d < 0).mean()), "top1": top1})
        print(f"   s{s}: net {d.mean():+.5f} = {down:+.5f} {up:+.5f}; loss falls on {(d < 0).mean():.1%} of events; the 1% "
              f"largest decreases give {top1:.0%} of the decrease part")
    print(f"   between seeds: Pearson {min(pear):+.3f} to {max(pear):+.3f} (mean {np.mean(pear):+.3f}); Spearman "
          f"{min(spear):+.3f} to {max(spear):+.3f} (mean {np.mean(spear):+.3f})")
    out["fail"]["events"] = {"per_seed": ev, "pearson": pear, "spearman": spear}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--json", help="write the numbers to this file")
    ap.add_argument("--threads", type=int, default=3, help="CPU threads, at most 3 (q007 trains on the GPU)")
    ap.add_argument("--only", default="0,1,2", help="sections to run, comma-separated")
    args = ap.parse_args()
    threads = max(1, min(args.threads, 3))
    only = {int(x) for x in args.only.split(",")}
    torch.set_num_threads(threads)
    out: dict = {}
    with threadpool_limits(threads):
        if 0 in only:
            section0(out)
        if 1 in only:
            section1(out)
        if 2 in only:
            section2(out)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
