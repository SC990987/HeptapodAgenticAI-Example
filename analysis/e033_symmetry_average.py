"""E033: eight-copy symmetry averaging of E028 at evaluation (validation only, CPU).

Experiment record: memory/experiments/E033-eight-copy-symmetry-averaging-of-e028-at.md (hypothesis and decision rule
written 2026-12-17, before any transformed copy of an event was scored by an E028 network).

    python analysis/e033_symmetry_average.py --self-test      # the rule and the averaging on made-up numbers
    OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 nice -n 10 python analysis/e033_symmetry_average.py --threads 3 --json out.json

The eight copies are those of analysis/i002_symmetry_check.py (E017's gate, agenda Next up 2b), made by the same code:
the group of ``higgs.symmetry`` built as ``train.augment.symmetry`` builds it in training (``SymmetryGroup.from_data`` on
the paper protocol's training rows [0, 10M)) and applied with ``SymmetryGroup.apply``. Each of the six azimuthal
columns is rotated by its own half-range with wrap-around inside its own measured range and reflected about its own
centre, each of the five pseudorapidity columns is reflected about its own centre, and the 17 other columns are left
as they are. Element k applies the generators whose bits are set in k: R (rotate all azimuthal angles by pi) 1,
Fphi (reflect all azimuthal angles) 2, Feta (reflect all pseudorapidities) 4.

Networks: E028's five seeds, runs/i003-final/1732524321-s4 ... -s8, at checkpoints/ema1_best.pt (the 1-epoch weight
EMA at its best val AUC, with BatchNorm statistics re-estimated for the averaged weights on 262,144 training rows,
issue I005), loaded on the CPU and read with the statistics stored in the checkpoint.

0. The group: half-periods and centres, against the half-periods i002_symmetry_check.py printed on 2026-12-14, and the
   largest Kolmogorov-Smirnov distance of each transformed copy of the validation rows from the original (i002's
   Gate (1), information here).
1. Checks per checkpoint: every BatchNorm layer's num_batches_tracked equals the re-estimation's batch count
   (bn_reestimate in the payload: 262,144 rows / 1,024 = 256); the payload's epoch and val AUC equal summary.json
   ema.best.ema1; the val AUC of the events as given, on the CPU, equals the stored kept EMA-1 val AUC (summary.json
   ema.best.ema1 and eval/val@ema1_best.json) within 1e-5, on the same events as eval/val@ema1_best_scores.npz, whose
   scores it reproduces (largest |difference| reported).
2. Per seed: val AUC and BCE of the events as given, of each of the seven transformed copies and of the mean
   probability over the eight copies.
3. E033's rule: gain = AUC(mean probability over the eight copies) - AUC(events as given), per seed; on the mean gain
   over the five seeds, >= 0.0003 supported, < 0.0001 refuted, otherwise inconclusive.
4. Reported as well (E033): each single copy's AUC change from the events as given; the five-seed ensemble (mean
   probability of the five seeds, E031: 0.90116) and the mean probability over the five seeds' eight copies each
   (40 predictions per event).
5. Information beyond the record, not part of the rule: the paired DeLong SE of each gain (500,000 events) and of each
   single copy's change (under exact symmetry of the data a transformed copy of the validation rows is another sample
   of the same distribution, so a copy's AUC differs from the original's only by this noise); the gain of the mean of
   two copies (the events as given and one generator's copy); how much one network's eight copies disagree against
   how much the five seeds do (median over events of the SD of the logit, as E031's post hoc); and exact duplicates
   of validation rows among the training rows (byte-identical rows, found by a 64-bit hash and confirmed row by row),
   which a network can have memorized in their original orientation only, with their twins' labels and the groups of
   byte-identical rows within the training rows; and two slices: the AUCs, single-copy changes and gains on the
   validation rows without a training twin, and the AUC of the positives against the duplicated rows alone (added
   2026-12-18 after the rule was applied, when the check found 22,837 duplicated rows).
6. Added 2026-12-18 for E033's rigor review, information only: the standard errors of five-seed means on the shared
   validation rows (DeLong's structural components of each seed and copy, averaged over the seeds before their
   variance is taken: the five networks share the rows, so a t over seeds would understate the error), for each single
   copy's change on all rows and without the duplicated rows, for the three reflections and the four copies with the
   rotation together, for the excess of the positives-against-duplicated-backgrounds AUC over the
   positives-against-other-backgrounds AUC on each copy, and for all rows minus the rows without a training twin,
   split into the part that falls on the copies (tied to the events' orientation) and the part that persists; the
   eight copies on top of each four-seed ensemble; and the mean member and the ensemble with eight copies on all rows
   against the rows without a training twin.

The JSON (--json) holds every number of the printed sections: "rule", "group", "ensemble" and "seeds" as before, and
"section_2" (per seed: each copy's val AUC, BCE, change from the events as given with its paired DeLong SE and z, and
the eight-copy mean and gain), "section_5" (the information of section 5, with the slices per seed) and "section_6".

Validation only: reads training rows [0, 10M) (the group's ranges) and validation rows [10M, 10.5M) of
data/processed, and in each run directory config.yaml, summary.json, checkpoints/ema1_best.pt and
eval/val@ema1_best.json / _scores.npz; every read in a run directory goes through _guard, which refuses a file whose
name contains "test". Writes nothing unless --json is given (never in the run directories).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "3")  # before numpy and torch: the GPU is training q007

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

from labmind.config import load_yaml  # noqa: E402
from labmind.metrics import roc_auc  # noqa: E402
from labmind.stats import delong_test  # noqa: E402

from higgs.data import FEATURE_NAMES, PAPER_RANGES  # noqa: E402
from higgs.ema import batchnorm_layers  # noqa: E402
from higgs.model import build_model  # noqa: E402
from higgs.symmetry import N_ELEMENTS, REFLECT_AZIMUTH, REFLECT_ETA, ROTATE, SymmetryGroup  # noqa: E402
from higgs.train import predict  # noqa: E402
from i002_symmetry_check import bce, copies_report  # noqa: E402  (the gate's KS table and BCE)

RUNS = [f"i003-final/1732524321-s{s}" for s in range(4, 9)]  # E028 (E031 lists the same five)
CHECKPOINT = "ema1_best"
SUPPORT, REFUTE = 3e-4, 1e-4  # E033's rule, on the mean gain over the five seeds
CHECK_TOL = 1e-5  # the events as given against the stored readout (E030's precondition)
E031_ENSEMBLE = 0.901158  # E031, Results: AUC of the mean probability of the five seeds (labmind ensemble: 0.90116)
E031_SEED_LOGIT_SD = 0.260  # E031, post hoc: median over events of the across-seed SD of the logit
I002_HALF_PERIODS = {  # printed by analysis/i002_symmetry_check.py on 2026-12-14 (E017, Setup, Gate)
    "lepton_phi": 1.7428721, "missing_energy_phi": 1.7436002, "jet1_phi": 1.7413455,
    "jet2_phi": 1.7427732, "jet3_phi": 1.7424763, "jet4_phi": 1.7430315}
LABELS = ["as given", "R", "Fphi", "R Fphi", "Feta", "R Feta", "Fphi Feta", "R Fphi Feta"]  # element k, bits R=1 ...
assert (ROTATE, REFLECT_AZIMUTH, REFLECT_ETA) == (1, 2, 4) and N_ELEMENTS == len(LABELS)
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.0f} s] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- the rule (E033)
def decide(gains) -> str:
    """E033's rule on the mean gain over the seeds."""
    g = float(np.mean(np.asarray(gains, dtype=np.float64)))
    if not np.isfinite(g):
        return "inconclusive"
    if g >= SUPPORT:
        return "supported"
    if g < REFUTE:
        return "refuted"
    return "inconclusive"


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)  # as E031's post hoc
    return np.log(p / (1 - p))


# ---------------------------------------------------------------- DeLong components (section 6)
REFLECTIONS = (REFLECT_AZIMUTH, REFLECT_ETA, REFLECT_AZIMUTH | REFLECT_ETA)  # the copies without the rotation
ROTATIONS = tuple(k for k in range(1, N_ELEMENTS) if k & ROTATE)  # the four copies with the rotation


def components(pos: np.ndarray, neg: np.ndarray, dneg: np.ndarray) -> dict[str, np.ndarray]:
    """DeLong's structural components of one score vector. v01: per background, the share of the positives scored
    above it; v10_pd and v10_nd: per positive, the share of the duplicated backgrounds (dneg) and of the other
    backgrounds scored below it (ties count half). mean(v10_pd) is the positives-against-duplicated-backgrounds AUC,
    mean(v10_nd) the AUC without the duplicated rows, mean(v01) the AUC on all rows."""
    ps = np.sort(pos)
    out = {"v01": 1.0 - (np.searchsorted(ps, neg, "left") + np.searchsorted(ps, neg, "right")) / (2.0 * ps.size)}
    for name, m in (("v10_pd", dneg), ("v10_nd", ~dneg)):
        ns = np.sort(neg[m])
        out[name] = (np.searchsorted(ns, pos, "left") + np.searchsorted(ns, pos, "right")) / (2.0 * ns.size)
    return out


def var_shared(*parts: np.ndarray) -> float:
    """Variance of a linear combination of AUCs from its components: one array per independent sample (the positives'
    component, then the backgrounds' components, one array per set of backgrounds), each an average over the seeds
    and copies combined."""
    return float(sum(np.var(p, ddof=1) / p.size for p in parts))


def _num(diff: float, var: float) -> dict[str, float]:
    se = float(np.sqrt(var))
    return {"diff": float(diff), "se": se, "z": float(diff / se) if se > 0 else float("nan")}


def six_numbers(comp: list[dict[str, np.ndarray]], w: float, dneg: np.ndarray) -> dict:
    """Section 6 from the components of the eight copies (one seed's, or their mean over the seeds): each copy's change
    from the events as given on all rows and without the duplicated rows, the same for the reflections, the copies with
    the rotation and all seven together, the excess AUC(pos vs dup) - AUC(pos vs other) on each copy, and all rows
    minus the rows without a training twin (= w x the excess as given), split into the part the copies remove
    (w x (excess as given - mean excess of the seven copies)) and the part that persists on them."""
    v10_all = [(1 - w) * c["v10_nd"] + w * c["v10_pd"] for c in comp]

    def change(ks) -> dict:
        a10 = np.mean([v10_all[k] - v10_all[0] for k in ks], axis=0)
        a01 = np.mean([comp[k]["v01"] - comp[0]["v01"] for k in ks], axis=0)
        n10 = np.mean([comp[k]["v10_nd"] - comp[0]["v10_nd"] for k in ks], axis=0)
        return {"all": _num(a10.mean(), var_shared(a10, a01)),
                "without": _num(n10.mean(), var_shared(n10, a01[~dneg]))}

    def excess(weights: dict[int, float]) -> dict:
        e10 = sum(c * (comp[k]["v10_pd"] - comp[k]["v10_nd"]) for k, c in weights.items())
        e01 = sum(c * comp[k]["v01"] for k, c in weights.items())
        return _num(e10.mean(), var_shared(e10, e01[dneg], e01[~dneg]))

    copies = {k: 1.0 / (N_ELEMENTS - 1) for k in range(1, N_ELEMENTS)}
    ex0, exc, orient = excess({0: 1.0}), excess(copies), excess({0: 1.0, **{k: -c for k, c in copies.items()}})
    scale = lambda d: {"diff": w * d["diff"], "se": w * d["se"], "z": d["z"]}  # noqa: E731
    return {"copy_change": {LABELS[k]: change([k]) for k in range(1, N_ELEMENTS)},
            "groups": {"reflections": change(REFLECTIONS), "rotations": change(ROTATIONS),
                       "all_seven": change(range(1, N_ELEMENTS))},
            "excess": {LABELS[k]: excess({k: 1.0}) for k in range(N_ELEMENTS)},
            "excess_copies_mean": exc, "duplicates_share_of_backgrounds": w,
            "all_minus_without": scale(ex0), "persisting_on_copies": scale(exc), "removed_by_copies": scale(orient)}


def self_test() -> int:
    assert decide([0.00031] * 5) == "supported"
    assert decide([0.00029] * 5) == "inconclusive"
    assert decide([0.00011] * 5) == "inconclusive"
    assert decide([0.00009] * 5) == "refuted"
    assert decide([-0.0005] * 5) == "refuted"
    assert decide([0.002, 0.0, 0.0, 0.0, 0.0]) == "supported"  # the mean decides, not each seed
    assert decide([0.0004, 0.0004, 0.0004, 0.0004, -0.0012]) == "refuted"  # mean 0.00008
    assert decide([float("nan")] * 5) == "inconclusive"
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.5).astype(np.float64)
    s = np.clip(0.5 + 0.3 * (y - 0.5) + 0.2 * rng.standard_normal(2000), 0.001, 0.999)
    copies = np.stack([s] * N_ELEMENTS)  # an invariant network: eight equal copies
    assert abs(roc_auc(y, copies.mean(0)) - roc_auc(y, s)) < 1e-12
    noisy = np.stack([np.clip(s + 0.1 * rng.standard_normal(2000), 0.001, 0.999) for _ in range(N_ELEMENTS)])
    assert roc_auc(y, noisy.mean(0)) > np.mean([roc_auc(y, c) for c in noisy])  # averaging noisy copies helps
    d = delong_test(y, s, s)
    assert d["diff"] == 0.0 and d["se"] == 0.0
    # section 6's components: their means are the AUCs, and a paired difference's variance is labmind's DeLong's
    s2 = np.round(np.clip(s + 0.05 * rng.standard_normal(2000), 0.001, 0.999), 2)  # rounded: ties
    dup = (y == 0) & (rng.random(2000) < 0.2)
    pos, neg, dneg = y == 1, y == 0, dup[y == 0]
    c1, c2 = components(s[pos], s[neg], dneg), components(s2[pos], s2[neg], dneg)
    w = dneg.mean()
    assert abs(c2["v01"].mean() - roc_auc(y, s2)) < 1e-12
    assert abs(c2["v10_nd"].mean() - roc_auc(y[~dup], s2[~dup])) < 1e-12
    assert abs(c2["v10_pd"].mean() - roc_auc(y[pos | dup], s2[pos | dup])) < 1e-12
    all1, all2 = [(1 - w) * c["v10_nd"] + w * c["v10_pd"] for c in (c1, c2)]
    assert abs(all2.mean() - roc_auc(y, s2)) < 1e-12
    dl = delong_test(y, s, s2)
    se = np.sqrt(var_shared(all2 - all1, c2["v01"] - c1["v01"]))
    assert abs(dl["diff"] - (all2 - all1).mean()) < 1e-12 and abs(dl["se"] - se) < 1e-9 * max(dl["se"], 1e-300), (dl, se)
    dl = delong_test(y[~dup], s[~dup], s2[~dup])
    se = np.sqrt(var_shared(c2["v10_nd"] - c1["v10_nd"], (c2["v01"] - c1["v01"])[~dneg]))
    assert abs(dl["se"] - se) < 1e-9 * dl["se"], (dl, se)
    assert logit(np.array([0.5]))[0] == 0.0 and np.isfinite(logit(np.array([0.0, 1.0]))).all()
    A = rng.standard_normal((50, 28)).astype(np.float32)
    A[40] = A[30]  # one group of two identical training rows
    yA = (np.arange(50) % 2).astype(np.uint8)  # rows 30 and 40 both 0
    B = np.concatenate([A[:3], rng.standard_normal((20, 28)).astype(np.float32), A[7:8]])
    B[1, 5] = np.nextafter(B[1, 5], np.float32(10))  # one bit away from a training row: not a duplicate
    yB = np.zeros(B.shape[0], dtype=np.uint8)
    yB[23] = 1  # A[7] has label 1: same label; B[0] (= A[0], label 0) same; B[2] (= A[2], label 0) same
    yB[0] = 1  # ... except B[0], given label 1 here: one twin with another label
    d, mask = duplicates(A, slice(0, 50), B, yA, yB, chunk=16)
    assert d["val_rows_identical_to_training"] == 3 and d["val_rows_hash_matching_training"] == 3, d
    assert d["twins_with_the_same_label"] == 2, d
    assert d["val_hash_values_repeated_within_val"] == 0
    assert np.array_equal(np.nonzero(mask)[0], [0, 2, 23])
    assert d["training_pairs_identical"] == 1 and d["training_rows_in_groups"] == 2, d
    assert d["training_rows_in_groups_positive_fraction"] == 0.0 and d["training_largest_group"] == 2, d
    print("self-test passed: E033's rule, the eight-copy mean, the paired DeLong test, section 6's DeLong components "
          "and the duplicate check on made-up numbers")
    return 0


# ---------------------------------------------------------------- files (read only; never a test file)
def _guard(path: Path) -> Path:
    if "test" in path.name:
        raise SystemExit(f"refusing to read {path}: validation only")
    return path


def read_json(path: Path) -> dict:
    return json.loads(_guard(path).read_text())


def load_network(d: Path):
    """(network on the CPU in eval mode with the checkpoint's stored BatchNorm statistics, payload, config)."""
    cfg = load_yaml(_guard(d / "config.yaml"))
    saved = torch.load(_guard(d / "checkpoints" / f"{CHECKPOINT}.pt"), map_location="cpu", weights_only=True)
    model = build_model(len(FEATURE_NAMES), cfg["model"])
    model.load_state_dict(saved["model"])
    model.eval()
    if any(p.device.type != "cpu" for p in model.parameters()) or any(b.device.type != "cpu" for b in model.buffers()):
        raise SystemExit("the network is not on the CPU")
    return model, saved, cfg


def row_hashes(A: np.ndarray) -> np.ndarray:
    """64-bit FNV-1a-style hash of each float32 row's bytes (28 columns = 14 uint64 words)."""
    w = np.ascontiguousarray(A, dtype=np.float32).view(np.uint64)
    h = np.full(w.shape[0], 0xCBF29CE484222325, dtype=np.uint64)
    for j in range(w.shape[1]):
        h ^= w[:, j]
        h *= np.uint64(0x100000001B3)
    return h


def duplicates(X, train_rows: slice, XV: np.ndarray, y_train: np.ndarray, y_val: np.ndarray,
               chunk: int = 1_000_000) -> tuple[dict, np.ndarray]:
    """Validation rows byte-identical to a training row (counts, their twins' labels, and the mask of those rows);
    repeats within the validation rows; groups of byte-identical rows within the training rows and their labels."""
    hv = row_hashes(XV)
    ht = np.concatenate([row_hashes(np.asarray(X[i:min(i + chunk, train_rows.stop)]))
                         for i in range(train_rows.start, train_rows.stop, chunk)])
    order = np.argsort(ht, kind="stable")
    hs = ht[order]
    pos = np.searchsorted(hs, hv)
    cand = np.nonzero((pos < hs.size) & (hs[np.minimum(pos, hs.size - 1)] == hv))[0]
    mask = np.zeros(XV.shape[0], dtype=bool)
    same_label = 0
    for i in cand:  # confirm every hash match on the rows themselves
        p = pos[i]
        while p < hs.size and hs[p] == hv[i]:
            if np.array_equal(np.asarray(X[train_rows.start + order[p]]), XV[i]):
                mask[i] = True
                same_label += int(y_train[order[p]] == y_val[i])
                break
            p += 1
    _, counts = np.unique(hv, return_counts=True)
    # within the training rows: neighbours in hash order with equal hashes, each pair confirmed on the rows themselves
    eq = hs[1:] == hs[:-1]
    a, b = order[:-1][eq], order[1:][eq]
    identical = np.zeros(a.size, dtype=bool)
    for s in range(0, a.size, 100_000):
        ia, ib = a[s:s + 100_000], b[s:s + 100_000]
        identical[s:s + 100_000] = np.all(np.asarray(X[train_rows.start + ia]) == np.asarray(X[train_rows.start + ib]),
                                          axis=1)
    in_group = np.zeros(hs.size, dtype=bool)
    in_group[:-1] |= eq
    in_group[1:] |= eq
    rows_in_groups = order[in_group]
    return ({"val_rows_hash_matching_training": int(cand.size), "val_rows_identical_to_training": int(mask.sum()),
             "twins_with_the_same_label": same_label,
             "val_hash_values_repeated_within_val": int((counts > 1).sum()),
             "training_pairs_equal_hash": int(a.size), "training_pairs_identical": int(identical.sum()),
             "training_pairs_same_label": int((y_train[a] == y_train[b]).sum()),
             "training_rows_in_groups": int(rows_in_groups.size),
             "training_rows_in_groups_positive_fraction": float(y_train[rows_in_groups].mean()) if rows_in_groups.size
             else None,
             "training_backgrounds_in_groups_share": float((y_train[rows_in_groups] == 0).sum() / (y_train == 0).sum()),
             "training_largest_group": int(np.unique(ht, return_counts=True)[1].max())}, mask)


def bn_check(model, saved: dict) -> dict:
    """num_batches_tracked of every BatchNorm layer against the re-estimation recorded in the payload."""
    layers = batchnorm_layers(model)
    nbt = [int(m.num_batches_tracked) for m in layers]
    bn = saved.get("bn_reestimate")
    expected = (int(bn["rows"]) // int(bn["batch_size"])) if bn else None
    ok = (bn is not None and len(layers) == 5 and expected == int(bn["batches"])
          and all(n == expected for n in nbt))
    return {"layers": len(layers), "num_batches_tracked": nbt, "bn_reestimate": bn, "expected": expected, "ok": ok}


# ---------------------------------------------------------------- main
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
    train_rows, val_rows = slice(*PAPER_RANGES["train"]), slice(*PAPER_RANGES["val"])
    if not train_rows.stop <= val_rows.start < val_rows.stop <= PAPER_RANGES["test"][0]:
        raise SystemExit("the validation rows overlap the test rows")
    print(f"E033, eight-copy symmetry averaging of E028 at {CHECKPOINT} (validation only): {proc} ({X.shape[0]:,} rows, "
          f"sha256 {manifest['source_sha256'][:12]}); torch {torch.__version__} on the CPU, {torch.get_num_threads()} "
          f"threads; group from training rows [{train_rows.start:,}, {train_rows.stop:,}), scored on validation rows "
          f"[{val_rows.start:,}, {val_rows.stop:,})")
    out: dict = {"script": "analysis/e033_symmetry_average.py", "torch": torch.__version__,
                 "threads": torch.get_num_threads(), "runs": RUNS, "checkpoint": CHECKPOINT,
                 "rule": {"support": SUPPORT, "refute": REFUTE}}

    # ---------------------------------------------------------- 0. the group
    log("measuring the angle columns' ranges on the training rows")
    group = SymmetryGroup.from_data(X[train_rows], 0, len(FEATURE_NAMES))  # as build_augmenter does in training
    hp = {FEATURE_NAMES[j]: float(group.half_period[j]) for j in group.azimuthal}
    hp_same = all(abs(hp[n] - v) <= 5.01e-8 for n, v in I002_HALF_PERIODS.items()) and set(hp) == set(I002_HALF_PERIODS)
    centres = {FEATURE_NAMES[j]: float(group.centre[j]) for j in group.azimuthal + group.pseudorapidity}
    print("\n== 0. The group (higgs.symmetry, ranges measured on the training rows as in training) ==")
    print("half-periods: " + ", ".join(f"{n} {v:.7f}" for n, v in hp.items())
          + f"; equal to i002_symmetry_check.py's of 2026-12-14 to 7 decimals: {hp_same}")
    print("centres: " + ", ".join(f"{n} {v:+.2e}" for n, v in centres.items()))
    XV = torch.from_numpy(np.array(X[val_rows], dtype=np.float32))
    yv = np.asarray(Y[val_rows]).astype(np.float32)
    YV = torch.from_numpy(yv)
    yd = yv.astype(np.float64)
    log("KS distances of the validation copies (i002's Gate (1), information)")
    gate = copies_report(group, XV, group.lo, group.hi,
                         "KS of each transformed copy of the 500,000 validation rows against the original "
                         "(information; i002's gate: max KS < 0.005 and no azimuthal value outside its range)")
    worst = max(r["max_ks"] for r in gate.values())
    outside = sum(r["azimuthal_outside_own_range"] + r["azimuthal_outside_pm_h"] for r in gate.values())
    print(f"largest KS {worst:.6f} (i002 on 2026-12-14: 0.003780); azimuthal values outside their range: {outside}")
    out["group"] = {"half_periods": hp, "equal_to_i002": hp_same, "centres": centres,
                    "gate": {"max_ks": worst, "outside": outside, "elements": gate}}

    log("exact duplicates of validation rows among the training rows (information)")
    dup, dmask = duplicates(X, train_rows, XV.numpy(), np.asarray(Y[train_rows]), np.asarray(Y[val_rows]))
    clean = ~dmask  # validation rows without a byte-identical training row
    sel_dup = (yv == 1) | dmask  # positives and the duplicated rows (all background if dup_labels says so)
    dup["duplicated_rows_positive_fraction"] = float(yv[dmask].mean()) if dmask.any() else None
    dup["share_of_validation_backgrounds"] = float(dmask.sum() / (yv == 0).sum())
    # section 6: DeLong components per copy, summed over the seeds (positives and backgrounds in row order)
    pos_m, neg_m = yv == 1, yv == 0
    dneg = dmask[neg_m]  # the duplicated rows among the backgrounds
    w_dup = float(dneg.mean())  # their share of the validation backgrounds
    acc = {"v10_nd": np.zeros((N_ELEMENTS, int(pos_m.sum()))), "v10_pd": np.zeros((N_ELEMENTS, int(pos_m.sum()))),
           "v01": np.zeros((N_ELEMENTS, int(neg_m.sum())))}

    # ---------------------------------------------------------- 1-2. the networks
    seeds, all_scores, checks_ok = {}, [], hp_same
    for run_id in RUNS:
        t0 = time.time()
        d = ROOT / "runs" / run_id
        model, saved, cfg = load_network(d)
        kept = read_json(d / "summary.json")["ema"]["best"]["ema1"]
        stored = read_json(d / "eval" / f"val@{CHECKPOINT}.json")
        npz = np.load(_guard(d / "eval" / f"val@{CHECKPOINT}_scores.npz"))
        bn = bn_check(model, saved)
        bs = int((cfg.get("runtime") or {}).get("eval_batch_size", 65536))
        scores, losses = [], []
        with torch.no_grad():
            for k in range(N_ELEMENTS):
                loss, s = predict(model, group.apply(XV, k), YV, bs)
                scores.append(s)
                losses.append(float(loss))
        S = np.stack(scores)  # (8, n): sigmoid scores of the eight copies
        all_scores.append(S)
        aucs = [roc_auc(yv, s) for s in S]
        mean8 = S.mean(0)
        auc8 = roc_auc(yv, mean8)
        dl = delong_test(yd, S[0], mean8)
        copy_dl = {LABELS[k]: delong_test(yd, S[0], S[k]) for k in range(1, N_ELEMENTS)}
        pair = {LABELS[k]: roc_auc(yv, 0.5 * (S[0] + S[k])) - aucs[0] for k in (ROTATE, REFLECT_AZIMUTH, REFLECT_ETA)}
        # slices (information): rows without a byte-identical training row, and positives vs duplicated backgrounds
        aucs_nd = [roc_auc(yv[clean], s[clean]) for s in S]
        auc8_nd = roc_auc(yv[clean], mean8[clean])
        dl_nd = delong_test(yd[clean], S[0][clean], mean8[clean])
        vs_dup = [roc_auc(yv[sel_dup], s[sel_dup]) for s in S] + [roc_auc(yv[sel_dup], mean8[sel_dup])]
        copy_dl_nd = {LABELS[k]: delong_test(yd[clean], S[0][clean], S[k][clean]) for k in range(1, N_ELEMENTS)}
        slices = {"auc_without_duplicated": dict(zip(LABELS, aucs_nd)), "mean8_auc_without_duplicated": auc8_nd,
                  "gain_without_duplicated": auc8_nd - aucs_nd[0], "gain_without_duplicated_delong_se": dl_nd["se"],
                  "copy_minus_as_given_without_duplicated": {LABELS[k]: aucs_nd[k] - aucs_nd[0]
                                                             for k in range(1, N_ELEMENTS)},
                  "copy_delong_z_without_duplicated": {lab: v["z"] for lab, v in copy_dl_nd.items()},
                  "copy_delong_se_without_duplicated": {lab: v["se"] for lab, v in copy_dl_nd.items()},
                  "auc_positives_vs_duplicated_backgrounds": dict(zip(LABELS + ["mean of 8"], vs_dup))}
        # section 6, per seed: each copy's change with its SE from the components (all rows: equal to the paired
        # DeLong SE above), the excess of pos-vs-dup over pos-vs-other on each copy, all minus without
        comp = [components(S[k][pos_m], S[k][neg_m], dneg) for k in range(N_ELEMENTS)]
        for key in acc:
            acc[key] += np.stack([c[key] for c in comp])
        s6 = six_numbers(comp, w_dup, dneg)
        s6["copy_se_all_rows_vs_delong_test"] = max(abs(s6["copy_change"][LABELS[k]]["all"]["se"] / copy_dl[LABELS[k]]["se"]
                                                        - 1.0) for k in range(1, N_ELEMENTS))
        z = logit(S)
        same_events = bool(np.array_equal(npz["y"].astype(np.float32), yv))
        score_diff = float(np.max(np.abs(S[0] - npz["score"].astype(np.float64))))
        c = {"bn": bn["ok"],
             "epoch": int(saved["epoch"]) == int(kept["epoch"]) == int(stored["epoch"]),
             "payload_auc": float(saved["val_auc"]) == float(kept["auc"]),
             "auc_summary": abs(aucs[0] - float(kept["auc"])) <= CHECK_TOL,
             "auc_eval_file": abs(aucs[0] - float(stored["auc"])) <= CHECK_TOL,
             "same_events": same_events}
        checks_ok = checks_ok and all(c.values())
        seeds[run_id] = {
            "seed": int(cfg["seed"]), "epoch": int(saved["epoch"]), "bn": bn, "checks": c,
            "stored_auc_summary": float(kept["auc"]), "stored_auc_eval_file": float(stored["auc"]),
            "auc_minus_stored": aucs[0] - float(kept["auc"]), "max_abs_score_diff_from_stored": score_diff,
            "auc": dict(zip(LABELS, aucs)), "bce": dict(zip(LABELS, losses)),
            "copy_minus_as_given": {LABELS[k]: aucs[k] - aucs[0] for k in range(1, N_ELEMENTS)},
            "copy_delong": {lab: {"se": v["se"], "z": v["z"]} for lab, v in copy_dl.items()},
            "mean8": {"auc": auc8, "bce": bce(yd, mean8)},
            "gain": auc8 - aucs[0], "gain_delong_se": dl["se"], "gain_delong_z": dl["z"],
            "pair_gain": pair, "slices": slices, "section_6": s6,
            "copy_logit_sd_median": float(np.median(z.std(axis=0, ddof=1)))}
        log(f"{run_id}: as given {aucs[0]:.6f}, mean of 8 {auc8:.6f} ({time.time() - t0:.0f} s)")

    # ---------------------------------------------------------- print: checks
    print("\n== 1. Checks per checkpoint (ema1_best, CPU) ==")
    print("| seed | run | epoch | num_batches_tracked (5 BatchNorm layers) | bn_reestimate | val AUC as given, CPU | "
          "stored kept EMA-1 (summary.json) | CPU - stored | eval/val@ema1_best.json | largest abs score diff |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for run_id, r in seeds.items():
        b = r["bn"]["bn_reestimate"]
        print(f"| {r['seed']} | `{run_id}` | {r['epoch']} | {', '.join(map(str, r['bn']['num_batches_tracked']))} | "
              f"{b['rows']:,} rows / {b['batch_size']:,} = {b['batches']} batches, seed {b['seed']} | "
              f"{r['auc']['as given']:.8f} | {r['stored_auc_summary']:.8f} | {r['auc_minus_stored']:+.1e} | "
              f"{r['stored_auc_eval_file']:.8f} | {r['max_abs_score_diff_from_stored']:.1e} |")
    print("checks: " + "; ".join(f"{run_id.split('-')[-1]} " + ", ".join(f"{k} {'ok' if v else 'FAILED'}"
                                                                        for k, v in r["checks"].items())
                                 for run_id, r in seeds.items()))
    print(f"ALL CHECKS {'PASSED' if checks_ok else 'FAILED'} (tolerance for the AUC {CHECK_TOL:g}; group equal to "
          f"i002's: {hp_same})")

    # ---------------------------------------------------------- print: per copy
    print("\n== 2. Val AUC of each copy and of the mean probability over the eight copies ==")
    print("R: all azimuthal angles rotated by pi (each column by its own half-range, wrap-around); Fphi: all "
          "azimuthal angles reflected about their centres; Feta: all pseudorapidities reflected about their centres")
    head = " | ".join(LABELS)
    print(f"| seed | {head} | mean of 8 | gain (paired DeLong SE) |")
    print("|---" * (N_ELEMENTS + 3) + "|")
    for r in seeds.values():
        print(f"| {r['seed']} | " + " | ".join(f"{r['auc'][lab]:.5f}" for lab in LABELS)
              + f" | {r['mean8']['auc']:.5f} | {r['gain']:+.5f} ({r['gain_delong_se']:.5f}) |")
    print("\nchange of each single copy from the events as given (copy - as given), val AUC:")
    print(f"| seed | {' | '.join(LABELS[1:])} | worst | best |")
    print("|---" * (N_ELEMENTS + 2) + "|")
    for r in seeds.values():
        ch = [r["copy_minus_as_given"][lab] for lab in LABELS[1:]]
        print(f"| {r['seed']} | " + " | ".join(f"{v:+.5f}" for v in ch) + f" | {min(ch):+.5f} | {max(ch):+.5f} |")
    ch_all = np.array([[r["copy_minus_as_given"][lab] for lab in LABELS[1:]] for r in seeds.values()])
    print("| mean ± SD | " + " | ".join(f"{m:+.5f} ± {s:.5f}" for m, s in zip(ch_all.mean(0), ch_all.std(0, ddof=1)))
          + f" | {ch_all.min(1).mean():+.5f} ± {ch_all.min(1).std(ddof=1):.5f} | "
            f"{ch_all.max(1).mean():+.5f} ± {ch_all.max(1).std(ddof=1):.5f} |")
    print("\npaired DeLong z of each single copy's change (copy - as given; SE in brackets, information):")
    print(f"| seed | {' | '.join(LABELS[1:])} |")
    print("|---" * N_ELEMENTS + "|")
    for r in seeds.values():
        print(f"| {r['seed']} | " + " | ".join(f"{r['copy_delong'][lab]['z']:+.1f} ({r['copy_delong'][lab]['se']:.5f})"
                                               for lab in LABELS[1:]) + " |")
    print("\nval BCE:")
    print(f"| seed | {head} | mean of 8 | mean of 8 - as given |")
    print("|---" * (N_ELEMENTS + 3) + "|")
    for r in seeds.values():
        print(f"| {r['seed']} | " + " | ".join(f"{r['bce'][lab]:.5f}" for lab in LABELS)
              + f" | {r['mean8']['bce']:.5f} | {r['mean8']['bce'] - r['bce']['as given']:+.5f} |")

    # ---------------------------------------------------------- 3. the rule
    gains = np.array([r["gain"] for r in seeds.values()])
    n = gains.size
    g_mean, g_sd = float(gains.mean()), float(gains.std(ddof=1))
    t975 = 2.7764451051977987  # Student t, 4 degrees of freedom, 0.975
    ci = (g_mean - t975 * g_sd / np.sqrt(n), g_mean + t975 * g_sd / np.sqrt(n))
    decision = decide(gains)
    print("\n== 3. E033's rule: gain = AUC(mean of the eight copies) - AUC(as given), mean over the five seeds ==")
    print("gains: " + ", ".join(f"s{r['seed']} {r['gain']:+.6f}" for r in seeds.values()))
    print(f"mean gain {g_mean:+.6f}, SD over seeds {g_sd:.6f}, SE {g_sd / np.sqrt(n):.6f}, 95% t interval "
          f"[{ci[0]:+.6f}, {ci[1]:+.6f}] (n = {n}); paired DeLong SE per seed "
          f"{min(r['gain_delong_se'] for r in seeds.values()):.6f}-{max(r['gain_delong_se'] for r in seeds.values()):.6f}")
    print(f"thresholds: >= {SUPPORT} supported, < {REFUTE} refuted, otherwise inconclusive -> "
          f"{decision.upper()}{'' if checks_ok else ' (CHECKS FAILED: not a valid reading)'}")
    out["rule"].update({"gains": gains.tolist(), "mean": g_mean, "sd": g_sd, "se": g_sd / np.sqrt(n),
                        "ci95_t": list(ci), "decision": decision, "checks_ok": checks_ok})

    # ---------------------------------------------------------- 4. the five-seed ensemble
    A = np.stack(all_scores)  # (5 seeds, 8 copies, n)
    ens1 = A[:, 0].mean(0)
    ens8 = A.mean(axis=(0, 1))
    auc1, auc_e8 = roc_auc(yv, ens1), roc_auc(yv, ens8)
    dl_e = delong_test(yd, ens1, ens8)
    members = [r["auc"]["as given"] for r in seeds.values()]
    members8 = [r["mean8"]["auc"] for r in seeds.values()]
    print("\n== 4. On top of the five-seed ensemble (mean probability) ==")
    print(f"five seeds, events as given: {auc1:.6f} (E031: {E031_ENSEMBLE:.6f}, difference {auc1 - E031_ENSEMBLE:+.1e}); "
          f"BCE {bce(yd, ens1):.5f}")
    print(f"five seeds x eight copies (40 predictions per event): {auc_e8:.6f}; BCE {bce(yd, ens8):.5f}")
    print(f"eight copies on top of the five-seed ensemble: {auc_e8 - auc1:+.6f} (paired DeLong SE {dl_e['se']:.6f}, "
          f"z {dl_e['z']:.1f})")
    print(f"for scale: mean member as given {np.mean(members):.6f}; mean member with eight copies "
          f"{np.mean(members8):.6f}; five-seed ensemble over the mean member {auc1 - np.mean(members):+.6f}")
    out["ensemble"] = {"five_seeds_as_given": auc1, "e031": E031_ENSEMBLE, "five_seeds_eight_copies": auc_e8,
                       "eight_copies_on_top": auc_e8 - auc1, "delong_se": dl_e["se"], "delong_z": dl_e["z"],
                       "bce_as_given": bce(yd, ens1), "bce_eight_copies": bce(yd, ens8),
                       "mean_member_as_given": float(np.mean(members)), "mean_member_eight_copies": float(np.mean(members8))}

    # ---------------------------------------------------------- 5. information
    print("\n== 5. Information, not part of the rule ==")
    print("gain of the mean of two copies (as given and one generator's copy) over the events as given:")
    for lab in (LABELS[ROTATE], LABELS[REFLECT_AZIMUTH], LABELS[REFLECT_ETA]):
        v = np.array([r["pair_gain"][lab] for r in seeds.values()])
        print(f"  as given + {lab:5s}: " + ", ".join(f"{x:+.5f}" for x in v) + f"; mean {v.mean():+.5f} ± {v.std(ddof=1):.5f}")
    zs = logit(A[:, 0])  # (5, n): the seeds' logits, events as given
    seed_sd = float(np.median(zs.std(axis=0, ddof=1)))
    copy_sd = [r["copy_logit_sd_median"] for r in seeds.values()]
    print(f"disagreement, median over events of the SD of the logit: across one network's eight copies "
          f"{np.mean(copy_sd):.3f} (per seed {', '.join(f'{v:.3f}' for v in copy_sd)}); across the five seeds "
          f"(as given) {seed_sd:.3f} (E031 post hoc: {E031_SEED_LOGIT_SD:.3f})")
    print(f"\nexact duplicates: validation rows whose 64-bit hash matches a training row's "
          f"{dup['val_rows_hash_matching_training']:,}, byte-identical to a training row "
          f"{dup['val_rows_identical_to_training']:,} ({dup['val_rows_identical_to_training'] / yv.size:.2%} of the rows, "
          f"{dup['share_of_validation_backgrounds']:.2%} of the background rows); share of signal among them "
          f"{dup['duplicated_rows_positive_fraction']}; twins with the same label {dup['twins_with_the_same_label']:,}; "
          f"hash values repeated within the validation rows {dup['val_hash_values_repeated_within_val']:,}")
    print(f"within the training rows: {dup['training_pairs_equal_hash']:,} neighbouring pairs with equal hashes, "
          f"{dup['training_pairs_identical']:,} byte-identical, {dup['training_pairs_same_label']:,} with the same label; "
          f"{dup['training_rows_in_groups']:,} rows in such groups ({dup['training_rows_in_groups'] / (train_rows.stop - train_rows.start):.2%} "
          f"of the training rows, {dup['training_backgrounds_in_groups_share']:.2%} of the training backgrounds), share of "
          f"signal among them {dup['training_rows_in_groups_positive_fraction']}, largest group {dup['training_largest_group']}")
    print("slices: 'without' = the validation rows without a byte-identical training row (all positives and the other "
          "backgrounds); 'pos vs dup' = the positives against the duplicated backgrounds only")
    print("| seed | AUC as given: all rows | without | all - without | single copies' change: all, mean (worst) | "
          "without, mean (worst) | gain of the mean of 8: all | without (paired DeLong SE) | pos vs dup: as given | "
          "copies, mean | mean of 8 |")
    print("|---" * 11 + "|")
    for r in seeds.values():
        sl = r["slices"]
        ch_a = list(r["copy_minus_as_given"].values())
        ch_n = list(sl["copy_minus_as_given_without_duplicated"].values())
        pd_ = sl["auc_positives_vs_duplicated_backgrounds"]
        print(f"| {r['seed']} | {r['auc']['as given']:.5f} | {sl['auc_without_duplicated']['as given']:.5f} | "
              f"{r['auc']['as given'] - sl['auc_without_duplicated']['as given']:+.5f} | "
              f"{np.mean(ch_a):+.5f} ({min(ch_a):+.5f}) | {np.mean(ch_n):+.5f} ({min(ch_n):+.5f}) | {r['gain']:+.5f} | "
              f"{sl['gain_without_duplicated']:+.5f} ({sl['gain_without_duplicated_delong_se']:.5f}) | "
              f"{pd_['as given']:.5f} | {np.mean([pd_[lab] for lab in LABELS[1:]]):.5f} | {pd_['mean of 8']:.5f} |")
    g_nd = np.array([r["slices"]["gain_without_duplicated"] for r in seeds.values()])
    ch_nd = np.array([list(r["slices"]["copy_minus_as_given_without_duplicated"].values()) for r in seeds.values()])
    z_nd = np.array([list(r["slices"]["copy_delong_z_without_duplicated"].values()) for r in seeds.values()])
    print(f"without the duplicated rows: gain of the mean of 8 {g_nd.mean():+.6f} ± {g_nd.std(ddof=1):.6f} (SD over "
          f"seeds); single copies' change by element, mean over seeds (paired DeLong z per seed, min to max): "
          + ", ".join(f"{lab} {v:+.5f} ({zz.min():+.1f} to {zz.max():+.1f})"
                      for lab, v, zz in zip(LABELS[1:], ch_nd.mean(0), z_nd.T)))
    ens1_c, ens8_c = roc_auc(yv[clean], ens1[clean]), roc_auc(yv[clean], ens8[clean])
    dl_ec = delong_test(yd[clean], ens1[clean], ens8[clean])
    print(f"five-seed ensemble without the duplicated rows: as given {ens1_c:.6f}, with eight copies {ens8_c:.6f} "
          f"({ens8_c - ens1_c:+.6f}, paired DeLong SE {dl_ec['se']:.6f})")
    out["information"] = {"pair_gain": {lab: [r["pair_gain"][lab] for r in seeds.values()]
                                        for lab in (LABELS[ROTATE], LABELS[REFLECT_AZIMUTH], LABELS[REFLECT_ETA])},
                          "copy_logit_sd_median": copy_sd, "seed_logit_sd_median": seed_sd, "duplicates": dup,
                          "gain_without_duplicated": {"mean": float(g_nd.mean()), "sd": float(g_nd.std(ddof=1))},
                          "ensemble_without_duplicated": {"as_given": ens1_c, "eight_copies": ens8_c,
                                                          "delong_se": dl_ec["se"]}}
    out["seeds"] = seeds

    # ---------------------------------------------------------- 6. information for the rigor review
    n_seeds = len(seeds)
    s6 = six_numbers([{key: acc[key][k] / n_seeds for key in acc} for k in range(N_ELEMENTS)], w_dup, dneg)
    print("\n== 6. Information added for E033's rigor review (2026-12-18): five-seed means with their SEs on the shared "
          "rows ==")
    print("SE of a five-seed mean: DeLong's structural components of each seed and copy, averaged over the seeds before "
          "their variance is taken (the five networks are read on the same rows; a t over seeds would understate it). "
          "Excess: AUC(positives vs duplicated backgrounds) - AUC(positives vs the other backgrounds), on the same copy.")
    print("| copy | change from the events as given, all rows (SE, z) | without the duplicated rows (SE, z) | "
          "excess (SE) |")
    print("|---|---|---|---|")
    print(f"| as given | | | {s6['excess']['as given']['diff']:+.5f} ({s6['excess']['as given']['se']:.5f}) |")
    for k in range(1, N_ELEMENTS):
        lab = LABELS[k]
        a, n_ = s6["copy_change"][lab]["all"], s6["copy_change"][lab]["without"]
        print(f"| {lab} | {a['diff']:+.6f} ({a['se']:.6f}, {a['z']:+.2f}) | {n_['diff']:+.6f} ({n_['se']:.6f}, "
              f"{n_['z']:+.2f}) | {s6['excess'][lab]['diff']:+.5f} ({s6['excess'][lab]['se']:.5f}) |")
    for name, title in (("reflections", "the three reflections (Fphi, Feta, Fphi Feta)"),
                        ("rotations", "the four copies with R"), ("all_seven", "all seven copies")):
        a, n_ = s6["groups"][name]["all"], s6["groups"][name]["without"]
        extra = (f"{s6['excess_copies_mean']['diff']:+.5f} ({s6['excess_copies_mean']['se']:.5f})"
                 if name == "all_seven" else "")
        print(f"| mean of {title} | {a['diff']:+.6f} ({a['se']:.6f}, {a['z']:+.2f}) | {n_['diff']:+.6f} "
              f"({n_['se']:.6f}, {n_['z']:+.2f}) | {extra} |")
    se_check = max(r["section_6"]["copy_se_all_rows_vs_delong_test"] for r in seeds.values())
    print(f"check: per seed, each copy's SE on all rows from the components equals labmind's paired DeLong SE "
          f"(largest relative difference {se_check:.1e})")
    print(f"all rows minus the rows without a training twin = {s6['duplicates_share_of_backgrounds']:.7f} (the "
          f"duplicated rows' share of the validation backgrounds) x the excess as given:")
    for r in seeds.values():
        v = r["section_6"]
        print(f"  seed {r['seed']}: {v['all_minus_without']['diff']:+.6f} (SE {v['all_minus_without']['se']:.6f}); "
              f"persisting on the copies {v['persisting_on_copies']['diff']:+.6f}, removed by the copies "
              f"{v['removed_by_copies']['diff']:+.6f}")
    print(f"  five-seed mean: {s6['all_minus_without']['diff']:+.6f} (SE on the shared rows "
          f"{s6['all_minus_without']['se']:.6f}) = persisting on the seven copies {s6['persisting_on_copies']['diff']:+.6f} "
          f"(SE {s6['persisting_on_copies']['se']:.6f}) + removed by the copies (tied to the events' orientation) "
          f"{s6['removed_by_copies']['diff']:+.6f} (SE {s6['removed_by_copies']['se']:.6f})")
    subsets = {}
    for i, run_id in enumerate(RUNS):
        sub = [j for j in range(len(RUNS)) if j != i]
        e1, e8 = A[sub, 0].mean(0), A[sub].mean(axis=(0, 1))
        dl_s = delong_test(yd, e1, e8)
        dl_sn = delong_test(yd[clean], e1[clean], e8[clean])
        subsets[f"without s{seeds[run_id]['seed']}"] = {"as_given": dl_s["auc_a"], "eight_copies": dl_s["auc_b"],
                                                        "gain": dl_s["diff"], "delong_se": dl_s["se"],
                                                        "without_duplicated": {"as_given": dl_sn["auc_a"],
                                                                               "eight_copies": dl_sn["auc_b"],
                                                                               "gain": dl_sn["diff"],
                                                                               "delong_se": dl_sn["se"]}}
    print("eight copies on top of each four-seed ensemble (mean probability of four seeds, the seed named left out): "
          "all rows " + ", ".join(f"{k} {v['gain']:+.6f} ({v['delong_se']:.6f})" for k, v in subsets.items())
          + "; without the duplicated rows " + ", ".join(f"{k} {v['without_duplicated']['gain']:+.6f}"
                                                         for k, v in subsets.items()))
    mm = {"as_given": {"all": float(np.mean(members)),
                       "without": float(np.mean([r["slices"]["auc_without_duplicated"]["as given"]
                                                 for r in seeds.values()]))},
          "eight_copies": {"all": float(np.mean(members8)),
                           "without": float(np.mean([r["slices"]["mean8_auc_without_duplicated"]
                                                     for r in seeds.values()]))}}
    en = {"as_given": {"all": auc1, "without": ens1_c}, "eight_copies": {"all": auc_e8, "without": ens8_c}}
    for d_ in (mm, en):
        for v in d_.values():
            v["all_minus_without"] = v["all"] - v["without"]
    print(f"mean member: as given {mm['as_given']['all']:.6f} on all rows, {mm['as_given']['without']:.6f} without the "
          f"duplicated rows ({mm['as_given']['all_minus_without']:+.6f}); with eight copies {mm['eight_copies']['all']:.6f} "
          f"and {mm['eight_copies']['without']:.6f} ({mm['eight_copies']['all_minus_without']:+.6f})")
    print(f"five-seed ensemble: as given {en['as_given']['all']:.6f} on all rows, {en['as_given']['without']:.6f} without "
          f"the duplicated rows ({en['as_given']['all_minus_without']:+.6f}); with eight copies "
          f"{en['eight_copies']['all']:.6f} and {en['eight_copies']['without']:.6f} "
          f"({en['eight_copies']['all_minus_without']:+.6f})")
    s6.update(four_seed_subsets=subsets, mean_member=mm, ensemble=en, copy_se_check_max_relative=se_check,
              per_seed={r["seed"]: r["section_6"] for r in seeds.values()})
    out["section_6"] = s6

    # ---------------------------------------------------------- the JSON's copies of sections 2 and 5, by seed
    out["section_2"] = {
        "labels": LABELS, "elements": "R: all azimuthal angles rotated by pi; Fphi: reflected; Feta: all "
                                      "pseudorapidities reflected; a combination applies each of its generators",
        "per_seed": {r["seed"]: {"run": run_id, "auc": r["auc"], "bce": r["bce"], "mean8": r["mean8"],
                                 "gain": r["gain"], "gain_delong_se": r["gain_delong_se"],
                                 "gain_delong_z": r["gain_delong_z"], "copy_minus_as_given": r["copy_minus_as_given"],
                                 "copy_delong": r["copy_delong"]} for run_id, r in seeds.items()},
        "copy_minus_as_given_mean_sd": {lab: [float(m), float(s)] for lab, m, s in
                                        zip(LABELS[1:], ch_all.mean(0), ch_all.std(0, ddof=1))}}
    out["section_5"] = {
        **out["information"],
        "slices_definition": "'without': the validation rows without a byte-identical training row (all positives "
                             "and the other backgrounds); 'pos vs dup': the positives against the duplicated "
                             "backgrounds only",
        "slices_per_seed": {r["seed"]: {
            "auc_all": r["auc"]["as given"], "auc_without": r["slices"]["auc_without_duplicated"]["as given"],
            "all_minus_without": r["auc"]["as given"] - r["slices"]["auc_without_duplicated"]["as given"],
            "copy_change_all": r["copy_minus_as_given"],
            "copy_change_without": r["slices"]["copy_minus_as_given_without_duplicated"],
            "copy_delong_without": {lab: {"se": r["slices"]["copy_delong_se_without_duplicated"][lab],
                                          "z": r["slices"]["copy_delong_z_without_duplicated"][lab]}
                                    for lab in LABELS[1:]},
            "gain_all": r["gain"], "gain_all_delong_se": r["gain_delong_se"],
            "gain_without": r["slices"]["gain_without_duplicated"],
            "gain_without_delong_se": r["slices"]["gain_without_duplicated_delong_se"],
            "auc_without_by_copy": r["slices"]["auc_without_duplicated"],
            "mean8_auc_without": r["slices"]["mean8_auc_without_duplicated"],
            "pos_vs_dup": r["slices"]["auc_positives_vs_duplicated_backgrounds"]} for r in seeds.values()},
        "copy_change_without_mean": {lab: float(v) for lab, v in zip(LABELS[1:], ch_nd.mean(0))},
        "four_seed_subsets": subsets}
    print(f"\ndone in {time.time() - T0:.0f} s")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
