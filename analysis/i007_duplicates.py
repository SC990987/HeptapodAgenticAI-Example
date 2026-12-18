"""I007: the background events UCI HIGGS repeats, where they sit, whether they differ, and what their validation twins
do to the project's numbers (training and validation rows only, CPU).

Issue: memory/issues/I007-uci-higgs-repeats-background-events-acro.md (step 1, evidence). Written 2026-12-18.

    python analysis/i007_duplicates.py --self-test
    OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 nice -n 10 python analysis/i007_duplicates.py --threads 3 --json OUT.json \
        --cache DIR > OUT.txt

Rows read: data/processed rows [0, 10.5M) only, the training rows [0, 10M) and the validation rows [10M, 10.5M); every
slice of X and y stops at VISIBLE (asserted), so the test rows [10.5M, 11M) are never read. In run directories:
config.yaml, summary.json, status.json, metrics.jsonl, checkpoints (last.pt, ema1_best.pt, ema1.pt, epoch_*.pt) and
eval/val*.json and eval/val*_scores.npz; every read goes through _guard, which refuses a file whose name contains
"test". Networks are loaded and run on the CPU only. Writes nothing in run directories; --cache keeps each
checkpoint's numbers and validation scores so that a rerun does not score them again.

Words. A group: rows of [0, 10.5M) that are byte-identical (64-bit hash of the row's bytes, every member then compared
with the group's first row byte by byte). T: a training row, V: a validation row. A twin of a validation row: a
training row of its group. "dup": the 22,837 validation backgrounds with a training twin; "without twins" (I007's
auc_nodup): the validation rows without a training twin, all positives and the other backgrounds (v0). The AUCs of
section c are all "the validation positives against a set of backgrounds": v0 (never seen in training), v1
(validation backgrounds whose one training twin is seen once per epoch), v2 (two training twins: seen twice per
epoch), s1 (a sample of training backgrounds in no group: seen once per epoch), s2 (a sample of within-training pairs,
one row each: seen twice per epoch), s3 (the within-training triples, one row each: three times per epoch).

a. Where the repeated rows sit: groups by size and by their members' splits against uniform placement of every copy
   (pairs TT:TV:VV = 100:10:0.25); the share of the backgrounds that are repeated in 100,000-row windows; the offsets
   between twins against uniform placement (density 2(V - d)/V^2 on the 10.5M visible rows) and per kind of pair; the
   most frequent offset; block copies (a pair (i, j) whose neighbours (i+1, j+1) are a pair too); runs tests of the
   labels and of the repeated rows along the file; the multiplicities against resampling with replacement (Poisson);
   what uniform placement predicts for the validation and test splits.
b. Whether the repeated backgrounds differ: per column, the Kolmogorov-Smirnov distance between repeated and other
   backgrounds (validation rows; training rows; one row per group against the backgrounds that appear once), with its
   5% critical value and the Bonferroni value for 28 columns; the b-tag levels' shares; each column's own AUC as a
   score, positives against repeated backgrounds minus positives against the others; the seven masses' densities in
   quantile bins, for the figure.
c. The models' validation numbers on all rows and without twins: the kept checkpoints of E003 (final weights), E022,
   E028, E029 (ema1_best) and the I006 screen E035-E039 (ema1_best), with the eight symmetry copies of
   analysis/e033_symmetry_average.py; the final weights of E022, E028 and E029; the I006 screen's 1-epoch EMA at
   epoch 40; E003's snapshots every 50 epochs; four one-epoch runs on the first 3M training rows; E031's five-seed
   ensemble and E033's eight-copy mean. Per checkpoint: the val AUC on all rows and without twins, all minus without
   (= w x the excess of the positives-against-dup AUC over the positives-against-v0 AUC, w = dup's share of the
   validation backgrounds) with its evaluation SE (DeLong components; the rows are a sample), the excess on each copy,
   and the AUCs against v1, v2, s1, s2, s3 (memorization by exposure; v1 - s1 tests whether the repeated events are
   easier, since both sets are seen once per epoch). The excess split as f1 x (s1 - v0) + f1 x (v1 - s1) + f2 x
   (v2 - v0) (f1, f2: the shares of dup with one and two training twins), as given and on the copies, per copy for
   E028, and across every checkpoint read: all minus without against w x (s1 - v0).
d. The project's comparisons read on all rows and without twins: E028 against E022 (rule 2 and its paired interval),
   the kept checkpoint against the final weights (E022's rule 4, E028's rule 3, the same for E029), E029 against E028
   (rule 2), E031 (the ensemble's gain), E033 (the eight-copy gain), and the I006 screen (the control rule and each
   arm's verdict, analysis/i006_screen_readout.py's rule with the kept EMA and the drop read without twins).
e. The within-training repeats: distinct events, the training prior with and without them, the backgrounds' effective
   sample size under their weights, and the exposure numbers of section c.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "3")  # before numpy and torch: the GPU is training

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import stats as sps  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

from labmind.config import load_yaml  # noqa: E402
from labmind.metrics import roc_auc  # noqa: E402
from labmind.stats import student_t_ppf, student_t_sf  # noqa: E402
from labmind.tracking.runs import parse_metrics  # noqa: E402

from higgs.data import FEATURE_NAMES, PAPER_RANGES  # noqa: E402
from higgs.ema import batchnorm_layers  # noqa: E402
from higgs.model import build_model  # noqa: E402
from higgs.symmetry import N_ELEMENTS, SymmetryGroup  # noqa: E402
from higgs.train import predict  # noqa: E402
from e033_symmetry_average import LABELS, row_hashes  # noqa: E402
from i006_screen_readout import (ARM_KEYS, ARMS, CONTROL, RUN_IDS, SEEDS, arm_stats, arm_verdict,  # noqa: E402
                                 control_rule, readout as i006_readout)

TRAIN_END = PAPER_RANGES["train"][1]  # 10,000,000
VISIBLE = PAPER_RANGES["val"][1]  # 10,500,000: rows at or after it (the test split) are never read
N_FILE = PAPER_RANGES["test"][1]  # 11,000,000 rows in the file, for the placement model only
WINDOW = 100_000
SAMPLE = 100_000  # training singletons and within-training pairs scored per checkpoint
SEED = 20261218
PREFIX = 3_000_000  # train_limit of the one-epoch runs
CHECK_TOL = 1e-5
HIGH_LEVEL = ["m_jj", "m_jjj", "m_lv", "m_jlv", "m_bb", "m_wbb", "m_wwbb"]
BTAGS = ["jet1_btag", "jet2_btag", "jet3_btag", "jet4_btag"]
QBINS = 20  # quantile bins of the masses' densities (figure)
DN_EPOCHS = range(200, 900, 50)  # E003's snapshots read (epoch_0200.pt, ... every 50 epochs, up to the stop)
FAMILIES = [  # key, label, runs, kept checkpoint
    ("E003", "E003 DN 4x300 tanh, SGD", [f"baldi2014-dn-all-published/21642f2c1e-s{s}" for s in range(1, 6)], "final"),
    ("E022", "E022 5x512 SiLU, AdamW wd 2e-2", [f"i002-final/e436bf34ef-s{s}" for s in range(4, 9)], "ema1_best"),
    ("E028", "E028 = E022 + BatchNorm", [f"i003-final/1732524321-s{s}" for s in range(4, 9)], "ema1_best"),
    ("E029", "E029 = E028 at wd 4e-2", [f"i003-final-wd4e-2/ece0601371-s{s}" for s in range(4, 9)], "ema1_best"),
] + [(k, f"{k} I006 {ARMS[k].label}", [RUN_IDS[k][s] for s in SEEDS], "ema1_best") for k in ARMS]
PREFIX_RUNS = [f"i002-mps-check/{h}-s2" for h in ("480f36a6d2", "05494f0aee", "1257ef3600", "ca4ef6f712")]
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.0f} s] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- files (read only; never a test file)
def _guard(path: Path) -> Path:
    if "test" in path.name:
        raise SystemExit(f"refusing to read {path}: validation only")
    return path


def read_json(path: Path) -> dict:
    return json.loads(_guard(path).read_text())


# ---------------------------------------------------------------- a. groups
@dataclass
class Groups:
    members: np.ndarray  # (n_groups, 3) row indices in ascending order, -1 where a group has two members
    size: np.ndarray  # (n_groups,)
    collisions: int  # equal hashes whose rows differ (then not grouped)

    @property
    def n_train(self) -> np.ndarray:
        m = self.members
        return ((m >= 0) & (m < TRAIN_END)).sum(1)

    @property
    def n_val(self) -> np.ndarray:
        return (self.members >= TRAIN_END).sum(1)


def find_groups(A: np.ndarray, chunk: int = 500_000) -> Groups:
    """Groups of byte-identical rows of A (rows of [0, VISIBLE) or a test array)."""
    n = A.shape[0]
    h = np.concatenate([row_hashes(np.asarray(A[i:min(i + chunk, n)])) for i in range(0, n, chunk)])
    order = np.argsort(h, kind="stable")  # equal hashes keep ascending row order
    hs = h[order]
    start = np.r_[True, hs[1:] != hs[:-1]]
    gid = np.cumsum(start) - 1
    in_g = np.bincount(gid)[gid] > 1
    rows, g = order[in_g], gid[in_g]
    first = np.r_[True, g[1:] != g[:-1]]
    gi = np.cumsum(first) - 1
    firsts = rows[first][gi]
    same = np.ones(rows.size, dtype=bool)
    for s in range(0, rows.size, 200_000):  # byte by byte against the group's first row
        a = np.ascontiguousarray(A[rows[s:s + 200_000]], dtype=np.float32).view(np.uint32)
        b = np.ascontiguousarray(A[firsts[s:s + 200_000]], dtype=np.float32).view(np.uint32)
        same[s:s + 200_000] = np.all(a == b, axis=1)
    collisions = int((~same).sum())
    rows, gi = rows[same], gi[same]  # a colliding row leaves its group (none expected)
    size = np.bincount(gi)
    keep = size > 1
    remap = np.cumsum(keep) - 1
    rows, gi = rows[keep[gi]], remap[gi[keep[gi]]]
    size = np.bincount(gi)
    if size.max() > 3:
        raise SystemExit(f"a group of {size.max()} rows: the members array holds three")
    members = np.full((size.size, 3), -1, dtype=np.int64)
    pos = np.arange(rows.size) - np.r_[0, np.cumsum(size)[:-1]][gi]
    members[gi, pos] = rows
    members = np.sort(np.where(members < 0, np.iinfo(np.int64).max, members), axis=1)
    members[members == np.iinfo(np.int64).max] = -1
    return Groups(members, size, collisions)


def composition(G: Groups) -> dict[str, int]:
    out = {}
    for size, names in ((2, ("TT", "TV", "VV")), (3, ("TTT", "TTV", "TVV", "VVV"))):
        nv = G.n_val[G.size == size]
        for j, name in enumerate(names):
            out[name] = int((nv == j).sum())
    return out


def uniform_composition(n2: int, n3: int, p_t: float) -> dict[str, float]:
    """Expected kinds of groups if every copy sits at a uniformly random visible row (train share p_t)."""
    p_v = 1.0 - p_t
    return {"TT": n2 * p_t ** 2, "TV": n2 * 2 * p_t * p_v, "VV": n2 * p_v ** 2,
            "TTT": n3 * p_t ** 3, "TTV": n3 * 3 * p_t ** 2 * p_v, "TVV": n3 * 3 * p_t * p_v ** 2, "VVV": n3 * p_v ** 3}


def runs_test(seq: np.ndarray) -> dict[str, float]:
    """Wald-Wolfowitz runs test of a 0/1 sequence: runs, expected runs, z (negative: clustered)."""
    s = np.asarray(seq, dtype=bool)
    n1, n = int(s.sum()), s.size
    n0 = n - n1
    runs = 1 + int(np.count_nonzero(s[1:] != s[:-1]))
    mu = 1 + 2.0 * n1 * n0 / n
    var = 2.0 * n1 * n0 * (2.0 * n1 * n0 - n) / (n * n * (n - 1.0))
    return {"n": n, "ones": n1, "runs": runs, "expected": mu, "z": (runs - mu) / math.sqrt(var)}


def triangular_cdf(d: np.ndarray, m: float) -> np.ndarray:
    """CDF of |i - j| for two independent uniform positions on [0, m)."""
    x = np.clip(np.asarray(d, dtype=np.float64) / m, 0.0, 1.0)
    return 1.0 - (1.0 - x) ** 2


def block_copies(pairs: np.ndarray, n: int) -> int:
    """Pairs (i, j), i < j, whose neighbours (i + 1, j + 1) are a pair too."""
    key = np.sort(pairs[:, 0] * n + pairs[:, 1])
    nxt = (pairs[:, 0] + 1) * n + (pairs[:, 1] + 1)
    p = np.searchsorted(key, nxt)
    return int(np.count_nonzero((p < key.size) & (key[np.minimum(p, key.size - 1)] == nxt)))


def member_pairs(G: Groups) -> np.ndarray:
    m = G.members
    out = [m[:, [0, 1]]]
    three = G.size == 3
    out += [m[three][:, [0, 2]], m[three][:, [1, 2]]]
    return np.concatenate(out)


def poisson_check(s1: int, s2: int, s3: int) -> dict[str, float]:
    """Multiplicities if the backgrounds were drawn with replacement from a pool (visible copies: Poisson)."""
    lam = 2.0 * s2 / s1
    return {"lambda": lam, "s3_expected": s2 * lam / 3.0, "s3_observed": s3, "s4_expected": s2 * lam ** 2 / 12.0,
            "s3_ratio": s3 / (s2 * lam / 3.0)}


def placement_model(n2: int, n3: int) -> dict[str, float]:
    """Groups of the whole file if every copy sits at a uniformly random row of N_FILE: visible groups are thinned
    copies; returns the file's pairs and triples and the expected validation and test rows with a training twin."""
    r = VISIBLE / N_FILE
    p3 = n3 / r ** 3
    p2 = (n2 - p3 * 3 * r ** 2 * (1 - r)) / r ** 2
    p_t, p_x = TRAIN_END / N_FILE, (N_FILE - VISIBLE) / N_FILE  # p_x: the share of the validation or test rows

    def twins(p_split: float) -> float:  # members of one split with at least one training co-member
        return p2 * 2 * p_split * p_t + p3 * 3 * p_split * (1 - (1 - p_t) ** 2)
    return {"file_pairs": p2, "file_triples": p3, "val_rows_with_training_twin": twins(p_x),
            "test_rows_with_training_twin": twins(p_x), "test_rows_with_validation_twin":
                p2 * 2 * p_x * p_x + p3 * 3 * p_x * (1 - (1 - p_x) ** 2)}


# ---------------------------------------------------------------- AUC components
def v01(pos_sorted: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Per background: the share of the positives scored above it (ties half). Its mean is the AUC."""
    return 1.0 - (np.searchsorted(pos_sorted, neg, "left") + np.searchsorted(pos_sorted, neg, "right")) / (
        2.0 * pos_sorted.size)


def v10(pos: np.ndarray, neg_sorted: np.ndarray) -> np.ndarray:
    """Per positive: the share of the backgrounds scored below it (ties half). Its mean is the AUC."""
    return (np.searchsorted(neg_sorted, pos, "left") + np.searchsorted(neg_sorted, pos, "right")) / (
        2.0 * neg_sorted.size)


def se_diff(pos: np.ndarray, a: np.ndarray, b: np.ndarray, pos_sorted: np.ndarray | None = None) -> float:
    """DeLong SE of AUC(pos vs a) - AUC(pos vs b) for disjoint sets of backgrounds a and b (shared positives)."""
    ps = np.sort(pos) if pos_sorted is None else pos_sorted
    c10 = v10(pos, np.sort(a)) - v10(pos, np.sort(b))
    va, vb = v01(ps, a), v01(ps, b)
    return float(math.sqrt(np.var(c10, ddof=1) / c10.size + np.var(va, ddof=1) / va.size
                           + np.var(vb, ddof=1) / vb.size))


def ks_crit(n: int, m: int, alpha: float) -> float:
    return math.sqrt(-0.5 * math.log(alpha / 2.0)) * math.sqrt((n + m) / (n * m))


# ---------------------------------------------------------------- self-test
def self_test() -> int:
    rng = np.random.default_rng(0)
    global TRAIN_END
    keep = TRAIN_END
    TRAIN_END = 80  # rows [0, 80) "training", [80, 100) "validation"
    try:
        A = rng.standard_normal((100, 28)).astype(np.float32)
        A[50] = A[10]  # TT
        A[85] = A[20]  # TV
        A[90], A[95] = A[30], A[30]  # TVV
        A[60], A[88] = A[40], A[40]  # TTV
        A[12], A[13] = A[2], A[2]  # TTT
        A[5] = A[3]
        A[5, 7] = np.nextafter(A[5, 7], np.float32(9))  # one bit away: not a twin
        A[99] = A[81]  # VV
        G = find_groups(A, chunk=33)
        assert G.collisions == 0 and sorted(G.size.tolist()) == [2, 2, 2, 3, 3, 3], G.size
        assert composition(G) == {"TT": 1, "TV": 1, "VV": 1, "TTT": 1, "TTV": 1, "TVV": 1, "VVV": 0}, composition(G)
        assert {tuple(r) for r in G.members.tolist()} == {(10, 50, -1), (20, 85, -1), (81, 99, -1), (30, 90, 95),
                                                          (40, 60, 88), (2, 12, 13)}, G.members
        assert sorted(G.n_train.tolist()) == [0, 1, 1, 2, 2, 3] and sorted(G.n_val.tolist()) == [0, 0, 1, 1, 2, 2]
        assert block_copies(member_pairs(G), 100) == 0
        B = A.copy()
        B[14] = B[2]  # a fourth copy: more than a group may hold
        try:
            find_groups(B)
        except SystemExit:
            pass
        else:
            raise AssertionError("a group of four rows was not refused")
    finally:
        TRAIN_END = keep
    assert block_copies(np.array([[3, 40], [4, 41], [9, 60]]), 100) == 1
    e = uniform_composition(1000, 100, 10 / 10.5)
    assert abs(e["TT"] / e["VV"] - 400.0) < 1e-9 and abs(sum(e.values()) - 1100) < 1e-9
    u = rng.integers(0, 10_500, size=(20_000, 2))
    d = np.abs(u[:, 0] - u[:, 1])
    assert sps.kstest(d[d > 0], lambda x: triangular_cdf(x, 10_500)).pvalue > 0.001
    assert abs(runs_test(rng.random(100_000) < 0.3)["z"]) < 4
    assert runs_test(np.repeat([0, 1] * 50, 1000))["z"] < -100
    pc = poisson_check(1_000_000, 50_000, 1_667)
    assert abs(pc["lambda"] - 0.1) < 1e-12 and abs(pc["s3_ratio"] - 1.0) < 1e-3
    pm = placement_model(int(1e5 * (10.5 / 11) ** 2), 0)
    assert abs(pm["file_pairs"] - 1e5) < 1 and pm["file_triples"] == 0
    y = (rng.random(3000) < 0.5).astype(np.float64)
    s = np.round(np.clip(0.5 + 0.3 * (y - 0.5) + 0.2 * rng.standard_normal(3000), 0, 1), 3)  # ties
    pos, neg = s[y == 1], s[y == 0]
    ps = np.sort(pos)
    assert abs(v01(ps, neg).mean() - roc_auc(y, s)) < 1e-12 and abs(v10(pos, np.sort(neg)).mean() - roc_auc(y, s)) < 1e-12
    from labmind.stats import auc_ci
    se1 = math.sqrt(np.var(v10(pos, np.sort(neg)), ddof=1) / pos.size + np.var(v01(ps, neg), ddof=1) / neg.size)
    assert abs(se1 - auc_ci(y, s)["se"]) < 1e-9 * se1
    half = neg.size // 2
    assert se_diff(pos, neg[:half], neg[half:]) > 0
    assert abs(ks_crit(22_837, 212_050, 0.05) - 0.009458) < 2e-6
    # the I006 rule wiring with made-up numbers: an arm whose drop is lower by more than 2 SD is supported
    ctl = arm_stats([{"drop": d_, "kept": 0.8966, "live_drop": 0.004, "peak_epoch": 28, "live_epoch": 33}
                     for d_ in (0.0080, 0.0085, 0.0090)])
    arm = arm_stats([{"drop": d_, "kept": 0.8967, "live_drop": 0.003, "peak_epoch": 30, "live_epoch": 34}
                     for d_ in (0.0030, 0.0032, 0.0034)])
    assert control_rule(ctl)["informative"] and arm_verdict(arm, ctl, True)["verdict"] == "supported"
    try:
        _guard(Path("eval/test@ema1_best_scores.npz"))
    except SystemExit:
        pass
    else:
        raise AssertionError("the guard let a test file through")
    print("self-test passed: groups and their kinds, block copies, uniform placement, runs and Poisson checks, AUC "
          "components and their SEs, KS critical values, the I006 rule's wiring and the guard, on made-up data")
    return 0


# ---------------------------------------------------------------- checkpoints
def load(run: str, ckpt: str):
    d = ROOT / "runs" / run
    cfg = load_yaml(_guard(d / "config.yaml"))
    fname = "last.pt" if ckpt == "final" else f"{ckpt}.pt"
    saved = torch.load(_guard(d / "checkpoints" / fname), map_location="cpu", weights_only=True)
    state = {k.removeprefix("_orig_mod."): v for k, v in saved["model"].items()}
    model = build_model(len(FEATURE_NAMES), cfg["model"])
    model.load_state_dict(state)
    model.eval()
    if any(t.device.type != "cpu" for t in list(model.parameters()) + list(model.buffers())):
        raise SystemExit("the network is not on the CPU")
    return model, saved, cfg, d


_METRICS: dict[str, dict[int, dict]] = {}


def val_records(d: Path) -> dict[int, dict]:
    if str(d) not in _METRICS:
        _, evals, _ = parse_metrics(_guard(d / "metrics.jsonl"))
        _METRICS[str(d)] = {int(e["epoch"]): e for e in evals if e.get("split", "val") == "val"}
    return _METRICS[str(d)]


def expected(run: str, ckpt: str, saved: dict, cfg: dict, d: Path) -> dict:
    """The stored readout a checkpoint must reproduce: (epoch, val AUC, rows, saved score file or None, bn)."""
    S = read_json(d / "summary.json")
    bn = None
    if ckpt == "final":
        v = read_json(d / "eval" / "val.json")
        ep = int(saved["state"]["epoch"])
        ok = v.get("checkpoint") == "final" and int(v["epoch"]) == ep
        return {"epoch": ep, "auc": float(v["auc"]), "n": int(v["n"]), "scores": d / "eval" / "val_scores.npz",
                "consistent": ok, "bn": None}
    if ckpt in ("ema1_best", "ema1"):
        ema = S["ema"]
        ref = ema["best"]["ema1"] if ckpt == "ema1_best" else {"epoch": int(S["epochs_completed"]),
                                                               "auc": ema["final"]["ema1"]["auc"]}
        ok = int(saved["epoch"]) == int(ref["epoch"]) and float(saved["val_auc"]) == float(ref["auc"])
        if (cfg.get("model") or {}).get("norm") == "batch":
            layers = batchnorm_layers_of(saved, cfg)
            b = saved.get("bn_reestimate") or {}
            bn = bool(b) and all(n == int(b.get("batches", -1)) for n in layers)
            ok = ok and bn
        f = d / "eval" / f"val@{ckpt}_scores.npz"
        return {"epoch": int(saved["epoch"]), "auc": float(ref["auc"]), "n": 500_000,
                "scores": f if f.is_file() else None, "consistent": ok, "bn": bn}
    if ckpt.startswith("epoch_"):
        ep = int(ckpt.removeprefix("epoch_"))
        rec = val_records(d).get(ep)
        return {"epoch": ep, "auc": float(rec["auc"]) if rec else None, "n": 500_000, "scores": None,
                "consistent": int(saved["state"]["epoch"]) == ep, "bn": None}
    raise ValueError(ckpt)


def batchnorm_layers_of(saved: dict, cfg: dict) -> list[int]:
    model = build_model(len(FEATURE_NAMES), cfg["model"])
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in saved["model"].items()})
    return [int(m.num_batches_tracked) for m in batchnorm_layers(model)]


# ---------------------------------------------------------------- categories of rows
@dataclass
class Cats:
    yv: np.ndarray  # validation labels (float64)
    pos: np.ndarray  # mask over validation rows
    neg: np.ndarray  # mask over validation rows
    dup: np.ndarray  # mask over the validation backgrounds: a training twin
    v1: np.ndarray  # mask over the validation backgrounds: one training twin
    v2: np.ndarray  # two training twins
    seen: np.ndarray  # a training twin in the first PREFIX rows (one-epoch runs)
    tr_rows: np.ndarray  # training rows scored: s1 sample, s2 sample, s3 (in this order)
    s1: slice
    s2: slice
    s3: slice
    s1_in: np.ndarray  # mask over the s1 sample: row < PREFIX

    @property
    def w(self) -> float:
        return float(self.dup.mean())


def categories(G: Groups, Y: np.ndarray) -> tuple[Cats, dict]:
    yv = Y[TRAIN_END:VISIBLE].astype(np.float64)
    n_val = VISIBLE - TRAIN_END
    twins = np.zeros(n_val, dtype=np.int64)
    first_twin = np.full(n_val, np.iinfo(np.int64).max, dtype=np.int64)
    m = G.members
    for col in range(3):
        rows = m[:, col]
        is_v = rows >= TRAIN_END
        for other in range(3):
            if other == col:
                continue
            o = m[:, other]
            t = is_v & (o >= 0) & (o < TRAIN_END)
            np.add.at(twins, rows[t] - TRAIN_END, 1)
            np.minimum.at(first_twin, rows[t] - TRAIN_END, o[t])
    neg = yv == 0
    if (twins[yv == 1] > 0).any():
        raise SystemExit("a validation positive has a training twin")
    tn = twins[neg]
    rng = np.random.default_rng(SEED)
    in_group = np.zeros(TRAIN_END, dtype=bool)
    r = m[(m >= 0) & (m < TRAIN_END)]
    in_group[r] = True
    single = np.nonzero((Y[:TRAIN_END] == 0) & ~in_group)[0]
    nt = G.n_train
    pair_rep = m[(nt == 2), 0]  # first training member of groups with two training rows (TT and TTV)
    trip_rep = m[(nt == 3), 0]
    s1 = np.sort(rng.choice(single, SAMPLE, replace=False))
    s2 = np.sort(rng.choice(pair_rep, min(SAMPLE, pair_rep.size), replace=False))
    tr_rows = np.concatenate([s1, s2, np.sort(trip_rep)])
    assert tr_rows.max() < TRAIN_END and not (Y[tr_rows] != 0).any()
    C = Cats(yv=yv, pos=yv == 1, neg=neg, dup=tn > 0, v1=tn == 1, v2=tn == 2,
             seen=first_twin[neg] < PREFIX, tr_rows=tr_rows, s1=slice(0, s1.size),
             s2=slice(s1.size, s1.size + s2.size), s3=slice(s1.size + s2.size, tr_rows.size), s1_in=s1 < PREFIX)
    info = {"validation_backgrounds": int(neg.sum()), "dup": int(C.dup.sum()), "v1": int(C.v1.sum()),
            "v2": int(C.v2.sum()), "w": C.w, "training_singletons": int(single.size), "s1_sample": int(s1.size),
            "within_training_pairs": int(pair_rep.size), "s2_sample": int(s2.size), "s3": int(trip_rep.size),
            "dup_with_twin_in_first_3M": int(C.seen[C.dup].sum()), "s1_sample_in_first_3M": int(C.s1_in.sum())}
    return C, info


# ---------------------------------------------------------------- c. one checkpoint's numbers
def numbers(SV: np.ndarray, ST: np.ndarray | None, C: Cats, prefix: bool = False) -> dict:
    """AUCs of the validation positives against each set of backgrounds, per copy, and the evaluation SEs (as given)."""
    per_copy = []
    for k in range(SV.shape[0]):
        pos = SV[k][C.pos]
        ps = np.sort(pos)
        vn = v01(ps, SV[k][C.neg])
        a = {"all": vn.mean(), "nodup": vn[~C.dup].mean(), "dup": vn[C.dup].mean(), "v1": vn[C.v1].mean(),
             "v2": vn[C.v2].mean()}
        if ST is not None:
            vt = v01(ps, ST[k])
            a.update(s1=vt[C.s1].mean(), s2=vt[C.s2].mean(), s3=vt[C.s3].mean())
            if prefix:
                a.update(s1_in=vt[C.s1][C.s1_in].mean(), s1_out=vt[C.s1][~C.s1_in].mean())
        if prefix:
            a.update(dup_seen=vn[C.dup & C.seen].mean(), dup_unseen=vn[C.dup & ~C.seen].mean())
        per_copy.append({key: float(v) for key, v in a.items()})
    out: dict = {"copies": per_copy}
    pos, negs = SV[0][C.pos], SV[0][C.neg]
    ps = np.sort(pos)
    se = {"excess": se_diff(pos, negs[C.dup], negs[~C.dup], ps)}
    se["all_minus_nodup"] = C.w * se["excess"]
    if ST is not None:
        tr = ST[0]
        se.update(v1_minus_s1=se_diff(pos, negs[C.v1], tr[C.s1], ps), s2_minus_v1=se_diff(pos, tr[C.s2], negs[C.v1], ps),
                  s1_minus_v0=se_diff(pos, tr[C.s1], negs[~C.dup], ps), s2_minus_s1=se_diff(pos, tr[C.s2], tr[C.s1], ps))
        if prefix:
            se.update(s1_in_minus_out=se_diff(pos, tr[C.s1][C.s1_in], tr[C.s1][~C.s1_in], ps))
    if prefix:
        se.update(unseen_minus_v0=se_diff(pos, negs[C.dup & ~C.seen], negs[~C.dup], ps),
                  seen_minus_unseen=se_diff(pos, negs[C.dup & C.seen], negs[C.dup & ~C.seen], ps))
    out["se"] = se
    if SV.shape[0] > 1:
        m8 = SV.mean(0)
        pos8 = np.sort(m8[C.pos])
        vn = v01(pos8, m8[C.neg])
        out["mean8"] = {"all": float(vn.mean()), "nodup": float(vn[~C.dup].mean()), "dup": float(vn[C.dup].mean())}
    return out


def derived(r: dict, w: float) -> dict:
    """Differences of one checkpoint's numbers (as given, and over the copies when there are copies)."""
    c0 = r["copies"][0]
    out = {"all": c0["all"], "nodup": c0["nodup"], "all_minus_nodup": c0["all"] - c0["nodup"],
           "excess": c0["dup"] - c0["nodup"]}
    if "s1" in c0:
        out.update({f"{k}_minus_v0": c0[k] - c0["nodup"] for k in ("v1", "v2", "s1", "s2", "s3")})
        out.update(v1_minus_s1=c0["v1"] - c0["s1"], s2_minus_v1=c0["s2"] - c0["v1"], s2_minus_s1=c0["s2"] - c0["s1"],
                   s3_minus_s2=c0["s3"] - c0["s2"])
    if len(r["copies"]) > 1:
        cs = r["copies"][1:]
        ex = [c["dup"] - c["nodup"] for c in cs]
        out.update(excess_by_copy={LABELS[k]: r["copies"][k]["dup"] - r["copies"][k]["nodup"]
                                   for k in range(N_ELEMENTS)},
                   excess_copies=float(np.mean(ex)), persisting=w * float(np.mean(ex)),
                   removed_by_copies=w * (out["excess"] - float(np.mean(ex))),
                   gain8_all=r["mean8"]["all"] - c0["all"], gain8_nodup=r["mean8"]["nodup"] - c0["nodup"])
        if "s1" in c0:
            out.update(s1_minus_v0_copies=float(np.mean([c["s1"] - c["nodup"] for c in cs])),
                       v1_minus_s1_copies=float(np.mean([c["v1"] - c["s1"] for c in cs])))
    return out


def score(model, X: torch.Tensor, group: SymmetryGroup, k: int, bs: int) -> np.ndarray:
    x = X if k == 0 else group.apply(X, k)
    with torch.no_grad():
        return predict(model, x, torch.zeros(x.shape[0]), bs)[1]


def read_checkpoint(run: str, ckpt: str, copies: bool, with_train: bool, XV, XT, group, C: Cats, cache: Path | None,
                    prefix: bool = False) -> dict:
    key = f"{run.replace('/', '__')}__{ckpt}"
    if cache is not None and (cache / f"{key}.json").is_file():
        r = json.loads((cache / f"{key}.json").read_text())
        if r.get("copies_read") == copies and r.get("with_train") == with_train:
            return r
    t0 = time.time()
    model, saved, cfg, d = load(run, ckpt)
    exp = expected(run, ckpt, saved, cfg, d)
    bs = int((cfg.get("runtime") or {}).get("eval_batch_size", 65536))
    K = N_ELEMENTS if copies else 1
    SV = np.stack([score(model, XV, group, k, bs) for k in range(K)])
    ST = np.stack([score(model, XT, group, k, bs) for k in range(K)]) if with_train else None
    n = exp["n"]
    auc_cpu = roc_auc(C.yv[:n], SV[0][:n])
    check = {"consistent": bool(exp["consistent"]), "bn": exp["bn"], "epoch": exp["epoch"], "rows_compared": n,
             "stored_auc": exp["auc"], "cpu_auc": float(auc_cpu),
             "auc_ok": exp["auc"] is None or abs(auc_cpu - exp["auc"]) <= CHECK_TOL}
    if exp["scores"] is not None:
        z = np.load(_guard(exp["scores"]))
        same = bool(np.array_equal(z["y"].astype(np.float64), C.yv[:z["y"].size]))
        check.update(same_events=same, max_abs_score_diff=float(np.max(np.abs(SV[0][:z["score"].size]
                                                                                - z["score"].astype(np.float64)))))
    check["ok"] = bool(check["consistent"] and check["auc_ok"] and check.get("same_events", True)
                       and check.get("max_abs_score_diff", 0.0) < 1e-4 and check["bn"] is not False)
    r = numbers(SV, ST, C, prefix)
    r.update(run=run, checkpoint=ckpt, check=check, copies_read=copies, with_train=with_train,
             seconds=time.time() - t0)
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        (cache / f"{key}.json").write_text(json.dumps(r) + "\n")
        if copies:
            np.savez(cache / f"{key}.npz", given=SV[0].astype(np.float32), mean8=SV.mean(0).astype(np.float32))
    log(f"{run} @ {ckpt}: all {r['copies'][0]['all']:.6f}, nodup {r['copies'][0]['nodup']:.6f}, check "
        f"{'ok' if check['ok'] else 'FAILED'} ({time.time() - t0:.0f} s)")
    return r


def cached_scores(run: str, ckpt: str, cache: Path) -> dict[str, np.ndarray]:
    z = np.load(cache / f"{run.replace('/', '__')}__{ckpt}.npz")
    return {"given": z["given"].astype(np.float64), "mean8": z["mean8"].astype(np.float64)}


def excess_split(res: dict, cinfo: dict, w: float) -> dict:
    """The excess split into memorization at equal exposure and the rest (as given and on the copies), per copy for
    E028, and all minus without against w x (s1 - v0) over every checkpoint read except the one-epoch runs."""
    f2 = cinfo["v2"] / cinfo["dup"]
    f1 = 1.0 - f2

    def parts(c: dict) -> dict:
        return {"excess": c["dup"] - c["nodup"], "mem": f1 * (c["s1"] - c["nodup"]), "rest": f1 * (c["v1"] - c["s1"]),
                "v2": f2 * (c["v2"] - c["nodup"]), "s1_minus_v0": c["s1"] - c["nodup"]}
    print(f"\nthe excess split at the kept checkpoints (mean ± SD over seeds): excess = f1 x (s1 - v0) + f1 x (v1 - s1) + "
          f"f2 x (v2 - v0), f1 = {f1:.4f} (dup rows with one training twin), f2 = {f2:.4f} (two). s1 - v0: memorization "
          f"of ordinary training backgrounds seen once per epoch (training rows in no group against unseen ones); "
          f"v1 - s1: repeated against ordinary events at the same exposure (> 0 if the repeated events were easier); "
          f"copies: the mean of the seven transformed copies")
    print("| model | read on | excess | f1 x (s1 - v0) | f1 x (v1 - s1) (SE) | f2 x (v2 - v0) | share in f1 x (s1 - v0) |")
    print("|---|---|---|---|---|---|---|")
    split = {}
    for key, label, runs, kept in FAMILIES:
        for view in ("as given", "copies"):
            P = [[parts(c) for c in (res[run][kept]["copies"][:1] if view == "as given" else res[run][kept]["copies"][1:])]
                 for run in runs]
            g = lambda n: np.array([np.mean([p[n] for p in ps]) for ps in P])  # noqa: E731
            se_rest = f1 * np.mean([res[run][kept]["se"]["v1_minus_s1"] for run in runs])
            split[f"{key} {view}"] = {n: g(n).tolist() for n in ("excess", "mem", "rest", "v2", "s1_minus_v0")}
            print(f"| {key} | {view} | {ms(g('excess'))} | {ms(g('mem'))} | {ms(g('rest'))}"
                  f"{f' ({se_rest:.5f})' if view == 'as given' else ''} | {ms(g('v2'))} | "
                  f"{np.mean(g('mem') / g('excess')):.2f} |")
    print("(SE of f1 x (v1 - s1): DeLong per seed, mean over seeds; the seeds share the rows, so it is about the SE of "
          "the five-seed mean too)")
    e028_runs_ = dict((k, r) for k, _, r, _ in FAMILIES)["E028"]
    ex_k = np.array([np.mean([res[run]["ema1_best"]["copies"][k]["dup"] - res[run]["ema1_best"]["copies"][k]["nodup"]
                              for run in e028_runs_]) for k in range(N_ELEMENTS)])
    mem_k = np.array([np.mean([res[run]["ema1_best"]["copies"][k]["s1"] - res[run]["ema1_best"]["copies"][k]["nodup"]
                               for run in e028_runs_]) for k in range(N_ELEMENTS)])
    print("E028 per copy, mean over seeds, excess / s1 - v0: " + ", ".join(
        f"{lab} {ex_k[k]:+.5f} / {mem_k[k]:+.5f}" for k, lab in enumerate(LABELS))
          + f"; correlation over the eight {np.corrcoef(ex_k, mem_k)[0, 1]:.2f}")
    sc_x, sc_y = [], []
    for run, v in res.items():
        if run in PREFIX_RUNS:
            continue  # one-epoch runs on 3M rows: most of s1 was never seen
        for ck, r in v.items():
            c0 = r["copies"][0]
            sc_x.append(w * (c0["s1"] - c0["nodup"]))
            sc_y.append(c0["all"] - c0["nodup"])
    sc_x, sc_y = np.array(sc_x), np.array(sc_y)
    slope0 = float((sc_x * sc_y).sum() / (sc_x ** 2).sum())
    ols = np.polyfit(sc_x, sc_y, 1)
    print(f"every checkpoint read (except the one-epoch runs), {sc_x.size}: all - without against w x (s1 - v0): "
          f"correlation {np.corrcoef(sc_x, sc_y)[0, 1]:.3f}; least squares through the origin, slope {slope0:.3f}; with an "
          f"intercept, slope {ols[0]:.3f}, intercept {ols[1]:+.6f}; all - without minus w x (s1 - v0): "
          f"{(sc_y - sc_x).mean():+.6f} on average ({(sc_y - sc_x).min():+.6f} to {(sc_y - sc_x).max():+.6f}); w x (s1 - v0) "
          f"from {sc_x.min():.5f} to {sc_x.max():.5f}")
    across = {"n": int(sc_x.size), "corr": float(np.corrcoef(sc_x, sc_y)[0, 1]), "slope_origin": slope0,
              "ols": [float(ols[0]), float(ols[1])], "resid_mean": float((sc_y - sc_x).mean()),
              "resid_range": [float((sc_y - sc_x).min()), float((sc_y - sc_x).max())],
              "x_range": [float(sc_x.min()), float(sc_x.max())]}
    return {"f1": f1, "f2": f2, "by_family": split,
            "e028_per_copy": {lab: {"excess": float(ex_k[k]), "s1_minus_v0": float(mem_k[k])}
                              for k, lab in enumerate(LABELS)},
            "across": across}


# ---------------------------------------------------------------- d. helpers
def paired_t(diffs) -> dict:
    d = np.asarray(diffs, dtype=np.float64)
    n = d.size
    m, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    q = student_t_ppf(0.975, n - 1)
    t = m / se if se > 0 else float("inf")
    return {"mean": m, "sd": sd, "ci95": [m - q * se, m + q * se], "t": t, "p": 2 * student_t_sf(abs(t), n - 1)}


def ms(v) -> str:
    v = np.asarray(v, dtype=np.float64)
    return f"{v.mean():+.5f} ± {v.std(ddof=1):.5f}" if v.size > 1 else f"{v.mean():+.5f}"


# ---------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--cache", type=Path, default=None, help="directory for each checkpoint's numbers and scores")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    torch.set_num_threads(args.threads)
    out: dict = {"script": "analysis/i007_duplicates.py", "torch": torch.__version__, "threads": torch.get_num_threads(),
                 "families": {k: runs for k, _, runs, _ in FAMILIES}}

    proc = ROOT / "data" / "processed"
    Xm = np.load(proc / "X.npy", mmap_mode="r")
    Ym = np.load(proc / "y.npy", mmap_mode="r")
    manifest = json.loads((proc / "manifest.json").read_text())
    if manifest["features"] != FEATURE_NAMES or Xm.shape[0] != N_FILE:
        raise SystemExit("data/processed is not the 11M-row file of higgs.data")
    log("reading rows [0, 10.5M) (the test rows are not read)")
    X = np.asarray(Xm[:VISIBLE])
    Y = np.asarray(Ym[:VISIBLE]).astype(np.int8)
    assert X.shape[0] == VISIBLE == Y.shape[0]
    print(f"I007, duplicated rows of UCI HIGGS (training and validation rows only): {proc} (sha256 "
          f"{manifest['source_sha256'][:12]}), rows [0, {VISIBLE:,}) read, [{VISIBLE:,}, {N_FILE:,}) not read; torch "
          f"{torch.__version__} on the CPU, {torch.get_num_threads()} threads")

    # ========================================================== a. where the twins sit
    log("a. groups of byte-identical rows")
    G = find_groups(X)
    comp = composition(G)
    n2, n3 = int((G.size == 2).sum()), int((G.size == 3).sum())
    p_t = TRAIN_END / VISIBLE
    expc = uniform_composition(n2, n3, p_t)
    bg = Y == 0
    in_group = np.zeros(VISIBLE, dtype=bool)
    in_group[G.members[G.members >= 0]] = True
    rows_in = int(in_group.sum())
    print("\n== a. Where the repeated rows sit ==")
    print(f"groups of byte-identical rows among the {VISIBLE:,} visible rows: {G.size.size:,} ({n2:,} pairs, {n3:,} "
          f"triples, none larger); {rows_in:,} rows in them, all background: {bool((Y[in_group] == 0).all())}; equal "
          f"hashes with different rows: {G.collisions}")
    print("kinds of groups by their members' splits (T training, V validation), against every copy at a uniformly "
          "random visible row:")
    print("| kind | groups | expected | (obs - exp) / sqrt(exp) |")
    print("|---|---|---|---|")
    for k in comp:
        print(f"| {k} | {comp[k]:,} | {expc[k]:,.1f} | {(comp[k] - expc[k]) / math.sqrt(expc[k]):+.2f} |")
    chi_p = sps.chisquare([comp["TT"], comp["TV"], comp["VV"]], [expc["TT"], expc["TV"], expc["VV"]])
    chi_t = sps.chisquare([comp["TTT"], comp["TTV"], comp["TVV"] + comp["VVV"]],
                          [expc["TTT"], expc["TTV"], expc["TVV"] + expc["VVV"]])
    print(f"chi-square, pairs: {chi_p.statistic:.2f} (2 df, p {chi_p.pvalue:.3f}); triples (TVV and VVV merged): "
          f"{chi_t.statistic:.2f} (2 df, p {chi_t.pvalue:.3f})")
    # windows
    nw = VISIBLE // WINDOW
    win_bg = bg.reshape(nw, WINDOW).sum(1)
    win_rep = in_group.reshape(nw, WINDOW).sum(1)
    share = win_rep.sum() / win_bg.sum()
    chi_w = sps.chi2_contingency(np.stack([win_rep, win_bg - win_rep]))
    z_w = (win_rep - share * win_bg) / np.sqrt(share * (1 - share) * win_bg)
    print(f"repeated rows per {WINDOW:,}-row window ({nw} windows): share of the backgrounds {share:.5f} overall, "
          f"{(win_rep / win_bg).min():.5f} to {(win_rep / win_bg).max():.5f} per window; homogeneity chi-square "
          f"{chi_w.statistic:.1f} ({chi_w.dof} df, p {chi_w.pvalue:.3f}); largest |z| of a window {np.abs(z_w).max():.2f}; "
          f"training windows {(win_rep[:TRAIN_END // WINDOW] / win_bg[:TRAIN_END // WINDOW]).mean():.5f}, validation "
          f"windows {(win_rep[TRAIN_END // WINDOW:] / win_bg[TRAIN_END // WINDOW:]).mean():.5f}")
    # offsets
    pairs2 = G.members[G.size == 2][:, :2]
    d2 = pairs2[:, 1] - pairs2[:, 0]
    ks_all = sps.kstest(d2, lambda x: triangular_cdf(x, VISIBLE))
    tt = pairs2[:, 1] < TRAIN_END
    tv = (pairs2[:, 0] < TRAIN_END) & (pairs2[:, 1] >= TRAIN_END)
    vv = pairs2[:, 0] >= TRAIN_END
    ks_tt = sps.kstest(d2[tt], lambda x: triangular_cdf(x, TRAIN_END))
    ks_vv = sps.kstest(d2[vv], lambda x: triangular_cdf(x, VISIBLE - TRAIN_END))
    ks_tv_t = sps.kstest(pairs2[tv, 0] / TRAIN_END, "uniform")
    ks_tv_v = sps.kstest((pairs2[tv, 1] - TRAIN_END) / (VISIBLE - TRAIN_END), "uniform")
    allp = member_pairs(G)
    dall = allp[:, 1] - allp[:, 0]
    vals, cnt = np.unique(dall, return_counts=True)
    blocks = block_copies(allp, VISIBLE)
    exp_small = {dd: float(d2.size * triangular_cdf(dd, VISIBLE)) for dd in (100, 1_000, 10_000)}
    print(f"offsets between the two rows of each pair ({d2.size:,} pairs): min {d2.min():,}, median {np.median(d2):,.0f}, "
          f"max {d2.max():,}; KS against uniform placement on the visible rows {ks_all.statistic:.5f} (p "
          f"{ks_all.pvalue:.3f}); TT pairs against [0, 10M) {ks_tt.statistic:.5f} (p {ks_tt.pvalue:.3f}); VV pairs "
          f"against [10M, 10.5M) {ks_vv.statistic:.4f} (p {ks_vv.pvalue:.3f}); TV pairs, the training row against "
          f"uniform on [0, 10M) {ks_tv_t.statistic:.4f} (p {ks_tv_t.pvalue:.3f}), the validation row on [10M, 10.5M) "
          f"{ks_tv_v.statistic:.4f} (p {ks_tv_v.pvalue:.3f})")
    print(f"pairs closer than 100 / 1,000 / 10,000 rows: {int((d2 < 100).sum())} / {int((d2 < 1000).sum())} / "
          f"{int((d2 < 10000).sum())} (uniform placement: {exp_small[100]:.1f} / {exp_small[1000]:.1f} / "
          f"{exp_small[10000]:.1f}); the most frequent offset over all {dall.size:,} member pairs occurs {cnt.max()} "
          f"times ({int((cnt >= 2).sum())} offsets occur twice or more); block copies (pairs whose next rows are a pair "
          f"too): {blocks}")
    rt_labels = runs_test(Y == 1)
    rt_rep = runs_test(in_group[bg])
    print(f"runs tests along the file: labels of the visible rows z {rt_labels['z']:+.2f}; repeated (1) or not (0) "
          f"among the backgrounds in file order z {rt_rep['z']:+.2f} (negative z: clustered)")
    s1_vis = int(bg.sum()) - rows_in
    pc = poisson_check(s1_vis, n2, n3)
    pm = placement_model(n2, n3)
    print(f"multiplicities: {s1_vis:,} backgrounds once, {n2:,} twice, {n3:,} three times, none more. Drawn with "
          f"replacement from a pool (Poisson, lambda {pc['lambda']:.4f} from the pairs), the backgrounds would show "
          f"{pc['s3_expected']:,.0f} triples ({n3:,} seen, {pc['s3_ratio']:.2f} of it) and {pc['s4_expected']:,.0f} "
          f"quadruples (0 seen)")
    val_twin_rows = int(((G.members >= TRAIN_END) & (G.n_train[:, None] > 0)).sum())
    print(f"uniform placement over the whole file (copies thinned by the {N_FILE - VISIBLE:,} unread rows): "
          f"{pm['file_pairs']:,.0f} pairs and {pm['file_triples']:,.0f} triples in the file; it predicts "
          f"{pm['val_rows_with_training_twin']:,.0f} validation rows with a training twin ({val_twin_rows:,} seen) and "
          f"as many test rows ({pm['test_rows_with_training_twin'] / (N_FILE - VISIBLE):.2%} of them), and "
          f"{pm['test_rows_with_validation_twin']:,.0f} test rows with a validation twin (a model's prediction, not a "
          f"count: the test rows are not read)")
    hist_edges = np.linspace(0, VISIBLE, 106)
    hist = np.histogram(d2, bins=hist_edges)[0]
    out["a"] = {"groups": int(G.size.size), "pairs": n2, "triples": n3, "rows_in_groups": rows_in,
                "collisions": G.collisions, "composition": comp, "expected": expc,
                "chi2_pairs": [float(chi_p.statistic), float(chi_p.pvalue)],
                "chi2_triples": [float(chi_t.statistic), float(chi_t.pvalue)],
                "windows": {"size": WINDOW, "backgrounds": win_bg.tolist(), "repeated": win_rep.tolist(),
                            "share": float(share), "chi2": [float(chi_w.statistic), int(chi_w.dof),
                                                            float(chi_w.pvalue)], "max_abs_z": float(np.abs(z_w).max())},
                "offsets": {"n": int(d2.size), "min": int(d2.min()), "median": float(np.median(d2)), "max": int(d2.max()),
                            "ks": [float(ks_all.statistic), float(ks_all.pvalue)],
                            "ks_tt": [float(ks_tt.statistic), float(ks_tt.pvalue)],
                            "ks_vv": [float(ks_vv.statistic), float(ks_vv.pvalue)],
                            "ks_tv_training_row": [float(ks_tv_t.statistic), float(ks_tv_t.pvalue)],
                            "ks_tv_validation_row": [float(ks_tv_v.statistic), float(ks_tv_v.pvalue)],
                            "closer_than": {"100": int((d2 < 100).sum()), "1000": int((d2 < 1000).sum()),
                                            "10000": int((d2 < 10000).sum())}, "closer_expected": exp_small,
                            "most_frequent_count": int(cnt.max()), "offsets_twice_or_more": int((cnt >= 2).sum()),
                            "hist_edges": hist_edges.tolist(), "hist": hist.tolist()},
                "block_copies": blocks, "runs_labels": rt_labels, "runs_repeated": rt_rep,
                "multiplicity": {"once": s1_vis, "twice": n2, "three": n3, **pc}, "placement_model": pm}

    # ========================================================== b. are the repeated backgrounds different?
    log("b. feature distributions")
    rep = G.members[:, 0]  # one row per group (the first)
    single_bg = np.nonzero(bg & ~in_group)[0]
    val_bg = TRAIN_END + np.nonzero(Y[TRAIN_END:] == 0)[0]
    C, cinfo = categories(G, Y)
    val_dup_rows = val_bg[C.dup]
    val_other_rows = val_bg[~C.dup]
    tr_grouped = np.nonzero(in_group[:TRAIN_END])[0]
    tr_other = np.nonzero(bg[:TRAIN_END] & ~in_group[:TRAIN_END])[0]
    val_pos_rows = TRAIN_END + np.nonzero(Y[TRAIN_END:] == 1)[0]
    vis_pos_rows = np.nonzero(Y == 1)[0]
    sets = {"validation": (val_dup_rows, val_other_rows), "training": (tr_grouped, tr_other),
            "distinct": (rep, single_bg)}
    ksb: dict = {name: {} for name in sets}
    for j, f in enumerate(FEATURE_NAMES):
        for name, (a_rows, b_rows) in sets.items():
            r = sps.ks_2samp(X[a_rows, j], X[b_rows, j], method="asymp")
            ksb[name][f] = [float(r.statistic), float(r.pvalue)]
    crit = {name: {"n": int(a.size), "m": int(b.size), "5%": ks_crit(a.size, b.size, 0.05),
                   "bonferroni_5%": ks_crit(a.size, b.size, 0.05 / len(FEATURE_NAMES))} for name, (a, b) in sets.items()}
    print("\n== b. Are the repeated backgrounds a special region? ==")
    print("Kolmogorov-Smirnov distance per column, repeated against other backgrounds: validation (the 22,837 rows with "
          "a training twin against the other validation backgrounds); training (training rows in a group against the "
          "training backgrounds in none; the pairs' rows count twice); distinct (one row per group against the visible "
          "backgrounds that appear once)")
    print("| column | validation | training | distinct |")
    print("|---|---|---|---|")
    for f in FEATURE_NAMES:
        print(f"| {f} | " + " | ".join(f"{ksb[n][f][0]:.4f}{' *' if ksb[n][f][0] > crit[n]['5%'] else ''}"
                                       for n in sets) + " |")
    for name in sets:
        D = np.array([ksb[name][f][0] for f in FEATURE_NAMES])
        crit[name].update(max=float(D.max()), argmax=FEATURE_NAMES[int(D.argmax())],
                          above_5=int((D > crit[name]["5%"]).sum()), above_bonferroni=int((D > crit[name]["bonferroni_5%"]).sum()))
        print(f"{name}: n {crit[name]['n']:,} against {crit[name]['m']:,}; largest {D.max():.4f} ({crit[name]['argmax']}); "
              f"5% critical value {crit[name]['5%']:.4f}, {crit[name]['above_5']} of 28 above (1.4 expected by chance); "
              f"Bonferroni (28 columns) {crit[name]['bonferroni_5%']:.4f}, {crit[name]['above_bonferroni']} above")
    print("(*: above the 5% critical value. The training comparison counts each pair's two rows, so its critical "
          "values understate the noise.)")
    btag = {}
    for f in BTAGS:
        j = FEATURE_NAMES.index(f)
        lv = np.unique(X[single_bg[:200_000], j])
        a_cnt = np.array([(X[rep, j] == v).sum() for v in lv])
        b_cnt = np.array([(X[single_bg, j] == v).sum() for v in lv])
        chi = sps.chi2_contingency(np.stack([a_cnt, b_cnt]))
        btag[f] = {"levels": lv.tolist(), "repeated_share": (a_cnt / rep.size).tolist(),
                   "other_share": (b_cnt / single_bg.size).tolist(), "chi2": float(chi.statistic),
                   "p": float(chi.pvalue), "unmatched": int(rep.size - a_cnt.sum())}
    print("b-tag levels, share among the distinct repeated events against the backgrounds that appear once: "
          + "; ".join(f"{f} " + ", ".join(f"{a:.4f}/{b:.4f}" for a, b in zip(v["repeated_share"], v["other_share"]))
                      + f" (chi-square p {v['p']:.2f})" for f, v in btag.items()))
    fauc = {}
    for scope, posr, (a_rows, b_rows) in (("validation", val_pos_rows, sets["validation"]),
                                          ("visible", vis_pos_rows, sets["distinct"])):
        fauc[scope] = {}
        for j, f in enumerate(FEATURE_NAMES):
            pos = X[posr, j].astype(np.float64)
            a, b = X[a_rows, j].astype(np.float64), X[b_rows, j].astype(np.float64)
            ps = np.sort(pos)
            auc_b = float(v01(ps, b).mean())
            sign = 1.0 if auc_b >= 0.5 else -1.0  # orient each column so that it separates the others above 0.5
            if sign < 0:
                pos, a, b = -pos, -a, -b
                ps = np.sort(pos)
            auc_a, auc_b = float(v01(ps, a).mean()), float(v01(ps, b).mean())
            fauc[scope][f] = {"auc_repeated": auc_a, "auc_other": auc_b, "diff": auc_a - auc_b,
                              "se": se_diff(pos, a, b, ps), "sign": sign}
    print(f"each column's own AUC as a score (oriented to read above 0.5 against the other backgrounds): positives "
          f"against the repeated backgrounds minus positives against the others, with its DeLong SE; validation rows "
          f"({val_dup_rows.size:,} against {val_other_rows.size:,} backgrounds, {val_pos_rows.size:,} positives) and all "
          f"visible rows ({rep.size:,} rows, one per group, against the {single_bg.size:,} backgrounds that appear once; "
          f"{vis_pos_rows.size:,} positives)")
    print("| column | validation: AUC other | difference (SE) | visible: difference (SE) |")
    print("|---|---|---|---|")
    for f in FEATURE_NAMES:
        a, b = fauc["validation"][f], fauc["visible"][f]
        print(f"| {f} | {a['auc_other']:.4f} | {a['diff']:+.5f} ({a['se']:.5f}) | {b['diff']:+.5f} ({b['se']:.5f}) |")
    for scope in fauc:
        hl = np.array([fauc[scope][f]["diff"] for f in HIGH_LEVEL])
        raw = np.array([fauc[scope][f]["diff"] * fauc[scope][f]["sign"] for f in HIGH_LEVEL])
        zz = np.array([fauc[scope][f]["diff"] / fauc[scope][f]["se"] for f in FEATURE_NAMES])
        print(f"{scope}: the seven masses' differences {hl.min():+.5f} to {hl.max():+.5f} ({int((hl > 0).sum())} "
              f"positive; with each mass as the score, unoriented, {raw.min():+.5f} to {raw.max():+.5f}); over the 28 "
              f"columns |z| at most {np.abs(zz).max():.2f}, {int((np.abs(zz) > 1.96).sum())} above 1.96 (1.4 expected "
              f"by chance)")
    qb = {}
    for f in HIGH_LEVEL:
        j = FEATURE_NAMES.index(f)
        edges = np.quantile(X[single_bg, j], np.linspace(0, 1, QBINS + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        qb[f] = {"repeated": np.histogram(X[rep, j], edges)[0].tolist(),
                 "other": np.histogram(X[single_bg, j], edges)[0].tolist()}
    out["b"] = {"ks": ksb, "crit": crit, "btag": btag, "feature_auc": fauc, "mass_quantile_bins": qb,
                "n_repeated_distinct": int(rep.size), "n_other": int(single_bg.size)}

    # ========================================================== c. the models
    print("\n== c. The models' val AUC on all rows and without twins ==")
    print(f"validation backgrounds {cinfo['validation_backgrounds']:,}: with a training twin (dup) {cinfo['dup']:,} "
          f"(w = {cinfo['w']:.7f} of them; one twin, v1, {cinfo['v1']:,}; two, v2, {cinfo['v2']:,}); training rows scored: "
          f"{cinfo['s1_sample']:,} of the {cinfo['training_singletons']:,} training backgrounds in no group (s1), "
          f"{cinfo['s2_sample']:,} of the {cinfo['within_training_pairs']:,} groups with two training rows, one row each "
          f"(s2), and the {cinfo['s3']:,} groups with three (s3), drawn with numpy default_rng({SEED})")
    log("c. the symmetry group (ranges of the training rows) and the scored rows")
    group = SymmetryGroup.from_data(X[:TRAIN_END], 0, len(FEATURE_NAMES))
    XV = torch.from_numpy(np.ascontiguousarray(X[TRAIN_END:VISIBLE], dtype=np.float32))
    XT = torch.from_numpy(np.ascontiguousarray(X[C.tr_rows], dtype=np.float32))
    del X
    res: dict = {}

    def read(run, ckpt, copies, with_train=True, prefix=False):
        r = read_checkpoint(run, ckpt, copies, with_train, XV, XT, group, C, args.cache, prefix)
        res.setdefault(run, {})[ckpt] = r
        return r

    for key, label, runs, kept in FAMILIES:
        for run in runs:
            read(run, kept, True)
    for key in ("E022", "E028", "E029"):
        for run in dict((k, r) for k, _, r, _ in FAMILIES)[key]:
            read(run, "final", False)
    for run in (RUN_IDS[k][s] for k in ARMS for s in SEEDS):
        read(run, "ema1", False)
    dn_runs = dict((k, r) for k, _, r, _ in FAMILIES)["E003"]
    traj = {}
    for run in dn_runs:
        last = int(read_json(ROOT / "runs" / run / "eval" / "val.json")["epoch"])
        traj[run] = []
        for ep in DN_EPOCHS:
            if ep < last and (ROOT / "runs" / run / "checkpoints" / f"epoch_{ep:04d}.pt").is_file():
                r = read(run, f"epoch_{ep:04d}", False)
                traj[run].append((ep, r))
        traj[run].append((last, res[run]["final"]))
    for run in PREFIX_RUNS:
        read(run, "final", False, True, True)
    checks = [(run, ck, r["check"]) for run, v in res.items() for ck, r in v.items()]
    bad = [(run, ck, c) for run, ck, c in checks if not c["ok"]]
    print(f"checks of {len(checks)} checkpoints (payload or state epoch against the run's files; val AUC on the CPU "
          f"against the stored readout within {CHECK_TOL:g}, on 500,000 rows or, for the one-epoch runs, on the first "
          f"50,000 as stored; saved scores reproduced; BatchNorm statistics re-estimated where the checkpoint says so): "
          + ("ALL PASSED" if not bad else "FAILED: " + "; ".join(f"{a} @ {b}: {c}" for a, b, c in bad)))
    worst = max((abs(c["cpu_auc"] - c["stored_auc"]) for _, _, c in checks if c["stored_auc"] is not None))
    worst_s = max((c.get("max_abs_score_diff", 0.0) for _, _, c in checks))
    unchecked = [f"{a} @ {b}" for a, b, c in checks if c["stored_auc"] is None]
    print(f"largest |CPU - stored| val AUC {worst:.1e}; largest |score difference| against saved scores {worst_s:.1e}; "
          f"without a stored val AUC to compare: {', '.join(unchecked) if unchecked else 'none'}")
    w = C.w
    fam_rows = {}
    print("\nkept checkpoints (mean ± SD over seeds; evaluation SE: DeLong, the rows as a sample, mean over seeds):")
    print("| model | checkpoint | seeds | val AUC all rows | without twins | all - without (eval SE) | excess as given | "
          "excess, mean of 7 copies | removed by the copies | persisting | 8-copy gain: all | without |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key, label, runs, kept in FAMILIES:
        D = [derived(res[run][kept], w) for run in runs]
        fam_rows[key] = D
        se_ = np.mean([res[run][kept]["se"]["all_minus_nodup"] for run in runs])
        g = lambda name: np.array([x[name] for x in D])  # noqa: E731
        print(f"| {label} | {kept} | {len(runs)} | {g('all').mean():.5f} ± {g('all').std(ddof=1):.5f} | "
              f"{g('nodup').mean():.5f} ± {g('nodup').std(ddof=1):.5f} | {ms(g('all_minus_nodup'))} ({se_:.5f}) | "
              f"{ms(g('excess'))} | {ms(g('excess_copies'))} | {ms(g('removed_by_copies'))} | {ms(g('persisting'))} | "
              f"{ms(g('gain8_all'))} | {ms(g('gain8_nodup'))} |")
    print("excess: AUC(positives vs dup) - AUC(positives vs v0) = (all - without) / w; removed by the copies: w x (excess "
          "as given - mean excess of the seven copies), the part tied to the events' orientation; persisting: w x the "
          "copies' mean excess")
    e028 = fam_rows["E028"]
    print("E028's excess per copy, mean over seeds: " + ", ".join(
        f"{lab} {np.mean([x['excess_by_copy'][lab] for x in e028]):+.5f}" for lab in LABELS))
    xs = excess_split(res, cinfo, w)
    print("\nother checkpoints, as given (mean ± SD over seeds):")
    print("| model | checkpoint | val AUC all rows | without twins | all - without |")
    print("|---|---|---|---|---|")
    other = {}
    for key, ck, runs in ([(k, "final", r) for k, _, r, _ in FAMILIES if k in ("E022", "E028", "E029")]
                          + [(k, "ema1", [RUN_IDS[k][s] for s in SEEDS]) for k in ARMS]):
        D = [derived(res[run][ck], w) for run in runs]
        other[f"{key}@{ck}"] = D
        a_, n_ = np.array([x["all"] for x in D]), np.array([x["nodup"] for x in D])
        print(f"| {key} | {ck}{' (epoch 40)' if ck == 'ema1' else ''} | {a_.mean():.5f} ± {a_.std(ddof=1):.5f} | "
              f"{n_.mean():.5f} ± {n_.std(ddof=1):.5f} | {ms(a_ - n_)} |")
    print("\nmemorization by exposure (as given): AUC of the validation positives against each set of backgrounds minus "
          "against v0 (never seen); v1 and s1 are seen once per epoch, v2 and s2 twice, s3 three times; v1 - s1 compares "
          "repeated with other events at equal exposure (> 0 if the repeated events were easier); SE: DeLong, mean "
          "over seeds")
    print("| model | checkpoint | AUC vs v0 | v1 | s1 | v1 - s1 (SE) | v2 | s2 | s2 - v1 (SE) | s3 | on the copies: s1 "
          "| dup (= excess) | v1 - s1 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    dose = {}
    for key, label, runs, kept in FAMILIES:
        for ck in ([kept] + (["final"] if key in ("E022", "E028", "E029") else []) + (["ema1"] if key in ARMS else [])):
            D = [derived(res[run][ck], w) for run in runs]
            se1 = np.mean([res[run][ck]["se"]["v1_minus_s1"] for run in runs])
            se2 = np.mean([res[run][ck]["se"]["s2_minus_v1"] for run in runs])
            g = lambda name: np.array([x[name] for x in D])  # noqa: E731
            cop = (f"{ms(g('s1_minus_v0_copies'))} | {ms(g('excess_copies'))} | {ms(g('v1_minus_s1_copies'))}"
                   if "excess_copies" in D[0] else " | | ")
            dose[f"{key}@{ck}"] = {n: g(n).tolist() for n in ("nodup", "v1_minus_v0", "s1_minus_v0", "v2_minus_v0",
                                                              "s2_minus_v0", "s3_minus_v0", "v1_minus_s1",
                                                              "s2_minus_v1", "s2_minus_s1", "s3_minus_s2")}
            dose[f"{key}@{ck}"].update(se_v1_minus_s1=float(se1), se_s2_minus_v1=float(se2))
            if "excess_copies" in D[0]:
                dose[f"{key}@{ck}"].update({n: g(n).tolist() for n in ("s1_minus_v0_copies", "excess_copies",
                                                                       "v1_minus_s1_copies")})
            print(f"| {key} | {ck} | {g('nodup').mean():.5f} | {ms(g('v1_minus_v0'))} | {ms(g('s1_minus_v0'))} | "
                  f"{ms(g('v1_minus_s1'))} ({se1:.5f}) | {ms(g('v2_minus_v0'))} | {ms(g('s2_minus_v0'))} | "
                  f"{ms(g('s2_minus_v1'))} ({se2:.5f}) | {ms(g('s3_minus_v0'))} | {cop} |")
    print("\nE003's DN over training (snapshots every 50 epochs and the final weights; mean ± SD over the seeds that "
          "reached the epoch): val AUC all rows, all - without twins, s1 - v0 (training backgrounds seen at every "
          "epoch against never seen), v1 - s1 (repeated against ordinary events at the same exposure)")
    by_ep: dict[int, list] = {}
    for run, pts in traj.items():
        for ep, r in pts:
            by_ep.setdefault(ep if ep in DN_EPOCHS else -1, []).append(derived(r, w))
    traj_out = {run: [{"epoch": ep, **{k: derived(r, w)[k] for k in ("all", "nodup", "all_minus_nodup", "s1_minus_v0",
                                                                      "v1_minus_s1")}} for ep, r in pts]
                for run, pts in traj.items()}
    for ep in sorted(by_ep):
        D = by_ep[ep]
        g = lambda name: np.array([x[name] for x in D])  # noqa: E731
        print(f"  {'final (843-893)' if ep < 0 else f'epoch {ep}'} ({len(D)} seeds): {g('all').mean():.5f}, "
              f"{ms(g('all_minus_nodup'))}, {ms(g('s1_minus_v0'))}, {ms(g('v1_minus_s1'))}")
    print("\none-epoch runs on the first 3M training rows (each row seen once, or never): excess over v0 of the repeated validation rows whose twin was in the first 3M rows (seen) and "
          "of those whose twins were not (unseen), and of training backgrounds inside and outside the first 3M rows")
    print("| run | AUC all | without twins | dup seen - v0 | dup unseen - v0 (SE) | seen - unseen (SE) | s1 in - out (SE) |")
    print("|---|---|---|---|---|---|---|")
    pre = {}
    for run in PREFIX_RUNS:
        r = res[run]["final"]
        c0, se = r["copies"][0], r["se"]
        pre[run] = {"all": c0["all"], "nodup": c0["nodup"], "seen_minus_v0": c0["dup_seen"] - c0["nodup"],
                    "unseen_minus_v0": c0["dup_unseen"] - c0["nodup"], "seen_minus_unseen": c0["dup_seen"] - c0["dup_unseen"],
                    "s1_in_minus_out": c0["s1_in"] - c0["s1_out"], "se": se}
        p = pre[run]
        print(f"| {run} | {p['all']:.5f} | {p['nodup']:.5f} | {p['seen_minus_v0']:+.5f} | {p['unseen_minus_v0']:+.5f} "
              f"({se['unseen_minus_v0']:.5f}) | {p['seen_minus_unseen']:+.5f} ({se['seen_minus_unseen']:.5f}) | "
              f"{p['s1_in_minus_out']:+.5f} ({se['s1_in_minus_out']:.5f}) |")
    ens = {}
    if args.cache is not None:
        e028_runs = dict((k, r) for k, _, r, _ in FAMILIES)["E028"]
        sc = [cached_scores(run, "ema1_best", args.cache) for run in e028_runs]
        y = C.yv
        nd = ~(np.zeros_like(y, dtype=bool))
        nd[np.nonzero(C.neg)[0][C.dup]] = False

        def both(s):
            return {"all": float(roc_auc(y, s)), "nodup": float(roc_auc(y[nd], s[nd]))}
        ens["members"] = [both(s["given"]) for s in sc]
        ens["members8"] = [both(s["mean8"]) for s in sc]
        ens["E031"] = both(np.mean([s["given"] for s in sc], axis=0))
        ens["E031_x8"] = both(np.mean([s["mean8"] for s in sc], axis=0))
        print("\nE031's five-seed ensemble of E028 (mean probability) and E033's eight-copy mean, val AUC all rows / "
              "without twins (all - without):")
        mm = lambda key, sl: float(np.mean([m[sl] for m in ens[key]]))  # noqa: E731
        for name, a_, n_ in (("mean member, as given", mm("members", "all"), mm("members", "nodup")),
                             ("mean member, eight copies (E033)", mm("members8", "all"), mm("members8", "nodup")),
                             ("five-seed ensemble (E031)", ens["E031"]["all"], ens["E031"]["nodup"]),
                             ("five-seed ensemble, eight copies each", ens["E031_x8"]["all"], ens["E031_x8"]["nodup"])):
            print(f"  {name}: {a_:.6f} / {n_:.6f} ({a_ - n_:+.6f})")
    out["c"] = {"categories": cinfo, "checks": {f"{a} @ {b}": c for a, b, c in checks},
                "kept": {k: v for k, v in fam_rows.items()}, "other": other, "dose": dose, "dn_trajectory": traj_out,
                "excess_split": {k: v for k, v in xs.items() if k != "across"}, "across_checkpoints": xs["across"],
                "prefix_runs": pre, "ensembles": ens,
                "raw": {run: {ck: {"copies": r["copies"], "se": r["se"], "mean8": r.get("mean8")}
                              for ck, r in v.items()} for run, v in res.items()}}

    # ========================================================== d. comparisons on both slices
    print("\n== d. The project's comparisons on all rows and without twins ==")
    fam = {k: (runs, kept) for k, _, runs, kept in FAMILIES}

    def per_seed(key, ck, sl):
        return np.array([res[run][ck]["copies"][0][sl] for run in fam[key][0]])
    comps = {}
    for sl, name in (("all", "all rows"), ("nodup", "without twins")):
        c = {}
        e22, e28, e29 = per_seed("E022", "ema1_best", sl), per_seed("E028", "ema1_best", sl), per_seed("E029", "ema1_best", sl)
        thr = e22.mean() - e22.std(ddof=1)
        pt = paired_t(e28 - e22)
        c["E028_rule2"] = {"e028_mean": float(e28.mean()), "threshold": float(thr), "passes": bool(e28.mean() >= thr),
                           "paired": pt, "reading": "higher" if pt["ci95"][0] > 0 else ("lower" if pt["ci95"][1] < 0
                                                                                        else "no difference detectable")}
        for key in ("E022", "E028", "E029"):
            dk = per_seed(key, "ema1_best", sl) - per_seed(key, "final", sl)
            c[f"{key}_kept_vs_final"] = {"diffs": dk.tolist(), "mean": float(dk.mean()),
                                         "keeps_ema": bool((dk >= 0.001).all() and dk.mean() > 0.002)}
        pt29 = paired_t(e29 - e28)
        c["E029_rule2"] = {**pt29, "reading": ("4e-2 higher" if pt29["mean"] > 0 and pt29["p"] < 0.05 else
                                               "lower" if pt29["mean"] < 0 and pt29["p"] < 0.05 else
                                               "no difference detectable with five seeds")}
        if ens:
            mem = float(np.mean([m[sl] for m in ens["members"]]))
            g31 = ens["E031"][sl] - mem
            c["E031"] = {"gain": g31, "verdict": "supported" if g31 >= 0.0005 else ("refuted" if g31 < 0.0002
                                                                                    else "inconclusive")}
            g33 = np.array([m8[sl] - m[sl] for m8, m in zip(ens["members8"], ens["members"])])
            c["E033"] = {"gains": g33.tolist(), "mean": float(g33.mean()),
                         "verdict": "supported" if g33.mean() >= 3e-4 else ("refuted" if g33.mean() < 1e-4
                                                                            else "inconclusive")}
        comps[sl] = c
    # the I006 screen: the registered readout (metrics.jsonl) on all rows; the same rule with kept and drop without twins
    official = i006_readout(ROOT)
    i006 = {}
    for sl in ("all", "nodup"):
        st = {}
        for k in ARMS:
            seeds = []
            for s, m in zip(SEEDS, official["runs"][k]):
                run = RUN_IDS[k][s]
                kept_, e40 = res[run]["ema1_best"]["copies"][0][sl], res[run]["ema1"]["copies"][0][sl]
                seeds.append({**m, "kept": kept_, "drop": kept_ - e40})
            st[k] = arm_stats(seeds)
        ctl = control_rule(st[CONTROL])
        i006[sl] = {"stats": st, "control": ctl,
                    "verdicts": {k: arm_verdict(st[k], st[CONTROL], ctl["informative"]) for k in ARM_KEYS}}
    agree = all(i006["all"]["verdicts"][k]["verdict"] == official["verdicts"][k]["verdict"] for k in ARM_KEYS) and \
        i006["all"]["control"]["informative"] == official["control"]["informative"]
    max_dev = max(abs(i006["all"]["stats"][k][f] - official["stats"][k][f]) for k in ARMS for f in ("drop_mean", "kept_mean"))
    print("| comparison | rule | all rows | without twins |")
    print("|---|---|---|---|")
    A_, N_ = comps["all"], comps["nodup"]
    print(f"| E028 against E022, kept checkpoints | rule 2: E028's mean >= E022's mean - 1 SD | {A_['E028_rule2']['e028_mean']:.5f} "
          f"against {A_['E028_rule2']['threshold']:.5f}: {'passes' if A_['E028_rule2']['passes'] else 'fails'} | "
          f"{N_['E028_rule2']['e028_mean']:.5f} against {N_['E028_rule2']['threshold']:.5f}: "
          f"{'passes' if N_['E028_rule2']['passes'] else 'fails'} |")
    pa, pn = A_["E028_rule2"]["paired"], N_["E028_rule2"]["paired"]
    print(f"| E028 - E022 by seed | paired 95% t interval | {pa['mean']:+.5f} [{pa['ci95'][0]:+.5f}, {pa['ci95'][1]:+.5f}]: "
          f"{A_['E028_rule2']['reading']} | {pn['mean']:+.5f} [{pn['ci95'][0]:+.5f}, {pn['ci95'][1]:+.5f}]: "
          f"{N_['E028_rule2']['reading']} |")
    for key, rule in (("E022", "rule 4"), ("E028", "rule 3"), ("E029", "E028's rule 3")):
        a, n = A_[f"{key}_kept_vs_final"], N_[f"{key}_kept_vs_final"]
        print(f"| {key} kept EMA - final weights | {rule}: >= 0.001 each seed, > 0.002 mean | {a['mean']:+.5f} (min "
              f"{min(a['diffs']):+.5f}): {'EMA' if a['keeps_ema'] else 'final'} | {n['mean']:+.5f} (min "
              f"{min(n['diffs']):+.5f}): {'EMA' if n['keeps_ema'] else 'final'} |")
    a, n = A_["E029_rule2"], N_["E029_rule2"]
    print(f"| E029 - E028 by seed | rule 2: paired t, two-sided p < 0.05 | {a['mean']:+.5f} [{a['ci95'][0]:+.5f}, "
          f"{a['ci95'][1]:+.5f}], p {a['p']:.3f}: {a['reading']} | {n['mean']:+.5f} [{n['ci95'][0]:+.5f}, "
          f"{n['ci95'][1]:+.5f}], p {n['p']:.3f}: {n['reading']} |")
    if ens:
        print(f"| E031 ensemble - mean member | >= 0.0005 supported, < 0.0002 refuted | {A_['E031']['gain']:+.5f}: "
              f"{A_['E031']['verdict']} | {N_['E031']['gain']:+.5f}: {N_['E031']['verdict']} |")
        print(f"| E033 eight-copy gain | mean >= 0.0003 supported, < 0.0001 refuted | {A_['E033']['mean']:+.5f}: "
              f"{A_['E033']['verdict']} | {N_['E033']['mean']:+.5f}: {N_['E033']['verdict']} |")
    ca, cn = i006["all"]["control"], i006["nodup"]["control"]
    sa, sn = i006["all"]["stats"][CONTROL], i006["nodup"]["stats"][CONTROL]
    print(f"| I006 control rule (E035) | mean drop > 4 SD, peaks <= 38 | drop {sa['drop_mean']:.5f} ± {sa['drop_sd']:.5f}: {'informative' if ca['informative'] else 'not informative'} | "
          f"drop {sn['drop_mean']:.5f} ± {sn['drop_sd']:.5f}: {'informative' if cn['informative'] else 'not informative'} |")
    for k in ARM_KEYS:
        va, vn = i006["all"]["verdicts"][k], i006["nodup"]["verdicts"][k]
        print(f"| I006 {k} {ARMS[k].label} | the screen's rule | drop {va.get('drop_diff', float('nan')):+.5f}, kept "
              f"{va.get('kept_diff', float('nan')):+.5f}: {va['verdict']} | drop {vn.get('drop_diff', float('nan')):+.5f}, "
              f"kept {vn.get('kept_diff', float('nan')):+.5f}: {vn['verdict']} |")
    print(f"the I006 rows on all rows use this script's CPU readouts and the registered readout's peaks; they agree with "
          f"analysis/i006_screen_readout.py: {agree} (largest difference of a mean drop or kept AUC {max_dev:.1e}). "
          f"Without twins the drop is read between the same two checkpoints (the epoch chosen on all rows and epoch 40): "
          f"a lower bound of the drop from the peak without twins, whose epoch is not known (no EMA checkpoint of the "
          f"other epochs).")
    changed = []
    for key in ("E028_rule2",):
        if A_[key]["passes"] != N_[key]["passes"] or A_[key]["reading"] != N_[key]["reading"]:
            changed.append(key)
    for key in ("E022_kept_vs_final", "E028_kept_vs_final", "E029_kept_vs_final"):
        if A_[key]["keeps_ema"] != N_[key]["keeps_ema"]:
            changed.append(key)
    if A_["E029_rule2"]["reading"] != N_["E029_rule2"]["reading"]:
        changed.append("E029_rule2")
    for key in ("E031", "E033"):
        if ens and A_[key]["verdict"] != N_[key]["verdict"]:
            changed.append(key)
    if i006["all"]["control"]["informative"] != i006["nodup"]["control"]["informative"]:
        changed.append("I006 control")
    for k in ARM_KEYS:
        if i006["all"]["verdicts"][k]["verdict"] != i006["nodup"]["verdicts"][k]["verdict"]:
            changed.append(f"I006 {k}")
    signs = [name for name, a, n in (("E028 - E022", pa["mean"], pn["mean"]),
                                     ("E029 - E028", A_["E029_rule2"]["mean"], N_["E029_rule2"]["mean"]))
             if np.sign(a) != np.sign(n)]
    print(f"outcomes that change without twins: {', '.join(changed) if changed else 'none'}; differences that change "
          f"sign: {', '.join(signs) if signs else 'none'}")
    out["d"] = {"comparisons": comps, "i006": i006, "i006_agrees_with_registered_readout": agree,
                "i006_max_dev": max_dev, "changed": changed, "sign_changes": signs}

    # ========================================================== e. the within-training repeats
    print("\n== e. The within-training repeats ==")
    tr_groups = G.n_train >= 2
    rows_tr_groups = int(G.n_train[tr_groups].sum())
    distinct_tr = TRAIN_END - rows_tr_groups + int(tr_groups.sum())
    bg_rows = int((Y[:TRAIN_END] == 0).sum())
    distinct_bg = bg_rows - rows_tr_groups + int(tr_groups.sum())
    w_counts = np.bincount(G.n_train[tr_groups])
    sum_w2 = (bg_rows - rows_tr_groups) + 4 * int((G.n_train == 2).sum()) + 9 * int((G.n_train == 3).sum())
    kish = bg_rows ** 2 / sum_w2
    prior_rows = bg_rows / TRAIN_END
    prior_distinct = distinct_bg / distinct_tr
    shift = math.log(prior_rows / (1 - prior_rows)) - math.log(prior_distinct / (1 - prior_distinct))
    print(f"training rows {TRAIN_END:,}: {rows_tr_groups:,} in {int(tr_groups.sum()):,} groups of two or three training "
          f"rows ({int((G.n_train == 2).sum()):,} with two, {int((G.n_train == 3).sum()):,} with three; "
          f"{rows_tr_groups / bg_rows:.2%} of the {bg_rows:,} training backgrounds), {distinct_tr:,} distinct events; "
          f"{distinct_bg:,} distinct backgrounds, of which {int(tr_groups.sum()):,} ({int(tr_groups.sum()) / distinct_bg:.2%}) "
          f"carry weight 2 or 3")
    print(f"background share: {prior_rows:.4%} of the rows, {prior_distinct:.4%} of the distinct events: the repeats move "
          f"the training prior's log-odds by {shift:+.4f} toward background (no effect on any AUC; the networks' "
          f"probabilities carry it)")
    print(f"effective sample size of the backgrounds under their weights (Kish, (sum w)^2 / sum w^2): {kish:,.0f}, "
          f"against {distinct_bg:,} distinct backgrounds ({kish / distinct_bg - 1:+.2%}) and {bg_rows:,} rows")
    has_v = (G.members >= TRAIN_END).any(axis=1)
    tr_with_val_twin = int(G.n_train[has_v].sum())
    tr_with_val_twin_by = {k: int(G.n_train[has_v & (G.n_train == j)].sum()) for j, k in ((1, "one"), (2, "two"))}
    print(f"training rows with a validation twin: {tr_with_val_twin:,} ({tr_with_val_twin_by['one']:,} alone in their "
          f"group's training part, {tr_with_val_twin_by['two']:,} in groups with two training rows); without them the "
          f"{cinfo['dup']:,} repeated validation rows would be unseen in training")
    print("exposure (section c, kept checkpoints, mean over seeds): AUC against training backgrounds seen twice per "
          "epoch minus seen once (s2 - s1), and three times minus twice (s3 - s2):")
    for key, label, runs, kept in FAMILIES:
        dd = dose[f"{key}@{kept}"]
        print(f"  {label}: s2 - s1 {ms(dd['s2_minus_s1'])}, s3 - s2 {ms(dd['s3_minus_s2'])}, s1 - v0 "
              f"{ms(dd['s1_minus_v0'])}")
    out["e"] = {"training_rows_in_groups": rows_tr_groups, "groups": int(tr_groups.sum()),
                "groups_by_training_rows": w_counts.tolist(), "distinct_events": distinct_tr,
                "distinct_backgrounds": distinct_bg, "background_rows": bg_rows, "prior_rows": prior_rows,
                "prior_distinct": prior_distinct, "logit_shift": shift, "kish_n_backgrounds": kish}
    print(f"\ndone in {time.time() - T0:.0f} s")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
                             + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
