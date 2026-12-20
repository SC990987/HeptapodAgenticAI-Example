"""E047: validation AUC against the number of training rows, the learning-curve readout (validation only, CPU).

Experiment record: memory/experiments/E047-validation-auc-against-the-number-of-tra.md (rule amended 2026-12-19, 16:15
CST, before any run of E047 and before q018's results were read). Queue: queue/q019-e047-learning-curve.yaml.

    python analysis/e047_learning_curve.py --selftest     # synthetic curves and fake run folders; reads no run, no data
    python analysis/e047_learning_curve.py [--rerun <40-epoch run id>=<80-epoch run id> ...] [--json out.json]

Points (rule 1). Per run, the AUC (labmind.metrics.roc_auc) of its kept 1-epoch EMA's per-example validation scores
(eval/val@ema1_best_scores.npz, written on the CPU by ``higgs.evaluate <run> --split val --checkpoint ema1_best --device
cpu``) on the 477,163 validation rows without a twin among all 10M training rows (the paper protocol's twin index,
data/processed/twins/twins-paper-e71f87dd402a.npz, ``val_twins == 0``; the same rows at every n) and, beside it, on all
500,000 validation rows. A point is the mean over its seeds. The runs: per arm, n = 312,500 to 5M from queue q019
(seed 1, and seed 2 at 2.5M and 5M in the primary MLP); at 10M, E035's three runs (i006-control/92e932d6a4-s1..s3; the
10M point of both MLP arms, whose decays coincide there) and q018's three E034 runs (e034-objformer/b3446b2f12-s1..s3).

Rule 1's flag: a run whose kept EMA-1 epoch (summary.json ema.best.ema1.epoch) is its last (epochs_completed) is rerun
at 80 epochs and the longer run counts. ``--rerun OLD=NEW`` names that rerun; its config must differ from OLD's only in
train.max_epochs (80) and train.early_stopping.min_epochs, and NEW then replaces OLD in every arm that holds it. While
a flagged run has no rerun, the verdicts are printed as provisional.

Per arm (rules 3-6, from the twin-free points):
* gain from 5M to 10M: mean AUC at 10M minus mean AUC at 5M, with the seed SD pooled over the arm's points that have
  several seeds and the gain's standard error from it, SD x sqrt(1/k_5M + 1/k_10M);
* fit of 1 - AUC = a n^(-b) + c by nonlinear least squares on the point means (unweighted), with x = n / 10M:
  1 - AUC = A x^(-b) + c, so a = A x 10M^b; A >= 0, b in [0.01, 4], c free (a negative c is a curve that would pass
  AUC 1: no floor). Variable projection: for each b, A and c in closed form; b on a grid of 241 log-spaced values,
  refined by golden-section search between the best value's neighbours;
* 95% percentile intervals from 1,000 bootstrap resamples: each draws the arm's points with replacement and, within each
  drawn point that has several seeds, its seeds with replacement; a resample with fewer than three distinct n cannot
  determine three parameters and is left out and counted (fewer than two for the fit with c = 0); numpy
  default_rng([20261219, arm, metric]);
* the fit with c = 0, 1 - AUC = A x^(-b), and the multiple of 10M rows at which it reaches AUC 0.95, (A / 0.05)^(1/b),
  with its interval from the same resamples;
* verdict: data-saturated if the gain is below 0.002 and the interval of 1 - c lies below 0.95 (rule 4); otherwise not
  identified if the interval of c includes 0, reported with the c = 0 fit's multiple (rule 5); otherwise as measured
  (rule 6).
The rule decides on the primary arms (MLP and transformer, decay x 10M/n). The secondary arm (MLP, decay unscaled) and
the AUCs on all 500,000 rows get the same numbers, as information.

Checks before any number (each refusal names the run): every run completed, meta.json naming the run id and config hash
the queue gave it with no overrides; config.yaml with the experiment name, data.train_limit (null at 10M), paper
protocol without val_limit, optim.weight_decay (2e-2 x 10M/n in the primary arms) and train.max_epochs (40; 80 for a
rerun) of its arm; eval/val@ema1_best.json of checkpoint ema1_best on split val at the kept epoch of summary.json, its
AUC within 1e-4 of the training's own readout of that EMA (the largest difference is printed); the score file's labels
equal to the validation labels (data/processed/y.npy rows [10M, 10.5M)) and its AUC equal to the JSON's; the twin index
built for the current data (its key against higgs.twins.index_spec), with 477,163 rows without a twin, none of its
twins a signal event.

Files read: per run folder status.json, meta.json, config.yaml, summary.json, eval/val@ema1_best.json and
eval/val@ema1_best_scores.npz; the twin index, data/processed/manifest.json, the header of data/processed/X.npy (the
index's key) and rows [10M, 10.5M) of data/processed/y.npy. Every read goes through _guard, which refuses a file whose
name contains "test". While any input is missing, real mode reads no score, prints the readout commands and exits 2.
Writes nothing unless --json is given (never under runs/).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "3")  # before numpy: the GPU trains other queues meanwhile

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from dataclasses import dataclass, replace  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from labmind.config import diff_configs, load_yaml  # noqa: E402
from labmind.metrics import roc_auc  # noqa: E402

RECORD = "E047-validation-auc-against-the-number-of-tra"
FULL = 10_000_000  # the paper protocol's training rows
SIZES = (312_500, 625_000, 1_250_000, 2_500_000, 5_000_000)
CHECKPOINT = "ema1_best"
TWIN_INDEX = ROOT / "data" / "processed" / "twins" / "twins-paper-e71f87dd402a.npz"
DATA = ROOT / "data" / "processed"
VAL_ROWS = (10_000_000, 10_500_000)
REAL_INDEX = {"n_val": 500_000, "nodup": 477_163, "protocol": "paper", "train_rows": [0, FULL],
              "val_rows": list(VAL_ROWS), "check_key": True}
GAIN_MAX = 0.002  # rule 4
TARGET_AUC = 0.95  # rules 4 and 5
N_BOOT = 1000  # rule 3
BOOT_SEED = 20261219
B_RANGE = (0.01, 4.0)  # the exponent's search interval (x = n / 10M)
B_GRID = np.geomspace(B_RANGE[0], B_RANGE[1], 241)
AUC_TOL = 1e-4  # the CPU readout against the training's readout of the same EMA (summary.json ema.best.ema1.auc)
EVAL = ("OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 nice -n 10 .venv.nosync/bin/python -m higgs.evaluate {ids} "
        "--split val --checkpoint ema1_best --device cpu")
METRICS = ("twin_free", "all_rows")

# arm: what it is, whether the rule decides on it, its experiment, run-id hashes and seeds per n (queue q019), whether
# its decay is scaled with n, and its 10M point (experiment, hash, seeds)
ARMS = {
    "mlp": {"label": "primary MLP: E035's recipe, weight decay 2e-2 x 10M/n", "primary": True,
            "experiment": "e047-curve-mlp", "scaled": True,
            "hashes": {312_500: "d75d629028", 625_000: "aed01378f1", 1_250_000: "1251ea4fed",
                       2_500_000: "c021a772ff", 5_000_000: "cfc13529e6"},
            "seeds": {312_500: (1,), 625_000: (1,), 1_250_000: (1,), 2_500_000: (1, 2), 5_000_000: (1, 2)},
            "ten_m": ("i006-control", "92e932d6a4", (1, 2, 3))},
    "objformer": {"label": "primary transformer: E034's recipe (lr 2e-3), weight decay 2e-2 x 10M/n", "primary": True,
                  "experiment": "e047-curve-objformer", "scaled": True,
                  "hashes": {1_250_000: "6069e67e0f", 2_500_000: "b9c8264d39", 5_000_000: "490185d82f"},
                  "seeds": {1_250_000: (1,), 2_500_000: (1,), 5_000_000: (1,)},
                  "ten_m": ("e034-objformer", "b3446b2f12", (1, 2, 3))},
    "mlp-wdfixed": {"label": "secondary MLP: E035's recipe, weight decay 2e-2 unscaled (information)", "primary": False,
                    "experiment": "e047-curve-mlp-wdfixed", "scaled": False,
                    "hashes": {312_500: "91ab3b1b2a", 625_000: "8be0c4442a", 1_250_000: "e8ad015283",
                               2_500_000: "c1b5cbd8dc", 5_000_000: "de7422ff5a"},
                    "seeds": {n: (1,) for n in SIZES},
                    "ten_m": ("i006-control", "92e932d6a4", (1, 2, 3))},
}


# ---------------------------------------------------------------- files (read only; never a test file)
def _guard(path: Path) -> Path:
    if "test" in Path(path).name:
        raise SystemExit(f"refusing to read {path}: validation only")
    return Path(path)


def read_json(path: Path) -> dict:
    return json.loads(_guard(path).read_text())


# ---------------------------------------------------------------- the runs
@dataclass(frozen=True)
class RunSpec:
    n: int
    seed: int
    experiment: str
    hash: str
    weight_decay: float
    max_epochs: int = 40

    @property
    def run_id(self) -> str:
        return f"{self.experiment}/{self.hash}-s{self.seed}"

    @property
    def train_limit(self) -> int | None:
        return None if self.n == FULL else self.n


def decay(arm: str, n: int) -> float:
    """The arm's optim.weight_decay at n: 2e-2, times 10M/n in the primary arms (an exact decimal)."""
    return float(Fraction(2, 100) * (Fraction(FULL, n) if ARMS[arm]["scaled"] else 1))


def arm_runs(arm: str) -> dict[int, list[RunSpec]]:
    spec = ARMS[arm]
    out = {n: [RunSpec(n, s, spec["experiment"], spec["hashes"][n], decay(arm, n)) for s in spec["seeds"][n]]
           for n in sorted(spec["hashes"])}
    exp, h, seeds = spec["ten_m"]
    out[FULL] = [RunSpec(FULL, s, exp, h, decay(arm, FULL)) for s in seeds]
    return out


def parse_run_id(run_id: str) -> tuple[str, str, int]:
    exp, _, rest = run_id.partition("/")
    h, _, s = rest.rpartition("-s")
    if not (exp and h and s.isdigit()):
        raise SystemExit(f"not a run id: {run_id!r} (experiment/hash-s<seed>)")
    return exp, h, int(s)


def plan(reruns: dict[str, str]) -> tuple[dict[str, dict[int, list[RunSpec]]], list[RunSpec]]:
    """Each arm's runs per n with the reruns in place of the runs they replace, and every run to read (the replaced
    runs too: their flags are reported)."""
    arms = {arm: arm_runs(arm) for arm in ARMS}
    base = {r.run_id: r for runs in arms.values() for rs in runs.values() for r in rs}
    extra = {}
    for old, new in reruns.items():
        if old not in base:
            raise SystemExit(f"--rerun {old}={new}: {old} is not one of E047's runs")
        exp, h, seed = parse_run_id(new)
        if seed != base[old].seed or new in base:
            raise SystemExit(f"--rerun {old}={new}: the rerun must be a new run with the same seed")
        extra[new] = replace(base[old], experiment=exp, hash=h, max_epochs=80)
    for runs in arms.values():
        for n, rs in runs.items():
            runs[n] = [extra[reruns[r.run_id]] if r.run_id in reruns else r for r in rs]
    return arms, list(base.values()) + list(extra.values())


def check_inputs(runs_dir: Path, specs: list[RunSpec]) -> tuple[list[str], list[str]]:
    """(runs not trained or not completed, runs without the kept EMA's per-example readout). Reads status.json only."""
    untrained, unread = [], []
    for r in specs:
        d = runs_dir / r.run_id
        status = d / "status.json"
        if not status.is_file() or read_json(status).get("state") != "completed":
            untrained.append(r.run_id)
        if not all((d / "eval" / f"val@{CHECKPOINT}{s}").is_file() for s in (".json", "_scores.npz")):
            unread.append(r.run_id)
    return untrained, unread


def report_missing(untrained: list[str], unread: list[str], index_missing: bool, out=print) -> None:
    out("E047's readout refuses to run: inputs are missing (nothing was read but the runs' status.json).")
    if untrained:
        out(f"Not trained or not completed ({len(untrained)}): {' '.join(untrained)}")
        out("  E047's runs are queue q019's: .venv.nosync/bin/labmind queue run queue/q019-e047-learning-curve.yaml")
    if unread:
        out(f"Without the kept 1-epoch EMA's per-example validation scores ({len(unread)}); once trained, on the CPU:")
        out("  " + EVAL.format(ids=" ".join(unread)))
    if index_missing:
        out(f"The twin index {TWIN_INDEX.relative_to(ROOT)} is missing; any `higgs.evaluate --split val` of a run on "
            "all 10M training rows (E035's above) writes it.")


@dataclass
class RunResult:
    spec: RunSpec
    epochs: int
    kept_epoch: int
    auc_train_readout: float  # summary.json ema.best.ema1.auc (the training's readout, on the GPU)
    auc_json: float  # eval/val@ema1_best.json (the CPU readout)
    auc_all: float  # from the scores, all validation rows
    auc_twin_free: float  # from the scores, the rows without a twin among all 10M training rows
    auc_nodup_json: float | None  # the readout's own auc_nodup (rows without a twin among its n training rows)
    cfg: dict

    @property
    def at_last_epoch(self) -> bool:
        return self.kept_epoch == self.epochs


def read_run(runs_dir: Path, r: RunSpec, twin_free: np.ndarray, y_val: np.ndarray) -> RunResult:
    d = runs_dir / r.run_id
    problems = []
    if read_json(d / "status.json").get("state") != "completed":
        problems.append("not completed")
    meta = read_json(d / "meta.json")
    if (meta.get("run_id"), meta.get("config_hash"), meta.get("seed")) != (r.run_id, r.hash, r.seed):
        problems.append(f"meta.json names {meta.get('run_id')} (hash {meta.get('config_hash')}, seed "
                        f"{meta.get('seed')})")
    if meta.get("overrides") not in (None, []):
        problems.append(f"trained with overrides {meta.get('overrides')}")
    cfg = load_yaml(_guard(d / "config.yaml"))
    got = {"experiment.name": cfg["experiment"]["name"], "data.train_limit": cfg["data"].get("train_limit"),
           "data.protocol": cfg["data"].get("protocol", "paper"), "data.val_limit": cfg["data"].get("val_limit"),
           "train.max_epochs": cfg["train"]["max_epochs"]}
    want = {"experiment.name": r.experiment, "data.train_limit": r.train_limit, "data.protocol": "paper",
            "data.val_limit": None, "train.max_epochs": r.max_epochs}
    problems += [f"{k} {got[k]!r}, not {want[k]!r}" for k in want if got[k] != want[k]]
    wd = cfg["optim"].get("weight_decay")
    if not (isinstance(wd, (int, float)) and math.isclose(wd, r.weight_decay, rel_tol=1e-12, abs_tol=0.0)):
        problems.append(f"optim.weight_decay {wd!r}, not {r.weight_decay!r}")
    summary = read_json(d / "summary.json")
    kept = ((summary.get("ema") or {}).get("best") or {}).get("ema1")
    if not kept:
        problems.append("no kept 1-epoch EMA in summary.json (runtime.ema_keep_best)")
    ev = read_json(d / "eval" / f"val@{CHECKPOINT}.json")
    if problems:
        raise SystemExit(f"{r.run_id}: " + "; ".join(problems))
    if (ev.get("checkpoint"), ev.get("split"), ev.get("epoch")) != (CHECKPOINT, "val", kept["epoch"]):
        raise SystemExit(f"{r.run_id}: eval/val@{CHECKPOINT}.json is of checkpoint {ev.get('checkpoint')}, split "
                         f"{ev.get('split')}, epoch {ev.get('epoch')}; the kept EMA-1 is epoch {kept['epoch']}")
    if not abs(ev["auc"] - kept["auc"]) <= AUC_TOL:
        raise SystemExit(f"{r.run_id}: the CPU readout's AUC {ev['auc']:.6f} is not within {AUC_TOL} of the kept "
                         f"EMA-1's {kept['auc']:.6f}")
    with np.load(_guard(d / "eval" / f"val@{CHECKPOINT}_scores.npz"), allow_pickle=False) as z:
        y, s = np.asarray(z["y"]), np.asarray(z["score"], dtype=np.float64)
    if y.shape != y_val.shape or not np.array_equal(y, y_val):
        raise SystemExit(f"{r.run_id}: the score file's labels are not the validation labels")
    if s.shape != y_val.shape or not np.isfinite(s).all():
        raise SystemExit(f"{r.run_id}: the score file holds {s.shape} scores, or non-finite ones")
    auc_all = roc_auc(y, s)
    if not abs(auc_all - ev["auc"]) <= 1e-9:
        raise SystemExit(f"{r.run_id}: the scores give AUC {auc_all:.9f}, the JSON {ev['auc']:.9f}")
    return RunResult(r, int(summary["epochs_completed"]), int(kept["epoch"]), float(kept["auc"]), float(ev["auc"]),
                     auc_all, roc_auc(y[twin_free], s[twin_free]), ev.get("auc_nodup"), cfg)


def check_rerun(old: RunResult, new: RunResult) -> None:
    diff = set(diff_configs([old.cfg, new.cfg]))
    if not diff <= {"train.max_epochs", "train.early_stopping.min_epochs"} or new.cfg["train"]["max_epochs"] != 80:
        raise SystemExit(f"--rerun {old.spec.run_id}={new.spec.run_id}: the rerun's config differs in {sorted(diff)}; "
                         "rule 1 reruns the same configuration at 80 epochs (train.max_epochs, and "
                         "train.early_stopping.min_epochs)")


def load_twin_index(path: Path, expect: dict) -> tuple[np.ndarray, dict]:
    """The rows without a training twin (boolean, per validation row) and the index's description."""
    with np.load(_guard(path), allow_pickle=False) as z:
        val_twins = np.asarray(z["val_twins"])
        meta = json.loads(str(z["meta"]))
    twin_free = val_twins == 0
    got = {"n_val": int(val_twins.size), "nodup": int(twin_free.sum()), "protocol": meta.get("protocol"),
           "train_rows": meta.get("train_rows"), "val_rows": meta.get("val_rows")}
    bad = {k: (got[k], expect[k]) for k in got if got[k] != expect[k]}
    if meta.get("val_without_twin") != got["nodup"] or meta.get("val_twins_positive") != 0:
        bad["meta"] = (meta.get("val_without_twin"), meta.get("val_twins_positive"))
    if expect.get("check_key"):  # the index was built for the data as it is now
        from higgs.twins import index_spec

        X = np.load(_guard(DATA / "X.npy"), mmap_mode="r")
        _guard(DATA / "manifest.json")
        key = index_spec({"protocol": "paper"}, int(X.shape[0]), DATA)["key"]
        if meta.get("key") != key:
            bad["key"] = (meta.get("key"), key)
    if bad:
        raise SystemExit(f"{path}: not the twin index E047 reads ({bad})")
    return twin_free, meta


def load_val_labels() -> np.ndarray:
    y = np.load(_guard(DATA / "y.npy"), mmap_mode="r")
    return np.array(y[VAL_ROWS[0]:VAL_ROWS[1]])


# ---------------------------------------------------------------- the fits
def _profile_floor(lx: np.ndarray, y: np.ndarray, b: np.ndarray):
    """For each exponent in b: the residual sum of squares, A and c of the least-squares fit of y = A x^-b + c with
    A >= 0."""
    u = np.exp(-np.multiply.outer(b, lx))  # x^-b, one row per exponent
    um, ym = u.mean(axis=1), y.mean()
    uc, yc = u - um[:, None], y - ym
    suu, suy = (uc * uc).sum(axis=1), (uc * yc).sum(axis=1)
    A = np.maximum(np.where(suu > 0, suy / np.where(suu > 0, suu, 1.0), 0.0), 0.0)
    c = ym - A * um
    r = y - A[:, None] * u - c[:, None]
    return (r * r).sum(axis=1), A, c


def _profile_power(lx: np.ndarray, y: np.ndarray, b: np.ndarray):
    """For each exponent in b: the residual sum of squares and A of the least-squares fit of y = A x^-b, A >= 0."""
    u = np.exp(-np.multiply.outer(b, lx))
    A = np.maximum((u * y).sum(axis=1) / (u * u).sum(axis=1), 0.0)
    r = y - A[:, None] * u
    return (r * r).sum(axis=1), A


def _best_exponent(sse) -> float:
    """The exponent in B_RANGE that minimizes sse(b): the best of B_GRID, refined by golden-section search between its
    neighbours (kept only if it improves on the grid)."""
    grid = sse(B_GRID)
    i = int(np.argmin(grid))
    lo, hi = B_GRID[max(i - 1, 0)], B_GRID[min(i + 1, B_GRID.size - 1)]
    g = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = hi - g * (hi - lo), lo + g * (hi - lo)
    fc, fd = sse(np.array([c]))[0], sse(np.array([d]))[0]
    for _ in range(60):
        if hi - lo <= 1e-10 * hi:
            break
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - g * (hi - lo)
            fc = sse(np.array([c]))[0]
        else:
            lo, c, fc = c, d, fd
            d = lo + g * (hi - lo)
            fd = sse(np.array([d]))[0]
    b = (lo + hi) / 2.0
    return b if sse(np.array([b]))[0] <= grid[i] else float(B_GRID[i])


def fit_floor(x, y) -> dict | None:
    """Least squares of y = A x^-b + c (x = n / 10M, y = 1 - AUC); None with fewer than three distinct x."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if np.unique(x).size < 3:
        return None
    lx = np.log(x)
    b = _best_exponent(lambda bb: _profile_floor(lx, y, bb)[0])
    sse, A, c = (v[0] for v in _profile_floor(lx, y, np.array([b])))
    return {"A": float(A), "b": float(b), "c": float(c), "auc_limit": float(1.0 - c), "sse": float(sse),
            "a": float(A) * FULL ** b, "b_at_bound": bool(b <= B_RANGE[0] * (1 + 1e-9) or b >= B_RANGE[1] * (1 - 1e-9))}


def fit_power(x, y) -> dict | None:
    """Least squares of y = A x^-b (the fit with c = 0) and the multiple of 10M rows at which it reaches AUC 0.95;
    None with fewer than two distinct x."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if np.unique(x).size < 2:
        return None
    lx = np.log(x)
    b = _best_exponent(lambda bb: _profile_power(lx, y, bb)[0])
    sse, A = (v[0] for v in _profile_power(lx, y, np.array([b])))
    target = 1.0 - TARGET_AUC
    log10_multiple = (math.log10(A) - math.log10(target)) / b if A > 0 else math.inf
    return {"A": float(A), "b": float(b), "sse": float(sse), "a": float(A) * FULL ** b,
            "log10_multiple": float(log10_multiple),
            "b_at_bound": bool(b <= B_RANGE[0] * (1 + 1e-9) or b >= B_RANGE[1] * (1 - 1e-9))}


def decide(gain: float, c_interval: tuple[float, float]) -> str:
    """Rules 4-6 on the gain from 5M to 10M and the 95% interval of c."""
    lo, hi = c_interval
    if math.isfinite(gain) and gain < GAIN_MAX and 1.0 - lo < TARGET_AUC:
        return "data-saturated"
    if lo <= 0.0 <= hi:
        return "not identified"
    return "as measured"


# ---------------------------------------------------------------- one arm's curve
@dataclass
class Point:
    n: int
    values: np.ndarray  # 1 - AUC of each counted run (one per seed)

    @property
    def x(self) -> float:
        return self.n / FULL


def pooled_sd(points: list[Point]) -> tuple[float, int]:
    """The seed SD pooled over the points with several seeds, and its degrees of freedom."""
    ss = sum(float(((p.values - p.values.mean()) ** 2).sum()) for p in points if p.values.size > 1)
    df = sum(p.values.size - 1 for p in points if p.values.size > 1)
    return (math.sqrt(ss / df) if df else math.nan), df


def bootstrap(points: list[Point], rng: np.random.Generator, n_boot: int) -> dict:
    """Rule 3's resamples: the points with replacement and, within each drawn point with several seeds, its seeds."""
    k = len(points)
    xs = np.array([p.x for p in points])
    floor, power = [], []
    for _ in range(n_boot):
        pick = rng.integers(0, k, size=k)
        ys = []
        for j in pick:
            v = points[j].values
            ys.append(float(v[rng.integers(0, v.size, size=v.size)].mean()) if v.size > 1 else float(v[0]))
        x, y = xs[pick], np.array(ys)
        f, g = fit_floor(x, y), fit_power(x, y)
        if f is not None:
            floor.append((f["c"], f["b"], f["A"]))
        if g is not None:
            power.append((g["log10_multiple"], g["b"]))
    F, G = np.array(floor).reshape(-1, 3), np.array(power).reshape(-1, 2)

    def interval(v: np.ndarray) -> list[float]:
        return [float(q) for q in np.percentile(v, [2.5, 97.5])] if v.size else [math.nan, math.nan]

    c_iv = interval(F[:, 0])
    return {"resamples": n_boot, "floor_fits": int(F.shape[0]), "floor_left_out": n_boot - int(F.shape[0]),
            "power_fits": int(G.shape[0]), "power_left_out": n_boot - int(G.shape[0]),
            "c": c_iv, "auc_limit": [1.0 - c_iv[1], 1.0 - c_iv[0]], "b": interval(F[:, 1]), "A": interval(F[:, 2]),
            "c0_log10_multiple": interval(G[:, 0]), "c0_b": interval(G[:, 1])}


def analyze(points: list[Point], rng: np.random.Generator, n_boot: int = N_BOOT) -> dict:
    by_n = {p.n: p for p in points}
    rows = [{"n": p.n, "seeds": int(p.values.size), "auc": float(1.0 - p.values.mean()),
             "auc_sd": float(p.values.std(ddof=1)) if p.values.size > 1 else None} for p in points]
    sd, df = pooled_sd(points)
    if 5_000_000 in by_n and FULL in by_n:
        k5, k10 = by_n[5_000_000].values.size, by_n[FULL].values.size
        gain = float(by_n[5_000_000].values.mean() - by_n[FULL].values.mean())  # AUC(10M) - AUC(5M)
        gain_se = sd * math.sqrt(1.0 / k5 + 1.0 / k10) if df else math.nan
    else:
        gain, gain_se = math.nan, math.nan
    x, y = [p.x for p in points], [float(p.values.mean()) for p in points]
    fit, fit0, boot = fit_floor(x, y), fit_power(x, y), bootstrap(points, rng, n_boot)
    verdict = decide(gain, tuple(boot["c"]))
    return {"points": rows, "gain_5m_10m": gain, "gain_se": gain_se, "seed_sd": sd, "seed_sd_df": df, "fit": fit,
            "fit_c0": fit0, "bootstrap": boot, "verdict": verdict,
            "c0_multiple_above_10": bool(boot["c0_log10_multiple"][0] > 1.0)}


def fmt_multiple(log10_m: float) -> str:
    if not math.isfinite(log10_m):
        return "never"
    return f"{10 ** log10_m:,.1f}" if log10_m < 4 else f"{10 ** (log10_m % 1):.1f}e{int(log10_m)}"


def describe(res: dict, out=print, indent: str = "    ", decisive: bool = True) -> None:
    """Print one arm's numbers for one metric; decisive: the rule's reading (a primary arm's twin-free points)."""
    b, f, g = res["bootstrap"], res["fit"], res["fit_c0"]
    out(f"{indent}gain 5M -> 10M: {res['gain_5m_10m']:+.5f} (SE {res['gain_se']:.5f}; seed SD {res['seed_sd']:.5f}, "
        f"pooled, {res['seed_sd_df']} df); rule 4 threshold {GAIN_MAX}")
    if f is None:
        out(f"{indent}fit 1 - AUC = a n^-b + c: not determined (fewer than three sizes)")
    else:
        bound = " (at its bound)" if f["b_at_bound"] else ""
        out(f"{indent}fit 1 - AUC = a n^-b + c: a {f['a']:.4g}, b {f['b']:.4f}{bound}, "
            f"c {f['c']:.5f}, 1 - c {f['auc_limit']:.5f} (A = a x 10M^-b {f['A']:.5f})")
    out(f"{indent}  95% intervals, {b['resamples']:,} resamples ({b['floor_left_out']} left out: fewer than three "
        f"distinct n): c [{b['c'][0]:.5f}, {b['c'][1]:.5f}], 1 - c [{b['auc_limit'][0]:.5f}, {b['auc_limit'][1]:.5f}], "
        f"b [{b['b'][0]:.3f}, {b['b'][1]:.3f}]")
    if g is not None:
        out(f"{indent}fit with c = 0: a {g['a']:.4g}, b {g['b']:.4f}; AUC {TARGET_AUC} at "
            f"{fmt_multiple(g['log10_multiple'])} "
            f"x 10M rows, 95% interval [{fmt_multiple(b['c0_log10_multiple'][0])}, "
            f"{fmt_multiple(b['c0_log10_multiple'][1])}] ({b['power_left_out']} of {b['resamples']:,} resamples left "
            "out: one distinct n)")
    out(f"{indent}{'verdict' if decisive else 'what the rule would read (information)'}: {res['verdict']}")
    if res["verdict"] == "not identified" and g is not None:
        lo, hi = b["c0_log10_multiple"]
        out(f"{indent}  rule 5: AUC {TARGET_AUC} under the fit with c = 0 at {fmt_multiple(g['log10_multiple'])} x 10M "
            f"rows, 95% interval [{fmt_multiple(lo)}, {fmt_multiple(hi)}]; the whole interval above ten times the "
            f"rows: {'yes' if res['c0_multiple_above_10'] else 'no'}")


# ---------------------------------------------------------------- real mode
def real_mode(runs_dir: Path, reruns: dict[str, str], json_path: Path | None = None, *, n_boot: int = N_BOOT,
              index_path: Path = TWIN_INDEX, index_expect: dict = REAL_INDEX, y_val: np.ndarray | None = None,
              out=print) -> int:
    arms, specs = plan(reruns)
    untrained, unread = check_inputs(runs_dir, specs)
    index_missing = not index_path.is_file()
    if untrained or unread or index_missing:
        report_missing(untrained, unread, index_missing, out)
        return 2
    twin_free, meta = load_twin_index(index_path, index_expect)
    y_val = load_val_labels() if y_val is None else y_val
    if y_val.shape != twin_free.shape or bool(y_val[~twin_free].any()):
        raise SystemExit("the validation labels do not fit the twin index (every twin is a background event)")
    results = {r.run_id: read_run(runs_dir, r, twin_free, y_val) for r in specs}
    for old, new in reruns.items():
        check_rerun(results[old], results[new])
    flags = [r for r in results.values() if r.at_last_epoch]
    unresolved = [r.spec.run_id for r in flags if r.spec.run_id not in reruns and r.spec.max_epochs == 40]
    report = {"record": RECORD, "twin_index": {"file": str(index_path), "key": meta.get("key"),
                                               "rows_without_twin": int(twin_free.sum()), "rows": int(twin_free.size)},
              "reruns": reruns, "rule1_flags": [{"run": r.spec.run_id, "kept_epoch": r.kept_epoch, "epochs": r.epochs}
                                                for r in flags],
              "provisional": bool(unresolved), "runs": {}, "arms": {}}
    diffs = [abs(r.auc_json - r.auc_train_readout) for r in results.values()]
    out(f"E047 learning curve (validation only): the kept 1-epoch EMA of each run, read on the CPU; twin index "
        f"{meta.get('key')}: {int(twin_free.sum()):,} of {twin_free.size:,} validation rows without a twin among the "
        f"10M training rows")
    out(f"checks: {len(results)} runs completed and configured as queued; each CPU readout within {max(diffs):.1e} of "
        f"the training's readout of the same EMA; score labels equal the validation labels")
    for r in results.values():
        report["runs"][r.spec.run_id] = {"n": r.spec.n, "seed": r.spec.seed, "kept_epoch": r.kept_epoch,
                                         "epochs": r.epochs, "auc_twin_free": r.auc_twin_free, "auc_all": r.auc_all,
                                         "auc_train_readout": r.auc_train_readout,
                                         "auc_nodup_own_n": r.auc_nodup_json}
    if flags:
        for r in flags:
            fix = (f"rerun {reruns[r.spec.run_id]} counts instead" if r.spec.run_id in reruns else
                   "still at its last epoch after 80 epochs" if r.spec.max_epochs == 80 else
                   "rerun at 80 epochs (rule 1); not given, so the verdicts below are provisional")
            out(f"rule 1: {r.spec.run_id} kept its EMA-1 at epoch {r.kept_epoch} of {r.epochs}: {fix}")
    else:
        out("rule 1: no run kept its EMA-1 at its last epoch")
    for ai, (arm, runs) in enumerate(arms.items()):
        spec = ARMS[arm]
        out(f"\n== {arm}: {spec['label']}{'' if spec['primary'] else ' (the rule decides on the primary arms)'}")
        out(f"  {'n':>10}  seeds  {'kept epochs':<12} {'AUC twin-free':>22}  {'AUC all rows':>22}  runs")
        pts = {m: [] for m in METRICS}
        for n, rs in sorted(runs.items()):
            res = [results[r.run_id] for r in rs]
            tf = np.array([1.0 - x.auc_twin_free for x in res])
            al = np.array([1.0 - x.auc_all for x in res])
            pts["twin_free"].append(Point(n, tf))
            pts["all_rows"].append(Point(n, al))

            def cell(v: np.ndarray) -> str:
                return f"{1 - v.mean():.5f}" + (f" (SD {v.std(ddof=1):.5f})" if v.size > 1 else "")

            out(f"  {n:>10,}  {len(res):>5}  {' '.join(str(x.kept_epoch) for x in res):<12} {cell(tf):>22}  "
                f"{cell(al):>22}  {' '.join(x.spec.run_id for x in res)}")
        report["arms"][arm] = {"label": spec["label"], "primary": spec["primary"],
                               "runs": {str(n): [r.run_id for r in rs] for n, rs in runs.items()}}
        for mi, m in enumerate(METRICS):
            res = analyze(pts[m], np.random.default_rng([BOOT_SEED, ai, mi]), n_boot)
            report["arms"][arm][m] = res
            out("  twin-free rows (rule 1):" if m == "twin_free" else "  all 500,000 rows (information):")
            describe(res, out, decisive=spec["primary"] and m == "twin_free")
        if spec["primary"]:
            v = report["arms"][arm]["twin_free"]["verdict"]
            out(f"  E047 verdict, {arm}: {v}{' (provisional: rule 1 reruns missing)' if unresolved else ''}")
    if "mlp" in arms and "mlp-wdfixed" in arms:
        a, b = report["arms"]["mlp"]["twin_free"]["points"], report["arms"]["mlp-wdfixed"]["twin_free"]["points"]
        diff = {p["n"]: p["auc"] - q["auc"] for p in a for q in b if p["n"] == q["n"] and p["n"] != FULL}
        report["decay_scaling_effect"] = diff
        out("\nscaled minus unscaled decay, MLP, twin-free AUC (seed 1 and 2 means against seed 1): "
            + ", ".join(f"{n:,}: {d:+.5f}" for n, d in sorted(diff.items())))
    if json_path is not None:
        json_path.write_text(json.dumps(report, indent=1, default=float) + "\n")
        out(f"\nwritten: {json_path}")
    return 0


# ---------------------------------------------------------------- self-test
CHECKS = {"n": 0, "failed": []}


def check(ok: bool, what: str) -> None:
    CHECKS["n"] += 1
    print(f"[{'ok' if ok else 'FAIL'}] {what}")
    if not ok:
        CHECKS["failed"].append(what)


def synthetic(layout, truth, sd: float, rng: np.random.Generator) -> list[Point]:
    """Points at the sizes of layout ((n, seeds), ...) with 1 - AUC = truth(n / 10M) plus N(0, sd) per seed."""
    return [Point(n, truth(n / FULL) + sd * rng.standard_normal(k)) for n, k in layout]


MLP_LAYOUT = [(312_500, 1), (625_000, 1), (1_250_000, 1), (2_500_000, 2), (5_000_000, 2), (FULL, 3)]
OBJ_LAYOUT = [(1_250_000, 1), (2_500_000, 1), (5_000_000, 1), (FULL, 3)]


def fake_scores(q: float, y: np.ndarray, twin: np.ndarray) -> np.ndarray:
    """Scores whose AUC on the rows without a twin is round(q P) / P exactly (P positives): the first round(q P)
    positives score 1, the others -1, backgrounds without a twin 0, twins -2 (below every positive)."""
    s = np.where(twin, -2.0, 0.0)
    pos = np.flatnonzero(y == 1)
    s[pos] = -1.0
    s[pos[:int(round(q * pos.size))]] = 1.0
    return s


def write_fake_run(runs_dir: Path, r: RunSpec, auc: float, y: np.ndarray, twin: np.ndarray, *, kept_epoch: int = 30,
                   overrides=None, lr: float = 4e-3) -> None:
    d = runs_dir / r.run_id
    (d / "eval").mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"state": "completed"}))
    (d / "meta.json").write_text(json.dumps({"run_id": r.run_id, "config_hash": r.hash, "seed": r.seed,
                                             "overrides": overrides or []}))
    cfg = {"experiment": {"name": r.experiment}, "data": {"protocol": "paper", "train_limit": r.train_limit,
                                                          "val_limit": None},
           "optim": {"name": "adamw", "lr": lr, "weight_decay": r.weight_decay, "l2_coeff": 0.0},
           "train": {"max_epochs": r.max_epochs, "early_stopping": {"min_epochs": r.max_epochs}},
           "runtime": {"log_every_steps": 100}}
    (d / "config.yaml").write_text(json.dumps(cfg))  # JSON is YAML
    s = fake_scores(auc, y, twin)
    a = roc_auc(y, s)
    (d / "summary.json").write_text(json.dumps({"epochs_completed": r.max_epochs,
                                                "ema": {"best": {"ema1": {"epoch": kept_epoch, "auc": a + 2e-6}}}}))
    (d / "eval" / f"val@{CHECKPOINT}.json").write_text(json.dumps({"auc": a, "epoch": kept_epoch,
                                                                    "checkpoint": CHECKPOINT, "split": "val"}))
    np.savez_compressed(d / "eval" / f"val@{CHECKPOINT}_scores.npz", y=y.astype(np.uint8), score=s.astype(np.float32))


def self_test() -> int:
    print("SYNTHETIC NUMBERS (selftest), NOT A RESULT: E047's readout on made-up curves and fake run folders")
    opened: list[str] = []

    def audit(event, args):  # every file the self-test opens for reading, to check that none is a test file
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        mode, flags = args[1], args[2]
        reading = (("r" in mode and "+" not in mode) if isinstance(mode, str)
                   else isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR) == 0)
        if reading:
            opened.append(os.fsdecode(args[0]))

    sys.addaudithook(audit)
    # the guard
    for name, refused in (("val@ema1_best_scores.npz", False), ("test.json", True), ("val@ema1_best_test.npz", True),
                          ("twins-test.npz", True), ("y.npy", False)):
        try:
            _guard(Path("runs/x") / name)
            got = False
        except SystemExit:
            got = True
        check(got == refused, f"_guard {'refuses' if refused else 'passes'} {name}")
    # rules 4-6
    for gain, c_iv, want in ((0.0015, (0.0950, 0.0970), "data-saturated"), (0.0025, (0.0950, 0.0970), "as measured"),
                             (0.0015, (0.0490, 0.0700), "as measured"), (0.0015, (0.0501, 0.0700), "data-saturated"),
                             (0.0015, (-0.0100, 0.0900), "not identified"),
                             (0.0030, (-0.0100, 0.0900), "not identified"),
                             (0.0015, (0.0, 0.0900), "not identified"), (math.nan, (0.0950, 0.0970), "as measured"),
                             (0.0015, (-0.2000, -0.0100), "as measured"),
                             (-0.0004, (0.0950, 0.0970), "data-saturated")):
        check(decide(gain, c_iv) == want, f"decide(gain {gain}, c in {c_iv}) = {want}")
    # the fits recover exact curves
    x = np.array([n / FULL for n, _ in MLP_LAYOUT])
    f = fit_floor(x, 0.0015 / x + 0.095)
    check(abs(f["b"] - 1.0) < 1e-5 and abs(f["A"] - 0.0015) < 1e-8 and abs(f["c"] - 0.095) < 1e-8,
          f"fit_floor recovers 0.0015 x^-1 + 0.095 (A {f['A']:.8f}, b {f['b']:.6f}, c {f['c']:.8f})")
    check(abs(f["a"] - 0.0015 * FULL) < 1e-2 * FULL * 1e-5, "a = A x 10M^b in rows")
    f = fit_floor(x, 0.02 * x ** -0.37 + 0.07)
    check(abs(f["b"] - 0.37) < 1e-5 and abs(f["c"] - 0.07) < 1e-7, f"fit_floor recovers b 0.37, c 0.07 ({f['b']:.6f})")
    g = fit_power(x, 0.1 * x ** -0.1)
    check(abs(g["b"] - 0.1) < 1e-6 and abs(g["A"] - 0.1) < 1e-9 and abs(g["log10_multiple"] - math.log10(1024)) < 1e-4,
          f"fit_power recovers 0.1 x^-0.1 and AUC 0.95 at 1,024 x 10M rows ({fmt_multiple(g['log10_multiple'])})")
    check(fit_floor([0.5, 1.0, 0.5, 1.0], [0.1, 0.09, 0.1, 0.09]) is None, "fit_floor: two distinct sizes, no fit")
    check(fit_power([1.0, 1.0], [0.1, 0.1]) is None, "fit_power: one distinct size, no fit")
    f = fit_floor(x, np.full(x.size, 0.1))
    check(f["A"] < 1e-12 and abs(f["c"] - 0.1) < 1e-12, f"a flat curve: A 0, c its level (A {f['A']:.1e})")
    f = fit_floor(x, 0.1 - 0.001 * np.log(x))  # rising AUC without bend: c far below 0 or b at its bound
    check(f["c"] < 0.05, f"a log-linear curve has no floor near its points (c {f['c']:.4f})")
    # the twin-free AUC equals the pairwise count on the rows without a twin
    rng = np.random.default_rng(7)
    yy = (rng.random(400) < 0.5).astype(np.uint8)
    ss = np.round(rng.random(400), 1)  # ties
    tw = (yy == 0) & (rng.random(400) < 0.2)
    p, q = ss[(yy == 1) & ~tw], ss[(yy == 0) & ~tw]
    brute = ((p[:, None] > q[None, :]).sum() + 0.5 * (p[:, None] == q[None, :]).sum()) / (p.size * q.size)
    check(abs(roc_auc(yy[~tw], ss[~tw]) - brute) < 1e-12, "AUC on the rows without a twin = the pairwise count")
    # synthetic curves through the whole analysis (rule 3's bootstrap, rules 4-6)
    cases = [
        ("clear floor at AUC 0.905, seed SD 2e-4", MLP_LAYOUT, lambda x: 0.0015 / x + 0.095, 2e-4, "data-saturated"),
        ("pure power law 0.1 x^-0.1, no floor, seed SD 3e-4", MLP_LAYOUT, lambda x: 0.1 * x ** -0.1, 3e-4,
         "not identified"),
        ("pure power law, noisy points (seed SD 2e-3)", MLP_LAYOUT, lambda x: 0.1 * x ** -0.1, 2e-3, "not identified"),
        ("floor at AUC 0.97, above 0.95", MLP_LAYOUT, lambda x: 0.07 * x ** -0.5 + 0.03, 2e-4, "as measured"),
        ("floor at AUC 0.92 but a gain of 0.008", MLP_LAYOUT, lambda x: 0.02 * x ** -0.5 + 0.08, 2e-4, "as measured"),
        ("clear floor, the transformer's four sizes", OBJ_LAYOUT, lambda x: 0.0015 / x + 0.095, 2e-4,
         "data-saturated"),
    ]
    for i, (name, layout, truth, sd, want) in enumerate(cases):
        pts = synthetic(layout, truth, sd, np.random.default_rng([BOOT_SEED, 99, i]))
        res = analyze(pts, np.random.default_rng([BOOT_SEED, 98, i]))
        b = res["bootstrap"]
        print(f"  {name}:")
        describe(res, indent="    ")
        check(res["verdict"] == want, f"{name}: {want}")
        if want == "data-saturated":
            check(b["auc_limit"][0] <= 1 - truth(1e9) <= b["auc_limit"][1] or abs(res["fit"]["c"] - truth(1e9)) < 1e-3,
                  f"{name}: the interval of 1 - c holds the true limit, or the fit is within 0.001 of it")
        if want == "not identified" and sd < 1e-3:
            check(b["c0_log10_multiple"][0] <= math.log10(1024) <= b["c0_log10_multiple"][1],
                  f"{name}: the c = 0 fit's multiple interval holds the true 1,024")
            check(res["c0_multiple_above_10"], f"{name}: 0.95 needs more than ten times the rows")
        if layout is OBJ_LAYOUT:  # 4 points: a third of the resamples has fewer than three distinct sizes
            check(250 <= b["floor_left_out"] <= 450, f"{name}: {b['floor_left_out']} of 1,000 resamples left out")
        else:
            check(b["floor_left_out"] <= 60, f"{name}: {b['floor_left_out']} of 1,000 resamples left out")
    # the gain and its seed SD
    pts = [Point(5_000_000, np.array([0.103, 0.101])), Point(FULL, np.array([0.100, 0.102, 0.101]))]
    sd, df = pooled_sd(pts)
    check(df == 3 and abs(sd - math.sqrt(4e-6 / 3)) < 1e-12, f"pooled seed SD {sd:.6f} with {df} df")
    # real mode on fake run folders: refusal, plumbing, rule 1's flag and its rerun, the checks
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        runs = tmp / "runs"
        n_val = 30_000
        rng = np.random.default_rng(11)
        y = np.zeros(n_val, dtype=np.uint8)
        y[rng.permutation(n_val)[:15_000]] = 1
        twin = (y == 0) & (rng.random(n_val) < 0.1)
        meta = {"protocol": "paper", "train_rows": [0, FULL], "val_rows": list(VAL_ROWS), "key": "fake",
                "val_without_twin": int((~twin).sum()), "val_twins_positive": 0}
        index = tmp / "twins-fake.npz"
        np.savez_compressed(index, val_twins=twin.astype(np.uint16), meta=np.array(json.dumps(meta)))
        expect = {"n_val": n_val, "nodup": int((~twin).sum()), "protocol": "paper", "train_rows": [0, FULL],
                  "val_rows": list(VAL_ROWS), "check_key": False}
        lines: list[str] = []
        rc = real_mode(runs, {}, index_path=index, index_expect=expect, y_val=y, out=lines.append, n_boot=200)
        _, specs = plan({})
        listed = " ".join(lines)
        check(rc == 2 and all(s.run_id in listed for s in specs) and len(specs) == 21,
              "no run folders: refused (exit 2), every one of the 21 run ids listed")
        check(EVAL.format(ids=" ".join(s.run_id for s in specs)) in listed,
              "the readout command names every run id (--split val --checkpoint ema1_best --device cpu)")
        truths = {"mlp": lambda x: 0.0015 / x + 0.095, "objformer": lambda x: 0.1 * x ** -0.1,
                  "mlp-wdfixed": lambda x: 0.002 / x + 0.095}
        offsets = {1: 2e-4, 2: -2e-4, 3: 0.0}
        written = set()
        for arm in ARMS:
            for n, rs in arm_runs(arm).items():
                for r in rs:
                    if r.run_id in written:
                        continue
                    written.add(r.run_id)
                    kept = 40 if r.run_id == "e047-curve-mlp/d75d629028-s1" else 30
                    write_fake_run(runs, r, 1.0 - truths[arm](n / FULL) - offsets[r.seed], y, twin, kept_epoch=kept,
                                   lr=2e-3 if arm == "objformer" else 4e-3)
        lines = []
        rc = real_mode(runs, {}, index_path=index, index_expect=expect, y_val=y, out=lines.append, n_boot=200)
        text = "\n".join(lines)
        check(rc == 0 and "e047-curve-mlp/d75d629028-s1 kept its EMA-1 at epoch 40 of 40" in text
              and "verdicts below are provisional" in text and "(provisional: rule 1 reruns missing)" in text,
              "a run kept at its last epoch is flagged and the verdicts are provisional")
        check("E047 verdict, mlp: data-saturated" in text, "fake runs, primary MLP with a floor: data-saturated")
        first = [x for x in lines if x.strip().startswith("312,500")][0]
        check(f"{1 - 0.0015 * 32 - 0.095 - 2e-4:.5f}" in first,
              f"the 312,500 point reads the fake run's AUC ({first.split()[3]})")
        new = RunSpec(312_500, 1, "e047-curve-mlp", "0123456789", decay("mlp", 312_500), max_epochs=80)
        write_fake_run(runs, new, 1.0 - 0.0015 * 32 - 0.095 + 0.001, y, twin, kept_epoch=61)
        lines = []
        rc = real_mode(runs, {"e047-curve-mlp/d75d629028-s1": new.run_id}, index_path=index, index_expect=expect,
                       y_val=y, out=lines.append, n_boot=200)
        text = "\n".join(lines)
        check(rc == 0 and f"rerun {new.run_id} counts instead" in text and "provisional" not in text
              and new.run_id in [x for x in lines if x.strip().startswith("312,500")][0],
              "--rerun OLD=NEW: the 80-epoch run counts, the verdicts are final")
        bad = RunSpec(312_500, 1, "e047-curve-mlp", "abcdef0123", decay("mlp", 312_500), max_epochs=80)
        write_fake_run(runs, bad, 0.9, y, twin, lr=3e-3)
        try:
            real_mode(runs, {"e047-curve-mlp/d75d629028-s1": bad.run_id}, index_path=index, index_expect=expect,
                      y_val=y, out=lambda _: None, n_boot=20)
            refused = False
        except SystemExit as exc:
            refused = "optim.lr" in str(exc)
        check(refused, "a rerun whose config differs in more than its epochs is refused")
        victim = runs / "e047-curve-objformer/490185d82f-s1" / "eval" / f"val@{CHECKPOINT}.json"
        ev = json.loads(victim.read_text())
        victim.write_text(json.dumps({**ev, "auc": ev["auc"] + 3e-4}))
        try:
            real_mode(runs, {}, index_path=index, index_expect=expect, y_val=y, out=lambda _: None, n_boot=20)
            refused = False
        except SystemExit as exc:
            refused = "490185d82f-s1" in str(exc)
        check(refused, "a CPU readout more than 1e-4 from the training's readout is refused")
        victim.write_text(json.dumps(ev))
        cfgp = runs / "e047-curve-mlp/c021a772ff-s2" / "config.yaml"
        c = json.loads(cfgp.read_text())
        cfgp.write_text(json.dumps({**c, "optim": {**c["optim"], "weight_decay": 0.02}}))
        try:
            real_mode(runs, {}, index_path=index, index_expect=expect, y_val=y, out=lambda _: None, n_boot=20)
            refused = False
        except SystemExit as exc:
            refused = "weight_decay" in str(exc) and "c021a772ff-s2" in str(exc)
        check(refused, "a run trained with another decay than its arm's is refused")
        cfgp.write_text(json.dumps(c))
        scores = runs / "e034-objformer/b3446b2f12-s2" / "eval" / f"val@{CHECKPOINT}_scores.npz"
        scores.rename(tmp / "kept.npz")
        lines = []
        rc = real_mode(runs, {}, index_path=index, index_expect=expect, y_val=y, out=lines.append, n_boot=20)
        check(rc == 2 and EVAL.format(ids="e034-objformer/b3446b2f12-s2") in "\n".join(lines),
              "one score file missing: refused, its readout command printed")
        bad_index = tmp / "twins-test.npz"
        bad_index.write_bytes(index.read_bytes())
        (tmp / "kept.npz").rename(scores)
        try:
            real_mode(runs, {}, index_path=bad_index, index_expect=expect, y_val=y, out=lambda _: None, n_boot=20)
            refused = False
        except SystemExit as exc:
            refused = "validation only" in str(exc)
        check(refused, "an index file whose name contains 'test' is refused")
        lines = []
        rc = real_mode(runs, {}, tmp / "e047.json", index_path=index, index_expect=expect, y_val=y,
                       out=lines.append, n_boot=20)
        rep = json.loads((tmp / "e047.json").read_text())
        check(rc == 0 and set(rep["arms"]) == set(ARMS) and len(rep["runs"]) == 21 and rep["provisional"],
              "--json holds every arm and run")
    names = [Path(p).name for p in opened if p.startswith(str(tmp)) or p.startswith(str(ROOT))]
    check(names and not [n for n in names if "test" in n],
          f"no file whose name contains 'test' was opened ({len(names)} files opened)")
    if CHECKS["failed"]:
        print(f"selftest FAILED: {len(CHECKS['failed'])} of {CHECKS['n']} checks")
        return 1
    print(f"selftest PASSED ({CHECKS['n']} checks)")
    return 0


# ---------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", "--self-test", action="store_true", help="synthetic curves and fake run folders")
    ap.add_argument("--rerun", action="append", default=[], metavar="OLD=NEW",
                    help="rule 1: the 80-epoch rerun NEW of the run OLD, which then counts")
    ap.add_argument("--json", type=Path, help="write every number here (not under runs/)")
    ap.add_argument("--runs", type=Path, default=ROOT / "runs", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.selftest:
        return self_test()
    reruns = {}
    for item in args.rerun:
        old, sep, new = item.partition("=")
        if not sep:
            raise SystemExit(f"--rerun {item!r}: OLD=NEW")
        reruns[old] = new
    if args.json is not None and (ROOT / "runs") in args.json.resolve().parents:
        raise SystemExit("--json: not under runs/ (run folders are never written)")
    return real_mode(args.runs, reruns, args.json)


if __name__ == "__main__":
    sys.exit(main())
