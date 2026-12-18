"""Distillation targets (``train.distill``, E032): the mean probability of teacher networks on each training row, which
the training loss fits instead of the row's 0/1 label.

    train:
      distill:
        teachers: [i003-final/1732524321-s4, ...]   # completed runs, by run id (directories under runs/)
        checkpoint: ema1_best                        # the teachers' weights: a name of higgs.evaluate --checkpoint
        targets: data/processed/distill/e028_ema1_best_mean.npy   # where the targets are kept; relative paths, as
                                                                    # data.root, from the working directory (a queue's
                                                                    # is the project root)

``train.distill`` absent or null means off, and off is the code's default: no key is added to ``configs/base.yaml``, so
existing configs keep their run ids, and their training loss reads the label tensor itself, as before. On, the binary
cross-entropy of each training batch takes as its target the teachers' mean probability of each of the batch's rows,
gathered with the same row indices as the features (``higgs.train``; with ``train.augment`` an augmented row keeps its
row's target, as it keeps its label). Validation and test metrics, early stopping and model selection keep the 0/1
labels. The keys enter the run id; ``train.init_from`` is refused with them.

The targets. Each teacher is the network of its run's ``config.yaml`` with the checkpoint's weights and buffers, in
evaluation mode, so a BatchNorm layer uses the statistics stored in the checkpoint (for E028's ``ema1_best``, those
re-estimated for the averaged weights, I005; an EMA checkpoint of a BatchNorm network without ``bn_reestimate`` is
refused). The teachers score the run's training rows only, a contiguous block ``[a, b)`` of ``X.npy`` (``data.protocol``
paper or ranges; with ``data.train_limit``, its first rows), which must not overlap the validation or test block: no
validation or test row is ever passed to a teacher. Each teacher's sigmoid probabilities are computed in float32, as
``higgs.train.predict`` computes scores; their mean is summed in float64 and stored in float32. The networks are built
on PyTorch's meta device and loaded with ``assign=True``, and scoring draws no random numbers, so a run's initial
weights and data order are those of the same seed without distillation.

The file. ``<targets>`` (float32, one value per row of ``[a, b)``) and its manifest, ``<targets>`` with suffix
``.json``: the row range; the data's identity (``source_sha256`` of the data's ``manifest.json``, ``X.npy``'s shape,
the feature set); the checkpoint name; per teacher its run id, the sha256 of the checkpoint file it was loaded from,
the epoch, val AUC and ``bn_reestimate`` stored in that checkpoint, and its AUC on the training rows; the mean of those
AUCs and the AUC of the mean probability on the training rows; the array's sha256, mean, range and mean binary entropy
in nats (the floor of the training loss: a logged training loss minus it is the KL divergence from the targets); the
device, batch size and seconds of the pass. Computed once, by the first run that finds the manifest missing (or by
``python -m higgs.distill``), under an exclusive ``fcntl.flock`` on ``<targets>`` with suffix ``.lock``: a second run
started meanwhile waits, then reads the file the first wrote. The array is written to a temporary file and renamed into
place before the manifest is written (also by rename), so a manifest always describes a complete array, and an array
without a manifest is recomputed. A pass stops before anything is written if a teacher's AUC on the training rows is
more than ``SANITY_MARGIN`` (0.02) below the val AUC stored in its checkpoint: a teacher scored wrongly (features,
statistics, mode), not a memorizing one.

Every run, at its start and at every resume, checks the manifest against its config, the teacher checkpoints as they
are on disk now, the data and its training rows, and the array against the manifest's sha256; any mismatch stops it
before training (:class:`TargetsError`) and the file is never overwritten: name another ``train.distill.targets``, or
remove both files to recompute them. The array's sha256 is kept in the run's checkpointed state, so a resume with other
targets is refused.

    python -m higgs.distill --config <config> [--device cpu] [overrides]

computes (or checks) the targets of a config's training rows as a run of that config would, without training.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import torch

from labmind.config import load_config, load_yaml
from labmind.metrics import roc_auc
from labmind.project import find_project
from labmind.tracking.runs import load_run
from labmind.util import sha256_file, utcnow_iso, write_json

from higgs.data import feature_columns, load_split, split_rows
from higgs.ema import batchnorm_layers
from higgs.evaluate import _EMA_CHECKPOINT, checkpoint_file
from higgs.model import build_model

FORMAT = "higgs-distill-targets/1"
KEYS = ("teachers", "checkpoint", "targets")
SANITY_MARGIN = 0.02  # a teacher's AUC on the training rows this far below its checkpoint's val AUC stops the pass
LOCK_POLL_SECONDS = 2.0  # how often a run waiting for another run's pass tries the lock again


class TargetsError(ValueError):
    """The targets are missing, do not match the run's config, teachers, data or rows, or their file is damaged."""


def settings(cfg: dict) -> dict[str, Any] | None:
    """Validated ``train.distill`` (``teachers``, ``checkpoint``, ``targets``), or None when absent or null (off)."""
    tr = cfg.get("train") or {}
    raw = tr.get("distill")
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) != set(KEYS):
        raise ValueError(f"train.distill must be a mapping with exactly the keys {', '.join(KEYS)} (or null: off), "
                         f"not {raw!r}")
    teachers = raw["teachers"]
    if (not isinstance(teachers, list) or not teachers or len(set(map(str, teachers))) != len(teachers)
            or not all(isinstance(t, str) and t.strip() == t and t for t in teachers)):
        raise ValueError(f"train.distill.teachers must be a non-empty list of distinct run ids (experiment/hash-sN), "
                         f"not {teachers!r}")
    name = raw["checkpoint"]
    if not isinstance(name, str):
        raise ValueError(f"train.distill.checkpoint must be a checkpoint name such as ema1_best, not {name!r}")
    checkpoint_file(name)  # ValueError for names higgs.evaluate does not know
    target = raw["targets"]
    if not isinstance(target, str) or not target.endswith(".npy") or len(target) <= len(".npy"):
        raise ValueError(f"train.distill.targets must be the path of a .npy file, not {target!r}")
    if tr.get("init_from"):
        raise ValueError("train.distill cannot be combined with train.init_from")
    return {"teachers": list(teachers), "checkpoint": name, "targets": target}


def paths(s: dict[str, Any]) -> tuple[Path, Path, Path]:
    """The targets array, its manifest and its lock file."""
    path = Path(s["targets"])
    return path, path.with_suffix(".json"), path.with_suffix(".lock")


# ---------------------------------------------------------------- the data and the teachers
def _data_root(cfg_data: dict) -> Path:
    return Path(cfg_data.get("root", "data/processed"))


def _x_shape(cfg_data: dict) -> list[int]:
    path = _data_root(cfg_data) / "X.npy"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run `python -m higgs.data prepare` first")
    return [int(v) for v in np.load(path, mmap_mode="r").shape]


def training_rows(cfg_data: dict) -> tuple[int, int]:
    """The run's training rows, a contiguous block ``[a, b)`` of ``X.npy``, checked not to overlap the validation and
    test blocks (whatever their limits): the only rows the teachers ever score."""
    n = _x_shape(cfg_data)[0]
    rows = split_rows(cfg_data, "train", n)
    if not isinstance(rows, slice):
        raise ValueError("train.distill needs a contiguous training split (data.protocol paper or ranges), not "
                         f"{cfg_data.get('protocol')!r}")
    a, b = int(rows.start), int(rows.stop)
    full = {k: v for k, v in cfg_data.items() if k not in ("val_limit", "test_limit")}
    for split in ("val", "test"):
        try:
            other = split_rows(full, split, n)
        except KeyError:  # data.ranges without this split
            continue
        if a < other.stop and other.start < b:
            raise ValueError(f"the training rows [{a:,}, {b:,}) overlap the {split} rows [{other.start:,}, "
                             f"{other.stop:,}): the teachers must never score them")
    return a, b


def data_identity(cfg_data: dict) -> dict[str, Any]:
    """The prepared data the targets belong to: the source's sha256 from the data's manifest.json, X.npy's shape and the
    feature set."""
    path = _data_root(cfg_data) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run `python -m higgs.data prepare` first")
    return {"source_sha256": json.loads(path.read_text()).get("source_sha256"), "x_shape": _x_shape(cfg_data),
            "features": cfg_data.get("features", "all")}


def teacher_runs(s: dict[str, Any], features: str, runs_dir: Path | None = None) -> list[dict[str, Any]]:
    """Each teacher's run id, run directory, checkpoint file and run config; refuses a teacher that is missing, not
    completed, without the checkpoint, or trained on another feature set."""
    if runs_dir is None:
        project = find_project(required=False)
        runs_dir = project.runs_dir if project else Path("runs")
    out = []
    for run_id in s["teachers"]:
        path = Path(runs_dir) / run_id
        if not (path / "config.yaml").is_file():
            raise TargetsError(f"train.distill.teachers: no run {run_id} in {runs_dir} (no config.yaml)")
        state = load_run(path, with_metrics=False).state
        if state != "completed":
            raise TargetsError(f"train.distill.teachers: {run_id} is {state}; a teacher must be a completed run")
        ckpt = path / "checkpoints" / f"{checkpoint_file(s['checkpoint'])}.pt"
        if not ckpt.is_file():
            raise TargetsError(f"train.distill.teachers: {run_id} has no {s['checkpoint']} checkpoint ({ckpt})")
        cfg_t = load_yaml(path / "config.yaml")
        got = (cfg_t.get("data") or {}).get("features", "all")
        if got != features:
            raise TargetsError(f"train.distill.teachers: {run_id} was trained on the {got!r} features, this run on "
                               f"{features!r}")
        out.append({"run_id": run_id, "path": path, "checkpoint_path": ckpt, "config": cfg_t})
    return out


def expected(cfg: dict, s: dict[str, Any], teachers: list[dict[str, Any]]) -> dict[str, Any]:
    """What a manifest must say for this run: the checkpoint name, the teachers with their checkpoint files' sha256 as
    they are now, the data's identity and (``rows``) the run's training rows, which its row range must cover."""
    return {"format": FORMAT, "checkpoint": s["checkpoint"],
            "teachers": [{"run_id": t["run_id"], "sha256": sha256_file(t["checkpoint_path"])} for t in teachers],
            "data": data_identity(cfg["data"]), "rows": list(training_rows(cfg["data"]))}


def mismatches(manifest: dict[str, Any], want: dict[str, Any]) -> list[str]:
    """How a manifest differs from :func:`expected` (empty: it matches)."""
    out = []
    if manifest.get("format") != FORMAT:
        out.append(f"format {manifest.get('format')!r}, expected {FORMAT!r}")
    if manifest.get("checkpoint") != want["checkpoint"]:
        out.append(f"checkpoint {manifest.get('checkpoint')!r}, the config names {want['checkpoint']!r}")
    have = [(t.get("run_id"), t.get("sha256")) for t in manifest.get("teachers") or []]
    need = [(t["run_id"], t["sha256"]) for t in want["teachers"]]
    if [r for r, _ in have] != [r for r, _ in need]:
        out.append(f"teachers {[r for r, _ in have]}, the config names {[r for r, _ in need]}")
    else:
        for (run_id, made), (_, now) in zip(have, need):
            if made != now:
                out.append(f"teacher {run_id}: its checkpoint file had sha256 {str(made)[:12]}... when the targets "
                           f"were made and has {now[:12]}... now")
    if manifest.get("data") != want["data"]:
        out.append(f"data {manifest.get('data')}, this run's {want['data']}")
    rows = manifest.get("rows")
    a, b = want["rows"]
    if not (isinstance(rows, list) and len(rows) == 2 and rows[0] <= a and b <= rows[1]):
        out.append(f"rows {rows} do not cover this run's training rows [{a}, {b}]")
    return out


# ---------------------------------------------------------------- reading the targets
def read_manifest(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        raise TargetsError(f"{path} not found") from None
    except json.JSONDecodeError as exc:
        raise TargetsError(f"{path} is not valid JSON ({exc})") from None


def load_targets(s: dict[str, Any], want: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    """The targets of the training rows ``want["rows"]`` (a float32 copy, row for row) and the manifest, after every
    check: the manifest against ``want`` (:func:`mismatches`), the array against the manifest (sha256, dtype, length)
    and its values (finite, in [0, 1]). :class:`TargetsError` otherwise; nothing is ever rewritten here."""
    path, mpath, _ = paths(s)
    if not mpath.is_file():
        raise TargetsError(f"{mpath} not found: the targets of train.distill have not been computed (a training run "
                           "computes them when their manifest is missing; `python -m higgs.distill --config <config>` "
                           "computes them alone)")
    manifest = read_manifest(mpath)
    problems = mismatches(manifest, want)
    if problems:
        raise TargetsError(f"{path} does not belong to this run: " + "; ".join(problems) + ". The file is never "
                           f"overwritten: name another train.distill.targets, or remove {path.name} and {mpath.name} "
                           "to recompute them")
    if not path.is_file():
        raise TargetsError(f"{path} not found, but its manifest {mpath} is there; remove the manifest to recompute")
    digest = sha256_file(path)
    made = (manifest.get("targets") or {}).get("sha256")
    if digest != made:
        raise TargetsError(f"{path} has sha256 {digest[:12]}..., its manifest says {str(made)[:12]}... (the file "
                           "changed after it was written); remove both files to recompute")
    arr = np.load(path, mmap_mode="r")
    a, b = manifest["rows"]
    if arr.dtype != np.float32 or arr.ndim != 1 or arr.shape[0] != b - a:
        raise TargetsError(f"{path} holds {arr.dtype} {list(arr.shape)}, the manifest float32 [{b - a}]")
    lo, hi = want["rows"]
    out = np.array(arr[lo - a:hi - a], dtype=np.float32)
    if out.size and not (np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0):
        raise TargetsError(f"{path} holds values outside [0, 1]")
    return out, manifest


def mean_entropy(t: np.ndarray) -> float:
    """Mean binary entropy of the targets in nats: the smallest mean binary cross-entropy any network can reach on
    them."""
    t = np.asarray(t, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(np.where(t > 0, t * np.log(t), 0.0) + np.where(t < 1, (1 - t) * np.log1p(-t), 0.0))
    return float(h.mean()) if h.size else float("nan")


# ---------------------------------------------------------------- computing the targets
def load_teacher(cfg_t: dict, saved: dict[str, Any], device: torch.device | str) -> torch.nn.Module:
    """A teacher's network with a checkpoint's weights and buffers, in evaluation mode. Built on the meta device and
    loaded with ``assign=True``: no random number is drawn and no initialization is computed."""
    lo, hi = feature_columns(cfg_t["data"])
    with torch.device("meta"):
        model = build_model(hi - lo, cfg_t["model"])
    model.load_state_dict(saved["model"], assign=True)  # strict: every parameter and buffer from the checkpoint
    return model.to(device).eval()


@torch.no_grad()
def probabilities(model: torch.nn.Module, X: torch.Tensor, batch_size: int) -> np.ndarray:
    """Sigmoid probabilities (float32 numpy) of ``model`` on the rows of ``X``, as ``higgs.train.predict`` scores."""
    out = [torch.sigmoid(model(X[i:i + batch_size])).float().cpu() for i in range(0, X.shape[0], batch_size)]
    return torch.cat(out).numpy() if out else np.zeros(0, dtype=np.float32)


def compute(cfg: dict, s: dict[str, Any], teachers: list[dict[str, Any]], X: torch.Tensor, y: np.ndarray,
            device: torch.device | str, batch_size: int, heartbeat: Callable[[], None] | None = None,
            log: Callable[[str], None] = print) -> tuple[np.ndarray, dict[str, Any]]:
    """The teachers' mean probability on the run's training rows ``X`` (labels ``y``, for the AUCs) and the manifest
    (without the array's sha256, which :func:`write` adds)."""
    t0 = time.time()
    a, b = training_rows(cfg["data"])
    if X.shape[0] != b - a or len(y) != b - a:
        raise ValueError(f"the teachers score the training rows [{a:,}, {b:,}) only; got {X.shape[0]:,} rows")
    acc = np.zeros(b - a, dtype=np.float64)
    described = []
    for t in teachers:
        raw = t["checkpoint_path"].read_bytes()  # hashed and loaded from the same bytes
        saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        model = load_teacher(t["config"], saved, device)
        if _EMA_CHECKPOINT.match(s["checkpoint"]) and batchnorm_layers(model) and saved.get("bn_reestimate") is None:
            raise TargetsError(f"teacher {t['run_id']}: {s['checkpoint']} is an EMA checkpoint of a BatchNorm network "
                               "with the live network's statistics (no bn_reestimate; I005), not statistics of its "
                               "averaged weights")
        p = probabilities(model, X, batch_size)
        auc = roc_auc(y, p)
        val_auc = saved.get("val_auc")
        rec = {"run_id": t["run_id"], "sha256": hashlib.sha256(raw).hexdigest(), "epoch": saved.get("epoch"),
               "val_auc": None if val_auc is None else float(val_auc), "bn_reestimate": saved.get("bn_reestimate"),
               "train_auc": auc}
        if val_auc is not None and not auc >= float(val_auc) - SANITY_MARGIN:
            raise TargetsError(f"teacher {t['run_id']} ({s['checkpoint']}): AUC {auc:.5f} on the training rows, "
                               f"{float(val_auc):.5f} on validation when it was saved: more than {SANITY_MARGIN} lower "
                               "means it is not being scored as it was trained (features, BatchNorm statistics or "
                               "mode); nothing was written")
        acc += p
        described.append(rec)
        log(f"[higgs] train.distill: teacher {t['run_id']} ({s['checkpoint']}, epoch {rec['epoch']}): AUC {auc:.5f} on "
            f"the {b - a:,} training rows ({time.time() - t0:.1f} s)")
        del model
        if heartbeat is not None:
            heartbeat()
    mean = (acc / len(teachers)).astype(np.float32)
    aucs = [r["train_auc"] for r in described]
    manifest = {
        "format": FORMAT, "created_at": utcnow_iso(), "checkpoint": s["checkpoint"], "rows": [a, b],
        "data": data_identity(cfg["data"]), "teachers": described,
        "train_auc": {"teachers_mean": float(np.mean(aucs)), "mean_probability": roc_auc(y, mean)},
        "targets": {"file": Path(s["targets"]).name, "dtype": "float32", "count": int(b - a), "sha256": None,
                    "mean": float(mean.mean(dtype=np.float64)), "min": float(mean.min()), "max": float(mean.max()),
                    "entropy": mean_entropy(mean)},
        "pass": {"device": str(device), "batch_size": int(batch_size), "seconds": round(time.time() - t0, 1)},
    }
    return mean, manifest


def write(s: dict[str, Any], values: np.ndarray, manifest: dict[str, Any]) -> None:
    """The array (temporary file, then renamed), then the manifest with the array's sha256 (renamed as well)."""
    path, mpath, _ = paths(s)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as fh:  # a file handle stops np.save from appending ".npy"
            np.save(fh, np.ascontiguousarray(values, dtype=np.float32))
            fh.flush()
            os.fsync(fh.fileno())
        manifest["targets"]["sha256"] = sha256_file(tmp)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    write_json(mpath, manifest)


@contextlib.contextmanager
def exclusive(lock: Path, on_wait: Callable[[bool], None] | None = None, poll_seconds: float = 2.0) -> Iterator[None]:
    """An exclusive ``fcntl.flock`` on ``lock`` (created if missing, never removed), polled every ``poll_seconds``;
    ``on_wait(first)`` is called at each poll while another open file holds it. Closing releases it, also when the
    process dies."""
    lock.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        first = True
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if on_wait is not None:
                    on_wait(first)
                first = False
                time.sleep(poll_seconds)
        yield
    finally:
        os.close(fd)


def preflight(cfg: dict, s: dict[str, Any]) -> None:
    """Checks that need no run directory: the teachers are completed runs with the checkpoint, and targets already on
    disk belong to this run (:func:`load_targets`). Missing targets are not an error here: the run computes them."""
    teachers = teacher_runs(s, cfg["data"].get("features", "all"))
    want = expected(cfg, s, teachers)
    if paths(s)[1].exists():
        load_targets(s, want)


def prepare(cfg: dict, s: dict[str, Any], X: torch.Tensor, y: np.ndarray, device: torch.device | str,
            run: Any = None, log: Callable[[str], None] = print) -> tuple[np.ndarray, dict[str, Any]]:
    """The targets of the run's training rows (float32, row for row with ``X`` and ``y``), computed under the lock if
    their manifest is missing, then checked (:func:`load_targets`); and what the run records about them."""
    path, mpath, lock = paths(s)
    teachers = teacher_runs(s, cfg["data"].get("features", "all"))
    want = expected(cfg, s, teachers)
    batch_size = int((cfg.get("runtime") or {}).get("eval_batch_size", 65536))
    beat = (lambda: run.heartbeat(force=True)) if run is not None else None

    def waiting(first: bool) -> None:
        if first:
            log(f"[higgs] train.distill: {lock} is held by another process (computing the targets); waiting for it")
        if beat is not None:
            beat()

    t0 = time.time()
    computed = False
    with exclusive(lock, on_wait=waiting, poll_seconds=LOCK_POLL_SECONDS):
        if not mpath.exists():
            log(f"[higgs] train.distill: {mpath} not found; computing the targets: {len(teachers)} teachers "
                f"({s['checkpoint']}) on the training rows [{want['rows'][0]:,}, {want['rows'][1]:,}) on {device}")
            values, manifest = compute(cfg, s, teachers, X, y, device, batch_size, heartbeat=beat, log=log)
            write(s, values, manifest)
            computed = True
            del values
        targets, manifest = load_targets(s, want)
    info = {"targets": str(path), "sha256": manifest["targets"]["sha256"], "rows": want["rows"],
            "file_rows": manifest["rows"], "checkpoint": s["checkpoint"],
            "teachers": [t["run_id"] for t in manifest["teachers"]], "train_auc": manifest["train_auc"],
            "target_mean": float(targets.mean(dtype=np.float64)) if targets.size else None,
            "target_entropy": mean_entropy(targets), "computed": computed, "seconds": round(time.time() - t0, 1)}
    return targets, info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m higgs.distill",
                                 description="compute (or check) the train.distill targets of a config's training rows")
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default=None, help="auto | cpu | mps | cuda (default: the config's runtime.device)")
    ap.add_argument("overrides", nargs="*", help="dotted overrides, as for higgs.train (e.g. data.train_limit=65536)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    s = settings(cfg)
    if s is None:
        print(f"{args.config}: train.distill is not set", file=sys.stderr)
        return 2
    from higgs.train import pick_device  # here: higgs.train imports this module

    device = pick_device(args.device or (cfg.get("runtime") or {}).get("device", "auto"))
    x, y = load_split(cfg["data"], "train")
    X = torch.from_numpy(x).to(device)
    del x
    _, info = prepare(cfg, s, X, y, device)
    manifest = read_manifest(paths(s)[1])
    print(json.dumps({"targets": info["targets"], "computed": info["computed"], "rows": info["rows"],
                      "file_rows": info["file_rows"], "sha256": info["sha256"], "train_auc": manifest["train_auc"],
                      "teachers": [{k: t[k] for k in ("run_id", "epoch", "val_auc", "train_auc")}
                                   for t in manifest["teachers"]],
                      "targets_stats": {k: manifest["targets"][k] for k in ("mean", "min", "max", "entropy")},
                      "pass": manifest["pass"], "seconds": info["seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
