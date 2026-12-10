"""Continue a finished run in a new run directory: ``train.init_from`` (default: off).

``train.init_from: runs/<experiment>/<hash>-s{seed}`` (project-relative; ``{seed}`` is replaced by the run's
seed, so one config continues each seed from its own source and the seeds share one config hash). The new run
starts from the source's ``checkpoints/last.pt``: model, optimizer (momentum buffers), every RNG, the step and
epoch counters (so the learning-rate and momentum schedules continue), the early-stopping state and
best_auc/best_epoch. ``stop_reason`` is cleared. Epoch numbering continues, and the data order of epoch e
stays ``seed * 1_000_003 + e``, so the continuation sees what an uninterrupted run would have seen.

The source run is only read. Before any run directory is created, :func:`prepare` refuses a source that is
not a completed run, a different seed, or a config that differs in anything except ``train.max_epochs``,
``train.early_stopping.*``, ``train.init_from``, the EMA keys, ``runtime.*``, ``experiment.*`` and
``benchmark``. It also checks the restored early-stopping state against a replay of the source's logged
validation curve, which gives the stop-signal count that the ``pylearn2_2014`` rule needs. The new run records
the source run id and the sha256 of the checkpoint it used (``meta.json`` ``init_from``, the ``init_from``
event and ``summary.init_from``). It also gets copies of the source's ``best.pt`` (and ``es_trigger.pt``),
which the restored ``best_epoch`` and ``es_trigger`` refer to. ``train.init_from`` is part of the config
hash, so different sources give different run ids.
"""

from __future__ import annotations

import hashlib
import io
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from labmind.checkpoint import CheckpointManager
from labmind.config import flatten
from labmind.project import find_project
from labmind.tracking.run import run_location
from labmind.tracking.runs import load_run
from labmind.util import canonical_json, read_json, utcnow_iso, write_json

from higgs import stopping

# Keys a continuation may change (dotted prefixes); every other key must equal the source run's config.
ALLOWED_DIFFERENCES = ("experiment", "runtime", "benchmark", "train.max_epochs", "train.early_stopping",
                       "train.init_from", "train.ema_windows_epochs", "train.ema_every_steps")
# The restored weights must reproduce the source's last logged validation record within these tolerances
# (the same data and weights give the same numbers up to float32 reduction order across devices).
RESTORE_TOL = {"auc": 1e-4, "loss": 1e-4}
_MISSING = "<missing>"


class InitFromError(ValueError):
    """``train.init_from`` names a source this run cannot continue."""


@dataclass
class Source:
    path: Path
    run_id: str
    rel_path: str
    template: str
    config: dict
    config_hash: str
    saved: dict
    sha256: str
    n_bytes: int
    replay: dict
    last_val: dict
    logged: dict  # {"auc": {epoch: value}, "objective": {...}} from the source chain's val records

    @property
    def epoch(self) -> int:
        return int(self.saved["state"]["epoch"])

    def provenance(self) -> dict[str, Any]:
        st = self.saved["state"]
        return {"run_id": self.run_id, "run_dir": self.rel_path, "template": self.template,
                "config_hash": self.config_hash, "checkpoint": "checkpoints/last.pt", "sha256": self.sha256,
                "bytes": self.n_bytes, "epoch": int(st["epoch"]), "step": int(st["step"]),
                "replay": self.replay}


def project_root() -> Path:
    project = find_project(required=False)
    return project.root if project else Path.cwd()


def source_path(template: str, seed: int, root: Path) -> Path:
    path = Path(str(template).replace("{seed}", str(int(seed))))
    return path if path.is_absolute() else Path(root) / path


def _allowed(key: str) -> bool:
    return any(key == a or key.startswith(a + ".") for a in ALLOWED_DIFFERENCES)


def config_differences(src_cfg: dict, cfg: dict) -> dict[str, tuple[Any, Any]]:
    """Keys (dotted) whose values differ between the source and the new config, allowed keys and seed excluded."""
    a, b = flatten(src_cfg), flatten(cfg)
    out = {}
    for key in sorted(set(a) | set(b)):
        if key == "seed" or _allowed(key):
            continue
        va, vb = a.get(key, _MISSING), b.get(key, _MISSING)
        if canonical_json(va) != canonical_json(vb):
            out[key] = (va, vb)
    return out


def logged_values(path: Path, channel: str, root: Path, depth: int = 0) -> dict[int, float]:
    """``{epoch: value}`` of one ``val`` eval field, following earlier ``init_from`` sources back to epoch 1."""
    if depth > 50:
        raise InitFromError(f"init_from chain deeper than 50 runs at {path}")
    rec = load_run(path)
    out: dict[int, float] = {}
    parent = (rec.meta.get("init_from") or {}).get("run_dir")
    if parent:
        out.update(logged_values(source_path(parent, 0, root), channel, root, depth + 1))
    for ev in rec.evals:  # labmind applies resume rewinds
        if ev.get("split", "val") == "val" and channel in ev and ev.get("epoch") is not None:
            out[int(ev["epoch"])] = float(ev[channel])
    return out


def prepare(cfg: dict, seed: int, root: str | Path | None = None) -> Source:
    """Resolve and validate ``train.init_from`` and load the source checkpoint (read-only)."""
    tr = cfg.get("train") or {}
    template = str(tr["init_from"])
    root = Path(root) if root is not None else project_root()
    path = source_path(template, seed, root)
    if not ((path / "meta.json").is_file() and (path / "config.yaml").is_file()):
        raise InitFromError(f"train.init_from: {path} is not a run directory")
    rec = load_run(path)
    if rec.state != "completed":
        raise InitFromError(f"train.init_from: source run {rec.run_id} is {rec.state}; continue only completed runs")
    if int(rec.config.get("seed", 0)) != int(seed):
        raise InitFromError(f"train.init_from: source run {rec.run_id} has seed {rec.config.get('seed')}, this run "
                            f"{seed}; the data order of every epoch depends on the seed")
    diffs = config_differences(rec.config, cfg)
    if diffs:
        detail = "; ".join(f"{k}: source {v[0]!r}, here {v[1]!r}" for k, v in diffs.items())
        raise InitFromError(f"train.init_from: config differs from source run {rec.run_id} in keys a continuation "
                            f"must keep ({detail}). Allowed differences: {', '.join(ALLOWED_DIFFERENCES)}")
    lr_sched = (cfg.get("schedule") or {}).get("lr") or {}
    src_max = (rec.config.get("train") or {}).get("max_epochs")
    if lr_sched.get("kind") == "cosine" and "total_epochs" not in lr_sched and src_max != tr.get("max_epochs"):
        raise InitFromError("train.init_from: the cosine schedule's length follows train.max_epochs, which differs "
                            "from the source's; set schedule.lr.total_epochs in both configs")
    ckpt_path = path / "checkpoints" / "last.pt"
    if not ckpt_path.is_file():
        raise InitFromError(f"train.init_from: source run {rec.run_id} has no checkpoints/last.pt")
    data = ckpt_path.read_bytes()  # hash exactly the bytes that are loaded
    saved = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    st = saved["state"]
    if int(st.get("batch", 0)) != 0:
        raise InitFromError(f"train.init_from: {ckpt_path} is not at an epoch boundary (batch {st.get('batch')})")
    epoch = int(st["epoch"])
    if int(tr["max_epochs"]) <= epoch:
        raise InitFromError(f"train.init_from: train.max_epochs ({tr['max_epochs']}) must exceed the source's "
                            f"{epoch} epochs")

    es_cfg = tr.get("early_stopping") or {}
    rule = es_cfg.get("rule", "monitor_based")
    channel = "objective" if es_cfg.get("monitor", "val_objective") == "val_objective" else "loss"
    patience = int(es_cfg.get("patience", 10))
    rel = float(es_cfg.get("min_rel_improvement", 1e-5))
    n = int(es_cfg["max_stop_signals"]) if rule == "pylearn2_2014" else None
    values = logged_values(path, channel, root)
    if sorted(values) != list(range(1, epoch + 1)):
        missing = sorted(set(range(1, epoch + 1)) - set(values))[:10]
        raise InitFromError(f"train.init_from: the logged val '{channel}' of {rec.run_id} does not cover epochs "
                            f"1-{epoch} (missing e.g. {missing}); the early-stopping state cannot be checked")
    rp = stopping.replay([values[e] for e in range(1, epoch + 1)], patience, rel, rule, n)
    es_saved, es_rp = st["es"], rp["es"]
    if es_rp["countdown"] != es_saved["countdown"] or not math.isclose(es_rp["best"], es_saved["best"],
                                                                         rel_tol=1e-12):
        raise InitFromError(
            f"train.init_from: the early-stopping state in {ckpt_path} (best {es_saved['best']!r}, countdown "
            f"{es_saved['countdown']}) differs from a replay of the logged val '{channel}' under this config's "
            f"monitor/patience/min_rel_improvement (best {es_rp['best']!r}, countdown {es_rp['countdown']}); "
            "the MonitorBased parameters cannot change in a continuation")
    if "signals" in es_saved and int(es_saved["signals"]) != int(es_rp.get("signals", -1)):
        raise InitFromError(f"train.init_from: stop-signal count in {ckpt_path} ({es_saved['signals']}) differs "
                            f"from the replay ({es_rp.get('signals')})")
    if rp["stop_epoch"] is not None:
        raise InitFromError(f"train.init_from: under rule pylearn2_2014 with max_stop_signals={n}, the source "
                            f"would already have stopped at epoch {rp['stop_epoch']}")
    last_val = next((ev for ev in reversed(rec.evals) if ev.get("split", "val") == "val"
                     and ev.get("epoch") == epoch), None)
    if last_val is None:
        raise InitFromError(f"train.init_from: {rec.run_id} has no val record at epoch {epoch}")
    try:
        rel_path = path.resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        rel_path = str(path.resolve())
    replay_info = {"monitor": es_cfg.get("monitor", "val_objective"), "patience": patience,
                   "min_rel_improvement": rel, "best": es_rp["best"], "countdown": es_rp["countdown"],
                   "signals": rp["signals"], "first_trigger": rp["first_trigger"]}
    logged = {"auc": logged_values(path, "auc", root),
              "objective": values if channel == "objective" else logged_values(path, "objective", root)}
    if rule == "pylearn2_2014":
        replay_info.update(rule=rule, max_stop_signals=n, post2015=es_rp["post2015"])
        if es_rp["post2015"] is not None:  # passed within the source's epochs: its logged values, no weights
            e = int(es_rp["post2015"])
            replay_info["post2015_record"] = {"epoch": e, "val_auc": logged["auc"].get(e),
                                              "val_objective": logged["objective"].get(e), "weights": None}
    return Source(path=path, run_id=rec.run_id, rel_path=rel_path, template=template, config=rec.config,
                  config_hash=rec.config_hash, saved=saved, sha256=hashlib.sha256(data).hexdigest(),
                  n_bytes=len(data), replay=replay_info, last_val=last_val, logged=logged)


def prepare_if_needed(cfg: dict, seed: int) -> Source | None:
    """:func:`prepare`, unless this run already exists with its own checkpoint (resume) or has completed."""
    project = find_project(required=False)
    runs_dir = project.runs_dir if project else Path("runs")
    _, _, path = run_location(cfg, runs_dir)
    status = read_json(path / "status.json", {}) or {}
    if status.get("state") == "completed" or (path / "checkpoints" / "last.pt").is_file():
        return None
    return prepare(cfg, seed, project.root if project else Path.cwd())


def initial_state(source: Source, cfg: dict) -> dict[str, Any]:
    """The training state a continuation starts from (see the module docstring)."""
    st = source.saved["state"]
    es_cfg = (cfg.get("train") or {}).get("early_stopping") or {}
    es = {"best": float(st["es"]["best"]), "countdown": int(st["es"]["countdown"])}
    state: dict[str, Any] = {"epoch": int(st["epoch"]), "batch": 0, "step": int(st["step"]),
                             "best_auc": st.get("best_auc"), "best_epoch": st.get("best_epoch"), "es": es,
                             "samples_per_s": [], "stop_reason": None, "es_trigger": st.get("es_trigger")}
    first = source.replay["first_trigger"]
    if state["es_trigger"] is None and first is not None:
        # The source stopped at its first trigger (no deferral, so no es_trigger); training now continues past
        # it. Its weights are the source's final ones when it was the last epoch (adopt writes es_trigger.pt).
        state["es_trigger"] = {"epoch": int(first), "val_auc": source.logged["auc"].get(first),
                               "val_objective": source.logged["objective"].get(first),
                               "weights": "es_trigger" if first == source.epoch else None}
    if es_cfg.get("rule", "monitor_based") == "pylearn2_2014":
        # counted by the replay of the source's logged curve (checked against the restored countdown in prepare)
        rp = source.replay
        es.update(signals=int(rp["signals"]), first_trigger=rp["first_trigger"], post2015=rp["post2015"])
        if st.get("post2015"):
            state["post2015"] = st["post2015"]
        elif rp.get("post2015_record"):
            state["post2015"] = rp["post2015_record"]
    return state


def adopt(run, source: Source, state: dict[str, Any]) -> dict[str, Any]:
    """Copy the checkpoints the restored state refers to and record provenance in the new run (never the source)."""
    if source.path.resolve() == Path(run.path).resolve():
        raise InitFromError("train.init_from points at the run itself")
    earlier = run.meta.get("init_from")  # set if an earlier attempt crashed before the first checkpoint
    if earlier and earlier.get("sha256") != source.sha256:
        raise InitFromError(f"train.init_from: {source.rel_path}/checkpoints/last.pt changed since this run was "
                            f"created (sha256 {earlier.get('sha256')} -> {source.sha256})")
    st = source.saved["state"]
    wanted = []
    if st.get("best_epoch") is not None:
        wanted.append("best.pt")
    if st.get("es_trigger"):
        wanted.append("es_trigger.pt")
    if st.get("post2015"):
        wanted.append("post2015.pt")
    for name in wanted:
        src = source.path / "checkpoints" / name
        if not src.is_file():
            raise InitFromError(f"train.init_from: the source state refers to {src}, which does not exist")
        shutil.copyfile(src, Path(run.checkpoint_dir) / name)  # reads the source, writes only the new run
    trig = state.get("es_trigger") or {}
    if not st.get("es_trigger") and trig.get("weights") == "es_trigger":
        CheckpointManager(run.checkpoint_dir).save(
            {"model": source.saved["model"], "epoch": trig["epoch"], "val_auc": trig.get("val_auc")}, name="es_trigger")
        wanted.append("es_trigger.pt (source's final weights)")
    prov = {**source.provenance(), "copied": wanted, "at": utcnow_iso()}
    run.meta["init_from"] = prov
    write_json(Path(run.path) / "meta.json", run.meta)
    return prov


def check_restored(source: Source, loss: float, auc: float, objective: float) -> dict[str, Any]:
    """Compare the restored weights' validation metrics with the source's last logged record; raise if off."""
    ref = source.last_val
    out = {"epoch": source.epoch, "auc": auc, "loss": loss, "objective": objective,
           "source_auc": ref.get("auc"), "source_loss": ref.get("loss"), "source_objective": ref.get("objective")}
    for key, tol in RESTORE_TOL.items():
        if ref.get(key) is not None and abs(float(ref[key]) - out[key]) > tol:
            raise InitFromError(f"train.init_from: restored weights give val {key} {out[key]:.6f}, the source logged "
                                f"{float(ref[key]):.6f} at epoch {source.epoch} (tolerance {tol}); different data or "
                                "weights")
    return out
