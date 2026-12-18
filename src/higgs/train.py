"""Training entry point (follows the labmind run contract).

    python -m higgs.train --config configs/baldi2014/dn_all.yaml --seed 1 [key=value ...]

Re-running the same config and seed resumes an interrupted run from its last
checkpoint (or exits at once if it completed). Ctrl-C once: checkpoint and stop
(exit 3); twice: stop immediately, keeping the previous checkpoint.

Faithful to the paper's protocol when configured so (configs/baldi2014/): SGD with
classical momentum, batch 100, per-step exponential learning-rate decay, momentum
raised linearly per epoch, L2 penalty on weight matrices only, early stopping on
the validation objective with pylearn2's ``MonitorBased`` rule, and evaluation of
the final model. ``optim.l2_coeff`` means ``loss += l2_coeff * sum(W**2)`` as in
pylearn2's ``WeightDecay``; for SGD this is ``weight_decay = 2 * l2_coeff``.

Data order is a function of (seed, epoch) only, and checkpoints carry the position
inside the epoch and every RNG state, so a resumed run is bit-identical to an
uninterrupted one on CPU.

Optional, all off by default:

* ``train.early_stopping.rule: pylearn2_2014`` with ``max_stop_signals: N``: stop on
  the N-th epoch with a MonitorBased stop signal, the released Baldi et al. script
  under the pylearn2 of 2013-2014 (``higgs.stopping``).
* ``train.init_from: <run dir>``: continue a completed run in a new run directory
  (``higgs.continuation``).
* ``train.ema_windows_epochs: [k, ...]``: EMAs of the weights, evaluated on
  validation every ``runtime.ema_eval_every_epochs`` (5) epochs, whenever the live
  weights reach a new best val AUC in this run, and at the stop (``higgs.ema``).
* ``runtime.ema_keep_best: true`` (needs ``train.ema_windows_epochs``; a runtime key, so
  the run id does not change): whenever one of those readouts beats that EMA's best val
  AUC so far in this run (strictly; ties keep the earlier epoch), its weights go to
  ``checkpoints/ema<k>_best.pt`` with the epoch, val AUC and val BCE. With
  ``runtime.ema_eval_every_epochs: 1`` the EMAs are read at every epoch. The bests are in
  ``last.pt`` and in ``summary.json`` (``ema.best.ema<k>``);
  ``python -m higgs.evaluate --checkpoint ema<k>_best`` evaluates the weights. Training is
  unchanged: readouts and checkpoint saves draw no random numbers. A resume that changes
  the switch after the first readout is refused.
* ``runtime.ema_bn_reestimate_rows: N`` (needs ``train.ema_windows_epochs``; a runtime key, so the
  run id does not change): with BatchNorm, every EMA readout and every EMA checkpoint
  (``ema<k>.pt``, ``ema<k>_best.pt``) uses BatchNorm statistics re-estimated for the averaged
  weights on N fixed training rows (a multiple of ``train.batch_size``; ``higgs.ema.BatchNormStats``)
  instead of the live network's. Recorded as ``bn_reestimate`` in those checkpoints, in
  ``eval/val@ema<k>.json`` and in ``summary.json`` (``ema.bn_reestimate``). Training is unchanged:
  the rows come from their own generator, the re-estimation runs in the evaluation copy without
  gradients and with dropout off. Without BatchNorm it changes nothing and may be left out. With
  BatchNorm and EMAs it is required (I005): a config without it is refused before its run directory
  is opened (a completed run still exits 0 at once), and an explicit ``null`` reads the EMAs with
  the live network's statistics, as before the switch existed (queue q012), with a warning. A resume
  that changes it after the first readout is refused.
* ``runtime.snapshot_every_epochs: k``: keep ``checkpoints/epoch_XXXX.pt`` only at
  multiples of k (up to ``runtime.keep_snapshots`` of them).
* ``train.augment``: symmetry copies and cut-out on the training batches only
  (``higgs.augment``); validation and test evaluations never see them.
* ``runtime.diagnostics: true`` (a runtime key, so the run id does not change): step-level
  diagnostics in ``diagnostics.jsonl`` (``higgs.diagnostics``): every
  ``runtime.diag_window_steps`` (25) steps the window's batch losses, per-tensor gradient norms and
  AdamW update RMS; every ``runtime.diag_probe_every_steps`` (250) steps dead units, pre-activations,
  biases and second moments per layer on the first 20,000 validation rows. Training is unchanged.
* ``optim.weight_decay_hidden`` and ``optim.weight_decay_output`` (AdamW only; I006): the decoupled
  decay of the hidden weight matrices (every linear layer but the last) and of the output layer's,
  each defaulting to ``optim.weight_decay``; biases and normalization parameters keep none. With
  either key (or the next) the weight matrices form two parameter groups instead of one
  (``decay_group`` hidden and output, then none for the other parameters); without them the
  optimizer is the one of before. ``optim.weight_decay_schedule: corrected`` (default ``constant``):
  the hidden group's decay is ``weight_decay_hidden x lr_t / optim.lr`` at every step, set after the
  step's learning rate, so its decoupled shrink per step is ``lr_t**2 x weight_decay_hidden /
  optim.lr`` (AdamC, arxiv:2506.02285); the output group's stays constant. Train and val records then
  carry ``weight_decay_hidden``, the value that goes with their ``lr``. These keys enter the run id;
  SGD refuses them. The groups are recorded in a ``weight_decay_groups`` event.

Always on, reading only the val AUC: I003's issue metric in every val record after the first
(``auc_fall``, and its running maximum ``auc_fall_max`` with ``auc_fall_max_epoch``), and
``auc_fall_max`` in ``summary.json`` (``higgs.diagnostics``). With weight EMAs, I006's issue metric
in every val record with an EMA readout (``auc_<ema>_drop``: the EMA's best readout so far minus
this one, with ``auc_<ema>_peak`` and ``auc_<ema>_peak_epoch``), and at the last readout in
``summary.json``. Reading only the weights: each linear layer's weight norm in every val record
(``weight_norm_h1``, ..., ``weight_norm_out``).
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from labmind.checkpoint import CheckpointManager, capture_rng_state, restore_rng_state
from labmind.config import load_config
from labmind.interrupt import GracefulInterrupt
from labmind.metrics import binary_report, best_discovery_significance, roc_auc
from labmind.project import find_project
from labmind.stats import auc_ci
from labmind.tracking import Run
from labmind.tracking.run import run_location
from labmind.tracking.runs import load_run
from labmind.util import read_json, utcnow_iso, write_json

from higgs import continuation, stopping
from higgs.augment import build_augmenter
from higgs.data import feature_columns, load_split
from higgs.diagnostics import (StepDiagnostics, auc_fall_new, auc_fall_state, auc_fall_update, ema_drop_new,
                               ema_drop_state, ema_drop_summary, ema_drop_update, weight_norms)
from higgs.ema import BatchNormStats, WeightEMA, batchnorm_layers
from higgs.model import build_model, count_params
from higgs.schedules import lr_at, momentum_at

EXIT_OK, EXIT_FAILED, EXIT_DIVERGED, EXIT_INTERRUPTED = 0, 1, 2, 3


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(name)


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


class AutoreleasePool:
    """An Objective-C autorelease pool on the training thread, drained on demand (macOS; a no-op elsewhere).

    PyTorch's MPS reductions (sum, mean, and so the mean of the BCE-with-logits loss) autorelease five NSMutableArray
    and one NSArray per call outside any autorelease pool (torch 2.11.0, macOS 26.5.2). A Python thread never drains
    one, so they stay allocated: 10 malloc blocks, about 384 bytes per reduction, about 37 MB per 100,000-step epoch
    (q007; analysis/leak_probe.py). ``drain()`` releases what was autoreleased since the last drain. Nothing computed
    changes: the probe's parameters, momentum buffers and EMAs are bit-identical with and without draining on MPS.
    """

    def __init__(self) -> None:
        self._objc = self._token = None
        if sys.platform == "darwin":
            try:
                objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
            except OSError:
                return
            objc.objc_autoreleasePoolPush.argtypes, objc.objc_autoreleasePoolPush.restype = [], ctypes.c_void_p
            objc.objc_autoreleasePoolPop.argtypes, objc.objc_autoreleasePoolPop.restype = [ctypes.c_void_p], None
            self._objc = objc

    def __enter__(self) -> "AutoreleasePool":
        if self._objc is not None:
            self._token = self._objc.objc_autoreleasePoolPush()
        return self

    def drain(self) -> None:
        if self._token is not None:
            self._objc.objc_autoreleasePoolPop(self._token)
            self._token = self._objc.objc_autoreleasePoolPush()

    def __exit__(self, *exc) -> None:
        if self._token is not None:
            self._objc.objc_autoreleasePoolPop(self._token)
            self._token = None


WD_SCHEDULES = ("constant", "corrected")  # optim.weight_decay_schedule (I006)
WD_SPLIT_KEYS = ("weight_decay_hidden", "weight_decay_output", "weight_decay_schedule")


def weight_decay_split(cfg_optim: dict[str, Any]) -> dict[str, Any] | None:
    """I006: AdamW's decoupled weight decay set apart for the hidden weight matrices and the output layer's.

    ``optim.weight_decay_hidden`` (every weight matrix but the last linear layer's) and ``optim.weight_decay_output``
    (the last linear layer's, ``MLP.out``) each default to ``optim.weight_decay``; ``optim.weight_decay_schedule`` is
    ``constant`` (the default) or ``corrected``: the hidden group's ``weight_decay`` set to ``weight_decay_hidden x
    lr_t / optim.lr`` at every step (:func:`corrected_weight_decay`), the output group's left constant. Biases and
    normalization parameters keep no decay. Returns None if none of the three keys is set (or all are null): the one
    group of weight matrices of before, so existing configs and checkpoints are unchanged. AdamW only."""
    if all(cfg_optim.get(k) is None for k in WD_SPLIT_KEYS):
        return None
    name = cfg_optim.get("name", "sgd")
    if name != "adamw":
        set_keys = ", ".join(f"optim.{k}" for k in WD_SPLIT_KEYS if cfg_optim.get(k) is not None)
        raise ValueError(f"{set_keys}: AdamW only (optim.name is {name!r})")
    wd = cfg_optim.get("weight_decay", 0.0)
    out: dict[str, Any] = {}
    for key, short in (("weight_decay_hidden", "hidden"), ("weight_decay_output", "output")):
        value = cfg_optim.get(key)
        value = wd if value is None else value
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"optim.{key} must be a non-negative number (default optim.weight_decay), not {value!r}")
        out[short] = float(value)
    schedule = cfg_optim.get("weight_decay_schedule")
    schedule = "constant" if schedule is None else schedule
    if schedule not in WD_SCHEDULES:
        raise ValueError(f"optim.weight_decay_schedule must be one of {WD_SCHEDULES}, not {schedule!r}")
    out["schedule"] = schedule
    return out


def corrected_weight_decay(weight_decay: float, lr: float, lr_max: float) -> float:
    """AdamC's decay of the normalized layers (arxiv:2506.02285, Alg. ``alg:corrected``): ``weight_decay x lr /
    lr_max``, so that AdamW's decoupled shrink per step, ``lr x`` this, is ``lr**2 x weight_decay / lr_max``."""
    return weight_decay * lr / lr_max


def make_optimizer(model, cfg_optim: dict[str, Any]) -> tuple[torch.optim.Optimizer, bool]:
    """Optimizer with weight matrices and other parameters in separate groups.

    Returns (optimizer, l2_in_loss): for SGD the L2 penalty is applied as coupled weight
    decay; other optimizers get it added to the loss (AdamW's decoupled ``weight_decay``
    is a separate knob). With :func:`weight_decay_split` (AdamW, I006) the weight matrices
    form two groups, ``decay_group`` ``hidden`` and ``output``, before the group of the
    other parameters (``decay_group`` ``none``); the parameters keep their order, so the
    optimizer state's parameter indices are those of the one-group layout.
    """
    name = cfg_optim.get("name", "sgd")
    weights = model.weight_matrices()
    weight_ids = {id(p) for p in weights}
    decay = [p for p in model.parameters() if id(p) in weight_ids]
    other = [p for p in model.parameters() if id(p) not in weight_ids]
    lr = float(cfg_optim["lr"])
    l2 = float(cfg_optim.get("l2_coeff", 0.0))
    split = weight_decay_split(cfg_optim)  # None unless the I006 keys are set; refuses them for SGD
    if name == "sgd":
        groups = [{"params": decay, "weight_decay": 2.0 * l2}, {"params": other, "weight_decay": 0.0}]
        opt = torch.optim.SGD(groups, lr=lr, momentum=float(cfg_optim.get("momentum", 0.0)),
                              nesterov=bool(cfg_optim.get("nesterov", False)))
        return opt, False
    if name == "adamw":
        wd = float(cfg_optim.get("weight_decay", 0.0))
        if split is None:
            groups = [{"params": decay, "weight_decay": wd}, {"params": other, "weight_decay": 0.0}]
        else:
            last = weights[-1]  # the output layer (MLP.out, the last linear layer)
            groups = [{"params": [p for p in decay if p is not last], "weight_decay": split["hidden"],
                       "decay_group": "hidden"},
                      {"params": [last], "weight_decay": split["output"], "decay_group": "output"},
                      {"params": other, "weight_decay": 0.0, "decay_group": "none"}]
        opt = torch.optim.AdamW(groups, lr=lr, betas=tuple(cfg_optim.get("betas", (0.9, 0.999))),
                                eps=float(cfg_optim.get("eps", 1e-8)))
        return opt, l2 > 0
    raise ValueError(f"optim.name must be sgd or adamw, not {name!r}")


def decay_group(opt: torch.optim.Optimizer, name: str) -> dict[str, Any]:
    """The parameter group ``decay_group == name`` of an optimizer built with :func:`weight_decay_split` (look it up
    after ``load_state_dict``, which replaces the group dicts)."""
    (group,) = [g for g in opt.param_groups if g.get("decay_group") == name]
    return group


def l2_penalty(model) -> torch.Tensor:
    return sum((w * w).sum() for w in model.weight_matrices())


@torch.no_grad()
def predict(model, X: torch.Tensor, y: torch.Tensor, batch_size: int = 65536) -> tuple[float, np.ndarray]:
    """Mean BCE loss and sigmoid scores (float64 numpy) over a split held on the device."""
    was_training = model.training
    model.eval()
    total = 0.0  # accumulated on the host: MPS has no float64
    scores = []
    for i in range(0, X.shape[0], batch_size):
        logits = model(X[i:i + batch_size])
        total += float(torch.nn.functional.binary_cross_entropy_with_logits(
            logits, y[i:i + batch_size], reduction="sum").item())
        scores.append(torch.sigmoid(logits).float().cpu())
    model.train(was_training)
    return total / X.shape[0], torch.cat(scores).double().numpy()


def evaluation_record(y: np.ndarray, scores: np.ndarray, loss: float, cfg: dict) -> dict[str, Any]:
    """Metrics written to eval/<split>.json: binary metrics, AUC CI, discovery significance."""
    sig = (cfg.get("eval") or {}).get("significance") or {}
    rec: dict[str, Any] = binary_report(y, scores)
    ci = auc_ci(y, scores)
    rec.update(loss=loss, auc_se=ci["se"], auc_ci_low=ci["ci_low"], auc_ci_high=ci["ci_high"])
    disc = best_discovery_significance(y, scores, n_signal=sig.get("n_signal", 100),
                                       n_background=sig.get("n_background", 1000),
                                       rel_background_uncertainty=sig.get("rel_background_uncertainty", 0.05),
                                       min_background_mc=sig.get("min_background_mc", 100))
    rec["discovery_z"] = disc.get("z")
    rec["discovery"] = disc
    return rec


def to_device(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(arr).to(device)


# I005: the weight EMAs of a BatchNorm network are read either with BatchNorm statistics re-estimated for their own
# weights or with the live network's, and the config must say which (higgs.ema).
EMA_BN_CHOICE = (
    "the model has BatchNorm layers and train.ema_windows_epochs is set, so runtime.ema_bn_reestimate_rows must be "
    "set (issue I005: EMA readouts and EMA checkpoints that use the live network's BatchNorm statistics are not "
    "readouts of the averaged weights). Choose one: a number of training rows, a multiple of train.batch_size (262144 "
    "as in configs/modern/i003_final.yaml), re-estimates each EMA's BatchNorm statistics for its own weights before "
    "every EMA readout and EMA checkpoint; an explicit null reproduces the old readouts with the live network's "
    "statistics (as queue q012 ran), with a warning. It is a runtime key: the run id does not change.")


def ema_bn_choice_missing(cfg: dict, model: torch.nn.Module | None = None) -> bool:
    """True if ``cfg`` sets weight EMAs (``train.ema_windows_epochs``) of a network with BatchNorm layers
    (:func:`higgs.ema.batchnorm_layers`) and its runtime section has no ``ema_bn_reestimate_rows``
    (:data:`EMA_BN_CHOICE`). ``model``: that network; by default the configured one, built on PyTorch's meta device
    (no data, no memory and no random numbers drawn)."""
    if "ema_bn_reestimate_rows" in (cfg.get("runtime") or {}):
        return False
    if not (cfg.get("train") or {}).get("ema_windows_epochs"):
        return False
    if model is None:
        lo, hi = feature_columns(cfg["data"])
        with torch.device("meta"):
            model = build_model(hi - lo, cfg["model"])
    return bool(batchnorm_layers(model))


def run_completed(cfg: dict) -> bool:
    """Whether the run of ``cfg`` (and its seed) has completed, so that :func:`main` exits 0 without training; read
    before ``Run.start`` opens the run directory (as ``continuation.prepare_if_needed`` does)."""
    project = find_project(required=False)
    _, _, path = run_location(cfg, project.runs_dir if project else Path("runs"))
    return (read_json(path / "status.json", {}) or {}).get("state") == "completed"


def load_ema(ema: WeightEMA, ema_model, model, i: int, bn: BatchNormStats | None = None):
    """EMA ``i`` in ``ema_model``: with BatchNorm statistics re-estimated for its weights (``bn``,
    ``runtime.ema_bn_reestimate_rows``), else with the live model's buffers (as before the switch existed)."""
    if bn is None:
        return ema.copy_to(ema_model, i, buffers_from=model)
    return bn.load(ema, i, ema_model)


def evaluate_emas(ema: WeightEMA, ema_model, model, XV: torch.Tensor, YV: torch.Tensor, yv_np: np.ndarray,
                  batch_size: int, bn: BatchNormStats | None = None) -> dict[str, tuple[float, np.ndarray, float]]:
    """``{ema name: (val loss, val scores, val auc)}`` for every EMA, evaluated in ``ema_model`` (:func:`load_ema`)."""
    out = {}
    for i, name in enumerate(ema.names):
        load_ema(ema, ema_model, model, i, bn)
        loss, scores = predict(ema_model, XV, YV, batch_size)
        out[name] = (loss, scores, roc_auc(yv_np, scores))
    return out


def ema_payload(ema: WeightEMA, ema_model, i: int, epoch: int, bn: BatchNormStats | None = None,
                **extra: Any) -> dict[str, Any]:
    """The content of ``checkpoints/ema<k>.pt`` and ``ema<k>_best.pt`` (``bn_reestimate`` only with the switch)."""
    payload = {"model": ema_model.state_dict(), "epoch": epoch, **extra, "window_epochs": ema.windows[i],
               "start_epoch": ema.start_epoch, "updates": ema.updates}
    if bn is not None:
        payload["bn_reestimate"] = bn.describe()
    return payload


def keep_ema_bests(ema: WeightEMA, ema_model, model, evaluated: dict[str, tuple[float, np.ndarray, float]],
                   bests: dict[str, dict[str, Any]], epoch: int, ckpt: CheckpointManager,
                   bn: BatchNormStats | None = None) -> list[str]:
    """``runtime.ema_keep_best``: save every EMA whose val AUC in ``evaluated`` (a readout, :func:`evaluate_emas`)
    is finite and strictly higher than its own best so far (ties keep the earlier epoch) to
    ``checkpoints/<name>_best.pt``, and record ``{"epoch", "auc", "loss"}`` in ``bests``. Returns the names that
    improved. With ``bn`` the checkpoint holds the BatchNorm statistics the readout used."""
    improved = []
    for i, name in enumerate(ema.names):
        loss, _, auc = evaluated[name]
        prev = bests.get(name)
        if not math.isfinite(auc) or (prev is not None and not auc > prev["auc"]):
            continue
        load_ema(ema, ema_model, model, i, bn)
        ckpt.save(ema_payload(ema, ema_model, i, epoch, bn, val_auc=auc, val_loss=loss), name=f"{name}_best")
        bests[name] = {"epoch": epoch, "auc": auc, "loss": loss}
        improved.append(name)
    return improved


def auc_fall_from_logs(run: Run, epoch: int) -> dict[str, Any]:
    """The issue metric's bookkeeping rebuilt from the val AUCs this run (and its ``train.init_from`` sources) logged
    for epochs 1 to ``epoch``, for a checkpoint written before the bookkeeping existed. Call it after the ``resume``
    event, so that records past the checkpoint are dropped. It must not stop training: on any error it starts afresh
    at this resume (the first evaluation then logs no fall) and records why."""
    try:
        values = continuation.logged_values(Path(run.path), "auc", continuation.project_root())
        return auc_fall_state([(e, values[e]) for e in sorted(values) if e <= epoch])
    except Exception as exc:  # noqa: BLE001 - bookkeeping only
        run.event("auc_fall_restart", epoch=epoch, reason=f"{type(exc).__name__}: {exc}")
        print(f"[higgs] auc_fall: could not rebuild from the logged val records ({exc}); starting afresh", flush=True)
        return auc_fall_new()


def ema_drop_from_logs(run: Run, epoch: int, names: list[str]) -> dict[str, dict[str, Any]]:
    """I006's issue-metric bookkeeping rebuilt from the EMA readouts (``auc_<name>``) this run logged for epochs up to
    ``epoch``, for a checkpoint written before the bookkeeping existed. Only this run's records: the EMAs of a
    continuation start with it. Call it after the ``resume`` event, so that records past the checkpoint are dropped.
    It must not stop training: on any error the bookkeeping starts afresh at this resume and the run records why."""
    try:
        evals = load_run(Path(run.path)).evals  # labmind applies the resume rewinds
        out = {}
        for name in names:
            key = f"auc_{name}"
            readouts = {int(e["epoch"]): float(e[key]) for e in evals
                        if e.get("split", "val") == "val" and e.get(key) is not None and e.get("epoch") is not None
                        and int(e["epoch"]) <= epoch}
            out[name] = ema_drop_state(sorted(readouts.items()))
        return out
    except Exception as exc:  # noqa: BLE001 - bookkeeping only
        run.event("ema_drop_restart", epoch=epoch, reason=f"{type(exc).__name__}: {exc}")
        print(f"[higgs] auc_ema<k>_drop: could not rebuild from the logged val records ({exc}); starting afresh",
              flush=True)
        return {}


def _train(run: Run, cfg: dict, seed: int, source: continuation.Source | None = None) -> int:
    rt = cfg.get("runtime") or {}
    tr = cfg["train"]
    es_cfg = tr.get("early_stopping") or {}
    rule = es_cfg.get("rule", "monitor_based")
    if rule not in stopping.RULES:
        raise ValueError(f"train.early_stopping.rule must be one of {stopping.RULES}, not {rule!r}")
    max_signals = int(es_cfg.get("max_stop_signals") or 0) if rule == "pylearn2_2014" else None
    if rule == "pylearn2_2014" and max_signals < 1:
        raise ValueError("train.early_stopping.rule pylearn2_2014 needs max_stop_signals >= 1")
    keep_best = rt.get("ema_keep_best")  # absent or null: off
    if keep_best is not None and not isinstance(keep_best, bool):
        raise ValueError(f"runtime.ema_keep_best must be true or false, not {keep_best!r}")
    keep_best = bool(keep_best)
    if keep_best and not tr.get("ema_windows_epochs"):
        raise ValueError("runtime.ema_keep_best needs train.ema_windows_epochs")
    bn_rows = rt.get("ema_bn_reestimate_rows")  # absent or null: off
    if bn_rows is not None:
        if isinstance(bn_rows, bool) or not isinstance(bn_rows, int) or bn_rows < 1:
            raise ValueError("runtime.ema_bn_reestimate_rows must be a positive number of training rows (or null), "
                             f"not {bn_rows!r}")
        if not tr.get("ema_windows_epochs"):
            raise ValueError("runtime.ema_bn_reestimate_rows needs train.ema_windows_epochs")
        if bn_rows % int(tr["batch_size"]):
            raise ValueError(f"runtime.ema_bn_reestimate_rows ({bn_rows:,}) must be a multiple of train.batch_size "
                             f"({int(tr['batch_size']):,})")
    diagnostics = rt.get("diagnostics")  # absent or null: off
    if diagnostics is not None and not isinstance(diagnostics, bool):
        raise ValueError(f"runtime.diagnostics must be true or false, not {diagnostics!r}")
    diagnostics = bool(diagnostics)
    if diagnostics:  # checked before any data is loaded
        diag_window, diag_probe = int(rt.get("diag_window_steps", 25)), int(rt.get("diag_probe_every_steps", 250))
        if min(diag_window, diag_probe) < 1:
            raise ValueError("runtime.diag_window_steps and runtime.diag_probe_every_steps must be >= 1")
    patience = int(es_cfg.get("patience", 10))
    min_rel = float(es_cfg.get("min_rel_improvement", 1e-5))
    min_epochs = int(es_cfg.get("min_epochs", 0))
    device = pick_device(rt.get("device", "auto"))
    torch.manual_seed(seed)
    np.random.seed(seed)

    t_load = time.time()
    x_np, y_np = load_split(cfg["data"], "train")
    xv_np, yv_np = load_split(cfg["data"], "val")
    X, Y = to_device(x_np, device), to_device(y_np, device)
    XV, YV = to_device(xv_np, device), to_device(yv_np, device)
    del x_np, xv_np
    n, d = X.shape
    print(f"[higgs] {run.run_id}: train {n:,} x {d}, val {XV.shape[0]:,} on {device} "
          f"(loaded in {time.time() - t_load:.1f}s)", flush=True)
    if bn_rows is not None and bn_rows > n:
        raise ValueError(f"runtime.ema_bn_reestimate_rows ({bn_rows:,}) exceeds the {n:,} training rows")
    augmenter = build_augmenter(tr.get("augment"), X, cfg["data"], seed)  # None unless train.augment is on
    if augmenter is not None:
        run.event("augment", **augmenter.describe())
        print(f"[higgs] train.augment: {augmenter.summary()}", flush=True)

    model = build_model(d, cfg["model"]).to(device)
    opt, l2_in_loss = make_optimizer(model, cfg["optim"])
    l2 = float(cfg["optim"].get("l2_coeff", 0.0))
    params = count_params(model)
    bs = int(tr["batch_size"])
    steps_per_epoch = n // bs  # the incomplete last batch is dropped, as in pylearn2
    max_epochs = int(tr["max_epochs"])
    sched = cfg.get("schedule") or {}
    base_lr, base_m = float(cfg["optim"]["lr"]), float(cfg["optim"].get("momentum", 0.0))

    ckpt = CheckpointManager(run.checkpoint_dir, keep_snapshots=int(rt.get("keep_snapshots", 0)))
    snapshot_every = int(rt.get("snapshot_every_epochs") or 0)
    eval_bs = int(rt.get("eval_batch_size", 65536))
    state: dict[str, Any] = {"epoch": 0, "batch": 0, "step": 0, "best_auc": None, "best_epoch": None,
                             "es": stopping.new_state(patience, rule),
                             "samples_per_s": [], "stop_reason": None, "es_trigger": None,
                             "auc_fall": auc_fall_new()}
    saved_ema = saved_diag = None
    from_checkpoint = run.resumed and ckpt.exists("last")
    if from_checkpoint:
        saved = ckpt.load("last", map_location="cpu")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        restore_rng_state(saved["rng"])
        state = saved["state"]
        saved_ema = saved.get("ema")
        saved_diag = saved.get("diagnostics")
        run.event("resume", from_step=state["step"], epoch=state["epoch"], batch=state["batch"])
        print(f"[higgs] resumed at epoch {state['epoch']} batch {state['batch']} (step {state['step']:,})", flush=True)
        if "auc_fall" not in state:  # a checkpoint written before the issue metric was logged
            state["auc_fall"] = auc_fall_from_logs(run, state["epoch"])
    elif source is not None:
        # train.init_from: a new run continuing a completed one (validated by continuation.prepare in main)
        model.load_state_dict(source.saved["model"])
        opt.load_state_dict(source.saved["optimizer"])
        restore_rng_state(source.saved["rng"])
        state = continuation.initial_state(source, cfg)
        # the issue metric continues over the source chain's val AUCs, as best_auc does
        state.setdefault("auc_fall", auc_fall_state([(e, a) for e, a in sorted(source.logged["auc"].items())
                                                     if e <= state["epoch"]]))
        prov = continuation.adopt(run, source, state)
        vloss0, vscores0 = predict(model, XV, YV, eval_bs)
        with torch.no_grad():
            obj0 = vloss0 + float(l2_penalty(model).item()) * l2
        check = continuation.check_restored(source, vloss0, roc_auc(yv_np, vscores0), obj0)
        if run.resumed:
            run.event("resume", from_step=state["step"], note="no checkpoint yet; re-initialized from train.init_from")
        run.event("init_from", step=state["step"], epoch=state["epoch"], source=prov["run_id"],
                  sha256=prov["sha256"], replay=prov["replay"], restored_check=check, copied=prov["copied"])
        es0 = state["es"]
        print(f"[higgs] init_from {prov['run_id']} (last.pt sha256 {prov['sha256'][:12]}): epoch {state['epoch']}, "
              f"step {state['step']:,}; val auc {check['auc']:.5f} (source logged {check['source_auc']:.5f}); "
              f"countdown {es0['countdown']}" + (f", {es0['signals']} stop signals so far" if "signals" in es0
                                                 else ""), flush=True)
    elif run.resumed:
        run.event("resume", from_step=0, note="no checkpoint yet; starting over")

    ema = ema_model = None
    windows = list(tr.get("ema_windows_epochs") or [])
    ema_eval_every = int(rt.get("ema_eval_every_epochs", 5))
    if windows:
        ema = WeightEMA(model.parameters(), windows, steps_per_epoch, int(tr.get("ema_every_steps", 16)),
                        start_step=state["step"], start_epoch=state["epoch"])
        if saved_ema is not None:
            ema.load_state_dict(saved_ema)
        elif from_checkpoint and (state["step"] > 0 or state["batch"] > 0):
            raise RuntimeError("train.ema_windows_epochs is set but checkpoints/last.pt has no EMA state")
        ema_model = copy.deepcopy(model)  # evaluation copy; deepcopy draws no random numbers
        # runtime.ema_keep_best: {ema name: {"epoch", "auc", "loss"}} of each EMA's best readout in this run so far,
        # in state so that last.pt carries it (only with the switch on: last.pt is unchanged without it). A runtime
        # key is not in the run id, so it could change between sessions. The EMAs are always read at the first epoch
        # after their start (the live weights' first AUC is a new best); from then on a change would leave a best
        # that missed readouts, or ema<k>_best.pt files that silently stop, so a resume that changes it is refused.
        if from_checkpoint and ("ema_best" in state) != keep_best and state["epoch"] > ema.start_epoch:
            was, now = ("off", "on") if keep_best else ("on", "off")
            raise RuntimeError(f"runtime.ema_keep_best is {now}, but this run's EMAs were read with it {was} up to "
                               f"epoch {state['epoch']} (checkpoints/last.pt); resume with it {was}, or start a new "
                               "run (a new experiment.name keeps the config hash)")
        if keep_best:
            state.setdefault("ema_best", {})
        else:
            state.pop("ema_best", None)
        # I006's issue metric (higgs.diagnostics.ema_drop_update): per EMA, its best readout so far in this run, in
        # state so that last.pt carries it. A checkpoint written before the bookkeeping existed misses the readouts of
        # its epochs: they are rebuilt from this run's logged readouts. A continuation's EMAs start afresh, and so does
        # their bookkeeping (continuation.initial_state carries none).
        if "ema_drop" not in state:
            state["ema_drop"] = (ema_drop_from_logs(run, state["epoch"], ema.names)
                                 if from_checkpoint and state["epoch"] > ema.start_epoch else {})
        for name in ema.names:
            state["ema_drop"].setdefault(name, ema_drop_new())
    # runtime.ema_bn_reestimate_rows: BatchNorm statistics re-estimated for the averaged weights (higgs.ema). Only a
    # model with BatchNorm layers is affected; without them the switch changes nothing, not even last.pt. With them the
    # key must be present (main refuses a config without it before opening the run): rows, or an explicit null.
    bn = None
    if ema is not None and batchnorm_layers(model):
        if ema_bn_choice_missing(cfg, model):
            raise ValueError(EMA_BN_CHOICE)
        if bn_rows:
            bn = BatchNormStats(X, bn_rows, bs)  # the rows are drawn here, by their own generator
            print(f"[higgs] runtime.ema_bn_reestimate_rows: the EMAs' BatchNorm statistics are re-estimated for the "
                  f"averaged weights on {bn.rows:,} training rows ({bn.rows // bs} batches of {bs:,}; rows from "
                  f"numpy default_rng({bn.seed})) before every EMA readout and EMA checkpoint", flush=True)
        else:  # an explicit null: the readouts as before the switch existed
            msg = ("the model has BatchNorm layers and train.ema_windows_epochs is set, and "
                   "runtime.ema_bn_reestimate_rows is null: the EMA readouts (auc_ema<k>, loss_ema<k>), "
                   "eval/val@ema<k>.json, ema<k>.pt and ema<k>_best.pt use the live network's BatchNorm statistics, "
                   "not statistics of the averaged weights (I005)")
            run.event("warning", topic="ema_bn_live_statistics", message=msg)
            print(f"[higgs] WARNING: {msg}", flush=True)
        # Like runtime.ema_keep_best, the setting is in the checkpointed state (only with the switch on, so last.pt is
        # unchanged without it), and a resume that changes it after the EMAs' first readout is refused: the readouts
        # and kept checkpoints would mix statistics of two kinds.
        want = bn.describe() if bn is not None else None
        if from_checkpoint and state.get("ema_bn_reestimate") != want and state["epoch"] > ema.start_epoch:
            def kind(x):
                return ("off (the live network's statistics)" if x is None else
                        f"{x['rows']:,} rows (statistics re-estimated for the averaged weights)")
            raise RuntimeError(f"runtime.ema_bn_reestimate_rows is {kind(want)}, but this run's EMAs were read with "
                               f"{kind(state.get('ema_bn_reestimate'))} up to epoch {state['epoch']} "
                               "(checkpoints/last.pt); resume with that setting, or start a new run (a new "
                               "experiment.name keeps the config hash)")
        if want is not None:
            state["ema_bn_reestimate"] = want
        else:
            state.pop("ema_bn_reestimate", None)
    elif bn_rows:
        print("[higgs] runtime.ema_bn_reestimate_rows: the model has no BatchNorm layer; nothing to re-estimate",
              flush=True)
    last_ema: dict[str, tuple[float, np.ndarray, float]] | None = None
    last_ema_epoch = None
    diag = None
    if diagnostics:  # runtime.diagnostics: reads gradients, AdamW's state and the model; never changes them
        diag = StepDiagnostics(model, opt, run.path / "diagnostics.jsonl", XV, window_steps=diag_window,
                               probe_every_steps=diag_probe)
        diag.start(state["step"], resumed=run.resumed, saved=saved_diag)

    def save_last() -> None:
        payload = {"model": model.state_dict(), "optimizer": opt.state_dict(), "rng": capture_rng_state(),
                   "state": state}
        if ema is not None:
            payload["ema"] = ema.state_dict()
        if diag is not None:  # the partial window (absent without the switch: last.pt unchanged)
            payload["diagnostics"] = diag.state_dict()
        snap = None
        if state["batch"] == 0 and (not snapshot_every or state["epoch"] % snapshot_every == 0):
            snap = state["epoch"]
        ckpt.save(payload, snapshot_epoch=snap)

    if source is not None and not from_checkpoint:
        save_last()  # the continuation is self-contained from its first moment

    # I006: AdamW's decay of the hidden weight matrices apart from the output layer's (weight_decay_split); with
    # optim.weight_decay_schedule: corrected, the hidden group's decay follows the learning rate (AdamC), set at every
    # step after the learning rate, so a resumed run sets the same values at the same steps
    wd_split = weight_decay_split(cfg["optim"])
    hidden_group = None
    corrected: float | None = None  # optim.weight_decay_hidden when the schedule is corrected
    if wd_split is not None:
        hidden_group = decay_group(opt, "hidden")  # looked up after load_state_dict, which replaces the group dicts
        if wd_split["schedule"] == "corrected":
            corrected = wd_split["hidden"]
        names = {id(p): n for n, p in model.named_parameters()}
        members = {g["decay_group"]: [names[id(p)] for p in g["params"]] for g in opt.param_groups}
        run.event("weight_decay_groups", hidden=members["hidden"], output=members["output"],
                  weight_decay_hidden=wd_split["hidden"], weight_decay_output=wd_split["output"],
                  schedule=wd_split["schedule"], lr_max=base_lr)
        print(f"[higgs] AdamW weight decay: {wd_split['hidden']:g} on the {len(members['hidden'])} hidden weight "
              f"matrices" + (f" x lr_t / {base_lr:g} (corrected)" if corrected is not None else "")
              + f", {wd_split['output']:g} on the output layer's ({', '.join(members['output'])})", flush=True)

    def wd_fields(lr_now: float) -> dict[str, float]:
        """The corrected hidden decay that goes with the logged learning rate (train and val records)."""
        return {} if corrected is None else {"weight_decay_hidden": corrected_weight_decay(corrected, lr_now, base_lr)}

    log_every = int(rt.get("log_every_steps", 1000))
    ckpt_every = float(rt.get("checkpoint_every_minutes", 10)) * 60.0
    max_hours = rt.get("max_hours")
    session_start = time.time()
    last_ckpt = time.time()
    last_scores: tuple[float, np.ndarray] | None = None

    with GracefulInterrupt() as stop, AutoreleasePool() as pool:
        # state["stop_reason"] is checkpointed, so a crash after the last epoch cannot train past it
        for epoch in range(state["epoch"], max_epochs if state.get("stop_reason") is None else 0):
            momentum = momentum_at(epoch, base_m, sched.get("momentum"))
            if cfg["optim"].get("name", "sgd") == "sgd":
                for g in opt.param_groups:
                    g["momentum"] = momentum
            gen = torch.Generator().manual_seed(seed * 1_000_003 + epoch)
            order = torch.randperm(n, generator=gen).to(device)
            model.train()
            loss_acc = torch.zeros((), device=device)
            n_acc = 0
            lr = lr_at(state["step"], epoch, base_lr, sched.get("lr"), steps_per_epoch, max_epochs)
            synchronize(device)
            t_int = time.time()
            for b in range(state["batch"], steps_per_epoch):
                lr = lr_at(state["step"], epoch, base_lr, sched.get("lr"), steps_per_epoch, max_epochs)
                for g in opt.param_groups:
                    g["lr"] = lr
                if corrected is not None:  # optim.weight_decay_schedule: corrected (AdamC on the hidden matrices)
                    hidden_group["weight_decay"] = corrected_weight_decay(corrected, lr, base_lr)
                idx = order[b * bs:(b + 1) * bs]
                xb = X[idx] if augmenter is None else augmenter(X[idx], epoch, b)  # train.augment: this batch only
                logits = model(xb)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, Y[idx])
                total = loss + l2 * l2_penalty(model) if l2_in_loss else loss
                opt.zero_grad(set_to_none=True)
                total.backward()
                if tr.get("grad_clip"):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr["grad_clip"]))
                opt.step()
                loss_acc += loss.detach()
                n_acc += 1
                state["step"] += 1
                state["batch"] = b + 1
                if ema is not None and ema.due(state["step"]):
                    ema.update()
                if diag is not None:
                    diag.after_step(loss, state["step"], epoch, lr)
                if n_acc >= log_every or stop.requested:
                    pool.drain()  # the MPS reductions' autoreleased objects of this interval (AutoreleasePool)
                    mean_loss = float(loss_acc.item()) / n_acc  # one sync per interval
                    elapsed = time.time() - t_int
                    sps = n_acc * bs / max(elapsed, 1e-9)
                    if not math.isfinite(mean_loss):
                        run.finish("diverged", reason=f"non-finite training loss at step {state['step']}")
                        print(f"[higgs] diverged at step {state['step']}", flush=True)
                        return EXIT_DIVERGED
                    run.log("train", epoch=epoch, step=state["step"], loss=mean_loss, lr=lr, momentum=momentum,
                            samples_per_s=round(sps), **wd_fields(lr))
                    run.heartbeat(epoch=epoch, step=state["step"])
                    state["samples_per_s"] = (state["samples_per_s"] + [sps])[-200:]
                    loss_acc.zero_()
                    n_acc = 0
                    t_int = time.time()
                    if max_hours and time.time() - session_start > float(max_hours) * 3600 and not stop.requested:
                        stop.request("max_hours")
                    if stop.requested:
                        save_last()
                        run.finish("interrupted", reason=stop.signal_name)
                        print(f"[higgs] stopped ({stop.signal_name}) at epoch {epoch} batch {b + 1}; "
                              "rerun the same command to resume", flush=True)
                        return EXIT_INTERRUPTED
                    if time.time() - last_ckpt > ckpt_every:
                        save_last()
                        last_ckpt = time.time()

            # ---- end of epoch: evaluate, early stopping, checkpoint
            state["epoch"] = epoch + 1
            state["batch"] = 0
            if ema is not None:
                ema.reanchor()
            vloss, vscores = predict(model, XV, YV, eval_bs)
            vauc = roc_auc(yv_np, vscores)
            with torch.no_grad():
                penalty = float(l2_penalty(model).item()) * l2
            objective = vloss + penalty
            last_scores = (vloss, vscores)
            if state["best_auc"] is None or vauc > state["best_auc"]:
                state["best_auc"], state["best_epoch"] = vauc, epoch + 1
                ckpt.save({"model": model.state_dict(), "epoch": epoch + 1, "val_auc": vauc}, name="best")
            monitor = objective if es_cfg.get("monitor", "val_objective") == "val_objective" else vloss
            es = state["es"]
            done = state["epoch"]
            signal = stopping.monitor_update(es, monitor, patience, min_rel)  # updated even without es_cfg, as before
            triggered = bool(es_cfg) and signal
            if rule == "pylearn2_2014":  # the N-th stop signal, counted from epoch 1 across countdown resets
                would_stop = stopping.count_signal(es, done, triggered, max_signals)
            else:  # the first stop signal (after min_epochs)
                would_stop = triggered
            if would_stop and done >= min_epochs:
                stop_now = "early_stopping"
            elif done >= max_epochs:
                stop_now = "max_epochs"
            else:
                stop_now = None
            extra: dict[str, Any] = auc_fall_update(state["auc_fall"], done, vauc)  # I003's issue metric
            extra.update(weight_norms(model))  # each linear layer's weight norm, live weights (higgs.diagnostics)
            extra.update(wd_fields(lr))
            if rule == "pylearn2_2014":
                extra.update(es_countdown=es["countdown"], es_signals=es["signals"])
            improved: list[str] = []  # EMAs whose readout beat their own best (runtime.ema_keep_best)
            if ema is not None:
                new_run_best = ema.best_raw_auc is None or vauc > ema.best_raw_auc
                if new_run_best:
                    ema.best_raw_auc = vauc
                # also at this run's new bests, so `labmind compare --also auc_emaK` finds the EMA metrics on
                # the evaluation that model selection picks
                if new_run_best or stop_now or done % ema_eval_every == 0:
                    last_ema = evaluate_emas(ema, ema_model, model, XV, YV, yv_np, eval_bs, bn)
                    last_ema_epoch = done
                    for name, (eloss, _, eauc) in last_ema.items():
                        extra[f"auc_{name}"], extra[f"loss_{name}"] = eauc, eloss
                        extra.update(ema_drop_update(state["ema_drop"][name], name, done, eauc))  # I006's metric
                    if keep_best:
                        improved = keep_ema_bests(ema, ema_model, model, last_ema, state["ema_best"], done, ckpt,
                                                  bn)
            run.log_eval("val", epoch=epoch + 1, step=state["step"], loss=vloss, auc=vauc, objective=objective,
                         lr=lr, momentum=momentum, **extra)
            line = (f"[higgs] epoch {done}: val auc {vauc:.5f} loss {vloss:.5f} | lr {lr:.3g} m {momentum:.4f} | "
                    f"{np.mean(state['samples_per_s'][-20:] or [0]):,.0f} samples/s")
            if rule == "pylearn2_2014":
                line += f" | countdown {es['countdown']}, stop signals {es['signals']}/{max_signals}"
            if last_ema_epoch == done and ema is not None:  # * marks an EMA's new best (runtime.ema_keep_best)
                line += " | " + " ".join(f"{n} {extra[f'auc_{n}']:.5f}{'*' if n in improved else ''}"
                                         for n in ema.names)
            print(line, flush=True)
            defer = done < min_epochs if rule == "monitor_based" else stop_now is None
            if triggered and defer and state.get("es_trigger") is None:
                # The first MonitorBased stop signal, where training continues: past it to min_epochs, or (rule
                # pylearn2_2014) on to the max_stop_signals-th signal. Keep these weights (--checkpoint es_trigger).
                state["es_trigger"] = {"epoch": done, "val_auc": vauc, "val_objective": objective}
                ckpt.save({"model": model.state_dict(), "epoch": done, "val_auc": vauc}, name="es_trigger")
                if rule == "monitor_based":
                    run.event("early_stopping_deferred", epoch=done, step=state["step"], min_epochs=min_epochs)
                    print(f"[higgs] early stopping would trigger at epoch {done} (val auc {vauc:.5f}); "
                          f"continuing to min_epochs={min_epochs}, weights kept as es_trigger", flush=True)
                else:
                    run.event("early_stopping_deferred", epoch=done, step=state["step"], min_epochs=min_epochs,
                              rule=rule, max_stop_signals=max_signals)
                    print(f"[higgs] first MonitorBased stop signal at epoch {done} (val auc {vauc:.5f}); the "
                          f"{rule} rule continues to {max_signals} signals, weights kept as es_trigger", flush=True)
            if rule == "pylearn2_2014" and es.get("post2015") == done and not state.get("post2015"):
                # information only: pylearn2 from April 2015 on would stop here (first trigger + max_stop_signals)
                state["post2015"] = {"epoch": done, "val_auc": vauc, "val_objective": objective, "weights": "post2015"}
                ckpt.save({"model": model.state_dict(), "epoch": done, "val_auc": vauc}, name="post2015")
                run.event("pylearn2_post2015_stop", epoch=done, step=state["step"], val_auc=vauc)
            if stop_now:
                state["stop_reason"] = stop_now
                if diag is not None:  # the last window, if training ends inside one
                    diag.flush(state["step"], epoch, lr)
            last_ckpt = time.time()
            save_last()
            pool.drain()  # also when log_every_steps exceeds the steps per epoch
            run.heartbeat(force=True, epoch=done, step=state["step"])
            if state["stop_reason"]:
                run.event(state["stop_reason"], epoch=done, step=state["step"])
                break
            if stop.requested:
                run.finish("interrupted", reason=stop.signal_name)
                return EXIT_INTERRUPTED
    stop_reason = state.get("stop_reason") or "max_epochs"

    # ---- completed: evaluate the selected weights on validation and save their scores
    select = tr.get("select", "final")
    if select == "best" and state["best_epoch"] != state["epoch"]:
        model.load_state_dict(ckpt.load("best")["model"])
        last_scores = predict(model, XV, YV, int(rt.get("eval_batch_size", 65536)))
    if last_scores is None:  # resumed after the final epoch had been checkpointed
        last_scores = predict(model, XV, YV, int(rt.get("eval_batch_size", 65536)))
    vloss, vscores = last_scores
    rec = evaluation_record(yv_np, vscores, vloss, cfg)
    rec.update(checkpoint=select, epoch=state["epoch"] if select == "final" else state["best_epoch"],
               evaluated_at=utcnow_iso())
    run.eval_dir.mkdir(exist_ok=True)
    ema_summary = None
    if ema is not None:
        # The EMAs at the stop: weights in checkpoints/ema<k>.pt, validation metrics and per-example scores in
        # eval/val@ema<k>.json and _scores.npz (the names evaluate.py uses for non-final checkpoints).
        if last_ema is None or last_ema_epoch != state["epoch"]:
            last_ema = evaluate_emas(ema, ema_model, model, XV, YV, yv_np, eval_bs, bn)
        ema_summary = {"windows_epochs": ema.windows, "every_steps": ema.every, "start_epoch": ema.start_epoch,
                       "start_step": ema.start_step, "updates": ema.updates, "final": {}}
        for i, name in enumerate(ema.names):
            eloss, escores, eauc = last_ema[name]
            load_ema(ema, ema_model, model, i, bn)  # with bn: the statistics of the readout at the stop
            ckpt.save(ema_payload(ema, ema_model, i, state["epoch"], bn, val_auc=eauc), name=name)
            erec = evaluation_record(yv_np, escores, eloss, cfg)
            erec.update(checkpoint=name, epoch=state["epoch"], window_epochs=ema.windows[i],
                        ema_start_epoch=ema.start_epoch, evaluated_at=utcnow_iso())
            if bn is not None:
                erec["bn_reestimate"] = bn.describe()
            write_json(run.eval_dir / f"val@{name}.json", erec)
            np.savez_compressed(run.eval_dir / f"val@{name}_scores.npz", y=yv_np.astype(np.uint8),
                                score=escores.astype(np.float32))
            rec[f"auc_{name}"], rec[f"loss_{name}"] = eauc, eloss  # read by `labmind compare --also auc_<name>`
            ema_summary["final"][name] = {"auc": eauc, "loss": eloss}
        if keep_best:
            # Each EMA's best readout (runtime.ema_keep_best), weights in checkpoints/ema<k>_best.pt; None: no finite
            # val AUC. Not copied into val.json: a maximum over epochs would flatter `labmind compare --also`.
            ema_summary["best"] = {name: dict(state["ema_best"][name]) if name in state["ema_best"] else None
                                   for name in ema.names}
        if bn is not None:  # runtime.ema_bn_reestimate_rows
            ema_summary["bn_reestimate"] = bn.describe()
            run.event("ema_bn_reestimate", **bn.describe(), calls=bn.calls, reused=bn.reused,
                      seconds=round(bn.seconds, 3))
            print(f"[higgs] EMA BatchNorm statistics re-estimated {bn.calls} times in this session "
                  f"({bn.seconds:.1f} s, {bn.seconds / max(bn.calls, 1):.3f} s each); reused for {bn.reused} "
                  "checkpoint saves", flush=True)
    write_json(run.eval_dir / "val.json", rec)
    np.savez_compressed(run.eval_dir / "val_scores.npz", y=yv_np.astype(np.uint8), score=vscores.astype(np.float32))
    sps = float(np.mean(state["samples_per_s"])) if state["samples_per_s"] else None
    summary = {"params": params, "device": str(device), "samples_per_second": sps,
               "epochs_completed": state["epoch"], "steps": state["step"], "stop_reason_detail": stop_reason,
               "best": {"metric": "val_auc", "value": state["best_auc"], "epoch": state["best_epoch"]},
               "es_trigger": state.get("es_trigger"),
               "final_val_auc": rec["auc"], "final_val_discovery_z": rec["discovery_z"], "selected": select,
               "session_seconds": round(time.time() - session_start, 1),
               # I003's issue metric over the whole run (null with fewer than two evaluations)
               "auc_fall_max": state["auc_fall"]["max"], "auc_fall_max_epoch": state["auc_fall"]["max_epoch"]}
    if diag is not None:
        summary["diagnostics"] = {"file": "diagnostics.jsonl", "window_steps": diag.window,
                                  "probe_every_steps": diag.probe_every, "probe_rows": int(diag.X_probe.shape[0])}
    if rule == "pylearn2_2014":
        es = state["es"]
        summary["stopping"] = {
            "rule": rule, "max_stop_signals": max_signals, "stop_signals": es["signals"],
            "countdown": es["countdown"], "stop_epoch": state["epoch"], "stopped_by": stop_reason,
            # information only, not the protocol checkpoint:
            "first_trigger_epoch": es["first_trigger"], "post2015_stop_epoch": es["post2015"],
            "post2015": state.get("post2015"),
            "note": ("post2015_stop_epoch: where pylearn2 from April 2015 on would stop (first stop signal at least "
                     "max_stop_signals epochs after the first trigger); null if not reached before this stop")}
    if ema_summary is not None:
        summary["ema"] = ema_summary
        # I006's issue metric at the last readout (the stop), with each EMA's best readout and their epochs
        summary.update(ema_drop_summary(state["ema_drop"], ema.names))
    if run.meta.get("init_from"):
        prov = run.meta["init_from"]
        summary["init_from"] = {k: prov.get(k) for k in ("run_id", "run_dir", "sha256", "epoch", "step", "replay")}
    run.finish("completed", summary=summary, reason=stop_reason)
    print(f"[higgs] completed ({stop_reason}) after {state['epoch']} epochs: val auc {rec['auc']:.5f} "
          f"(best {state['best_auc']:.5f} @ epoch {state['best_epoch']})", flush=True)
    if tr.get("final_test"):
        from higgs.evaluate import evaluate_run

        evaluate_run(run.path, "test", checkpoint=select, reason="pre-registered final test (train.final_test)")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m higgs.train")
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None, help="overrides the config's seed")
    ap.add_argument("--retry-failed", action="store_true", help="reopen a failed or diverged run")
    ap.add_argument("overrides", nargs="*", help="dotted overrides: key=value, +key=value, ~key")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    if args.seed is not None:
        cfg["seed"] = args.seed
    seed = int(cfg.get("seed", 0))
    weight_decay_split(cfg.get("optim") or {})  # I006's keys are checked before any run directory is opened
    if ema_bn_choice_missing(cfg) and not run_completed(cfg):
        # I005, refused before any run directory is opened, so that setting the key is all a rerun needs; a completed
        # run still exits 0 below, whatever its runtime keys say (queues rely on it)
        raise ValueError(EMA_BN_CHOICE)
    source = None
    if (cfg.get("train") or {}).get("init_from"):
        # validate the source and load its checkpoint before any run directory exists (InitFromError otherwise)
        source = continuation.prepare_if_needed(cfg, seed)
    run = Run.start(cfg, config_source=args.config, overrides=args.overrides, retry_failed=args.retry_failed)
    if run.completed:
        print(f"[higgs] {run.run_id} already completed; nothing to do", flush=True)
        return EXIT_OK
    try:
        return _train(run, cfg, seed, source)
    except KeyboardInterrupt:
        run.finish("interrupted", reason="aborted by a second Ctrl-C; resumes from the previous checkpoint")
        print("[higgs] aborted; rerun the same command to resume from the previous checkpoint", flush=True)
        return EXIT_INTERRUPTED
    except Exception as exc:
        run.finish("failed", reason=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    sys.exit(main())
