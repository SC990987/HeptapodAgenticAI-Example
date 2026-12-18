"""Exponential moving averages (EMAs) of the weights: ``train.ema_windows_epochs`` (default: none).

A window of k epochs means ``alpha = 1 - 1/(k * steps_per_epoch)`` per optimizer step. The average is updated
every ``train.ema_every_steps`` (default 16) steps with ``alpha**16``, i.e. ``ema += beta * (w - ema)`` with
``beta = 1 - alpha**16``. Updating every 16 steps made no difference to updating every step in arxiv:2411.18704
(Sec. Training with EMA). The EMAs start when the run's own training starts (at the ``train.init_from`` point
for a continuation), initialized to the weights at that point; they observe training and never change it.

Readouts (``higgs.train``): validation AUC and BCE (``auc_ema<k>``, ``loss_ema<k>``) every
``runtime.ema_eval_every_epochs`` epochs (default 5; 1 reads them at every epoch), at the live weights' new bests and
at the stop, with the weights at the stop in ``checkpoints/ema<k>.pt``. ``runtime.ema_keep_best: true`` also keeps
each EMA at its best readout in ``checkpoints/ema<k>_best.pt``.

Precision. MPS has no float64. For the paper protocol the k = 20 window has ``beta = 8e-6``: a plain float32
``ema.lerp_(w, beta)`` loses every update smaller than half a unit in the last place of ``ema``, which for a
weight of size a happens when ``|w - ema| < 7.5e-3 * a``. The average would then freeze late in training, when
the weights move slowly. Each average is therefore stored as ``anchor + resid``. ``anchor`` is a float32
copy of the weights, shared by all windows and refreshed at every epoch end (``reanchor``); ``resid`` is
small, so its updates keep their precision. Refreshing changes only the split: ``resid += old_anchor -
new_anchor``.

Cost per update: one concatenation of the parameters into a flat buffer, one subtraction and one ``lerp_`` per
window, each a single kernel over all 279,901 weights.

Parameters only. Buffers (BatchNorm's running means and variances) are not averaged. With
``runtime.ema_bn_reestimate_rows: null`` an EMA is read and saved with the live model's buffers
(``WeightEMA.copy_to(..., buffers_from=model)``), which normalizes the averaged weights with statistics of other weights
(I005); ``higgs.train`` refuses a BatchNorm network with EMAs whose config leaves the key out, so that either choice is
explicit. ``runtime.ema_bn_reestimate_rows: N`` (a runtime key, not in the run
id; :class:`BatchNormStats`) instead re-estimates the statistics for the averaged weights before every EMA readout and
before every EMA checkpoint is written: the EMA's weights are loaded into the evaluation copy, every BatchNorm layer's
``running_mean``, ``running_var`` and ``num_batches_tracked`` are reset and re-estimated as the cumulative average
over N fixed training rows in batches of ``train.batch_size``, with only the BatchNorm layers in training mode (dropout
stays off) and no gradients, as SWA does for averaged weights (arxiv:1803.05407, "one additional pass over the data";
``torch.optim.swa_utils.update_bn``). The cumulative average is PyTorch's ``momentum=None`` average, computed with the
momentum set to ``1.0 / k`` for the k-th batch (each layer's momentum is restored afterwards): PyTorch's ``momentum=None``
path computes the same factor as ``1.0 / float(num_batches_tracked)``, which reads the counter back from the device at
every batch and layer (a synchronization on MPS), so the statistics are bit-identical without those reads
(tests/test_ema_bn.py). The rows are
``numpy.random.default_rng(BN_ROWS_SEED).choice(n_train, N, replace=False)`` in the order drawn (the same rows for every
run and seed; batch b holds rows ``b * batch_size`` to ``(b + 1) * batch_size - 1`` of that order): no global
generator and no data-order generator is touched. Being a cumulative average over equal batches, the running mean is
the mean of the N rows' BatchNorm inputs and the running variance the mean over batches of each batch's unbiased
variance (what training-mode BatchNorm feeds its running statistics), each layer's inputs computed with the layers
below it normalized by their batch statistics. The live model, its statistics and the optimizer are never touched.
"""

from __future__ import annotations

import math
import time
from typing import Any, Iterable

import numpy as np
import torch
from torch.nn.modules.batchnorm import _BatchNorm

BN_ROWS_SEED = 20261216  # numpy default_rng seed of the rows of runtime.ema_bn_reestimate_rows (fixed for every run)


def ema_name(window_epochs: float) -> str:
    """Metric and checkpoint suffix of a window: 1 -> ema1, 20 -> ema20, 0.5 -> ema0p5."""
    return "ema" + f"{float(window_epochs):g}".replace(".", "p")


def ema_beta(window_epochs: float, steps_per_epoch: int, every_steps: int) -> float:
    """``1 - alpha**every_steps`` with ``alpha = 1 - 1/(window_epochs * steps_per_epoch)``, in float64."""
    horizon = float(window_epochs) * int(steps_per_epoch)
    if horizon <= 1.0:
        raise ValueError(f"EMA window of {window_epochs} epochs is at most one step ({steps_per_epoch} steps/epoch)")
    return -math.expm1(int(every_steps) * math.log1p(-1.0 / horizon))


class WeightEMA:
    """Several EMAs of one model's parameters (see the module docstring)."""

    def __init__(self, params: Iterable[torch.nn.Parameter], windows_epochs: Iterable[float], steps_per_epoch: int,
                 every_steps: int = 16, start_step: int = 0, start_epoch: int = 0):
        self.params = list(params)
        self.windows = [float(k) for k in windows_epochs]
        if not self.windows or any(not k > 0 for k in self.windows):
            raise ValueError(f"train.ema_windows_epochs must be positive numbers, got {self.windows}")
        if len(set(map(ema_name, self.windows))) != len(self.windows):
            raise ValueError(f"train.ema_windows_epochs has duplicates: {self.windows}")
        self.every = int(every_steps)
        if self.every < 1:
            raise ValueError("train.ema_every_steps must be >= 1")
        self.steps_per_epoch = int(steps_per_epoch)
        self.betas = [ema_beta(k, self.steps_per_epoch, self.every) for k in self.windows]
        self.names = [ema_name(k) for k in self.windows]
        self.start_step, self.start_epoch = int(start_step), int(start_epoch)
        self.updates = 0
        self.best_raw_auc: float | None = None  # best val AUC of the live weights in this run (evaluation trigger)
        with torch.no_grad():
            self._buf = self._flat_new()
            self.anchor = self._buf.clone()
            self.resid = [torch.zeros_like(self.anchor) for _ in self.windows]

    # ------------------------------------------------------------------ updates
    def _flat_new(self) -> torch.Tensor:
        return torch.cat([p.detach().reshape(-1) for p in self.params])

    def _flat_into_buf(self) -> torch.Tensor:
        torch.cat([p.detach().reshape(-1) for p in self.params], out=self._buf)
        return self._buf

    def due(self, step: int) -> bool:
        """True after optimizer step ``step`` (1-based count of steps taken) if an update is scheduled."""
        return step > self.start_step and (step - self.start_step) % self.every == 0

    @torch.no_grad()
    def update(self) -> None:
        d = self._flat_into_buf()
        d.sub_(self.anchor)  # w - anchor
        for r, beta in zip(self.resid, self.betas):
            r.lerp_(d, beta)  # resid += beta * ((w - anchor) - resid)
        self.updates += 1

    @torch.no_grad()
    def reanchor(self) -> None:
        """Move the anchor to the current weights (call at every epoch end); the averages do not change."""
        w = self._flat_into_buf()
        shift = self.anchor - w
        for r in self.resid:
            r.add_(shift)
        self.anchor.copy_(w)

    # ------------------------------------------------------------------ read out
    @torch.no_grad()
    def vector(self, i: int) -> torch.Tensor:
        return self.anchor + self.resid[i]

    @torch.no_grad()
    def copy_to(self, model: torch.nn.Module, i: int, buffers_from: torch.nn.Module | None = None) -> torch.nn.Module:
        """Load EMA ``i`` into ``model`` (same architecture); buffers are copied from ``buffers_from`` (if given; with
        BatchNorm, :meth:`BatchNormStats.load` re-estimates them instead)."""
        torch.nn.utils.vector_to_parameters(self.vector(i), list(model.parameters()))
        if buffers_from is not None:
            for b_ema, b in zip(model.buffers(), buffers_from.buffers()):
                b_ema.copy_(b)
        return model

    # ------------------------------------------------------------------ checkpoints
    def state_dict(self) -> dict[str, Any]:
        return {"windows_epochs": list(self.windows), "every_steps": self.every,
                "steps_per_epoch": self.steps_per_epoch, "start_step": self.start_step,
                "start_epoch": self.start_epoch, "updates": self.updates, "best_raw_auc": self.best_raw_auc,
                "anchor": self.anchor.detach().cpu().clone(), "resid": [r.detach().cpu().clone() for r in self.resid]}

    @torch.no_grad()
    def load_state_dict(self, sd: dict[str, Any]) -> None:
        mine = (self.windows, self.every, self.steps_per_epoch)
        theirs = ([float(k) for k in sd["windows_epochs"]], int(sd["every_steps"]), int(sd["steps_per_epoch"]))
        if mine != theirs:
            raise ValueError(f"checkpointed EMA (windows, every_steps, steps_per_epoch) = {theirs} differs from "
                             f"the config's {mine}")
        if sd["anchor"].numel() != self.anchor.numel():
            raise ValueError("checkpointed EMA has a different number of parameters")
        self.start_step, self.start_epoch = int(sd["start_step"]), int(sd["start_epoch"])
        self.updates = int(sd["updates"])
        self.best_raw_auc = sd.get("best_raw_auc")
        self.anchor.copy_(sd["anchor"].to(self.anchor.device))
        for r, saved in zip(self.resid, sd["resid"]):
            r.copy_(saved.to(r.device))


# ---------------------------------------------------------------------- BatchNorm statistics of the averaged weights
def batchnorm_layers(model: torch.nn.Module) -> list[_BatchNorm]:
    """The model's BatchNorm layers (with running statistics), in module order."""
    return [m for m in model.modules() if isinstance(m, _BatchNorm) and m.track_running_stats]


def reestimation_rows(n_train: int, rows: int, seed: int = BN_ROWS_SEED) -> np.ndarray:
    """Indices into the training split of the rows that re-estimate BatchNorm statistics, in the order drawn:
    ``numpy.random.default_rng(seed).choice(n_train, rows, replace=False)`` (its own generator: no global state)."""
    return np.random.default_rng(int(seed)).choice(int(n_train), size=int(rows), replace=False)


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


class BatchNormStats:
    """``runtime.ema_bn_reestimate_rows``: BatchNorm statistics re-estimated for an EMA's weights (module docstring).

    ``X`` is the training split on the training device; the ``rows`` rows (a multiple of ``batch_size``) are drawn once,
    here, and kept on the device. :meth:`load` puts EMA ``i`` into the evaluation copy with statistics re-estimated for
    its weights; the statistics of each EMA's last re-estimation are kept with a copy of the weights they belong to,
    so that the checkpoint saved after a readout holds exactly the statistics that readout used (they are re-estimated
    whenever the weights differ by a single bit)."""

    def __init__(self, X: torch.Tensor, rows: int, batch_size: int, seed: int = BN_ROWS_SEED):
        n, rows, batch_size = int(X.shape[0]), int(rows), int(batch_size)
        if rows < 1 or batch_size < 1 or rows % batch_size:
            raise ValueError(f"runtime.ema_bn_reestimate_rows ({rows:,}) must be a positive multiple of "
                             f"train.batch_size ({batch_size:,})")
        if rows > n:
            raise ValueError(f"runtime.ema_bn_reestimate_rows ({rows:,}) exceeds the {n:,} training rows")
        self.rows, self.batch_size, self.seed = rows, batch_size, int(seed)
        self.indices = reestimation_rows(n, rows, self.seed)
        self.device = X.device
        self.X = X[torch.from_numpy(self.indices).to(X.device)]
        self.calls, self.reused, self.seconds = 0, 0, 0.0
        self._last: dict[int, tuple[torch.Tensor, list[torch.Tensor]]] = {}

    def describe(self) -> dict[str, int]:
        """What checkpoints, eval files and summary.json record (``bn_reestimate``)."""
        return {"rows": self.rows, "batch_size": self.batch_size, "batches": self.rows // self.batch_size,
                "seed": self.seed}

    @staticmethod
    def _buffers(model: torch.nn.Module) -> list[torch.Tensor]:
        return [b for m in batchnorm_layers(model) for b in (m.running_mean, m.running_var, m.num_batches_tracked)]

    @torch.no_grad()
    def reestimate(self, model: torch.nn.Module) -> None:
        """Reset and re-estimate every BatchNorm layer's running statistics of ``model`` in place, from its current
        parameters, over the fixed rows; every module's mode and every layer's momentum are restored."""
        layers = batchnorm_layers(model)
        if not layers:
            return
        t0 = time.perf_counter()
        modes = [(m, m.training) for m in model.modules()]
        momenta = [m.momentum for m in layers]
        try:
            model.eval()  # dropout off
            for m in layers:
                m.reset_running_stats()  # running_mean 0, running_var 1, num_batches_tracked 0
                m.train()
            for k, i in enumerate(range(0, self.rows, self.batch_size), start=1):
                for m in layers:  # the cumulative average: batch k enters with weight 1/k (momentum=None's factor,
                    m.momentum = 1.0 / k  # computed here instead of from num_batches_tracked on the device)
                model(self.X[i:i + self.batch_size])
        finally:
            for m, momentum in zip(layers, momenta):
                m.momentum = momentum
            for m, mode in modes:
                m.training = mode
        _sync(self.device)
        self.calls += 1
        self.seconds += time.perf_counter() - t0

    @torch.no_grad()
    def load(self, ema: WeightEMA, i: int, model: torch.nn.Module) -> torch.nn.Module:
        """Load EMA ``i`` into ``model`` (the evaluation copy) with BatchNorm statistics re-estimated for its weights,
        or those of EMA ``i``'s last re-estimation if its weights are bit-identical to the ones then."""
        vec = ema.vector(i)
        torch.nn.utils.vector_to_parameters(vec, list(model.parameters()))
        last = self._last.get(i)
        if last is not None and last[0].shape == vec.shape and torch.equal(last[0], vec):
            for b, saved in zip(self._buffers(model), last[1]):
                b.copy_(saved)
            self.reused += 1
            return model
        self.reestimate(model)
        self._last[i] = (vec, [b.detach().clone() for b in self._buffers(model)])
        return model
