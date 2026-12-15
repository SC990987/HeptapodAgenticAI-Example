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
window, each a single kernel over all 279,901 weights. Parameters only: models with buffers (batch norm) are
evaluated with the live model's buffers.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import torch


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
        """Load EMA ``i`` into ``model`` (same architecture); buffers are copied from ``buffers_from``."""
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
