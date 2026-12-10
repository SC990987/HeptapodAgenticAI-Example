"""Learning-rate and momentum schedules.

``exp_decay_per_step`` and ``linear_epochs`` reproduce the paper's protocol as run by
the released pylearn2 script:

* learning rate: ``ExponentialDecay(decay_factor=1.0000002, min_lr=1e-6)``, i.e.
  ``lr_t = max(lr0 / 1.0000002**t, 1e-6)`` after t batch updates;
* momentum: ``MomentumAdjustor(start=0, saturate=200, final_momentum=0.99)`` from an
  initial 0.9, updated once per epoch. pylearn2 counts monitor calls, and the first
  one happens before any training, so during epoch e (0-based) the momentum is
  ``0.9 + 0.09 * min(1, (e + 1) / 200)``: hence ``offset: 1``.
"""

from __future__ import annotations

import math
from typing import Any


def lr_at(step: int, epoch: int, base_lr: float, sched: dict[str, Any] | None, steps_per_epoch: int,
          max_epochs: int) -> float:
    """Learning rate for optimizer step ``step`` (0-based) within epoch ``epoch`` (0-based)."""
    sched = sched or {"kind": "constant"}
    kind = sched.get("kind", "constant")
    if kind == "constant":
        lr = base_lr
    elif kind == "exp_decay_per_step":
        lr = base_lr * math.exp(-step * math.log(float(sched["factor"])))
        lr = max(lr, float(sched.get("min_lr", 0.0)))
    elif kind == "step":
        lr = base_lr * float(sched.get("gamma", 0.1)) ** (epoch // int(sched["every_epochs"]))
    elif kind == "cosine":
        warmup = int(round(float(sched.get("warmup_epochs", 0.0)) * steps_per_epoch))
        total = int(sched.get("total_epochs", max_epochs)) * steps_per_epoch
        min_lr = float(sched.get("min_lr", 0.0))
        if warmup and step < warmup:
            lr = base_lr * (step + 1) / warmup
        else:
            frac = min(1.0, (step - warmup) / max(1, total - warmup))
            lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * frac))
    else:
        raise ValueError(f"unknown schedule.lr.kind {kind!r} (constant | exp_decay_per_step | step | cosine)")
    return lr


def momentum_at(epoch: int, base: float, sched: dict[str, Any] | None) -> float:
    """Momentum (or Adam beta1) during epoch ``epoch`` (0-based)."""
    sched = sched or {"kind": "constant"}
    kind = sched.get("kind", "constant")
    if kind == "constant":
        return base
    if kind == "linear_epochs":
        alpha = min(1.0, max(0.0, (epoch + int(sched.get("offset", 0))) / float(sched["saturate_epochs"])))
        return base * (1.0 - alpha) + float(sched["end"]) * alpha
    raise ValueError(f"unknown schedule.momentum.kind {kind!r} (constant | linear_epochs)")
