"""The issue metrics of I003 and I006 and the weight norms at every validation evaluation, and step-level diagnostics
(``runtime.diagnostics``).

I006's issue metric (always on with weight EMAs, ``train.ema_windows_epochs``; it only reads the logged EMA val AUCs, so
training is unchanged). At every validation evaluation where the EMAs are read (``runtime.ema_eval_every_epochs``, the
live weights' new bests and the stop; ``higgs.train``), the val record carries, for each EMA ``<name>`` (``ema1``,
``ema5``, ...), ``auc_<name>_drop``: the best val AUC of that EMA's readouts so far in this run, this one included,
minus this one (0 at a new best, never negative), with ``auc_<name>_peak`` and ``auc_<name>_peak_epoch``, that best and
the epoch of its readout (ties keep the earlier epoch, as ``runtime.ema_keep_best`` does). A readout whose val AUC is not
finite leaves the best unchanged and logs a null drop. The readouts are whatever the run reads: with BatchNorm and
``runtime.ema_bn_reestimate_rows`` they use statistics re-estimated for the averaged weights (I005). ``summary.json``
carries, per EMA, ``auc_<name>_drop`` and ``auc_<name>_drop_epoch`` (the drop at the last readout, normally the stop,
and its epoch), ``auc_<name>_peak`` and ``auc_<name>_peak_epoch``. The issue's reading is ``auc_ema1_drop`` at the final
evaluation. The bookkeeping is in the checkpointed training state (``state["ema_drop"]``, absent without EMAs), so a
resumed run continues it; the EMAs of a continuation (``train.init_from``) start at its first step, and so does their
bookkeeping; a run resumed from a checkpoint written before the bookkeeping existed rebuilds it from its own logged
readouts. ``labmind compare --also auc_ema1_drop`` reads the value at the live weights' best epoch (I004), not at the
final evaluation.

Weight norms (always on; read under ``no_grad``, so training is unchanged). Every val record carries the Frobenius norm
of each linear layer's weight matrix, live weights: ``weight_norm_h<i>`` for hidden layer i (1-based, ``blocks.<i-1>``)
and ``weight_norm_out`` for the output layer, computed in float32 on the training device and read in one
synchronization.

I003's issue metric (always on; it only reads the val AUC, so training is unchanged). At every validation evaluation the val
record of ``metrics.jsonl`` carries ``auc_fall``, the previous evaluation's val AUC minus this one (positive: a fall),
and ``auc_fall_max`` with ``auc_fall_max_epoch``, the largest ``auc_fall`` so far in the run and the epoch it falls
into (the later epoch of the pair; on ties the earlier epoch). The first evaluation of a run has no previous one, so
its record omits all three fields. ``summary.json`` carries ``auc_fall_max`` and ``auc_fall_max_epoch`` (null with
fewer than two evaluations). This is ``auc_fall_max`` of ``analysis/i003_evidence.py`` (``collapse``): the largest
fall of the live val AUC between two consecutive per-epoch evaluations over the whole run. The bookkeeping is in the
checkpointed training state (``state["auc_fall"]``), so a resumed run continues it; a continuation
(``train.init_from``) starts from the logged history of its source chain, like ``best_auc``, and a run resumed from a
checkpoint written before this bookkeeping existed rebuilds it from its own logged val records.

Step-level diagnostics (``runtime.diagnostics: true``; default off; runtime keys are not in the run id). They only
read gradients, optimizer state and the model, draw no random numbers and change no buffer, so training is
bit-identical with them on or off (tests/test_diagnostics.py; on MPS tests/test_diagnostics_mps.py). They write
``diagnostics.jsonl`` in the run directory (not ``metrics.jsonl``), one JSON object per line:

* ``{"kind": "start", ...}`` at the start of every session: the settings, the parameter names (``params``) and the
  weight matrices (``weight_matrices``: the linear layers' weights, hidden layers then the output layer).
* ``{"kind": "window", ...}`` every ``runtime.diag_window_steps`` (default 25) optimizer steps, at global steps that
  are multiples of it: ``step`` (the last step of the window, counted from 1 like ``train`` records), ``epoch``
  (0-based, as in ``train`` records), ``n_steps`` (25, fewer in a first window that starts mid-window or a last one
  at the end of training), ``lr`` (of the window's last step), ``loss_mean`` and ``loss_max`` (the mean and the
  largest batch training BCE of the window, without the L2 term, as the ``train`` records' ``loss``), ``loss_steps``
  (the batch BCE of each step of the window, in order: steps ``step - n_steps + 1`` to ``step``), ``grad_norm_max``
  (per parameter tensor by name: the largest L2 norm of its gradient), ``update_rms_max`` (per parameter tensor: the
  largest update RMS, ``sqrt(mean(g**2 / max(v_hat, eps**2))))`` over its entries, with ``g`` the step's gradient,
  ``v_hat = exp_avg_sq / (1 - beta2**t)`` AdamW's bias-corrected second moment after the step and ``eps`` the
  optimizer's; null for SGD), ``update_rms_steps`` (per parameter tensor: its update RMS at each step of the window,
  in order; null for SGD) and ``global_grad_norm_max`` (the largest L2 norm of all gradients together). ``g`` is
  ``p.grad`` read after ``optimizer.step()``, which AdamW and SGD leave unchanged (tested); with ``train.grad_clip``
  it is the clipped gradient the step used. ``loss_max`` is the largest of ``loss_steps`` and each tensor's
  ``update_rms_max`` the largest of its ``update_rms_steps``; ``loss_mean`` (float32 sum over the window divided by
  ``n_steps``) equals their mean up to float32 rounding.
* ``{"kind": "probe", ...}`` every ``runtime.diag_probe_every_steps`` (default 250) steps, after that step's
  update, on the first 20,000 validation rows (all of them if fewer) in evaluation mode under ``no_grad``:
  ``layers``, per hidden layer (1-based ``layer``): ``dead`` (share of units whose largest pre-activation over the
  rows is below -10; the pre-activation is the input to the activation, after the norm if there is one),
  ``max_below_0`` (share of units whose largest pre-activation is below 0), ``pre_median`` (the median of the
  layer's pre-activations over all rows and units; torch's median, the lower middle value), ``bias_median`` and
  ``bias_below_m10`` (the median of the linear layer's biases and the share below -10), ``gain_off_share`` (layers with
  a norm, BatchNorm or LayerNorm: the share of units whose norm gain, the norm's ``weight``, has absolute value below
  1e-3, units that the gain switches off whatever their input; computed from the parameters alone, in the probe's one
  synchronization; null for a layer without a norm or with a norm without gain; absent from records written before
  2026-12-16); ``sqrt_vhat_below_1e-8``
  (per weight matrix by name: the share of entries with ``sqrt(v_hat) < 1e-8``; null for SGD); ``logit_sd`` (the
  standard deviation of the output logit over the rows, 0 for a constant output).
* ``{"kind": "resume", "from_step": S}`` when a run resumes from a checkpoint at step S: as for ``metrics.jsonl``,
  readers drop earlier ``window`` and ``probe`` lines with ``step > S``. The partial window at a checkpoint is in
  ``last.pt`` (``diagnostics``), so a resumed run writes the same windows as an uninterrupted one.

Cost: the window maxima and one buffer of shape ``[window, n_tensors + 1]`` (per step: the batch loss and, for AdamW,
each tensor's update-RMS sum; ``[window, 1]`` for SGD) are kept on the device and read together once per window (one
synchronization every 25 steps). Per step, the gradients and second moments are copied into two flat buffers ordered
so that tensors of one size are adjacent, and the per-tensor sums come from one reduction per size group: about 15
kernels per step whatever the number of tensors, one of them the copy of the step's row into the buffer. Numbers are
written with 9 significant digits (float32 round-trips), in compact JSON.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Iterable

import torch

DEAD = -10.0  # a unit is dead when its largest pre-activation over the probe rows is below this (I003)
GAIN_OFF = 1e-3  # a unit of a normalized layer is switched off when its norm gain's absolute value is below this (E025)
PROBE_ROWS = 20_000
TINY_SQRT_VHAT = 1e-8
WINDOW_STEPS, PROBE_EVERY_STEPS = 25, 250
STATE_LAYOUT = 2  # of the partial window in last.pt; 2: with the per-step rows


# ---------------------------------------------------------------- the issue metric (always on)
def auc_fall_new() -> dict[str, Any]:
    """Bookkeeping before the first validation evaluation (``state["auc_fall"]``)."""
    return {"prev": None, "prev_epoch": None, "max": None, "max_epoch": None}


def auc_fall_update(st: dict[str, Any], epoch: int, auc: float) -> dict[str, Any]:
    """Record the val AUC of the evaluation at ``epoch`` in ``st``; return the fields of its val record: nothing at
    the first evaluation, else ``auc_fall`` (previous val AUC minus this one), ``auc_fall_max`` and
    ``auc_fall_max_epoch`` (the running maximum and the epoch it falls into; ties keep the earlier epoch)."""
    out: dict[str, Any] = {}
    auc = float(auc)
    if st["prev"] is not None:
        fall = float(st["prev"]) - auc
        if st["max"] is None or fall > st["max"]:
            st["max"], st["max_epoch"] = fall, int(epoch)
        out = {"auc_fall": fall, "auc_fall_max": st["max"], "auc_fall_max_epoch": st["max_epoch"]}
    st["prev"], st["prev_epoch"] = auc, int(epoch)
    return out


def auc_fall_state(history: Iterable[tuple[int, float]]) -> dict[str, Any]:
    """The bookkeeping after the val AUCs ``[(epoch, auc), ...]`` (in epoch order)."""
    st = auc_fall_new()
    for epoch, auc in history:
        auc_fall_update(st, epoch, auc)
    return st


# ---------------------------------------------------------------- I006's issue metric (always on with weight EMAs)
def ema_drop_new() -> dict[str, Any]:
    """Bookkeeping of one weight EMA before its first readout in this run (``state["ema_drop"][<name>]``): the best
    readout (``peak``, ``peak_epoch``) and the last one's drop and epoch (``drop``, ``epoch``)."""
    return {"peak": None, "peak_epoch": None, "drop": None, "epoch": None}


def ema_drop_update(st: dict[str, Any], name: str, epoch: int, auc: float) -> dict[str, Any]:
    """Record EMA ``name``'s val AUC read at ``epoch`` in ``st``; return the fields of its val record:
    ``auc_<name>_drop`` (the best readout so far, this one included, minus this one; None if ``auc`` is not finite),
    ``auc_<name>_peak`` and ``auc_<name>_peak_epoch`` (that best and its epoch; a tie keeps the earlier epoch)."""
    auc = float(auc)
    drop = None
    if math.isfinite(auc):
        if st["peak"] is None or auc > st["peak"]:
            st["peak"], st["peak_epoch"] = auc, int(epoch)
        drop = st["peak"] - auc  # 0.0 at a new best
    st["drop"], st["epoch"] = drop, int(epoch)
    return {f"auc_{name}_drop": drop, f"auc_{name}_peak": st["peak"], f"auc_{name}_peak_epoch": st["peak_epoch"]}


def ema_drop_state(history: Iterable[tuple[int, float]]) -> dict[str, Any]:
    """The bookkeeping of one EMA after its readouts ``[(epoch, auc), ...]`` (in epoch order)."""
    st = ema_drop_new()
    for epoch, auc in history:
        ema_drop_update(st, "x", epoch, auc)
    return st


def ema_drop_summary(states: dict[str, dict[str, Any]], names: Iterable[str]) -> dict[str, Any]:
    """The ``summary.json`` fields of the EMAs ``names`` from their bookkeeping (None where an EMA was never read)."""
    out: dict[str, Any] = {}
    for name in names:
        st = states.get(name) or ema_drop_new()
        out.update({f"auc_{name}_drop": st["drop"], f"auc_{name}_drop_epoch": st["epoch"],
                    f"auc_{name}_peak": st["peak"], f"auc_{name}_peak_epoch": st["peak_epoch"]})
    return out


# ---------------------------------------------------------------- weight norms (always on)
def weight_norm_names(model) -> list[str]:
    """The val-record field of each linear layer's weight norm, in ``model.weight_matrices()`` order:
    ``weight_norm_h<i>`` for ``blocks.<i-1>.linear``, ``weight_norm_out`` for ``out``. A network whose weight
    matrices are not all ``nn.Linear`` layers names them itself (``weight_matrix_names``; TabM, whose members' output
    layer is one matrix: ``h1`` ... ``out``)."""
    own = getattr(model, "weight_matrix_names", None)
    if own is not None:
        return [f"weight_norm_{name}" for name in own()]
    names = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        parts = name.split(".")
        if name == "out":
            names.append("weight_norm_out")
        elif len(parts) == 3 and parts[0] == "blocks" and parts[2] == "linear":
            names.append(f"weight_norm_h{int(parts[1]) + 1}")
        else:
            names.append("weight_norm_" + name.replace(".", "_"))
    return names


@torch.no_grad()
def weight_norms(model) -> dict[str, float]:
    """``{"weight_norm_h1": ..., ..., "weight_norm_out": ...}``: the Frobenius norm of each linear layer's weight
    matrix, float32 on the model's device, read in one synchronization. Reads the weights only."""
    weights = model.weight_matrices()
    names = weight_norm_names(model)
    if len(names) != len(weights):
        raise RuntimeError(f"{len(weights)} weight matrices but {len(names)} weight-norm names: {names}")
    values = torch.stack([torch.linalg.vector_norm(w.detach().float()) for w in weights]).tolist()
    return dict(zip(names, values))


# ---------------------------------------------------------------- step-level diagnostics
def read_records(path: str | Path) -> list[dict[str, Any]]:
    """The records of a ``diagnostics.jsonl`` in file order, with the resume rewinds applied: at a ``resume`` record
    with ``from_step`` S, earlier ``window`` and ``probe`` records with ``step > S`` are dropped (as labmind does for
    ``metrics.jsonl``)."""
    out: list[dict[str, Any]] = []
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("kind") == "resume":
                cut = int(rec["from_step"])
                out = [r for r in out if r.get("kind") not in ("window", "probe") or r["step"] <= cut]
            out.append(rec)
    return out


def _sig(x: float) -> float | None:
    """A float32 value as a short JSON number (9 significant digits round-trip float32); None if not finite."""
    x = float(x)
    return float(f"{x:.9g}") if math.isfinite(x) else None


def _rms(total: float, size: float) -> float | None:
    """The update RMS of a tensor of ``size`` entries from its sum of ``g**2 / max(v_hat, eps**2)``; None if the sum is
    not finite (no second moment yet)."""
    return _sig(math.sqrt(max(total, 0.0) / size)) if math.isfinite(total) else None


def _adam_like(opt: torch.optim.Optimizer) -> bool:
    return isinstance(opt, (torch.optim.Adam, torch.optim.AdamW))


def _median(t: torch.Tensor) -> torch.Tensor:
    """torch.median of all entries; on the CPU if the device has no kernel for it."""
    try:
        return t.median()
    except (RuntimeError, NotImplementedError):
        return t.detach().cpu().median().to(t.device)


@torch.no_grad()
def preactivations(model, x: torch.Tensor, keep: bool = True):
    """``model(x)`` block by block (the same operations as ``higgs.model.Block.forward``), returning ``(logits,
    pre)`` with ``pre`` the input of each hidden layer's activation (after the norm, if any). With ``keep`` False,
    ``pre`` holds per-layer summaries instead (see :func:`probe`), so only one layer is in memory at a time."""
    pre = []
    h = x
    for blk in model.blocks:
        z = blk.linear(h)
        if blk.norm is not None:
            z = blk.norm(z)
        pre.append(z if keep else _layer_stats(z, blk.linear.bias, getattr(blk.norm, "weight", None)))
        a = blk.act(z)
        if blk.drop is not None:
            a = blk.drop(a)
        h = h + a if blk.residual else a
    return model.out(h).squeeze(-1), pre


def _layer_stats(z: torch.Tensor, bias: torch.Tensor, gain: torch.Tensor | None = None) -> torch.Tensor:
    top = z.amax(dim=0)
    off = ((gain.abs() < GAIN_OFF).float().mean() if gain is not None
           else torch.full((), float("nan"), device=z.device))  # NaN: written as null
    return torch.stack([(top < DEAD).float().mean(), (top < 0).float().mean(), _median(z).float(),
                        _median(bias).float(), (bias < DEAD).float().mean(), off.float()])


LAYER_FIELDS = ("dead", "max_below_0", "pre_median", "bias_median", "bias_below_m10", "gain_off_share")


def _vhat_tiny_share(opt, p: torch.nn.Parameter) -> torch.Tensor:
    st = opt.state.get(p) or {}
    if "exp_avg_sq" not in st:  # before the first step: no second moment yet
        return torch.full((), float("nan"), device=p.device)
    beta2 = next(g["betas"][1] for g in opt.param_groups if any(q is p for q in g["params"]))
    bc2 = 1.0 - beta2 ** float(st["step"])
    return (torch.sqrt(st["exp_avg_sq"] / bc2) < TINY_SQRT_VHAT).float().mean()


@torch.no_grad()
def probe(model, X: torch.Tensor, opt: torch.optim.Optimizer, weight_names: list[str],
          weights: list[torch.nn.Parameter]) -> dict[str, Any]:
    """The probe record's fields (see the module docstring) on ``X``, in evaluation mode; the model's mode is
    restored. Draws no random numbers and changes no buffer (evaluation mode: batch norm uses its running
    statistics, dropout is off)."""
    was_training = model.training
    model.eval()
    try:
        logits, stats = preactivations(model, X, keep=False)
        parts = [torch.stack(stats).reshape(-1), logits.float().std().reshape(1)]
        adam = _adam_like(opt)
        if adam:
            parts.append(torch.stack([_vhat_tiny_share(opt, w) for w in weights]))
        values = torch.cat(parts).tolist()  # the probe's one synchronization
    finally:
        model.train(was_training)
    n = len(stats) * len(LAYER_FIELDS)
    layers = [{"layer": i + 1, **{k: _sig(values[i * len(LAYER_FIELDS) + j]) for j, k in enumerate(LAYER_FIELDS)}}
              for i in range(len(stats))]
    out = {"rows": int(X.shape[0]), "layers": layers, "logit_sd": _sig(values[n]),
           "sqrt_vhat_below_1e-8": ({name: _sig(v) for name, v in zip(weight_names, values[n + 1:])} if adam
                                    else None)}
    return out


class StepDiagnostics:
    """Window maxima and probes of one training run (``runtime.diagnostics``); see the module docstring."""

    def __init__(self, model, opt: torch.optim.Optimizer, path: str | Path, X_probe: torch.Tensor,
                 window_steps: int = WINDOW_STEPS, probe_every_steps: int = PROBE_EVERY_STEPS):
        if int(window_steps) < 1 or int(probe_every_steps) < 1:
            raise ValueError("runtime.diag_window_steps and runtime.diag_probe_every_steps must be >= 1")
        self.model, self.opt, self.path = model, opt, Path(path)
        self.window, self.probe_every = int(window_steps), int(probe_every_steps)
        self.X_probe = X_probe[:PROBE_ROWS]
        named = list(model.named_parameters())
        self.names = [n for n, _ in named]
        self.params = [p for _, p in named]
        weight_ids = {id(w) for w in model.weight_matrices()}
        self.weight_names = [n for n, p in named if id(p) in weight_ids]
        self.weights = [p for _, p in named if id(p) in weight_ids]
        self.adam = _adam_like(opt)
        group_of = {id(p): g for g in opt.param_groups for p in g["params"]}
        if self.adam:
            hyper = {(float(group_of[id(p)]["eps"]), float(group_of[id(p)]["betas"][1])) for p in self.params}
            self.uniform = len(hyper) == 1  # one eps and beta2 for every tensor (both groups of make_optimizer)
            self.eps_beta2 = [(float(group_of[id(p)]["eps"]), float(group_of[id(p)]["betas"][1]))
                              for p in self.params]
        dev = self.params[0].device
        self.device = dev
        n = len(self.params)
        sizes = [p.numel() for p in self.params]
        self.sizes = [float(s) for s in sizes]  # on the host: the window's one synchronization reads the device
        # flat buffers ordered by size, so that each group of equally sized tensors is a [k, size] view
        self.order = sorted(range(n), key=lambda i: (sizes[i], i))
        self.groups: list[tuple[int, int, int]] = []  # (start, tensors, size)
        start = 0
        for i in self.order:
            if self.groups and self.groups[-1][2] == sizes[i] and self.groups[-1][0] + self.groups[-1][1] * sizes[i] \
                    == start:
                a, k, s = self.groups[-1]
                self.groups[-1] = (a, k + 1, s)
            else:
                self.groups.append((start, 1, sizes[i]))
            start += sizes[i]
        inv = [0] * n
        for pos, i in enumerate(self.order):
            inv[i] = pos
        self.inv = torch.tensor(inv, dtype=torch.long, device=dev)
        dtype = self.params[0].dtype
        self.G = torch.empty(start, device=dev, dtype=dtype)
        self.V = torch.empty(start, device=dev, dtype=dtype) if self.adam else None
        self.SR = torch.empty(2 if self.adam else 1, start, device=dev, dtype=dtype)
        # one row per step of the window: the batch loss, then (AdamW) each tensor's update-RMS sum, parameter order
        self.cols = 1 + (n if self.adam else 0)
        self.per_step = torch.zeros((self.window, self.cols), device=dev)
        self._no_rms = None if self.adam else torch.full((n,), -math.inf, device=dev)
        self._reset()

    # ------------------------------------------------------------------ accumulation
    def _reset(self) -> None:
        n = len(self.params)
        # maxima of [squared grad norms (n), squared global norm, batch loss, update-RMS sums (n)]: a step's batch loss
        # and update-RMS sums are adjacent, so that one copy puts them into its row of ``per_step``
        self.acc_max = torch.full((2 * n + 2,), -math.inf, device=self.device)
        self.acc_loss = torch.zeros((), device=self.device)
        self.n_steps = 0

    def _sums(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Per tensor (parameter order): sum of g**2 and, for Adam, sum of g**2 / max(v_hat, eps**2)."""
        grads = [self.params[i].grad if self.params[i].grad is not None else torch.zeros_like(self.params[i])
                 for i in self.order]
        torch.cat([g.reshape(-1) for g in grads], out=self.G)
        torch.mul(self.G, self.G, out=self.SR[0])
        rms_sums = None
        if self.adam:
            states = [self.opt.state.get(self.params[i]) or {} for i in self.order]
            steps = {float(st["step"]) for st in states if "step" in st}
            if self.uniform and len(steps) == 1 and all("exp_avg_sq" in st for st in states):
                eps, beta2 = self.eps_beta2[0]
                bc2 = 1.0 - beta2 ** steps.pop()
                # g**2 / max(v / bc2, eps**2) = bc2 * g**2 / max(v, eps**2 * bc2): one threshold for every tensor
                torch.cat([st["exp_avg_sq"].reshape(-1) for st in states], out=self.V)
                self.V.clamp_min_(eps * eps * bc2)
                torch.div(self.SR[0], self.V, out=self.SR[1])
                scale = bc2
            else:  # tensors at different steps or with different eps/beta2: per tensor (not used by make_optimizer)
                scale = None
                pos = 0
                for i, st in zip(self.order, states):
                    size = self.params[i].numel()
                    seg = self.SR[1, pos:pos + size]
                    if "exp_avg_sq" in st:
                        eps, beta2 = self.eps_beta2[i]
                        bc2 = 1.0 - beta2 ** float(st["step"])
                        torch.div(self.SR[0, pos:pos + size], (st["exp_avg_sq"].reshape(-1) / bc2).clamp_min(eps * eps),
                                  out=seg)
                    else:
                        seg.fill_(float("nan"))
                    pos += size
        sums = torch.cat([self.SR[:, a:a + k * s].view(self.SR.shape[0], k, s).sum(-1) for a, k, s in self.groups],
                         dim=1).index_select(1, self.inv)
        if self.adam:
            rms_sums = sums[1] * scale if scale is not None else sums[1]
        return sums[0], rms_sums

    @torch.no_grad()
    def after_step(self, loss: torch.Tensor, step: int, epoch: int, lr: float) -> None:
        """Call after every optimizer step, with the batch loss (no L2 term) and the run's step count after it."""
        g2, r = self._sums()
        n = len(self.params)
        cur = torch.cat([g2, g2.sum().reshape(1), loss.detach().float().reshape(1),
                         r if r is not None else self._no_rms])
        torch.maximum(self.acc_max, cur, out=self.acc_max)
        self.acc_loss += loss.detach()
        # the step's row: its batch loss and (AdamW) update-RMS sums. A window is written at every step that is a
        # multiple of its length, so a window never holds more than ``window`` steps.
        self.per_step[self.n_steps].copy_(cur[n + 1:n + 1 + self.cols])
        self.n_steps += 1
        if step % self.window == 0:
            self.flush(step, epoch, lr)
        if step % self.probe_every == 0:
            self._write({"kind": "probe", "step": int(step), "epoch": int(epoch),
                         **probe(self.model, self.X_probe, self.opt, self.weight_names, self.weights)})

    def flush(self, step: int, epoch: int, lr: float) -> None:
        """Write the window that ends at ``step`` (also a partial one at the end of training) and start a new one."""
        if self.n_steps == 0:
            return
        n, k, c = len(self.params), self.n_steps, self.cols
        vals = torch.cat([self.acc_max, self.acc_loss.float().reshape(1),
                          self.per_step[:k].reshape(-1)]).tolist()  # the window's one synchronization
        g2, glob, loss_max, r = vals[:n], vals[n], vals[n + 1], vals[n + 2:2 * n + 2]
        loss_sum, rows = vals[2 * n + 2], vals[2 * n + 3:]  # rows: k rows of c values
        rec = {"kind": "window", "step": int(step), "epoch": int(epoch), "n_steps": k, "lr": float(lr),
               "loss_mean": loss_sum / k, "loss_max": _sig(loss_max),
               "loss_steps": [_sig(rows[i * c]) for i in range(k)],
               "grad_norm_max": {name: _sig(math.sqrt(v)) for name, v in zip(self.names, g2)},
               "update_rms_max": ({name: _rms(v, s) for name, v, s in zip(self.names, r, self.sizes)}
                                  if self.adam else None),
               "update_rms_steps": ({name: [_rms(rows[i * c + 1 + j], s) for i in range(k)]
                                     for j, (name, s) in enumerate(zip(self.names, self.sizes))} if self.adam else None),
               "global_grad_norm_max": _sig(math.sqrt(glob))}
        self._write(rec)
        self._reset()

    # ------------------------------------------------------------------ file and checkpoint
    def _write(self, rec: dict[str, Any]) -> None:
        with open(self.path, "a") as fh:
            fh.write(json.dumps({"kind": rec.pop("kind"), "t": round(time.time(), 3), **rec},
                                separators=(",", ":")) + "\n")

    def start(self, step: int, resumed: bool, saved: dict[str, Any] | None = None) -> None:
        """Begin a session at ``step``: on a resume, mark the rewind and restore the checkpoint's partial window (if it
        was written with the same window length, parameters and layout; otherwise the first window is partial)."""
        if resumed:
            self._write({"kind": "resume", "from_step": int(step)})
        if (saved and saved.get("layout") == STATE_LAYOUT and int(saved.get("window_steps", -1)) == self.window
                and list(saved.get("names") or []) == self.names
                and tuple(saved["per_step"].shape) == (int(saved["n_steps"]), self.cols)):
            k = int(saved["n_steps"])
            self.acc_max.copy_(saved["acc_max"].to(self.device))
            self.acc_loss.copy_(saved["acc_loss"].to(self.device))
            self.per_step[:k].copy_(saved["per_step"].to(self.device))
            self.n_steps = k
        self._write({"kind": "start", "step": int(step), "window_steps": self.window,
                     "probe_every_steps": self.probe_every, "probe_rows": int(self.X_probe.shape[0]),
                     "optimizer": type(self.opt).__name__.lower(), "params": self.names,
                     "weight_matrices": self.weight_names,
                     "eps_beta2": sorted({tuple(x) for x in self.eps_beta2}) if self.adam else None,
                     "partial_window_steps": self.n_steps})

    def state_dict(self) -> dict[str, Any]:
        """The partial window, for ``last.pt`` (read in one synchronization)."""
        k, m = self.n_steps, self.acc_max.numel()
        flat = torch.cat([self.acc_max, self.acc_loss.reshape(1).to(self.acc_max.dtype),
                          self.per_step[:k].reshape(-1)]).detach().cpu()
        return {"acc_max": flat[:m].clone(), "acc_loss": flat[m].clone(),
                "per_step": flat[m + 1:].reshape(k, self.cols).clone(), "n_steps": k, "window_steps": self.window,
                "names": list(self.names), "layout": STATE_LAYOUT}
