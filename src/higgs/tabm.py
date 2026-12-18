"""TabM: k MLPs that share their weight matrices, trained together and averaged (E040; arxiv:2410.24210).

``model.kind: tabm`` with ``model.k`` members, on the MLP keys ``widths``, ``activation``, ``norm`` (``batch`` or
``none``), ``dropout`` and ``dropout_top`` (``init: torch`` only; ``residual`` must be off). Member i computes, for
every hidden layer l, ``h_l = act(norm_i(W_l (r_{l,i} * h_{l-1}) + b_l))`` and outputs ``w_i . h_L + c_i``:

* ``W_l``, ``b_l``: the layer's weight matrix and bias, shared by all members (``blocks.<l>.linear``, an ``nn.Linear``,
  so that ``weight_norm_h<l>`` names it as for the MLP);
* ``r_{l,i}``: member i's multiplicative input adapter before every shared linear layer (``blocks.<l>.adapter``,
  ``k x d_in``), BatchEnsemble's ``r`` (arxiv:2410.24210, l.229-235). The first layer's is initialized with random
  signs (+-1, "to ensure diversity", l.235), the others with 1 ("initialize all multiplicative adapters R and S, except
  for the very first one, deterministically with 1", l.347);
* ``norm_i``: member i's own BatchNorm, statistics and affine parameters: one ``BatchNorm1d`` over ``k x d`` channels
  (``blocks.<l>.norm``), member i's channels being ``[i*d, (i+1)*d)``. Its affine parameters take the place of the
  paper's per-member output scaling ``s`` and bias (E040, Setup; the paper "did not explore backbones with
  normalization layers", l.766). With ``norm: none`` the members differ by their adapters and output layers only;
* ``w_i``, ``c_i``: member i's own output layer (``out_weight``, ``k x d``; ``out_bias``, ``k``), each initialized
  as ``nn.Linear(d, 1)`` initializes its weights and bias.

Every member sees the same batch ("shared training batches": "only minor performance loss on average", l.366). The
training loss is the mean of the members' binary cross-entropies, "the mean of the k individual losses" (l.598):
``higgs.train`` takes it over :meth:`TabM.member_logits`. The prediction, ``forward``, is the logit of the members'
mean probability, ``logit(mean_i sigmoid(z_i))``, computed as ``logsumexp_i log sigmoid(z_i) - logsumexp_i log
sigmoid(-z_i)`` (stable for any logits); so every val AUC, val loss, EMA readout, BatchNorm re-estimation, saved score
and ``higgs.evaluate`` reads the ensemble's mean probability with the MLP's code. With ``k = 1`` it is the member's
logit itself, and a TabM with unit adapters computes the MLP of the same weights (tests/test_tabm.py).

Weight decay: ``weight_matrices()`` lists the network's weight matrices, the five shared ones (``W_l``) and the
members' output layer (``out_weight``, ``k x d``, member i's row its ``w_i``), so AdamW's decay (and
``optim.l2_coeff``) applies to them as E035 applies it to its five hidden and its output weight matrices, and not to
the adapters, the biases (``b_l``, ``out_bias``) or the BatchNorm parameters, which E035 does not decay either. TabM
thus differs from E035 only in being TabM (E040, Setup, as amended on 2026-12-18; I006's screen showed that the output
layer's decay matters in this network). Their norms are logged as the MLP's: ``weight_norm_h1`` ... ``weight_norm_h5``
and ``weight_norm_out``, the Frobenius norm of all k output rows together (:meth:`TabM.weight_matrix_names`).

:func:`member_report` scores each member on its own (val AUC of its probability) and the spread of the members'
logits; ``higgs.train`` writes it to ``summary.json`` (``tabm``) for the kept EMAs and the final weights, and
``higgs.evaluate`` to its output (``members``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import nn

from higgs.model import ACTIVATIONS


class TabMBlock(nn.Module):
    """``act(norm(linear(x * adapter)))`` for k members at once: ``(batch, k or 1, d_in) -> (batch, k, d_out)``."""

    def __init__(self, d_in: int, d_out: int, k: int, activation: str, norm: str, dropout: float):
        super().__init__()
        self.adapter = nn.Parameter(torch.ones(k, d_in))  # r: one row per member
        self.linear = nn.Linear(d_in, d_out)  # shared by the members
        self.norm = nn.BatchNorm1d(k * d_out) if norm == "batch" else None  # each member's own channels
        self.act = ACTIVATIONS[activation]()
        self.drop = nn.Dropout(dropout) if dropout > 0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.linear(x * self.adapter)
        if self.norm is not None:
            n, k, d = h.shape
            h = self.norm(h.reshape(n, k * d)).reshape(n, k, d)
        h = self.act(h)
        if self.drop is not None:
            h = self.drop(h)
        return h


def ensemble_logit(z: torch.Tensor) -> torch.Tensor:
    """The logit of the mean probability of the members' logits ``z`` (``batch x k``): ``log p - log(1 - p)`` with
    ``p = mean_i sigmoid(z_i)``, from log-sum-exps of log-sigmoids (no overflow, no log of 0)."""
    return (torch.logsumexp(nn.functional.logsigmoid(z), dim=1)
            - torch.logsumexp(nn.functional.logsigmoid(-z), dim=1))


class TabM(nn.Module):
    def __init__(self, n_in: int, widths: list[int], k: int, activation: str = "tanh", norm: str = "none",
                 dropout: float = 0.0, dropout_top: float = 0.0):
        super().__init__()
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"model.k must be a positive integer (the number of TabM members), not {k!r}")
        if activation not in ACTIVATIONS:
            raise ValueError(f"model.activation must be one of {list(ACTIVATIONS)}")
        if norm not in ("none", "batch"):
            raise ValueError(f"model.kind tabm takes model.norm none or batch, not {norm!r}")
        if not widths:
            raise ValueError("model.kind tabm needs at least one hidden layer (model.widths)")
        self.k = k
        blocks = []
        d = n_in
        for i, w in enumerate(widths):
            top = i == len(widths) - 1
            p = dropout_top if (top and dropout_top > 0) else dropout
            blocks.append(TabMBlock(d, w, k, activation, norm, p))
            d = w
        self.blocks = nn.ModuleList(blocks)
        self.out_weight = nn.Parameter(torch.empty(k, d))
        self.out_bias = nn.Parameter(torch.empty(k))
        with torch.no_grad():
            # the first adapter: random signs (BatchEnsemble); the others stay 1
            self.blocks[0].adapter.copy_(torch.randint(0, 2, (k, n_in)).to(self.blocks[0].adapter.dtype) * 2 - 1)
            bound = 1.0 / math.sqrt(d)  # nn.Linear(d, 1)'s initialization, per member
            self.out_weight.uniform_(-bound, bound)
            self.out_bias.uniform_(-bound, bound)

    def member_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Every member's logit: ``(batch, n_in) -> (batch, k)``."""
        h = x.unsqueeze(1)  # one copy of the batch, broadcast against the first adapter's k rows
        for block in self.blocks:
            h = block(h)
        return (h * self.out_weight).sum(-1) + self.out_bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.member_logits(x)
        return z[:, 0] if self.k == 1 else ensemble_logit(z)

    def weight_matrices(self) -> list[nn.Parameter]:
        """The weight matrices, the parameters that take weight decay: the shared ones, then the members' output
        layer."""
        return [b.linear.weight for b in self.blocks] + [self.out_weight]

    def weight_matrix_names(self) -> list[str]:
        """The names of :meth:`weight_matrices` as the MLP's weight norms name them (``higgs.diagnostics``): ``h1`` ...
        for the shared matrices, ``out`` for the members' output layer, which is not an ``nn.Linear``."""
        return [f"h{i + 1}" for i in range(len(self.blocks))] + ["out"]


def build_tabm(n_in: int, cfg_model: dict[str, Any]) -> TabM:
    init = cfg_model.get("init", "torch")
    if init != "torch":
        raise ValueError(f"model.kind tabm takes model.init torch only, not {init!r}")
    if cfg_model.get("residual"):
        raise ValueError("model.kind tabm has no residual connections (model.residual must be false)")
    if cfg_model.get("k") is None:
        raise ValueError("model.kind tabm needs model.k, the number of members")
    return TabM(n_in, list(cfg_model["widths"]), cfg_model["k"], activation=cfg_model.get("activation", "tanh"),
                norm=cfg_model.get("norm", "none"), dropout=float(cfg_model.get("dropout", 0.0)),
                dropout_top=float(cfg_model.get("dropout_top", 0.0)))


@torch.no_grad()
def member_logits_of(model: TabM, X: torch.Tensor, batch_size: int = 65536) -> np.ndarray:
    """The members' logits over ``X`` (evaluation mode), ``rows x k`` float64 on the host."""
    was_training = model.training
    model.eval()
    try:
        out = [model.member_logits(X[i:i + batch_size]).float().cpu() for i in range(0, X.shape[0], batch_size)]
    finally:
        model.train(was_training)
    return torch.cat(out).double().numpy()


def member_report(model: TabM, X: torch.Tensor, y: np.ndarray, batch_size: int = 65536) -> dict[str, Any]:
    """Each member on its own and the spread between them, on ``X`` with labels ``y``: ``auc`` (each member's AUC),
    ``auc_member_mean``, ``auc_ensemble`` (of the mean probability, the model's prediction), ``logit_spread`` (the
    standard deviation of the k logits of a row, averaged over the rows) and ``logit_scale`` (each member's standard
    deviation of its logits over the rows, averaged over the members), which ``logit_spread`` is to be read against."""
    from labmind.metrics import roc_auc

    z = member_logits_of(model, X, batch_size)
    aucs = [float(roc_auc(y, z[:, i])) for i in range(z.shape[1])]
    p = (0.5 * (1.0 + np.tanh(0.5 * z))).mean(1)  # sigmoid, without overflow
    return {"k": int(z.shape[1]), "auc": aucs, "auc_member_mean": float(np.mean(aucs)),
            "auc_ensemble": float(roc_auc(y, p)), "logit_spread": float(z.std(1).mean()),
            "logit_scale": float(z.std(0).mean())}
