"""MLP classifiers for HIGGS, from the paper's architecture to modern variants.

``model.widths`` lists hidden-layer sizes; the network outputs one logit (trained
with BCE-with-logits, equivalent to the paper's sigmoid output and cross-entropy).

Layer counting: the paper's "five-layer neural network with 300 hidden units in each
layer" has 279,901 parameters with 28 inputs, i.e. four hidden layers of 300
(``widths: [300, 300, 300, 300]``). Its "DN 6 layers" (AUC 0.893, Supplementary Table 3)
is five hidden layers, 370,201 parameters. The shallow "NN" is one hidden layer of 300.

``init: paper`` draws weights from N(0, std) with std 0.1 for the first layer, 0.05
for the other hidden layers and 0.001 for the output layer, and zero biases (paper
Methods; ``istdev`` in the released pylearn2 script).

``model.kind`` (absent or null: ``mlp``, the network of every config before E034 and E040, built
exactly as before) selects the network that :func:`build_model` returns:

* ``mlp``: :class:`MLP` (this module).
* ``tabm``: k MLPs sharing their weight matrices, with per-member adapters, BatchNorm statistics and
  output layers (E040; ``higgs.tabm``); ``model.k`` members.
* ``objformer``: a transformer over the six objects, the high-level features as an event token and a
  class token (E034; ``higgs.objformer``), with ParT's pair features as attention biases if
  ``model.pair_bias`` is set (E041).

Every network maps a batch of rows to one logit per row (its prediction; for TabM the logit of the
members' mean probability) and lists in ``weight_matrices()`` the parameters that take weight decay.
A key that belongs to another kind (``k``, ``width``, ``depth``, ``heads``, ``ffn_mult``,
``pair_bias``) must be absent or null, so that no config carries a key its network ignores.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

ACTIVATIONS = {"tanh": nn.Tanh, "relu": nn.ReLU, "silu": nn.SiLU, "gelu": nn.GELU, "elu": nn.ELU}


class Block(nn.Module):
    """Linear -> [norm] -> activation -> [dropout], with an optional residual connection."""

    def __init__(self, d_in: int, d_out: int, activation: str, norm: str, dropout: float, residual: bool):
        super().__init__()
        self.linear = nn.Linear(d_in, d_out)
        self.norm = {"none": None, "batch": nn.BatchNorm1d(d_out), "layer": nn.LayerNorm(d_out)}[norm]
        self.act = ACTIVATIONS[activation]()
        self.drop = nn.Dropout(dropout) if dropout > 0 else None
        self.residual = residual and d_in == d_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.linear(x)
        if self.norm is not None:
            h = self.norm(h)
        h = self.act(h)
        if self.drop is not None:
            h = self.drop(h)
        return x + h if self.residual else h


class MLP(nn.Module):
    def __init__(self, n_in: int, widths: list[int], activation: str = "tanh", norm: str = "none",
                 dropout: float = 0.0, dropout_top: float = 0.0, residual: bool = False):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"model.activation must be one of {list(ACTIVATIONS)}")
        if norm not in ("none", "batch", "layer"):
            raise ValueError("model.norm must be none, batch or layer")
        blocks = []
        d = n_in
        for i, w in enumerate(widths):
            top = i == len(widths) - 1
            p = dropout_top if (top and dropout_top > 0) else dropout
            blocks.append(Block(d, w, activation, norm, p, residual))
            d = w
        self.blocks = nn.ModuleList(blocks)
        self.out = nn.Linear(d, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.out(x).squeeze(-1)

    def weight_matrices(self) -> list[nn.Parameter]:
        """Linear weights (what pylearn2's WeightDecay penalizes; biases and norms are excluded)."""
        return [m.weight for m in self.modules() if isinstance(m, nn.Linear)]


def init_weights(model: MLP, cfg_model: dict[str, Any]) -> None:
    kind = cfg_model.get("init", "torch")
    linears = [b.linear for b in model.blocks] + [model.out]
    if kind == "torch":
        return
    if kind == "paper":
        std = cfg_model.get("init_std") or {}
        first, hidden, output = std.get("first", 0.1), std.get("hidden", 0.05), std.get("output", 0.001)
        for i, lin in enumerate(linears):
            s = output if lin is model.out else (first if i == 0 else hidden)
            nn.init.normal_(lin.weight, 0.0, s)
            nn.init.zeros_(lin.bias)
        return
    for lin in linears:
        if kind == "kaiming":
            nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")
        elif kind == "xavier":
            nn.init.xavier_normal_(lin.weight)
        else:
            raise ValueError(f"model.init must be torch, paper, kaiming or xavier, not {kind!r}")
        nn.init.zeros_(lin.bias)


MODEL_KINDS = ("mlp", "tabm", "objformer")
KIND_KEYS = {"mlp": (), "tabm": ("k",), "objformer": ("width", "depth", "heads", "ffn_mult", "pair_bias")}


def model_kind(cfg_model: dict[str, Any]) -> str:
    """``model.kind`` (absent or null: ``mlp``), checked: one of :data:`MODEL_KINDS`, and every key of another kind
    (:data:`KIND_KEYS`) absent or null."""
    kind = cfg_model.get("kind")
    kind = "mlp" if kind is None else kind
    if kind not in MODEL_KINDS:
        raise ValueError(f"model.kind must be one of {MODEL_KINDS} (absent: mlp), not {kind!r}")
    foreign = [f"model.{key}" for other, keys in KIND_KEYS.items() if other != kind for key in keys
               if cfg_model.get(key) is not None]
    if foreign:
        raise ValueError(f"{', '.join(foreign)}: not a key of model.kind {kind} (set it null or remove it)")
    return kind


def build_model(n_in: int, cfg_model: dict[str, Any]) -> torch.nn.Module:
    kind = model_kind(cfg_model)
    if kind == "tabm":
        from higgs.tabm import build_tabm

        return build_tabm(n_in, cfg_model)
    if kind == "objformer":
        from higgs.objformer import build_objformer

        return build_objformer(n_in, cfg_model)
    model = MLP(n_in, list(cfg_model["widths"]), activation=cfg_model.get("activation", "tanh"),
                norm=cfg_model.get("norm", "none"), dropout=float(cfg_model.get("dropout", 0.0)),
                dropout_top=float(cfg_model.get("dropout_top", 0.0)),
                residual=bool(cfg_model.get("residual", False)))
    init_weights(model, cfg_model)
    return model


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
