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


def build_model(n_in: int, cfg_model: dict[str, Any]) -> MLP:
    model = MLP(n_in, list(cfg_model["widths"]), activation=cfg_model.get("activation", "tanh"),
                norm=cfg_model.get("norm", "none"), dropout=float(cfg_model.get("dropout", 0.0)),
                dropout_top=float(cfg_model.get("dropout_top", 0.0)),
                residual=bool(cfg_model.get("residual", False)))
    init_weights(model, cfg_model)
    return model


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
