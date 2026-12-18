"""A transformer over the six objects of an event (E034), with ParT's pair features as attention biases (E041).

``model.kind: objformer``. Eight tokens per event, in this order:

0. a class token (a learned vector), read by the head;
1. an event token: the seven high-level columns (``m_jj`` ... ``m_wwbb``) through their own linear layer;
2. the lepton: (pT, eta, phi) through the lepton's linear layer;
3. the missing energy: (magnitude, phi) through its own linear layer;
4-7. jets 1-4: (pT, eta, phi, b-tag) through one linear layer shared by the jets.

Each of the six object tokens (2-7) adds a learned embedding of its slot: the jet slots are not exchangeable (their
b-tag shares and pT scales differ, ``analysis/research_object_slots.py``), so the slot embeddings let the model tell
them apart; without them the jets would enter symmetrically (tests/test_objformer.py). The columns enter as they are
in the data, scaled as the UCI file scales them; no pair quantity, angle difference or mass is computed (E034, Setup).

Blocks (``model.depth`` of them, width ``model.width``, ``model.heads`` heads): pre-norm, ``x + attention(LN(x))`` then
``x + FFN(LN(x))`` with ``FFN = Linear(width, ffn_mult * width) -> model.activation -> Linear(ffn_mult * width,
width)``, and ``model.dropout`` on both residual branches (0 in E034). Pre-norm is ParT's arrangement (arxiv:2202.03772)
and trains without the learning-rate warm-up that post-norm needs; the one warm-up epoch of E035's schedule is kept.
A final LayerNorm on the class token, then a linear head: one logit. Initialization: PyTorch's defaults for the linear
and LayerNorm layers; the slot embeddings and the class token from a normal distribution with standard deviation
0.02. With width 64, four blocks, four heads and ``ffn_mult: 4`` the network has 201,857 parameters and 1.61M
multiply-adds per event (1.57M in its linear layers), 1.5 times the 5x512 MLP's 1.06M (E034, Setup); with E041's pair
network of widths [64, 64], 206,597 and 1.68M. Weight decay (``weight_matrices``)
applies to the weights of its linear layers, not to biases, LayerNorm parameters, slot embeddings or the class token.

No BatchNorm: LayerNorm normalizes each token with its own statistics and keeps no running statistics, so a weight
EMA is read exactly as it is (``runtime.ema_bn_reestimate_rows`` finds no BatchNorm layer and does nothing; the EMA
readouts load the averaged weights, and the network's only buffers are the constants below).

Pair biases (E041, ``model.pair_bias: {widths: [...]}``; absent or null: none). For each of the 15 pairs of the six
objects, ParT's four features (arxiv:2202.03772, Eq. ``interaction``, l.284-290) of the pair's massless four-vectors:
``ln Delta R``, ``ln k_T`` with ``k_T = min(pT_a, pT_b) Delta R``, ``ln z`` with ``z = min(pT_a, pT_b) / (pT_a +
pT_b)``, and ``ln m^2``, with ``m^2 = (p_a + p_b)^2 = 2 pT_a pT_b (cosh Delta eta - cos Delta phi) = 4 pT_a pT_b
(sinh^2(Delta eta / 2) + sin^2(Delta phi / 2))`` for massless four-vectors (the last form has no cancellation).
Pairs with the missing energy, which has no eta, use ``|Delta phi|`` in place of ``Delta R`` and the transverse mass,
``m_T^2 = 2 pT_a MET (1 - cos Delta phi) = 4 pT_a MET sin^2(Delta phi / 2)``, in place of ``m^2``. Every logarithm
takes its argument clamped at 1e-8, as ParT does. The four features are standardized with fixed means and standard
deviations (:data:`FEATURE_MEAN`, :data:`FEATURE_SD`, measured over the 15 pairs of training rows [0, 1M)), which takes
the place of the BatchNorm at the input of ParT's pair embedding (frozen: no running statistics, no batch dependence).
A pointwise network, ``Linear(4, w_1) -> act -> ... -> Linear(w_n, heads)``, maps them to one bias per head and pair,
added to the attention logits of every block (ParT adds one interaction matrix to every particle-attention block),
in both directions of the pair. A token's bias with itself, and every bias of a pair with the event or class token,
is 0.

Units of the four-vectors, rebuilt from the scaled UCI columns. Every constant is measured on the training rows [0, 1M)
of the paper protocol, whose angle columns reach the same extremes as all 10M training rows;
``analysis/e041_pair_units.py`` reproduces each one and exits 1 if one differs. Measured:

* azimuth: each column's values span [lo, hi], one period (the 1 mrad grid of ``higgs.symmetry``): ``phi = (x - c)
  * pi / h`` radians with ``c = (lo + hi) / 2`` and ``h = (hi - lo) / 2`` (:data:`PHI_RANGES`; the half-ranges are
  those printed by ``analysis/research_object_slots.py``, 1.7413-1.7436). Above the m_lv peak the transverse mass of
  the lepton and the missing energy is m_lv up to one constant: ``log(m_lv^2 / m_T^2)`` has median -0.73432 and
  interquartile range 0.00021 over 266,057 rows (``analysis/e041_pair_units.py``, check 4);
* pseudorapidity: ``eta = x * E / max|x|`` per column (:data:`ETA_EDGE`, :data:`ETA_MAX`), each column's largest |x|
  at the edge E of its object's acceptance: 3.0 for the jets (scales 1.0102, 1.0298, 1.0989 and 1.2010 for jets 1-4)
  and 2.5 for the lepton (1.0267). ``analysis/e041_eta_scale_check.py`` measured the edges with two independent tests
  (numbers at :data:`ETA_EDGE`): only with the jets at 3.0 is the massless mass of the known b-jet pair m_bb up to
  one constant per pair, and only with the lepton at 2.5 and the jets at 3.0 is the lepton's isolation from the jets
  at Delta R 0.4 exact. The first version of this module read every column at edge 2.5, after
  ``analysis/research_object_slots.py``: wrong for the jets, corrected on 2026-12-18 before any run;
* transverse momentum of the jets: each jet's column times its unit (:data:`PT_UNIT`), which puts the four jets in
  m_bb's unit; the units come from a least-squares fit of m_bb on the known b-jet pairs
  (``analysis/e041_eta_scale_check.py``, check 2; largest residual 9e-6 on the log scale). In that one unit every jet
  slot's smallest pT is the same, 0.1186-0.1195: one jet threshold.

Assumed: the four-vectors are massless (the data holds no object masses; m_bb matches the massless mass of its pair to
an interquartile range of 0.0002-0.0003 on the log scale), and the lepton's and the missing energy's pT stay in their
columns' units (:data:`PT_UNIT` 1.0), since their units relative to the jets' are not known (m_lv fixes only their
product, in m_lv's own unit). What remains: the pairs of jets are physical up to m_bb's unit, one constant shared by
all of them on the log scale, but every pair with the lepton or the missing energy still carries a constant of its own
on the log scale (its ``ln m^2``, or ``ln m_T^2``, is off by the logarithm of the unknown unit ratio), and its ``k_T``
and ``z`` take the minimum of two pTs in different units.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from higgs.data import FEATURE_NAMES
from higgs.model import ACTIVATIONS

OBJECTS = ("lepton", "missing_energy", "jet1", "jet2", "jet3", "jet4")
CLASS_TOKEN, EVENT_TOKEN, FIRST_OBJECT = 0, 1, 2
N_TOKENS = FIRST_OBJECT + len(OBJECTS)  # 8
LEPTON = slice(0, 3)  # lepton_pt, lepton_eta, lepton_phi
MISSING_ENERGY = slice(3, 5)  # missing_energy_magnitude, missing_energy_phi
JETS = slice(5, 21)  # jet<k>_pt, _eta, _phi, _btag for k = 1-4
HIGH_LEVEL = slice(21, 28)  # m_jj, m_jjj, m_lv, m_jlv, m_bb, m_wbb, m_wwbb
assert FEATURE_NAMES[LEPTON] == ["lepton_pt", "lepton_eta", "lepton_phi"]
assert FEATURE_NAMES[MISSING_ENERGY] == ["missing_energy_magnitude", "missing_energy_phi"]
assert FEATURE_NAMES[JETS] == [f"jet{k}_{q}" for k in range(1, 5) for q in ("pt", "eta", "phi", "btag")]
assert FEATURE_NAMES[HIGH_LEVEL] == ["m_jj", "m_jjj", "m_lv", "m_jlv", "m_bb", "m_wbb", "m_wwbb"]

# ---------------------------------------------------------------- units of the scaled columns (module docstring)
PT_COLUMNS = ("lepton_pt", "missing_energy_magnitude", "jet1_pt", "jet2_pt", "jet3_pt", "jet4_pt")
# Transverse momentum: pT = column x PT_UNIT, which puts the four jets in one unit, m_bb's.
# analysis/e041_eta_scale_check.py, check 2 (training rows [0, 1M), 2026-12-18): with the jets' eta at edge 3.0
# (ETA_EDGE), the median of log(m_bb / m) on the events whose b-jets are known, m the massless mass of the b-jet pair
# from the pT columns as they are, is (beta_a + beta_b) / 2 for each of the six pair classes; the least-squares fit
# gives PT_UNIT = exp(beta) (largest residual 9.1e-6). In these units every jet slot's smallest pT is the same,
# 0.1186-0.1195: one jet threshold. The lepton's and the missing energy's units relative to the jets are not known
# (m_lv fixes only their product, in its own unit): 1.0, their columns' units (module docstring).
PT_UNIT = {"lepton_pt": 1.0, "missing_energy_magnitude": 1.0,
           "jet1_pt": 0.86241, "jet2_pt": 0.62746, "jet3_pt": 0.44982, "jet4_pt": 0.32459}
PHI_RANGES = {  # [lo, hi] of each azimuthal column over the training rows (float32 values)
    "lepton_phi": (-1.7425083, 1.7432359),
    "missing_energy_phi": (-1.7439436, 1.7432570),
    "jet1_phi": (-1.7412374, 1.7414538),
    "jet2_phi": (-1.7423717, 1.7431748),
    "jet3_phi": (-1.7420688, 1.7428839),
    "jet4_phi": (-1.7426908, 1.7433723),
}
# Pseudorapidity: eta = x * ETA_EDGE / ETA_MAX per column, each column's largest |x| at the edge of its object's
# acceptance: 3.0 for the jets, 2.5 for the lepton. Measured by analysis/e041_eta_scale_check.py (training rows
# [0, 1M), 2026-12-18) with two independent tests:
# 1. jets: on the events whose b-jets are known (two jets at the top b-tag level, the other two untagged), the
#    massless mass of the b-jet pair equals m_bb up to one constant per pair with the jets at edge 3.0: interquartile
#    range of the log ratio 0.0002-0.0003 in all six pair classes, against 0.0023-0.0039 at 2.98 and 3.02 and
#    0.058-0.100 at 2.5;
# 2. lepton: the lepton is isolated from the jets at Delta R 0.4. With the lepton at edge 2.5 and the jets at 3.0, 0-3
#    events per million have Delta R(lepton, jet) below 0.399 for each jet slot, against 2,183-2,655 per million with
#    the jets at 2.5 and 1,350-1,633 with the lepton at 3.0.
# This module's first reading, 2.5 for every column, was wrong for the jets (corrected before any run).
ETA_EDGE = {"lepton_eta": 2.5, "jet1_eta": 3.0, "jet2_eta": 3.0, "jet3_eta": 3.0, "jet4_eta": 3.0}
ETA_MAX = {  # largest |x| of each pseudorapidity column over the training rows (float32 values)
    "lepton_eta": 2.4349761,
    "jet1_eta": 2.9697251,
    "jet2_eta": 2.9132099,
    "jet3_eta": 2.7300088,
    "jet4_eta": 2.4980090,
}
PHI_COLUMNS = tuple(PHI_RANGES)
ETA_COLUMNS = ("lepton_eta", None, "jet1_eta", "jet2_eta", "jet3_eta", "jet4_eta")  # the missing energy has none
assert set(PT_UNIT) == set(PT_COLUMNS) and set(ETA_EDGE) == set(ETA_MAX) == {c for c in ETA_COLUMNS if c is not None}
PAIRS = tuple((a, b) for a in range(len(OBJECTS)) for b in range(a + 1, len(OBJECTS)))  # 15, objects' order
FEATURES = ("ln_delta_r", "ln_kt", "ln_z", "ln_m2")
LOG_FLOOR = 1e-8  # ParT's eps
# Standardization: each feature's mean and standard deviation over the 15 pairs of training rows [0, 1M), float32 as
# in training, with the units above (analysis/e041_pair_units.py, check 3, 2026-12-18). Its quantiles 0.001 / 1 / 50 /
# 99 / 99.999%: ln Delta R -9.01 / -2.07 / 0.76 / 1.41 / 1.82, ln k_T -10.11 / -3.16 / -0.27 / 1.27 / 2.45, ln z
# -4.99 / -2.45 / -1.06 / -0.70 / -0.69, ln m^2 -18.42 / -5.33 / -0.03 / 2.81 / 5.48. At the 1e-8 floor: 223 of the
# 15M ln m^2 values, all of pairs with the missing energy (m_T^2 with Delta phi near 0; the other pairs' smallest ln m^2
# is -6.02), and no value of the other three features.
FEATURE_MEAN = (0.5811, -0.3523, -1.1704, -0.1741)
FEATURE_SD = (0.6720, 0.8633, 0.4061, 1.5056)


class PairFeatures(nn.Module):
    """``(batch, 28) -> (batch, 15, 4)``: ParT's four features of every object pair (:data:`PAIRS`), standardized
    unless ``standardize`` is false (module docstring). Constants only: no parameters, nothing saved."""

    def __init__(self, standardize: bool = True):
        super().__init__()
        col = FEATURE_NAMES.index
        self.standardize = standardize
        half = [(hi - lo) / 2.0 for lo, hi in PHI_RANGES.values()]
        centre = [(lo + hi) / 2.0 for lo, hi in PHI_RANGES.values()]
        eta_scale = [0.0 if c is None else ETA_EDGE[c] / ETA_MAX[c] for c in ETA_COLUMNS]
        a, b = zip(*PAIRS)
        missing = OBJECTS.index("missing_energy")
        for name, value in (
                ("pt_cols", [col(c) for c in PT_COLUMNS]),
                ("pt_unit", torch.tensor([PT_UNIT[c] for c in PT_COLUMNS], dtype=torch.float32)),
                ("phi_cols", [col(c) for c in PHI_COLUMNS]),
                ("phi_centre", torch.tensor(centre, dtype=torch.float32)),
                ("phi_scale", torch.tensor([math.pi / h for h in half], dtype=torch.float32)),
                ("eta_cols", [col(c if c is not None else "lepton_eta") for c in ETA_COLUMNS]),  # times 0 if None
                ("eta_scale", torch.tensor(eta_scale, dtype=torch.float32)),
                ("pair_a", list(a)), ("pair_b", list(b)),
                ("pair_met", torch.tensor([missing in p for p in PAIRS])),
                ("mean", torch.tensor(FEATURE_MEAN, dtype=torch.float32)),
                ("sd", torch.tensor(FEATURE_SD, dtype=torch.float32))):
            self.register_buffer(name, value if isinstance(value, torch.Tensor) else torch.tensor(value),
                                 persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pt = x[:, self.pt_cols] * self.pt_unit  # the jets in m_bb's unit; the lepton and missing energy as they are
        phi = (x[:, self.phi_cols] - self.phi_centre) * self.phi_scale  # radians
        eta = x[:, self.eta_cols] * self.eta_scale  # 0 for the missing energy
        pa, pb = pt[:, self.pair_a], pt[:, self.pair_b]
        dphi = phi[:, self.pair_a] - phi[:, self.pair_b]
        adphi = (torch.remainder(dphi + math.pi, 2.0 * math.pi) - math.pi).abs()  # |Delta phi| in [0, pi]
        deta = eta[:, self.pair_a] - eta[:, self.pair_b]
        dr = torch.where(self.pair_met, adphi, torch.sqrt(deta * deta + adphi * adphi))
        lo = torch.minimum(pa, pb)
        sh, s = torch.sinh(0.5 * deta), torch.sin(0.5 * dphi)
        m2 = 4.0 * pa * pb * (torch.where(self.pair_met, torch.zeros_like(sh), sh * sh) + s * s)
        f = torch.stack([dr, lo * dr, lo / (pa + pb), m2], dim=-1).clamp_min(LOG_FLOOR).log()
        return (f - self.mean) / self.sd if self.standardize else f


class PairBias(nn.Module):
    """``(batch, 28) -> (batch, heads, 8, 8)``: a pointwise network of the pair features, one bias per head and pair,
    placed at both (a, b) and (b, a) of the object tokens; 0 elsewhere."""

    def __init__(self, heads: int, widths: list[int], activation: str):
        super().__init__()
        self.heads = heads
        self.features = PairFeatures()
        layers: list[nn.Module] = []
        d = len(FEATURES)
        for w in widths:
            layers += [nn.Linear(d, w), ACTIVATIONS[activation]()]
            d = w
        layers.append(nn.Linear(d, heads))
        self.net = nn.Sequential(*layers)
        place = torch.zeros(len(PAIRS), N_TOKENS * N_TOKENS)
        for p, (a, b) in enumerate(PAIRS):
            i, j = FIRST_OBJECT + a, FIRST_OBJECT + b
            place[p, i * N_TOKENS + j] = place[p, j * N_TOKENS + i] = 1.0
        self.register_buffer("placement", place, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.net(self.features(x))  # (batch, 15, heads)
        return (u.transpose(1, 2) @ self.placement).reshape(x.shape[0], self.heads, N_TOKENS, N_TOKENS)


class Block(nn.Module):
    """A pre-norm transformer block: ``x + attention(LN(x), bias)``, then ``x + FFN(LN(x))``."""

    def __init__(self, width: int, heads: int, ffn: int, activation: str, dropout: float):
        super().__init__()
        self.heads, self.scale = heads, (width // heads) ** -0.5
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ff1 = nn.Linear(width, ffn)
        self.act = ACTIVATIONS[activation]()
        self.ff2 = nn.Linear(ffn, width)
        self.drop = nn.Dropout(dropout) if dropout > 0 else None

    def attention(self, x: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        n, t, w = x.shape
        q, k, v = self.qkv(x).reshape(n, t, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        a = (q @ k.transpose(-2, -1)) * self.scale  # (batch, heads, tokens, tokens)
        if bias is not None:
            a = a + bias
        return self.proj((a.softmax(-1) @ v).transpose(1, 2).reshape(n, t, w))

    def forward(self, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        h = self.attention(self.norm1(x), bias)
        x = x + (h if self.drop is None else self.drop(h))
        h = self.ff2(self.act(self.ff1(self.norm2(x))))
        return x + (h if self.drop is None else self.drop(h))


class ObjectTransformer(nn.Module):
    def __init__(self, n_in: int, width: int = 64, depth: int = 4, heads: int = 4, ffn_mult: int = 4,
                 activation: str = "gelu", dropout: float = 0.0, pair_bias: dict[str, Any] | None = None):
        super().__init__()
        if n_in != len(FEATURE_NAMES):
            raise ValueError(f"model.kind objformer reads all {len(FEATURE_NAMES)} columns (data.features: all), "
                             f"not {n_in}")
        for key, value in (("width", width), ("depth", depth), ("heads", heads), ("ffn_mult", ffn_mult)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"model.{key} must be a positive integer, not {value!r}")
        if width % heads:
            raise ValueError(f"model.width ({width}) must be a multiple of model.heads ({heads})")
        if activation not in ACTIVATIONS:
            raise ValueError(f"model.activation must be one of {list(ACTIVATIONS)}")
        self.embed_lepton = nn.Linear(3, width)
        self.embed_missing_energy = nn.Linear(2, width)
        self.embed_jet = nn.Linear(4, width)
        self.embed_event = nn.Linear(HIGH_LEVEL.stop - HIGH_LEVEL.start, width)
        self.slot = nn.Parameter(torch.empty(len(OBJECTS), width))
        self.cls = nn.Parameter(torch.empty(width))
        nn.init.trunc_normal_(self.slot, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.blocks = nn.ModuleList(Block(width, heads, ffn_mult * width, activation, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 1)
        self.pairs = None
        if pair_bias is not None:
            self.pairs = PairBias(heads, list(pair_bias["widths"]), activation)

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        """``(batch, 28) -> (batch, 8, width)``: class, event, lepton, missing energy, jets 1-4."""
        n = x.shape[0]
        objects = torch.cat([self.embed_lepton(x[:, LEPTON]).unsqueeze(1),
                             self.embed_missing_energy(x[:, MISSING_ENERGY]).unsqueeze(1),
                             self.embed_jet(x[:, JETS].reshape(n, 4, 4))], dim=1) + self.slot
        return torch.cat([self.cls.expand(n, 1, -1), self.embed_event(x[:, HIGH_LEVEL]).unsqueeze(1), objects], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tokens(x)
        bias = None if self.pairs is None else self.pairs(x)
        for block in self.blocks:
            h = block(h, bias)
        return self.head(self.norm(h[:, CLASS_TOKEN])).squeeze(-1)

    def weight_matrices(self) -> list[nn.Parameter]:
        """The weights of the linear layers (the parameters that take weight decay)."""
        return [m.weight for m in self.modules() if isinstance(m, nn.Linear)]


MLP_ONLY = ("widths", "init_std", "dropout_top", "residual")  # inherited from base.yaml; null in objformer configs


def build_objformer(n_in: int, cfg_model: dict[str, Any]) -> ObjectTransformer:
    set_keys = [f"model.{k}" for k in MLP_ONLY if cfg_model.get(k) is not None]
    if set_keys:
        raise ValueError(f"{', '.join(set_keys)}: keys of the MLP; set them null for model.kind objformer")
    norm, init = cfg_model.get("norm"), cfg_model.get("init", "torch")
    if norm != "layer":
        raise ValueError(f"model.kind objformer normalizes with LayerNorm: model.norm must be layer, not {norm!r}")
    if init != "torch":
        raise ValueError(f"model.kind objformer takes model.init torch only, not {init!r}")
    pair_bias = cfg_model.get("pair_bias")
    if pair_bias is not None:
        if not isinstance(pair_bias, dict) or set(pair_bias) != {"widths"} or not pair_bias["widths"] or any(
                isinstance(w, bool) or not isinstance(w, int) or w < 1 for w in pair_bias["widths"]):
            raise ValueError("model.pair_bias must be null or {widths: [positive integers]} (the pointwise network's "
                             f"hidden widths), not {pair_bias!r}")
    return ObjectTransformer(n_in, width=cfg_model.get("width", 64), depth=cfg_model.get("depth", 4),
                             heads=cfg_model.get("heads", 4), ffn_mult=cfg_model.get("ffn_mult", 4),
                             activation=cfg_model.get("activation", "gelu"),
                             dropout=float(cfg_model.get("dropout") or 0.0), pair_bias=pair_bias)
