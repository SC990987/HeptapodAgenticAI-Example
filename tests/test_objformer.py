"""model.kind objformer (E034, E041; higgs.objformer): the object transformer and ParT's pair features (CPU, synthetic
data, seconds).

Each token is built from its own columns. The output depends on the slot order through the slot embeddings: with the
jets' slot embeddings made equal, exchanging two jets leaves it unchanged. The pair features are right on known
four-vectors (a back-to-back massless pair: Delta R = pi, m^2 = 4 pT_a pT_b; a missing-energy pair: |Delta phi| and
the transverse mass), agree with explicit massless four-vectors on random events, wrap the azimuth, and clamp their
logarithms at 1e-8; the unit constants are the measured ones (each pseudorapidity column's edge, the jets' pT units),
and the jets' pT enter in one unit while the lepton's and the missing energy's enter as their columns are. The pair
bias is symmetric, 0 for the event and class tokens and on the diagonal, and the same in every block; with its last
layer at 0 the network is E034's. E034's own network (model.pair_bias: null) is bit-identical to the one built before
E041's unit correction. Weight decay applies to the linear layers' weights only. Runs train and read their EMAs exactly
(no BatchNorm, nothing to re-estimate), and an interrupted run resumes bit-identically."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from labmind.config import load_config

from higgs import objformer, train
from higgs.data import FEATURE_NAMES
from higgs.evaluate import evaluate_run
from higgs.model import build_model
from higgs.objformer import (ETA_COLUMNS, ETA_EDGE, ETA_MAX, OBJECTS, PAIRS, PHI_COLUMNS, PHI_RANGES, PT_COLUMNS,
                             PT_UNIT, Block, PairBias, PairFeatures)

REPO = Path(__file__).resolve().parents[1]
COL = FEATURE_NAMES.index
TOL = 1e-6  # the unit constants are float32 buffers, as in training: about 1e-7 relative in float64 tests
OBJ = {"kind": "objformer", "width": 16, "depth": 2, "heads": 2, "ffn_mult": 2, "pair_bias": None,
       "activation": "gelu", "norm": "layer", "dropout": 0.0, "init": "torch", "widths": None, "init_std": None,
       "dropout_top": None, "residual": None}
TIMING = ("t", "samples_per_s", "evaluated_at", "session_seconds", "samples_per_second", "active_seconds")


def physical_rows(n: int, seed: int = 0) -> torch.Tensor:
    """HIGGS-like rows in the scaled units: positive pT, azimuths and pseudorapidities inside their columns' ranges."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 28, generator=g, dtype=torch.float64)
    for c in PT_COLUMNS + ("m_jj", "m_jjj", "m_lv", "m_jlv", "m_bb", "m_wbb", "m_wwbb"):
        x[:, COL(c)] = x[:, COL(c)].abs() + 0.2
    for c, (lo, hi) in PHI_RANGES.items():
        x[:, COL(c)] = lo + (hi - lo) * torch.rand(n, generator=g, dtype=torch.float64)
    for c, m in ETA_MAX.items():
        x[:, COL(c)] = x[:, COL(c)].clamp(-m, m)
    for k in range(1, 5):
        x[:, COL(f"jet{k}_btag")] = x[:, COL(f"jet{k}_btag")].abs()
    return x


def scaled(pt, eta, phi) -> torch.Tensor:
    """One row in the scaled units from physical values per object (lepton, missing energy, jets 1-4): pT in the
    module's units (the jets' in m_bb's, the lepton's and the missing energy's in their columns'), eta (ignored for the
    missing energy) and phi in radians."""
    x = physical_rows(1, seed=99)
    for i in range(len(OBJECTS)):
        x[0, COL(PT_COLUMNS[i])] = pt[i] / PT_UNIT[PT_COLUMNS[i]]
        lo, hi = PHI_RANGES[PHI_COLUMNS[i]]
        x[0, COL(PHI_COLUMNS[i])] = (lo + hi) / 2 + phi[i] * (hi - lo) / 2 / math.pi
        if ETA_COLUMNS[i] is not None:
            x[0, COL(ETA_COLUMNS[i])] = eta[i] * ETA_MAX[ETA_COLUMNS[i]] / ETA_EDGE[ETA_COLUMNS[i]]
    return x


def raw_features(x: torch.Tensor) -> torch.Tensor:
    return PairFeatures(standardize=False).double()(x)


def four_vectors(pt, eta, phi) -> np.ndarray:
    """Massless (E, px, py, pz) per object."""
    pt, eta, phi = (np.asarray(v, dtype=np.float64) for v in (pt, eta, phi))
    return np.stack([pt * np.cosh(eta), pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)], -1)


def test_the_unit_constants_are_the_measured_ones():
    # analysis/e041_pair_units.py measures them on training rows [0, 1M) and exits 1 if they differ
    assert PHI_RANGES == {"lepton_phi": (-1.7425083, 1.7432359), "missing_energy_phi": (-1.7439436, 1.7432570),
                          "jet1_phi": (-1.7412374, 1.7414538), "jet2_phi": (-1.7423717, 1.7431748),
                          "jet3_phi": (-1.7420688, 1.7428839), "jet4_phi": (-1.7426908, 1.7433723)}
    assert ETA_MAX == {"lepton_eta": 2.4349761, "jet1_eta": 2.9697251, "jet2_eta": 2.9132099,
                       "jet3_eta": 2.7300088, "jet4_eta": 2.4980090}
    # each column's largest |x| at its object's acceptance edge (analysis/e041_eta_scale_check.py): jets 3.0, lepton 2.5
    assert ETA_EDGE == {"lepton_eta": 2.5, "jet1_eta": 3.0, "jet2_eta": 3.0, "jet3_eta": 3.0, "jet4_eta": 3.0}
    # the jets' pT units relative to m_bb's (its check 2); the lepton's and the missing energy's: their columns'
    assert PT_UNIT == {"lepton_pt": 1.0, "missing_energy_magnitude": 1.0, "jet1_pt": 0.86241, "jet2_pt": 0.62746,
                       "jet3_pt": 0.44982, "jet4_pt": 0.32459}
    assert objformer.FEATURE_MEAN == (0.5811, -0.3523, -1.1704, -0.1741)
    assert objformer.FEATURE_SD == (0.6720, 0.8633, 0.4061, 1.5056)
    assert objformer.LOG_FLOOR == 1e-8 and len(PAIRS) == 15 and objformer.N_TOKENS == 8
    # each column's range is one period, centred: lo -> -pi, hi -> +pi; each column's largest |x| -> |eta| = its edge
    f = PairFeatures().double()
    for i, c in enumerate(PHI_COLUMNS):
        lo, hi = PHI_RANGES[c]
        phi = (torch.tensor([lo, hi], dtype=torch.float64) - f.phi_centre[i]) * f.phi_scale[i]
        assert torch.allclose(phi, torch.tensor([-math.pi, math.pi], dtype=torch.float64), rtol=0, atol=TOL)
    for i, c in enumerate(ETA_COLUMNS):
        assert float(f.eta_scale[i]) == (0.0 if c is None else pytest.approx(ETA_EDGE[c] / ETA_MAX[c], rel=1e-7))
    # the scales the check measured: lepton, missing energy (none), jets 1-4
    assert [round(float(s), 4) for s in f.eta_scale] == [1.0267, 0.0, 1.0102, 1.0298, 1.0989, 1.2010]
    assert f.pt_unit.tolist() == pytest.approx([PT_UNIT[c] for c in PT_COLUMNS], rel=1e-7)
    assert {b.dtype for b in f.buffers() if b.is_floating_point()} == {torch.float64}  # .double() above
    assert {b.dtype for b in PairFeatures().buffers() if b.is_floating_point()} == {torch.float32}


def test_the_jets_pt_enter_in_one_unit_and_the_lepton_and_missing_energy_as_their_columns_are():
    # every pT column at 1: each jet's pT is its unit, the lepton's and the missing energy's are 1, so the smaller pT of
    # each pair (ln k_T - ln Delta R) and z are those of the units
    x = physical_rows(1, seed=5)
    for c in PT_COLUMNS:
        x[0, COL(c)] = 1.0
    f = raw_features(x)[0]
    unit = [PT_UNIT[c] for c in PT_COLUMNS]
    assert unit == [1.0, 1.0, 0.86241, 0.62746, 0.44982, 0.32459]
    for p, (a, b) in enumerate(PAIRS):
        lo, hi = sorted((unit[a], unit[b]))
        assert float(f[p, 1] - f[p, 0]) == pytest.approx(math.log(lo), abs=TOL), (a, b)
        assert float(f[p, 2]) == pytest.approx(math.log(lo / (lo + hi)), abs=TOL), (a, b)
    # m^2 scales with the product of the pair's units: doubling a column adds ln 2 to the ln m^2 of its pairs only
    y = x.clone()
    y[0, COL("jet3_pt")] = 2.0
    shift = raw_features(y)[0, :, 3] - f[:, 3]
    jet3 = OBJECTS.index("jet3")
    want = torch.tensor([math.log(2.0) if jet3 in pair else 0.0 for pair in PAIRS], dtype=torch.float64)
    assert torch.allclose(shift, want, rtol=0, atol=TOL)


def test_a_back_to_back_massless_pair():
    # lepton and jet 1 at eta 0, phi 0 and pi: Delta R = pi, k_T = min pT x pi, z = min / sum, m^2 = 4 pT_a pT_b
    x = scaled(pt=[1.0, 0.7, 2.0, 1.1, 1.2, 1.3], eta=[0.0, 0.0, 0.0, 0.4, -0.9, 1.7],
               phi=[0.0, 1.0, math.pi, 2.0, -2.5, 0.3])
    f = raw_features(x)[0]
    p = PAIRS.index((OBJECTS.index("lepton"), OBJECTS.index("jet1")))
    want = torch.tensor([math.log(math.pi), math.log(math.pi), math.log(1 / 3), math.log(8.0)], dtype=torch.float64)
    assert torch.allclose(f[p], want, rtol=0, atol=TOL)
    v = four_vectors([1.0, 2.0], [0.0, 0.0], [0.0, math.pi]).sum(0)  # E = 3, p = (-1, 0, 0): m^2 = 9 - 1 = 8
    assert v[0] ** 2 - (v[1:] ** 2).sum() == pytest.approx(8.0, abs=1e-12)


def test_a_missing_energy_pair_uses_the_azimuth_and_the_transverse_mass():
    # lepton pT 1.5 at phi 0 with missing energy 0.5 at phi pi/2: |Delta phi| = pi/2, m_T^2 = 2 x 1.5 x 0.5 x (1 - 0)
    x = scaled(pt=[1.5, 0.5, 2.0, 1.1, 1.2, 1.3], eta=[1.3, 0.0, 0.0, 0.4, -0.9, 1.7],
               phi=[0.0, math.pi / 2, 1.0, 2.0, -2.5, 0.3])
    f = raw_features(x)[0]
    p = PAIRS.index((OBJECTS.index("lepton"), OBJECTS.index("missing_energy")))
    want = [math.log(math.pi / 2), math.log(0.5 * math.pi / 2), math.log(0.5 / 2.0), math.log(1.5)]
    assert torch.allclose(f[p], torch.tensor(want, dtype=torch.float64), rtol=0, atol=TOL)  # the lepton's eta unused
    # the same pair with the azimuths equal: Delta phi = 0, so Delta R, k_T and m_T^2 sit at the 1e-8 floor
    x = scaled(pt=[1.5, 0.5, 2.0, 1.1, 1.2, 1.3], eta=[1.3, 0.0, 0.0, 0.4, -0.9, 1.7],
               phi=[0.3, 0.3, 1.0, 2.0, -2.5, 0.3])
    f = raw_features(x)[0]
    floor = math.log(1e-8)
    assert f[p, 0] == pytest.approx(floor, abs=1e-6) and f[p, 1] == pytest.approx(floor, abs=1e-6)
    assert f[p, 3] == pytest.approx(floor, abs=1e-6) and f[p, 2] == pytest.approx(math.log(0.25), abs=TOL)


def test_the_pair_features_are_those_of_massless_four_vectors():
    g = np.random.default_rng(3)
    n = 500
    pt = g.uniform(0.2, 4.0, (n, 6))
    edge = np.array([0.0 if c is None else ETA_EDGE[c] for c in ETA_COLUMNS])  # up to each object's edge
    eta = g.uniform(-1.0, 1.0, (n, 6)) * edge
    phi = g.uniform(-math.pi, math.pi, (n, 6))
    phi[:10, 2], phi[:10, 3] = 3.1, -3.1  # azimuths across the +-pi seam: Delta phi = 2 pi - 6.2
    x = torch.cat([scaled(pt[i], eta[i], phi[i]) for i in range(n)])
    pf = PairFeatures(standardize=False).double()
    f = pf(x).numpy()
    # the reference takes the angles and the pT as the module decodes them (its float32 unit constants; the decoding
    # itself is checked in test_the_unit_constants_are_the_measured_ones), so that it checks the formulas to 1e-9
    pt = (x[:, pf.pt_cols] * pf.pt_unit).numpy()
    phi = ((x[:, pf.phi_cols] - pf.phi_centre) * pf.phi_scale).numpy()
    eta = (x[:, pf.eta_cols] * pf.eta_scale).numpy()
    v = four_vectors(pt, eta, phi)  # (n, 6, 4)
    met = OBJECTS.index("missing_energy")
    for p, (a, b) in enumerate(PAIRS):
        dphi = np.abs(np.angle(np.exp(1j * (phi[:, a] - phi[:, b]))))  # wrapped into [0, pi]
        lo = np.minimum(pt[:, a], pt[:, b])
        if met in (a, b):
            dr = dphi
            et = pt[:, a] + pt[:, b]  # massless: E_T = |pT|
            m2 = et ** 2 - (v[:, a, 1] + v[:, b, 1]) ** 2 - (v[:, a, 2] + v[:, b, 2]) ** 2
        else:
            dr = np.hypot(eta[:, a] - eta[:, b], dphi)
            s = v[:, a] + v[:, b]
            m2 = s[:, 0] ** 2 - (s[:, 1:] ** 2).sum(1)
        want = np.log(np.maximum(np.stack([dr, lo * dr, lo / (pt[:, a] + pt[:, b]), m2], 1), 1e-8))
        np.testing.assert_allclose(f[:, p], want, rtol=0, atol=1e-9, err_msg=str((a, b)))
    p = PAIRS.index((2, 3))
    assert np.allclose(np.exp(f[:10, p, 0]), np.hypot(eta[:10, 2] - eta[:10, 3], 2 * math.pi - 6.2), atol=TOL)


def test_the_standardized_features_use_the_fixed_constants():
    x = physical_rows(64)
    raw, std = raw_features(x), PairFeatures().double()(x)
    mean = torch.tensor(objformer.FEATURE_MEAN, dtype=torch.float64)
    sd = torch.tensor(objformer.FEATURE_SD, dtype=torch.float64)
    assert torch.allclose(std, (raw - mean) / sd, rtol=0, atol=TOL)
    assert not PairFeatures().state_dict()  # constants only: nothing in checkpoints


def test_the_pair_bias_is_symmetric_and_zero_off_the_object_pairs():
    torch.manual_seed(0)
    pb = PairBias(heads=3, widths=[8], activation="gelu").double()
    x = physical_rows(16)
    bias = pb(x)
    assert bias.shape == (16, 3, 8, 8)
    assert torch.equal(bias, bias.transpose(-1, -2))
    assert torch.equal(bias[:, :, :2, :], torch.zeros_like(bias[:, :, :2, :]))  # class and event tokens
    assert torch.equal(torch.diagonal(bias, dim1=-2, dim2=-1), torch.zeros(16, 3, 8, dtype=torch.float64))
    u = pb.net(pb.features(x))  # (batch, 15, heads)
    for p, (a, b) in enumerate(PAIRS):
        assert torch.allclose(bias[:, :, 2 + a, 2 + b], u[:, p, :], rtol=0, atol=1e-15)


def objformer_model(seed: int = 0, **kw) -> objformer.ObjectTransformer:
    torch.manual_seed(seed)
    return build_model(28, {**OBJ, **kw}).double().eval()


def test_each_token_is_built_from_its_own_columns():
    model = objformer_model(1)
    x = physical_rows(8)
    base = model.tokens(x)
    for column, token in (("m_jj", 1), ("m_wwbb", 1), ("lepton_pt", 2), ("lepton_phi", 2),
                          ("missing_energy_phi", 3), ("jet1_eta", 4), ("jet3_btag", 6), ("jet4_pt", 7)):
        y = x.clone()
        y[:, COL(column)] += 0.5
        moved = (model.tokens(y) - base).abs().amax(dim=(0, 2)) > 0
        assert moved.tolist() == [t == token for t in range(8)], column


def test_the_output_depends_on_the_slot_order_through_the_slot_embeddings():
    model = objformer_model(2)
    x = physical_rows(32)
    swap = x.clone()
    j1, j2 = [COL(f"jet1_{q}") for q in ("pt", "eta", "phi", "btag")], [COL(f"jet2_{q}") for q in
                                                                         ("pt", "eta", "phi", "btag")]
    swap[:, j1], swap[:, j2] = x[:, j2], x[:, j1]
    assert (model(swap) - model(x)).abs().max() > 1e-4  # the slots tell the jets apart
    with torch.no_grad():
        model.slot[2:].copy_(model.slot[2].expand(4, -1))  # jets 1-4 (slots 2-5) with one slot embedding
    assert torch.allclose(model(swap), model(x), rtol=0, atol=1e-12)  # then the jets enter symmetrically


def test_with_its_last_layer_at_zero_the_pair_bias_network_is_e034s():
    e041 = objformer_model(3, pair_bias={"widths": [8, 8]})
    e034 = objformer_model(4)
    e034.load_state_dict({k: v for k, v in e041.state_dict().items() if not k.startswith("pairs.")})
    x = physical_rows(32)
    assert not torch.allclose(e041(x), e034(x))
    with torch.no_grad():
        last = e041.pairs.net[-1]
        last.weight.zero_()
        last.bias.zero_()
    assert torch.equal(e041(x), e034(x))


# E034's network (configs/modern/e034_objformer.yaml, model.pair_bias null) as build_model builds it on the CPU after
# torch.manual_seed(0), and its logits in evaluation mode on 512 rows of torch.randn (generator seed 1: no constant of
# higgs.objformer shapes them), with one CPU thread (the logits differ in their last bits between 1 and 3 threads).
# SHA-256 of its parameters and of its logits, recorded on 2026-12-18 with higgs.objformer as it was before E041's unit
# correction (ETA_EDGE 2.5 for every column, no PT_UNIT, the former FEATURE_MEAN and FEATURE_SD), with torch 2.11.0 on
# the Apple M5's CPU (BLAS: Accelerate). Queue q016 trains this network: no pair-feature constant may change it.
# Another torch or machine may change the digests with the network unchanged; then record them again with this recipe
# from a version of higgs.objformer whose E034 network is known to be the same.
E034_PARAMETERS_SHA256 = "fe3ab911e571ae89c75b35dbc8746793f61ddc104acf7c714acea602fc7f141b"
E034_LOGITS_SHA256 = "14c4c278f3919cb3ed768f6a408b7b5329f98e6147e0d4a777388a2a233df903"


def sha256(tensors: dict[str, torch.Tensor]) -> str:
    """SHA-256 of each tensor's name, dtype, shape and bytes, in order."""
    h = hashlib.sha256()
    for name, t in tensors.items():
        t = t.detach().cpu().contiguous()
        h.update(f"{name} {t.dtype} {tuple(t.shape)}\n".encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


@pytest.fixture
def one_cpu_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def test_e034s_network_is_bit_identical_to_the_one_before_e041s_unit_correction(one_cpu_thread):
    cfg = load_config(REPO / "configs" / "modern" / "e034_objformer.yaml")["model"]
    assert cfg["pair_bias"] is None
    torch.manual_seed(0)
    model = build_model(28, cfg).eval()
    assert model.pairs is None and not any(isinstance(m, (PairBias, PairFeatures)) for m in model.modules())
    assert sum(p.numel() for p in model.parameters()) == 201_857
    x = torch.randn(512, 28, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        logits = model(x)
    assert x.dtype == logits.dtype == torch.float32 and logits.shape == (512,)
    assert sha256(model.state_dict()) == E034_PARAMETERS_SHA256
    assert sha256({"output": logits}) == E034_LOGITS_SHA256


def test_every_block_receives_the_same_pair_bias(monkeypatch):
    model = objformer_model(5, pair_bias={"widths": [8]}, depth=3)
    seen = []
    forward = Block.forward

    def spy(self, x, bias=None):
        seen.append(bias)
        return forward(self, x, bias)

    monkeypatch.setattr(Block, "forward", spy)
    x = physical_rows(4)
    model(x)
    assert len(seen) == 3 and all(b is seen[0] for b in seen)
    assert torch.equal(seen[0], model.pairs(x))
    seen.clear()
    objformer_model(5, depth=3)(x)
    assert seen == [None, None, None]


def test_weight_decay_applies_to_the_linear_layers_weights_only():
    model = objformer_model(6, pair_bias={"widths": [8]}).float()
    opt, _ = train.make_optimizer(model, {"name": "adamw", "lr": 1e-3, "weight_decay": 0.02})
    names = {id(p): n for n, p in model.named_parameters()}
    decayed = sorted(names[id(p)] for p in opt.param_groups[0]["params"])
    assert opt.param_groups[0]["weight_decay"] == 0.02 and opt.param_groups[1]["weight_decay"] == 0.0
    linear = sorted(f"{n}.weight" for n, m in model.named_modules() if isinstance(m, torch.nn.Linear))
    assert decayed == linear and "slot" not in decayed and "cls" not in decayed
    undecayed = sorted(names[id(p)] for p in opt.param_groups[1]["params"])
    assert "slot" in undecayed and "cls" in undecayed and "norm.weight" in undecayed
    assert all(n.endswith(("bias", "slot", "cls")) or ".norm" in n or n.startswith("norm") for n in undecayed)
    # the always-on weight norms name every linear layer
    from higgs.diagnostics import weight_norms
    norms = weight_norms(model)
    assert len(norms) == len(linear) and "weight_norm_head" in norms and "weight_norm_blocks_0_qkv" in norms


def test_the_builder_refuses_what_the_network_does_not_have():
    with pytest.raises(ValueError, match="all 28 columns"):
        build_model(21, OBJ)
    with pytest.raises(ValueError, match="model.widths"):
        build_model(28, {**OBJ, "widths": [64]})
    with pytest.raises(ValueError, match="model.dropout_top"):
        build_model(28, {**OBJ, "dropout_top": 0.0})
    with pytest.raises(ValueError, match="LayerNorm"):
        build_model(28, {**OBJ, "norm": "batch"})
    with pytest.raises(ValueError, match="multiple of model.heads"):
        build_model(28, {**OBJ, "width": 18, "heads": 4})
    with pytest.raises(ValueError, match="model.pair_bias"):
        build_model(28, {**OBJ, "pair_bias": {"widths": [8], "layers": 2}})
    with pytest.raises(ValueError, match="model.k"):
        build_model(28, {**OBJ, "k": 4})


# ---------------------------------------------------------------- training runs (tiny_project, HIGGS-like rows)
@pytest.fixture
def physical(tiny_project):
    """tiny_project with HIGGS-like columns (positive pT and masses, angles inside their columns' ranges); the labels
    still shift the pT and mass columns."""
    root = tiny_project / "data" / "processed"
    X = np.load(root / "X.npy")
    phys = physical_rows(X.shape[0], seed=7).numpy()
    for c in range(28):
        if FEATURE_NAMES[c].endswith(("_phi", "_eta")):
            X[:, c] = phys[:, c]
        else:
            X[:, c] = np.abs(X[:, c]) + 0.2
    np.save(root / "X.npy", X.astype(np.float32))
    return tiny_project


RUN = {
    "model": dict(OBJ),
    "optim": {"name": "adamw", "lr": 2.0e-3, "weight_decay": 2.0e-2, "betas": [0.9, 0.999], "l2_coeff": 0.0},
    "schedule": {"lr": {"kind": "cosine", "warmup_epochs": 1, "min_lr": 1.0e-5}, "momentum": None},
    "train": {"batch_size": 50, "max_epochs": 3, "select": "final", "ema_windows_epochs": [1, 2], "ema_every_steps": 2,
              "early_stopping": {"monitor": "val_loss", "patience": 10, "min_rel_improvement": 1.0e-5,
                                 "min_epochs": 3}},
    "runtime": {"device": "cpu", "log_every_steps": 5, "ema_eval_every_epochs": 1, "ema_keep_best": True,
                "ema_bn_reestimate_rows": 600},
}


def write_config(project, name: str, pair_bias=None) -> str:
    base = yaml.safe_load((project / "configs" / "tiny.yaml").read_text())
    for key, value in RUN.items():
        base[key] = {**base.get(key, {}), **value} if key not in ("schedule", "model") else value
    base["model"] = {**RUN["model"], "pair_bias": pair_bias}
    base["experiment"] = {"name": name}
    path = project / "configs" / f"{name}.yaml"
    path.write_text(yaml.safe_dump(base))
    return str(path.relative_to(project))


def the_run(project, name: str):
    (d,) = (project / "runs" / name).iterdir()
    return d


@pytest.mark.parametrize("pair_bias", [None, {"widths": [8]}], ids=["e034", "e041"])
def test_a_run_reads_its_emas_as_they_are(physical, capsys, pair_bias):
    cfg = write_config(physical, "obj", pair_bias)
    assert train.main(["--config", cfg]) == 0
    out = capsys.readouterr().out
    assert "the model has no BatchNorm layer; nothing to re-estimate" in out
    d = the_run(physical, "obj")
    summary = json.loads((d / "summary.json").read_text())
    assert "bn_reestimate" not in summary["ema"] and "tabm" not in summary
    assert summary["params"] == sum(p.numel() for p in build_model(28, load_config(cfg)["model"]).parameters())
    for name in ("ema1", "ema2"):
        kept = summary["ema"]["best"][name]
        saved = torch.load(d / "checkpoints" / f"{name}_best.pt", weights_only=True)
        assert "bn_reestimate" not in saved and set(saved["model"]) == set(build_model(28, load_config(cfg)["model"])
                                                                           .state_dict())
        ev = evaluate_run(d, "val", checkpoint=f"{name}_best", device="cpu")
        assert ev["auc"] == kept["auc"] and ev["loss"] == pytest.approx(kept["loss"], rel=1e-12)
        assert "members" not in ev and "bn_live_statistics" not in ev
    records = [json.loads(line) for line in (d / "metrics.jsonl").read_text().splitlines()]
    val = [r for r in records if r.get("split") == "val"]
    assert len(val) == 3 and all(math.isfinite(r["auc_ema1"]) for r in val)
    assert "weight_norm_head" in val[-1]


@pytest.mark.parametrize("pair_bias", [None, {"widths": [8]}], ids=["e034", "e041"])
def test_an_interrupted_run_resumes_bit_identically(physical, pair_bias):
    cfg = write_config(physical, "obj", pair_bias)
    assert train.main(["--config", cfg, "experiment.name=whole"]) == 0
    assert train.main(["--config", cfg, "experiment.name=parts", "+runtime.max_hours=1e-12"]) == 3
    assert train.main(["--config", cfg, "experiment.name=parts"]) == 0
    a, b = the_run(physical, "whole"), the_run(physical, "parts")
    files = sorted(p.name for p in (a / "checkpoints").iterdir())
    assert files == sorted(p.name for p in (b / "checkpoints").iterdir()) and "ema1_best.pt" in files
    for f in files:
        assert_same(torch.load(a / "checkpoints" / f, weights_only=False),
                    torch.load(b / "checkpoints" / f, weights_only=False), f)
    for f in ("val.json", "val@ema1.json", "val@ema2.json"):
        ja, jb = json.loads((a / "eval" / f).read_text()), json.loads((b / "eval" / f).read_text())
        assert {k: v for k, v in ja.items() if k not in TIMING} == {k: v for k, v in jb.items() if k not in TIMING}


def assert_same(x, y, where: str) -> None:
    """Equal tensors (bit for bit) and values, recursively; timing fields and Python's own random state skipped."""
    if isinstance(x, torch.Tensor):
        assert isinstance(y, torch.Tensor) and torch.equal(x, y), where
    elif isinstance(x, dict):
        keys = {k for k in x if k not in TIMING and k != "python"}
        assert keys == {k for k in y if k not in TIMING and k != "python"}, where
        for k in keys:
            assert_same(x[k], y[k], f"{where}.{k}")
    elif isinstance(x, (list, tuple)):
        assert len(x) == len(y), where
        for i, (u, v) in enumerate(zip(x, y)):
            assert_same(u, v, f"{where}[{i}]")
    elif isinstance(x, np.ndarray):
        assert np.array_equal(x, y), where
    else:
        assert x == y, where
