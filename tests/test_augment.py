"""Training-batch augmentation (E017, E018): the 8-element symmetry group (higgs.symmetry), cut-out and the training-path
switches (higgs.augment; off by default, and off is the code as before), and the configs and queue of the two I002
arms. CPU only, synthetic data."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from labmind.config import config_hash, diff_configs, get_path, load_config
from labmind.tracking.runs import load_run, select_runs

from higgs import augment, data, train
from higgs.evaluate import evaluate_run
from higgs.symmetry import (ELEMENT_NAMES, N_ELEMENTS, REFLECT_AZIMUTH, REFLECT_ETA, ROTATE, SymmetryGroup,
                            angle_columns, column_ranges)

REPO = Path(__file__).resolve().parents[1]

# Ranges as measured on the training rows [0, 10M) (analysis/i002_symmetry_check.py): each angle column has its own
# half-range and a centre a little off zero.
RANGES = {
    1: (-2.4349761, 2.4348679), 2: (-1.7425083, 1.7432359), 4: (-1.7439436, 1.7432570), 6: (-2.9697251, 2.9696741),
    7: (-1.7412374, 1.7414538), 10: (-2.9130895, 2.9132099), 11: (-1.7423717, 1.7431748), 14: (-2.7296629, 2.7300088),
    15: (-1.7420688, 1.7428839), 18: (-2.4972649, 2.4980090), 19: (-1.7426908, 1.7433723),
}
PHI, ETA = angle_columns()
OTHERS = [j for j in range(28) if j not in PHI + ETA]


def real_like_group() -> SymmetryGroup:
    lo, hi = np.zeros(28, np.float32), np.full(28, 10.0, np.float32)
    for j, (a, b) in RANGES.items():
        lo[j], hi[j] = a, b
    return SymmetryGroup(lo, hi, PHI, ETA, names=data.FEATURE_NAMES)


def real_like_rows(group: SymmetryGroup, n: int = 4000, seed: int = 0) -> torch.Tensor:
    """Angle columns uniform in their ranges (plus the edges lo, hi, the centre and its neighbours); the others
    positive, as transverse momenta, b-tags and masses are."""
    rng = np.random.default_rng(seed)
    x = rng.gamma(2.0, 0.5, size=(n, 28)).astype(np.float32)
    for j in PHI + ETA:
        lo, hi, c = group.lo[j], group.hi[j], group.centre[j]
        x[:, j] = rng.uniform(lo, hi, n).astype(np.float32)
        x[:6, j] = [lo, hi, c, np.nextafter(c, np.float32(-9)), np.nextafter(c, np.float32(9)),
                    np.nextafter(lo, np.float32(9))]
    return torch.from_numpy(x)


def close_mod_period(a: torch.Tensor, b: torch.Tensor, group: SymmetryGroup, atol: float = 5e-7) -> bool:
    """a == b within atol, azimuthal columns compared modulo their period 2h (lo and hi are the same angle)."""
    d = (a.double() - b.double())
    for j in group.azimuthal:
        period = 2.0 * float(group.half_period[j])
        d[:, j] = torch.remainder(d[:, j] + period / 2, period) - period / 2
    return float(d.abs().max()) <= atol


# ---------------------------------------------------------------- the group (higgs.symmetry)
def test_angle_columns_come_from_the_feature_names():
    names = data.FEATURE_NAMES
    assert [names[j] for j in PHI] == ["lepton_phi", "missing_energy_phi", "jet1_phi", "jet2_phi", "jet3_phi",
                                       "jet4_phi"]
    assert [names[j] for j in ETA] == ["lepton_eta", "jet1_eta", "jet2_eta", "jet3_eta", "jet4_eta"]
    others = [names[j] for j in OTHERS]  # 17 columns that are not angles: momenta, b-tags, the MET magnitude, masses
    assert len(others) == 17
    assert all(n.endswith(("_pt", "_btag")) or n.startswith("m_") or n == "missing_energy_magnitude" for n in others)
    assert angle_columns(0, 21) == (PHI, ETA)  # data.features: low keeps every angle column
    assert angle_columns(21, 28) == ([], [])  # high has none
    with pytest.raises(ValueError, match="no azimuthal"):
        SymmetryGroup(np.zeros(7), np.ones(7), [], [])


def test_eight_distinct_elements_and_an_exact_identity():
    group = real_like_group()
    x = real_like_rows(group)
    outs = [group.apply(x, k) for k in range(N_ELEMENTS)]
    assert torch.equal(outs[0], x)
    for a in range(N_ELEMENTS):
        for b in range(a + 1, N_ELEMENTS):
            assert not torch.equal(outs[a], outs[b]), (ELEMENT_NAMES[a], ELEMENT_NAMES[b])
    # the elements move exactly the columns of their generators
    moved = [set(torch.nonzero((o != x).any(0)).flatten().tolist()) for o in outs]
    assert moved[ROTATE] == moved[REFLECT_AZIMUTH] == set(PHI) and moved[REFLECT_ETA] == set(ETA)
    assert moved[7] == set(PHI + ETA)


def test_each_generator_applied_twice_is_the_identity():
    group = real_like_group()
    x = real_like_rows(group)
    for k in (ROTATE, REFLECT_AZIMUTH, REFLECT_ETA):
        assert close_mod_period(group.apply(group.apply(x, k), k), x, group), ELEMENT_NAMES[k]
    # the reflections are exact up to one rounding; the rotation only modulo the period at the range's edges
    assert close_mod_period(group.apply(group.apply(x, REFLECT_ETA), REFLECT_ETA), x, group, atol=2.5e-7)


def test_the_group_is_closed():
    group = real_like_group()
    x = real_like_rows(group)
    for a in range(N_ELEMENTS):
        xa = group.apply(x, a)
        for b in range(N_ELEMENTS):
            assert close_mod_period(group.apply(xa, b), group.apply(x, a ^ b), group), (a, b)


def test_invariant_columns_are_untouched_bit_for_bit():
    group = real_like_group()
    x = real_like_rows(group)
    x[:, 8] = torch.tensor([0.0, 1.0868, 2.1730762] * (x.shape[0] // 3) + [0.0] * (x.shape[0] % 3))  # b-tag values
    for k in range(N_ELEMENTS):
        assert torch.equal(group.apply(x, k)[:, OTHERS], x[:, OTHERS])
    per_row = group.apply(x, torch.randint(0, N_ELEMENTS, (x.shape[0],), generator=torch.Generator().manual_seed(1)))
    assert torch.equal(per_row[:, OTHERS], x[:, OTHERS])


def test_transformed_values_stay_inside_each_measured_range():
    group = real_like_group()
    x = real_like_rows(group)
    lo, hi = torch.from_numpy(group.lo), torch.from_numpy(group.hi)
    h = torch.from_numpy(group.largest_abs())
    for k in range(N_ELEMENTS):
        out = group.apply(x, k)[:, PHI + ETA]
        assert bool(((out >= lo[PHI + ETA]) & (out <= hi[PHI + ETA])).all()), ELEMENT_NAMES[k]  # exact, no tolerance
        assert bool((out.abs() <= h[PHI + ETA]).all())  # hence inside [-h, h] with h = the largest |value|


def test_rotation_preserves_azimuthal_differences_modulo_the_period():
    group = real_like_group()
    x = real_like_rows(group)

    def angles(t: torch.Tensor) -> torch.Tensor:  # radians, each column in its own units
        cols = [(t[:, j].double() - float(group.centre[j])) * math.pi / float(group.half_period[j]) for j in PHI]
        return torch.stack(cols, 1)

    def wrapped(d: torch.Tensor) -> torch.Tensor:
        return torch.remainder(d + math.pi, 2 * math.pi) - math.pi

    before = angles(x)
    rotated, reflected = angles(group.apply(x, ROTATE)), angles(group.apply(x, REFLECT_AZIMUTH))
    for i in range(len(PHI)):
        for j in range(i + 1, len(PHI)):
            d0 = before[:, i] - before[:, j]
            assert float(wrapped(rotated[:, i] - rotated[:, j] - d0).abs().max()) < 1e-6
            assert float(wrapped(reflected[:, i] - reflected[:, j] + d0).abs().max()) < 1e-6  # reflected: -d0
    assert float(wrapped(rotated - before - math.pi).abs().max()) < 1e-6  # every azimuth moved by pi


def test_matches_an_independent_float64_reference():
    group = real_like_group()
    x = real_like_rows(group)
    xd = x.double().numpy()

    def reference(k: int) -> np.ndarray:
        out = xd.copy()
        for j in PHI:
            lo, hi = float(group.lo[j]), float(group.hi[j])
            c, h = (lo + hi) / 2, (hi - lo) / 2
            if k & ROTATE:
                out[:, j] = np.where(out[:, j] >= c, out[:, j] - h, out[:, j] + h)
            if k & REFLECT_AZIMUTH:
                out[:, j] = lo + hi - out[:, j]
        for j in ETA:
            if k & REFLECT_ETA:
                out[:, j] = float(group.lo[j]) + float(group.hi[j]) - out[:, j]
        return out

    for k in range(N_ELEMENTS):
        assert np.abs(group.apply(x, k).double().numpy() - reference(k)).max() < 5e-7, ELEMENT_NAMES[k]


def test_ranges_are_measured_on_the_given_rows():
    x = torch.randn(5000, 28) * 1.7
    group = SymmetryGroup.from_data(x)
    assert np.array_equal(group.lo, x.amin(0).numpy()) and np.array_equal(group.hi, x.amax(0).numpy())
    lo_np, hi_np = column_ranges(x.numpy(), chunk_rows=700)  # chunked, as for a memmap
    assert np.array_equal(lo_np, group.lo) and np.array_equal(hi_np, group.hi)
    for j in PHI:
        exact = (float(group.hi[j]) - float(group.lo[j])) / 2
        assert float(group.half_period[j]) <= exact and exact - float(group.half_period[j]) < 2.5e-7  # rounded down
    with pytest.raises(ValueError, match="no azimuthal"):
        SymmetryGroup.from_data(x[:, 21:], 21, 28)
    with pytest.raises(ValueError, match="columns"):
        SymmetryGroup.from_data(x[:, :21], 0, 28)


# ---------------------------------------------------------------- cut-out and the batch augmenter (higgs.augment)
def test_cutout_masks_six_features_in_about_half_of_the_rows():
    n = 20_000
    means = torch.linspace(-1.0, 1.0, 28)
    x = torch.rand(n, 28) + 5.0  # never equal to a mean
    cut = augment.CutOut(0.5, 6, means)
    out = cut.apply(x, *cut.draw(torch.Generator().manual_seed(0), n))
    masked = out != x
    counts = masked.sum(1)
    assert set(counts.unique().tolist()) == {0, 6}
    assert abs(float((counts == 6).float().mean()) - 0.5) < 0.015  # 4.2 binomial SDs
    assert torch.equal(out[masked], means.expand(n, 28)[masked])  # the right values
    assert torch.equal(out[~masked], x[~masked])  # and nothing else changed
    per_feature = masked[counts == 6].float().mean(0)
    assert float((per_feature - 6 / 28).abs().max()) < 0.03  # each feature in about 6/28 of the masked rows (7 SDs)
    subsets = {tuple(r.nonzero().flatten().tolist()) for r in masked[counts == 6][:200]}
    assert len(subsets) > 190  # drawn per row (C(28, 6) = 376,740 subsets)


def test_parse_settings_defaults_to_off_and_rejects_typos():
    assert augment.parse_settings(None) is None
    assert augment.parse_settings({}) is None
    assert augment.parse_settings({"symmetry": False, "cutout": None}) is None
    assert augment.parse_settings({"symmetry": True}) == {"symmetry": True, "cutout": None}
    assert augment.parse_settings({"cutout": {"prob": 0.5, "features": 6}}) == \
        {"symmetry": False, "cutout": {"prob": 0.5, "features": 6}}
    for bad in ({"symetry": True}, {"symmetry": "yes"}, {"cutout": {"prob": 0.5}}, {"cutout": {"prob": 0, "features": 6}},
                {"cutout": {"prob": 0.5, "features": 6.0}}, {"cutout": 0.5}, [1]):
        with pytest.raises(ValueError):
            augment.parse_settings(bad)


def make_augmenter(seed: int = 7) -> augment.BatchAugmenter:
    return augment.BatchAugmenter(seed, "cpu", real_like_group(), augment.CutOut(0.5, 6, torch.linspace(-1, 1, 28)))


def test_draws_are_a_function_of_seed_epoch_and_batch():
    x = real_like_rows(real_like_group(), n=64)
    first = make_augmenter()
    seq = {(e, b): first(x, e, b) for e in (0, 1) for b in range(4)}
    other = make_augmenter()
    assert torch.equal(other(x, 1, 2), seq[(1, 2)])  # straight to epoch 1, batch 2: the draws of batches 0-1 replayed
    assert torch.equal(other(x, 1, 3), seq[(1, 3)])
    assert torch.equal(other(x, 0, 1), seq[(0, 1)])  # and back
    assert not torch.equal(seq[(0, 0)], seq[(0, 1)]) and not torch.equal(seq[(0, 0)], seq[(1, 0)])
    assert not torch.equal(make_augmenter(seed=8)(x, 0, 0), seq[(0, 0)])
    assert augment.epoch_seed(1, 0) != augment.epoch_seed(1, 1) != augment.epoch_seed(2, 1)


def test_augmenter_never_touches_the_global_generators():
    torch.manual_seed(123)
    np.random.seed(123)
    t0, n0 = torch.get_rng_state(), np.random.get_state()[1].copy()
    aug = make_augmenter()
    x = real_like_rows(real_like_group(), n=64)
    aug(x, 0, 0)
    aug(x, 3, 5)
    assert torch.equal(torch.get_rng_state(), t0) and np.array_equal(np.random.get_state()[1], n0)


# ---------------------------------------------------------------- the training path (higgs.train), tiny project
def runs(project, selector):
    return [load_run(p) for p in select_runs(project / "runs", [selector])]


def capture(monkeypatch) -> list[dict]:
    """One record per model built by train.py: its training-mode inputs and its weights at the first of them."""
    models: list[dict] = []
    real_build = train.build_model

    def build(n_in, cfg_model):
        model = real_build(n_in, cfg_model)
        rec = {"inputs": [], "weights": None}
        models.append(rec)

        def hook(module, args):
            if module.training:
                if rec["weights"] is None:
                    rec["weights"] = {k: v.detach().clone() for k, v in module.state_dict().items()}
                rec["inputs"].append(args[0].detach().clone())

        model.register_forward_pre_hook(hook)
        return model

    monkeypatch.setattr(train, "build_model", build)
    return models


def original_batches(project: Path, seed: int = 1) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """The training rows of configs/tiny.yaml in train.py's order: (X, the batches of every epoch)."""
    cfg = load_config(project / "configs" / "tiny.yaml")
    x, _ = data.load_split(cfg["data"], "train")
    X = torch.from_numpy(x)
    bs, n = cfg["train"]["batch_size"], X.shape[0]
    batches = []
    for epoch in range(cfg["train"]["max_epochs"]):
        order = torch.randperm(n, generator=torch.Generator().manual_seed(seed * 1_000_003 + epoch))
        batches += [X[order[b * bs:(b + 1) * bs]] for b in range(n // bs)]
    return X, batches


def train_losses(rec) -> list[float]:
    return [v for _, _, v in rec.train_series("loss")]


def test_switches_off_train_on_the_stored_rows_as_before(tiny_project, monkeypatch):
    seen = capture(monkeypatch)
    assert train.main(["--config", "configs/tiny.yaml"]) == 0
    _, batches = original_batches(tiny_project)
    inputs = seen[0]["inputs"]
    assert len(inputs) == len(batches) == 4 * 24
    assert all(torch.equal(x, b) for x, b in zip(inputs, batches))  # exactly X[idx], batch by batch
    (rec,) = runs(tiny_project, "tiny")
    assert not rec.events_named("augment")
    # explicitly off is the same as absent: same losses, evaluations and weights
    assert train.main(["--config", "configs/tiny.yaml", "experiment.name=explicit-off",
                       "+train.augment={symmetry: false, cutout: null}"]) == 0
    (off,) = runs(tiny_project, "explicit-off")
    assert train_losses(off) == train_losses(rec) and [e["auc"] for e in off.evals] == [e["auc"] for e in rec.evals]
    a = torch.load(rec.path / "checkpoints" / "last.pt", weights_only=True)
    b = torch.load(off.path / "checkpoints" / "last.pt", weights_only=True)
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    assert torch.equal(a["rng"]["torch"], b["rng"]["torch"])


def test_symmetry_switch_trains_on_one_random_group_copy_per_row(tiny_project, monkeypatch):
    seen = capture(monkeypatch)
    assert train.main(["--config", "configs/tiny.yaml", "experiment.name=sym", "+train.augment.symmetry=true"]) == 0
    X, batches = original_batches(tiny_project)
    group = SymmetryGroup.from_data(X)  # the ranges train.py measured on the same training rows
    counts = torch.zeros(N_ELEMENTS)
    for x, b in zip(seen[0]["inputs"], batches):
        candidates = torch.stack([group.apply(b, k) for k in range(N_ELEMENTS)])  # (8, n, d)
        match = (candidates == x.unsqueeze(0)).all(-1)  # (8, n)
        assert bool((match.sum(0) == 1).all())  # every row is exactly one copy of its own original row
        counts += match.sum(1)
    assert counts.sum() == 4 * 24 * 50 and bool((counts > 450).all() and (counts < 750).all())  # about 600 each
    (rec,) = runs(tiny_project, "sym")
    (event,) = rec.events_named("augment")
    assert event["symmetry"]["azimuthal"]["jet1_phi"]["half_period"] == float(group.half_period[7])
    # validation is not augmented: re-evaluating the stored final weights on the stored rows gives eval/val.json
    stored = json.loads((rec.path / "eval" / "val.json").read_text())
    assert evaluate_run(rec.path, "val", device="cpu")["auc"] == pytest.approx(stored["auc"], abs=1e-12)


def test_cutout_switch_masks_six_training_features_in_half_the_rows(tiny_project, monkeypatch):
    seen = capture(monkeypatch)
    assert train.main(["--config", "configs/tiny.yaml", "experiment.name=cut",
                       "+train.augment.cutout={prob: 0.5, features: 6}"]) == 0
    _, batches = original_batches(tiny_project)
    manifest = json.loads((tiny_project / "data" / "processed" / "manifest.json").read_text())
    means = torch.tensor(manifest["train_feature_stats"]["mean"], dtype=torch.float32)
    rows = masked_rows = 0
    for x, b in zip(seen[0]["inputs"], batches):
        changed = x != b
        per_row = changed.sum(1)
        assert set(per_row.unique().tolist()) <= {0, 6}
        assert torch.equal(x[changed], means.expand_as(x)[changed])
        rows, masked_rows = rows + x.shape[0], masked_rows + int((per_row == 6).sum())
    assert abs(masked_rows / rows - 0.5) < 0.04  # 4800 rows: 5.5 binomial SDs
    (rec,) = runs(tiny_project, "cut")
    assert rec.events_named("augment")[0]["cutout"]["features"] == 6
    stored = json.loads((rec.path / "eval" / "val.json").read_text())
    assert evaluate_run(rec.path, "val", device="cpu")["auc"] == pytest.approx(stored["auc"], abs=1e-12)


BOTH = "+train.augment={symmetry: true, cutout: {prob: 0.5, features: 6}}"


def test_augmented_resume_is_bit_identical(tiny_project):
    assert train.main(["--config", "configs/tiny.yaml", "experiment.name=ref", BOTH]) == 0
    assert train.main(["--config", "configs/tiny.yaml", "experiment.name=cut", BOTH, "+runtime.max_hours=1e-12"]) == 3
    (cut,) = runs(tiny_project, "cut")
    assert cut.state == "interrupted" and 0 < cut.step < 24  # inside the first epoch
    assert train.main(["--config", "configs/tiny.yaml", "experiment.name=cut", BOTH]) == 0
    (ref,), (cut,) = runs(tiny_project, "ref"), runs(tiny_project, "cut")
    assert ref.config_hash == cut.config_hash and cut.status["resumes"] == 1
    a = torch.load(ref.path / "checkpoints" / "last.pt", weights_only=True)["model"]
    b = torch.load(cut.path / "checkpoints" / "last.pt", weights_only=True)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert [e["auc"] for e in ref.evals] == [e["auc"] for e in cut.evals]


def test_augmentation_changes_only_the_inputs(tiny_project, monkeypatch):
    # with dropout the global generator is drawn at every step: it must see the same draws with and without
    # augmentation, and the network must start from the same weights (the pairing by seed of the I002 screen)
    seen = capture(monkeypatch)
    assert train.main(["--config", "configs/tiny.yaml", "experiment.name=d0", "+model.dropout=0.1"]) == 0
    assert train.main(["--config", "configs/tiny.yaml", "experiment.name=d1", "+model.dropout=0.1", BOTH]) == 0
    w_off, w_on = seen[0]["weights"], seen[1]["weights"]
    assert all(torch.equal(w_off[k], w_on[k]) for k in w_off)
    (d0,), (d1,) = runs(tiny_project, "d0"), runs(tiny_project, "d1")
    r0 = torch.load(d0.path / "checkpoints" / "last.pt", weights_only=True)["rng"]
    r1 = torch.load(d1.path / "checkpoints" / "last.pt", weights_only=True)["rng"]
    assert torch.equal(r0["torch"], r1["torch"]) and r0["numpy"] == r1["numpy"]
    assert not any(torch.equal(a, b) for a, b in zip(seen[0]["inputs"], seen[1]["inputs"]))  # the inputs changed


def test_symmetry_needs_angle_columns_and_cutout_reads_the_manifest_means(tiny_project):
    cfg = load_config(tiny_project / "configs" / "tiny.yaml")
    x, _ = data.load_split({**cfg["data"], "features": "high"}, "train")
    with pytest.raises(ValueError, match="no azimuthal"):
        augment.build_augmenter({"symmetry": True}, torch.from_numpy(x), {**cfg["data"], "features": "high"}, 1)
    aug = augment.build_augmenter({"cutout": {"prob": 0.5, "features": 6}}, torch.from_numpy(x),
                                  {**cfg["data"], "features": "high"}, 1)
    manifest = json.loads((tiny_project / "data" / "processed" / "manifest.json").read_text())
    assert torch.equal(aug.cutout.means, torch.tensor(manifest["train_feature_stats"]["mean"][21:28],
                                                      dtype=torch.float32))


# ---------------------------------------------------------------- configs and queue of E017 and E018
CONTROL = REPO / "configs" / "modern" / "i002_control.yaml"
needs_control = pytest.mark.skipif(not CONTROL.is_file(), reason="configs/modern/i002_control.yaml not present")
ARMS = {  # file: (experiment.name, record, the keys it changes against the control besides experiment.name)
    "i002_symmetry.yaml": ("i002-symmetry", "E017-training-on-random-symmetry-copies-for-t",
                           {"train.augment.symmetry": True}),
    "i002_cutout.yaml": ("i002-cutout", "E018-cut-out-on-the-inputs-of-the-lr-4e-3-mod",
                         {"train.augment.cutout.prob": 0.5, "train.augment.cutout.features": 6}),
}


def cfg(rel: str) -> dict:
    return load_config(REPO / "configs" / rel)


@needs_control
@pytest.mark.parametrize("name", sorted(ARMS))
def test_augment_arm_differs_from_the_control_only_in_its_switch(name):
    exp, _, keys = ARMS[name]
    control, arm = cfg("modern/i002_control.yaml"), cfg(f"modern/{name}")
    assert set(diff_configs([control, arm], include_non_semantic=True)) == {"experiment.name", *keys}
    assert arm["experiment"]["name"] == exp
    for key, value in keys.items():
        got = get_path(arm, key)
        assert got == value and type(got) is type(value), key
    assert augment.parse_settings(get_path(control, "train.augment")) is None  # the control is not augmented
    assert augment.parse_settings(arm["train"]["augment"]) is not None


@needs_control
def test_q009_runs_the_two_arms_seed_by_seed_with_their_run_ids():
    queue = yaml.safe_load((REPO / "queue" / "q009-i002-augment.yaml").read_text())
    assert queue["name"] == "q009-i002-augment" and queue["estimated_hours"] > 0 and "q007" in queue["description"]
    order = [(Path(e["config"]).name, e["seeds"]) for e in queue["runs"]]
    assert order == [(f, [s]) for s in (1, 2, 3) for f in ("i002_symmetry.yaml", "i002_cutout.yaml")]
    for entry in queue["runs"]:
        exp, record, _ = ARMS[Path(entry["config"]).name]
        assert entry["record"] == record
        run_id = f"{exp}/{config_hash(load_config(REPO / entry['config']))}-s{entry['seeds'][0]}"
        assert run_id in entry["note"], (run_id, entry["note"])


def test_symmetry_check_ks_distance_is_the_two_sample_statistic():
    stats = pytest.importorskip("scipy.stats")
    spec = importlib.util.spec_from_file_location("i002_symmetry_check", REPO / "analysis" / "i002_symmetry_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rng = np.random.default_rng(3)
    for a, b in ((rng.normal(size=3000), rng.normal(0.05, 1, 2000)), (np.round(rng.uniform(size=999), 2),
                                                                       np.round(rng.uniform(size=999), 2))):
        assert mod.ks_distance(a, b) == pytest.approx(stats.ks_2samp(a, b).statistic, abs=1e-12)
    x = rng.uniform(size=500)
    assert mod.ks_distance(x, x) == 0.0
