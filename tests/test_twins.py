"""higgs.twins, I007's twin index: the validation rows with a byte-identical training row, the training rows with a
byte-identical validation row, and the halves of the validation rows (CPU; synthetic data with planted twins, and the
real data when data/processed is present).

The index must reproduce the definition of analysis/i007_duplicates.py (find_groups) and
analysis/e033_symmetry_average.py (row_hashes) exactly, read no row outside the protocol's training and validation
rows (a guard on the arrays fails the test if any other row is touched), stay relative to a training subset
(data.train_limit), keep its cache keyed by the data and the protocol, and split each stratum of label x twin status in
two halves with a fixed seed."""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from conftest import TWIN_COUNTS, TWIN_RANGES, twin_rows
from labmind.config import load_config
from labmind.metrics import roc_auc
from higgs import twins

REPO = Path(__file__).resolve().parents[1]
REAL = REPO / "data" / "processed"


def ranges_cfg(**extra) -> dict:
    return {"root": "data/processed", "protocol": "ranges", "features": "all",
            "ranges": {k: list(v) for k, v in TWIN_RANGES.items()}, **extra}


def brute_force(X: np.ndarray, train: slice, val: slice) -> tuple[np.ndarray, np.ndarray]:
    """(training twins per validation row, whether each training row has a validation twin), comparing every pair of
    rows byte by byte."""
    T = np.ascontiguousarray(X[train]).view(np.uint32)
    V = np.ascontiguousarray(X[val]).view(np.uint32)
    eq = (V[:, None, :] == T[None, :, :]).all(-1)
    return eq.sum(1), eq.any(0)


class RowGuard:
    """An array that lets only whole-row slices inside ``allowed`` through (each recorded) and fails the test on any
    other access: a test row read by the index would raise here."""

    def __init__(self, arr, allowed: list[tuple[int, int]]):
        self.arr, self.allowed, self.accessed = arr, allowed, []
        self.shape, self.ndim, self.dtype = arr.shape, arr.ndim, arr.dtype

    def __getitem__(self, key):
        rows = key[0] if isinstance(key, tuple) else key
        if not isinstance(rows, slice):
            raise AssertionError(f"the index read rows {rows!r} of the whole array, not a slice of its splits")
        start, stop, step = rows.indices(self.arr.shape[0])
        if step != 1 or not any(a <= start and stop <= b for a, b in self.allowed):
            raise AssertionError(f"the index read rows [{start}, {stop}) outside {self.allowed}")
        self.accessed.append((start, stop))
        return self.arr[key]

    def __len__(self):
        return self.arr.shape[0]


def guarded(monkeypatch, allowed) -> list[RowGuard]:
    guards: list[RowGuard] = []
    real = twins._open_arrays

    def open_arrays(root):
        X, y = real(root)
        guards[:] = [RowGuard(X, allowed), RowGuard(y, allowed)]
        return guards[0], guards[1]

    monkeypatch.setattr(twins, "_open_arrays", open_arrays)
    return guards


def _analysis(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "analysis" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- the definition
def test_row_hashes_are_those_of_the_e033_analysis():
    e033 = _analysis("e033_symmetry_average")
    A = np.random.default_rng(1).normal(size=(5000, 28)).astype(np.float32)
    A[7] = -0.0  # zeros of both signs, a NaN, an infinity: bytes, not values
    A[8] = 0.0
    A[9, 3], A[10, 4] = np.nan, np.inf
    assert np.array_equal(twins.row_hashes(A), e033.row_hashes(A))
    assert twins.row_hashes(A[7:8])[0] != twins.row_hashes(A[8:9])[0]


def test_planted_twins_are_found_exactly(twin_project):
    idx = twins.load_index(ranges_cfg(), cache=False)
    X = np.load(twin_project / "data" / "processed" / "X.npy")
    counts, train_has = brute_force(X, slice(*TWIN_RANGES["train"]), slice(*TWIN_RANGES["val"]))
    assert np.array_equal(idx.val_twins, counts) and np.array_equal(idx.train_has_val_twin, train_has)
    assert {k: idx.meta[k] for k in TWIN_COUNTS} == TWIN_COUNTS
    assert idx.n_val == 400 and idx.n_train == 1200 and idx.val_twins.dtype == np.uint16
    # the roles of the fixture: the near-duplicate (one ulp) and the rows copied into the test split are not twins
    _, _, roles = twin_rows()
    v0 = TWIN_RANGES["val"][0]
    for t, v in roles["near"]:
        assert not idx.val_has_twin[v - v0] and not idx.train_has_val_twin[t]
    for src, _ in roles["test"]:
        assert not (idx.train_has_val_twin[src] if src < v0 else idx.val_has_twin[src - v0])
    for ta, tb, v in roles["ttv"]:
        assert idx.val_twins[v - v0] == 2 and idx.train_has_val_twin[[ta, tb]].all()


def test_the_index_is_find_groups_of_the_i007_analysis(twin_project):
    # the analysis groups all visible rows ([0, 1600) here) and reads the validation members of groups with a training
    # member; the index must give the same rows on both sides
    dup = _analysis("i007_duplicates")
    X = np.load(twin_project / "data" / "processed" / "X.npy")
    t_end, visible = TWIN_RANGES["train"][1], TWIN_RANGES["val"][1]
    G = dup.find_groups(X[:visible], chunk=333)
    m = G.members
    has_t, has_v = ((m >= 0) & (m < t_end)).any(1), (m >= t_end).any(1)
    val_mask, train_mask = np.zeros(visible - t_end, dtype=bool), np.zeros(t_end, dtype=bool)
    for col in range(3):
        r = m[:, col]
        val_mask[r[(r >= t_end) & has_t] - t_end] = True
        train_mask[r[(r >= 0) & (r < t_end) & has_v]] = True
    idx = twins.load_index(ranges_cfg(), cache=False)
    assert np.array_equal(idx.val_has_twin, val_mask) and np.array_equal(idx.train_has_val_twin, train_mask)
    assert G.collisions == 0 and val_mask.sum() == TWIN_COUNTS["val_with_twin"]


def test_hash_collisions_are_settled_on_the_bytes(twin_project, monkeypatch):
    honest = twins.load_index(ranges_cfg(), cache=False)
    # a hash with 3 values: nearly every pair of rows collides, and only the byte comparison tells twins apart
    monkeypatch.setattr(twins, "row_hashes",
                        lambda A: (np.ascontiguousarray(A, dtype=np.float32).view(np.uint32)[:, 0] % 3)
                        .astype(np.uint64))
    weak = twins.load_index(ranges_cfg(), cache=False)
    assert np.array_equal(weak.val_twins, honest.val_twins)
    assert np.array_equal(weak.train_twin_rows, honest.train_twin_rows) and np.array_equal(weak.half, honest.half)
    assert weak.meta["hash_collisions"] > 100_000 and honest.meta["hash_collisions"] == 0


def test_bytes_not_values_make_a_twin():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(10, 28)).astype(np.float32)
    y = np.zeros(10, dtype=np.uint8)
    X[6], X[7], X[8] = X[0], X[1], X[2]  # rows 6-9 validate against 0-5
    X[0, 5], X[6, 5] = 0.0, -0.0  # equal values, different bytes: not a twin
    X[1, 2] = X[7, 2] = np.float32(np.nan)  # NaN != NaN as values, the same bytes: a twin
    out = twins.build(X, y, slice(0, 6), slice(6, 10))
    assert out["val_twins"].tolist() == [0, 1, 1, 0] and out["train_twin_rows"].tolist() == [1, 2]


# ---------------------------------------------------------------- rows read
def test_no_row_outside_the_training_and_validation_rows_is_read(twin_project, monkeypatch):
    (t0, t1), (v0, v1) = TWIN_RANGES["train"], TWIN_RANGES["val"]
    guards = guarded(monkeypatch, [(t0, t1), (v0, v1)])
    idx = twins.load_index(ranges_cfg(), cache=False)
    assert idx.meta["val_with_twin"] == TWIN_COUNTS["val_with_twin"]
    assert sorted(set(guards[0].accessed)) == [(t0, t1), (v0, v1)]  # sliced once each, then only the slices are read
    assert sorted(set(guards[1].accessed)) == [(t0, t1), (v0, v1)]
    # the guard bites: an index over the test rows' range would be refused
    bad = guarded(monkeypatch, [(t0, t1)])
    with pytest.raises(AssertionError, match="outside"):
        twins.load_index(ranges_cfg(), cache=False)
    assert bad[0].accessed == [(t0, t1)]


@pytest.mark.parametrize("ranges,match", [
    ({"train": [0, 1700], "val": [1700, 1800], "test": [1600, 2000]}, "overlap the test rows"),
    ({"train": [0, 1200], "val": [1500, 1700], "test": [1600, 2000]}, "overlap the test rows"),
    ({"train": [0, 1300], "val": [1200, 1600], "test": [1600, 2000]}, "overlap the validation rows"),
])
def test_overlapping_ranges_are_refused(twin_project, ranges, match):
    with pytest.raises(ValueError, match=match):
        twins.load_index({**ranges_cfg(), "ranges": ranges}, cache=False)


def test_the_hackathon_protocol_is_refused():
    with pytest.raises(ValueError, match="contiguous"):
        twins.protocol_rows({"protocol": "hackathon"}, 11_000_000)


def test_the_paper_protocols_rows():
    train, val, test = twins.protocol_rows({"protocol": "paper"}, 11_000_000)
    assert (train, val, test) == (slice(0, 10_000_000), slice(10_000_000, 10_500_000), slice(10_500_000, 11_000_000))
    train, val, _ = twins.protocol_rows({"protocol": "paper", "train_limit": 2_600_000, "val_limit": 100_000},
                                        11_000_000)
    assert (train, val) == (slice(0, 2_600_000), slice(10_000_000, 10_100_000))  # the screen protocol's subset


def test_a_training_subset_defines_its_own_twins(twin_project):
    X = np.load(twin_project / "data" / "processed" / "X.npy")
    idx = twins.load_index(ranges_cfg(train_limit=600), cache=False)
    counts, train_has = brute_force(X, slice(0, 600), slice(*TWIN_RANGES["val"]))
    assert np.array_equal(idx.val_twins, counts) and np.array_equal(idx.train_has_val_twin, train_has)
    full = twins.load_index(ranges_cfg(), cache=False)
    assert 0 < idx.meta["val_with_twin"] < full.meta["val_with_twin"] and idx.n_train == 600
    # a validation limit keeps the first rows, and their twins
    lim = twins.load_index(ranges_cfg(val_limit=150), cache=False)
    assert np.array_equal(lim.val_twins, full.val_twins[:150])


# ---------------------------------------------------------------- halves
def test_halves_split_every_stratum_in_two_with_a_fixed_seed(twin_project):
    idx = twins.load_index(ranges_cfg(), cache=False)
    yv = np.load(twin_project / "data" / "processed" / "y.npy")[slice(*TWIN_RANGES["val"])]
    assert idx.half.dtype == np.int8 and set(np.unique(idx.half)) == {0, 1}
    strata = idx.meta["halves"]["strata"]
    for label in (0, 1):
        for twin in (0, 1):
            rows = (yv == label) & (idx.val_has_twin == bool(twin))
            a, b = int(((idx.half == 0) & rows).sum()), int(((idx.half == 1) & rows).sum())
            assert (a, b) == (rows.sum() // 2, rows.sum() - rows.sum() // 2)
            assert strata[f"label{label}_twin{twin}"] == {"rows": int(rows.sum()), "a": a, "b": b}
            if rows.sum():  # the stratum's own generator, as documented
                sel = np.nonzero(rows)[0]
                perm = np.random.default_rng([twins.HALVES_SEED, label, twin]).permutation(sel.size)
                assert np.array_equal(np.sort(sel[perm[: sel.size // 2]]), np.nonzero((idx.half == 0) & rows)[0])
    assert idx.meta["halves_seed"] == twins.HALVES_SEED == 20261218
    assert np.array_equal(idx.half, twins.load_index(ranges_cfg(), cache=False).half)  # the same every time
    other, _ = twins._halves(yv, idx.val_has_twin, seed=1)
    assert not np.array_equal(other, idx.half)


def test_readouts_are_the_auc_on_their_rows(twin_project):
    idx = twins.load_index(ranges_cfg(), cache=False)
    yv = np.load(twin_project / "data" / "processed" / "y.npy")[slice(*TWIN_RANGES["val"])].astype(np.float32)
    s = np.random.default_rng(0).random(yv.size) + 0.3 * yv
    s[idx.val_has_twin] += 0.5  # the twins (backgrounds) score high: auc_nodup differs from the AUC on all rows
    got = idx.readouts(yv, s, "auc_ema1")
    a, nod = idx.half == 0, ~idx.val_has_twin
    want = {"auc_ema1_nodup": roc_auc(yv[nod], s[nod]), "auc_ema1_half_a": roc_auc(yv[a], s[a]),
            "auc_ema1_half_b": roc_auc(yv[~a], s[~a]), "auc_ema1_nodup_half_a": roc_auc(yv[nod & a], s[nod & a]),
            "auc_ema1_nodup_half_b": roc_auc(yv[nod & ~a], s[nod & ~a])}
    assert got == want and got["auc_ema1_nodup"] > roc_auc(yv, s) + 0.01
    assert idx.val_fields(yv, s) == {"auc_nodup": want["auc_ema1_nodup"], "n_nodup": 360}
    with pytest.raises(ValueError, match="validation rows"):
        idx.readouts(yv[:-1], s[:-1])


def test_drop_setting():
    assert twins.drop_setting({}) is False and twins.drop_setting({"drop_val_twins": True}) is True
    for bad in (False, None, "true", 1):
        with pytest.raises(ValueError, match="true or absent"):
            twins.drop_setting({"drop_val_twins": bad})


# ---------------------------------------------------------------- the cache
def test_the_cache_is_keyed_by_the_data_and_the_protocol(twin_project, monkeypatch):
    cfg = ranges_cfg()
    first = twins.load_index(cfg)
    assert first.built and first.file.is_file() and first.file.parent == Path("data/processed/twins")
    assert first.file.name == f"twins-ranges-{first.key[:12]}.npz"
    assert not list(first.file.parent.glob("*.tmp")) and not list(first.file.parent.glob(".*"))  # written atomically
    umask = os.umask(0)
    os.umask(umask)
    assert first.file.stat().st_mode & 0o777 == 0o666 & ~umask  # as open() makes it, not mkstemp's 0600

    def no_build(*a, **k):
        raise AssertionError("rebuilt although the cache matches")
    with monkeypatch.context() as mp:
        mp.setattr(twins, "build", no_build)
        again = twins.load_index(cfg)
    assert not again.built and again.key == first.key and again.meta == first.meta
    assert np.array_equal(again.val_twins, first.val_twins) and np.array_equal(again.half, first.half)
    assert np.array_equal(again.train_twin_rows, first.train_twin_rows)
    # another protocol (a training subset) gets its own file
    sub = twins.load_index(ranges_cfg(train_limit=600))
    assert sub.built and sub.file != first.file and sub.key != first.key
    # the data re-prepared: the manifest changes, so the key and the file
    manifest = twin_project / "data" / "processed" / "manifest.json"
    m = json.loads(manifest.read_text())
    m["prepared_at"] = "2027-01-01T00:00:00Z"
    manifest.write_text(json.dumps(m))
    new = twins.load_index(cfg)
    assert new.built and new.key != first.key and new.meta["manifest_sha256"] != first.meta["manifest_sha256"]
    # a damaged file with the right name is rebuilt, not read
    new.file.write_bytes(b"not an npz")
    fixed = twins.load_index(cfg)
    assert fixed.built and np.array_equal(fixed.val_twins, first.val_twins)
    assert twins.load_index(cfg, cache=False).file is None


def test_a_cache_file_with_another_key_is_not_read(twin_project):
    first = twins.load_index(ranges_cfg())
    with np.load(first.file) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays.pop("meta")))
    meta["halves_seed"] = 1
    arrays["half"] = 1 - arrays["half"]
    np.savez_compressed(first.file, **arrays, meta=np.array(json.dumps(meta)))
    again = twins.load_index(ranges_cfg())
    assert again.built and np.array_equal(again.half, first.half)


# ---------------------------------------------------------------- the real data
@pytest.mark.skipif(not (REAL / "X.npy").is_file(), reason="data/processed is not prepared here")
def test_the_paper_protocols_twins_on_the_real_data(monkeypatch):
    # I007, Symptom: 22,837 validation rows with a training twin (22,373 with one, 464 with two), 477,163 without,
    # 23,276 training rows with a validation twin; read through a guard that refuses the test rows [10.5M, 11M)
    cfg = load_config(REPO / "configs" / "modern" / "i006_control.yaml", [])["data"]
    cfg = {**cfg, "root": str(REAL)}
    guards = guarded(monkeypatch, [(0, 10_000_000), (10_000_000, 10_500_000)])
    t0 = time.perf_counter()
    idx = twins.load_index(cfg, cache=False)
    seconds = time.perf_counter() - t0
    c = idx.meta
    assert (c["val"], c["val_with_twin"], c["val_twin_counts"], c["val_without_twin"]) == (
        500_000, 22_837, {"1": 22_373, "2": 464}, 477_163)
    assert (c["train"], c["train_with_val_twin"], c["hash_collisions"], c["label_mismatches"],
            c["val_twins_positive"]) == (10_000_000, 23_276, 0, 0, 0)
    assert all(a < 10_500_000 and b <= 10_500_000 for a, b in guards[0].accessed + guards[1].accessed)
    for s in c["halves"]["strata"].values():
        assert s["a"] + s["b"] == s["rows"] and 0 <= s["b"] - s["a"] <= 1
    assert c["halves"]["a_nodup"] + c["halves"]["b_nodup"] == 477_163
    # what analysis/i007_screen_readout.py requires of every run's twin_index event (E042-E044)
    spec = importlib.util.spec_from_file_location("i007_screen_readout_for_twins", REPO / "analysis" /
                                                  "i007_screen_readout.py")
    readout = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = readout  # its dataclasses look their module up
    spec.loader.exec_module(readout)
    assert {k: c[k] for k in readout.REAL_COUNTS} == readout.REAL_COUNTS
    assert {k: c["halves"][k] for k in readout.REAL_HALVES} == readout.REAL_HALVES
    assert (c["train_rows"], c["val_rows"], c["halves_seed"]) == ([0, readout.TRAIN_END],
                                                                  [readout.TRAIN_END, readout.VISIBLE],
                                                                  readout.HALVES_SEED)
    print(f"twin index of the paper protocol built in {seconds:.1f} s")
