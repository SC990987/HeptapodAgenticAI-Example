"""I007: the byte-identical training twins of the validation rows (the twin index), and the readouts that use it.

UCI HIGGS repeats some background events verbatim (issue I007): 22,837 of the 500,000 validation rows of the paper
protocol are byte-identical to a training row (22,373 to one, 464 to two), and 23,276 training rows are byte-identical
to a validation row. The validation AUC on the rows without a training twin is I007's issue metric, ``auc_nodup``.

Definition, as ``analysis/i007_duplicates.py`` (``find_groups``) and ``analysis/e033_symmetry_average.py``
(``row_hashes``): a twin of a validation row is a training row whose 28 float32 features are byte-identical to it. Each
row's 112 bytes (14 uint64 words) get a 64-bit FNV-1a-style hash (:func:`row_hashes`, the same constants), and every
hash match is then compared byte by byte (uint32 views: -0.0 and 0.0 differ, a NaN equals its own bit pattern). A hash
match whose bytes differ is a collision, counted and not a twin. Labels are not part of the hash; the index counts the
twins whose labels differ (none in HIGGS, where every twin is a background). All 28 columns are compared whatever
``data.features`` selects: a twin is the same event.

Rows read: only the protocol's training and validation rows (``data.protocol`` paper or ranges, with
``data.train_limit`` and ``data.val_limit`` applied, as :func:`higgs.data.split_rows` gives them). ``X.npy`` and
``y.npy`` are memory-mapped and sliced to those two row ranges before anything is read (:func:`build` indexes the
arrays only with those two slices; tests/test_twins.py fails if any other row is touched). A ranges protocol whose
training or validation rows overlap its test rows (or each other) is refused, and so is the hackathon protocol, whose
index arrays interleave the test rows with the others.

The training rows that define the index are the rows the protocol makes available for training, before
``data.drop_val_twins`` (train.py): a run that drops them and its control are read on the same validation rows. With
``data.train_limit`` the index is relative to that subset (a validation row whose only twins lie past the limit has no
twin).

The index (:class:`TwinIndex`):

* ``val_twins``: per validation row, the number of its training twins (0, 1, 2, ...); ``val_has_twin`` is ``> 0``;
* ``train_has_val_twin``: per training row, whether a validation row is byte-identical to it;
* ``half``: per validation row, 0 (half A) or 1 (half B). Each stratum of label (0, 1) x twin status (without, with)
  is split in two at random: its rows in file order, permuted by ``numpy.random.default_rng([HALVES_SEED, label,
  twin])``, the first ``size // 2`` of the permutation in half A and the rest in half B (half B gets the odd row). A
  stratum's halves therefore do not depend on the other strata. E044 (I007's F2) selects an epoch on one half and reads
  it on the other.

Readouts (:meth:`TwinIndex.readouts`): the AUC (labmind's, on the CPU) of given validation scores on the rows without
a twin (``<prefix>_nodup``), on each half (``<prefix>_half_a``, ``<prefix>_half_b``) and on each half without twins
(``<prefix>_nodup_half_a``, ``<prefix>_nodup_half_b``); train.py logs them with prefix ``auc`` for the live weights
and ``auc_<ema>`` for the weight EMAs, and higgs.evaluate writes ``auc_nodup`` and ``n_nodup`` (:meth:`val_fields`).

Cache: ``<data.root>/twins/twins-<protocol>-<key>.npz`` (the twin rows, the counts, the halves and a JSON
description), keyed by the sha256 of ``manifest.json``, the number of rows of ``X.npy``, the two row ranges, the
halves' seed and :data:`INDEX_VERSION`. It is written atomically (a temporary file in the same folder, then
``os.replace``) with the mode ``open()`` would give it (0644 under the usual umask), read back only if its stored key
matches, and rebuilt otherwise (a re-prepared dataset changes the manifest, so its index is rebuilt). Building reads the training rows once (about 1.1 GB for the paper protocol).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from labmind.metrics import roc_auc

from higgs.data import PAPER_RANGES, split_rows

INDEX_VERSION = 1  # bump when the definition or the stored arrays change (old cache files are then rebuilt)
HALVES_SEED = 20261218  # numpy default_rng([HALVES_SEED, label, twin]) per stratum (fixed for every run and seed)
PROTOCOLS = ("paper", "ranges")  # contiguous row ranges; the hackathon split interleaves the test rows
FNV_OFFSET, FNV_PRIME = 0xCBF29CE484222325, 0x100000001B3
CHUNK_ROWS = 500_000
READOUTS = ("nodup", "half_a", "half_b", "nodup_half_a", "nodup_half_b")  # the suffixes of the logged AUCs


def row_hashes(A: np.ndarray) -> np.ndarray:
    """64-bit FNV-1a-style hash of each float32 row's bytes (28 columns = 14 uint64 words); the function of
    ``analysis/e033_symmetry_average.py``, constants and word order included."""
    w = np.ascontiguousarray(A, dtype=np.float32).view(np.uint64)
    h = np.full(w.shape[0], FNV_OFFSET, dtype=np.uint64)
    for j in range(w.shape[1]):
        h ^= w[:, j]
        h *= np.uint64(FNV_PRIME)
    return h


# ---------------------------------------------------------------- the protocol's rows
def protocol_rows(cfg_data: dict, n_rows: int) -> tuple[slice, slice, slice | None]:
    """``(train, val, test)`` row ranges of a contiguous protocol: training and validation with their limits applied
    (:func:`higgs.data.split_rows`), test without (the whole test range is kept out of reach; None if a ranges protocol
    has none). Refuses other protocols, and ranges that overlap."""
    protocol = cfg_data.get("protocol", "paper")
    if protocol not in PROTOCOLS:
        raise ValueError(f"I007's twin index needs contiguous training and validation rows (data.protocol paper or "
                         f"ranges); data.protocol {protocol!r} interleaves the test rows with them, so "
                         "runtime.twin_readouts, data.drop_val_twins and auc_nodup are not defined for it")
    train, val = split_rows(cfg_data, "train", n_rows), split_rows(cfg_data, "val", n_rows)
    ranges = PAPER_RANGES if protocol == "paper" else {k: tuple(v) for k, v in cfg_data["ranges"].items()}
    test = slice(*ranges["test"]) if "test" in ranges else None

    def overlap(a: slice, b: slice) -> bool:
        return a.start < b.stop and b.start < a.stop

    if train.stop <= train.start or val.stop <= val.start:
        raise ValueError(f"I007's twin index: empty training or validation rows ({train}, {val})")
    if overlap(train, val):
        raise ValueError(f"I007's twin index: the training rows [{train.start}, {train.stop}) overlap the validation "
                         f"rows [{val.start}, {val.stop})")
    if test is not None and (overlap(train, test) or overlap(val, test)):
        raise ValueError(f"I007's twin index reads no test row: the training rows [{train.start}, {train.stop}) or "
                         f"the validation rows [{val.start}, {val.stop}) overlap the test rows [{test.start}, "
                         f"{test.stop})")
    return train, val, test


def drop_setting(cfg_data: dict) -> bool:
    """``data.drop_val_twins``: absent is off; ``true`` drops the training rows that have a validation twin (I007, F3).
    The key enters the run id, so any other value (false or null among them) is refused: leave it out to train on every
    row, and the run keeps the run id of the configuration without it."""
    if "drop_val_twins" not in cfg_data:
        return False
    value = cfg_data["drop_val_twins"]
    if value is not True:
        raise ValueError(f"data.drop_val_twins must be true or absent, not {value!r}: the key enters the run id, so "
                         "an explicit false would give the training of the configuration without it a new run id; "
                         "leave it out to train on every row")
    return True


# ---------------------------------------------------------------- the index
@dataclass
class TwinIndex:
    val_twins: np.ndarray  # uint16 per validation row: its number of training twins
    train_twin_rows: np.ndarray  # int64, ascending: the training rows (0-based in the training rows) with a val twin
    half: np.ndarray  # int8 per validation row: 0 half A, 1 half B
    n_train: int
    meta: dict[str, Any]  # the key's fields and the counts (describe)
    file: Path | None = None
    built: bool = False
    seconds: float = 0.0
    _masks: dict[str, np.ndarray] | None = field(default=None, repr=False)

    @property
    def n_val(self) -> int:
        return int(self.val_twins.size)

    @property
    def val_has_twin(self) -> np.ndarray:
        return self.val_twins > 0

    @property
    def train_has_val_twin(self) -> np.ndarray:
        mask = np.zeros(self.n_train, dtype=bool)
        mask[self.train_twin_rows] = True
        return mask

    @property
    def key(self) -> str:
        return self.meta["key"]

    @property
    def masks(self) -> dict[str, np.ndarray]:
        """The validation rows of each readout (:data:`READOUTS`), boolean."""
        if self._masks is None:
            nodup, a = ~self.val_has_twin, self.half == 0
            b = ~a
            self._masks = {"nodup": nodup, "half_a": a, "half_b": b, "nodup_half_a": nodup & a,
                           "nodup_half_b": nodup & b}
        return self._masks

    def readouts(self, y: np.ndarray, scores: np.ndarray, prefix: str = "auc") -> dict[str, float]:
        """``{<prefix>_nodup, <prefix>_half_a, <prefix>_half_b, <prefix>_nodup_half_a, <prefix>_nodup_half_b}``: the
        AUC of ``scores`` (one per validation row, in file order) on each set of rows. Reads the scores only."""
        y, scores = np.asarray(y), np.asarray(scores)
        if y.shape != (self.n_val,) or scores.shape != (self.n_val,):
            raise ValueError(f"twin readouts: {y.shape} labels and {scores.shape} scores for {self.n_val:,} validation "
                             "rows")
        return {f"{prefix}_{name}": roc_auc(y[m], scores[m]) for name, m in self.masks.items()}

    def val_fields(self, y: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
        """What an evaluation on the validation split records: ``auc_nodup`` and its row count ``n_nodup``."""
        m = self.masks["nodup"]
        y, scores = np.asarray(y), np.asarray(scores)
        if y.shape != (self.n_val,) or scores.shape != (self.n_val,):
            raise ValueError(f"auc_nodup: {y.shape} labels and {scores.shape} scores for {self.n_val:,} validation rows")
        return {"auc_nodup": roc_auc(y[m], scores[m]), "n_nodup": int(m.sum())}

    def state_entry(self) -> dict[str, Any]:
        """What a run's checkpointed state records while the readouts are on: the rows they are read on."""
        return {"key": self.key, "val_without_twin": self.meta["val_without_twin"],
                "halves_seed": self.meta["halves_seed"]}

    def describe(self) -> dict[str, Any]:
        """The counts, the rows and the key (the ``twin_index`` event and ``summary.json`` ``twins``)."""
        return {**self.meta, "file": None if self.file is None else str(self.file), "built": self.built,
                "seconds": round(self.seconds, 2)}


def _halves(yv: np.ndarray, has_twin: np.ndarray, seed: int = HALVES_SEED) -> tuple[np.ndarray, dict[str, Any]]:
    half = np.ones(yv.size, dtype=np.int8)
    strata = {}
    for label in (0, 1):
        for twin in (0, 1):
            rows = np.nonzero((yv == label) & (has_twin == bool(twin)))[0]
            perm = np.random.default_rng([seed, label, twin]).permutation(rows.size)
            half[rows[perm[: rows.size // 2]]] = 0
            strata[f"label{label}_twin{twin}"] = {"rows": int(rows.size), "a": int(rows.size // 2),
                                                  "b": int(rows.size - rows.size // 2)}
    return half, strata


def build(X, y, train: slice, val: slice, *, chunk: int = CHUNK_ROWS,
          log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """The index's arrays and counts from the arrays ``X`` (rows x 28 float32) and ``y`` (labels), read through the
    two slices ``X[train]``, ``X[val]``, ``y[train]``, ``y[val]`` only (memory-mapped arrays are not read before);
    every later read goes through these views."""
    XT, XV = X[train], X[val]  # memmap views: nothing is read yet, and nothing outside these rows ever is
    yT, yV = y[train], y[val]
    n_train, n_val = int(XT.shape[0]), int(XV.shape[0])
    t0 = time.perf_counter()
    ht = np.empty(n_train, dtype=np.uint64)
    for i in range(0, n_train, chunk):
        ht[i:i + chunk] = row_hashes(np.asarray(XT[i:i + chunk]))
    xv = np.asarray(XV)
    hv = row_hashes(xv)
    yv = np.asarray(yV).astype(np.int64)
    if log:
        log(f"[higgs] twin index: hashed {n_train:,} training and {n_val:,} validation rows "
            f"({time.perf_counter() - t0:.1f} s)")
    order = np.argsort(ht, kind="stable")
    hs = ht[order]
    lo, hi = np.searchsorted(hs, hv, side="left"), np.searchsorted(hs, hv, side="right")
    cand = np.nonzero(hi > lo)[0]  # validation rows with a hash match among the training rows
    counts = (hi - lo)[cand]
    vi = np.repeat(cand, counts)  # every (validation row, training row) pair with equal hashes
    starts = np.repeat(lo[cand], counts)
    offsets = np.arange(vi.size) - np.repeat(np.cumsum(counts) - counts, counts)
    tj = order[starts + offsets]
    by_row = np.argsort(tj, kind="stable")  # read the training rows in file order
    vi, tj = vi[by_row], tj[by_row]
    same = np.ones(vi.size, dtype=bool)
    for s in range(0, vi.size, 200_000):  # byte by byte
        a = np.ascontiguousarray(xv[vi[s:s + 200_000]], dtype=np.float32).view(np.uint32)
        b = np.ascontiguousarray(np.asarray(XT[tj[s:s + 200_000]]), dtype=np.float32).view(np.uint32)
        same[s:s + 200_000] = np.all(a == b, axis=1)
    vi_t, tj_t = vi[same], tj[same]
    val_twins = np.bincount(vi_t, minlength=n_val)
    if val_twins.max(initial=0) > np.iinfo(np.uint16).max:
        raise ValueError("a validation row with more than 65,535 training twins")
    train_rows = np.unique(tj_t)
    yt = np.asarray(yT[train_rows]).astype(np.int64) if train_rows.size else np.zeros(0, dtype=np.int64)
    label_of = dict(zip(train_rows.tolist(), yt.tolist()))
    mismatches = int(sum(label_of[t] != yv[v] for v, t in zip(vi_t.tolist(), tj_t.tolist())))
    has_twin = val_twins > 0
    half, strata = _halves(yv, has_twin)
    hist = np.bincount(val_twins[has_twin]) if has_twin.any() else np.zeros(1, dtype=np.int64)
    out = {"val_twins": val_twins.astype(np.uint16), "train_twin_rows": train_rows.astype(np.int64),
           "half": half, "n_train": n_train,
           "counts": {"val": n_val, "val_with_twin": int(has_twin.sum()),
                      "val_twin_counts": {str(k): int(v) for k, v in enumerate(hist) if k > 0 and v},
                      "val_without_twin": int((~has_twin).sum()), "train": n_train,
                      "train_with_val_twin": int(train_rows.size), "hash_collisions": int((~same).sum()),
                      "label_mismatches": mismatches, "val_twins_positive": int((yv[has_twin] == 1).sum()),
                      "halves": {"a": int((half == 0).sum()), "b": int((half == 1).sum()),
                                 "a_nodup": int(((half == 0) & ~has_twin).sum()),
                                 "b_nodup": int(((half == 1) & ~has_twin).sum()), "strata": strata}}}
    if log:
        c = out["counts"]
        log(f"[higgs] twin index: {c['val_with_twin']:,} of {n_val:,} validation rows have a training twin "
            f"({', '.join(f'{v:,} with {k}' for k, v in c['val_twin_counts'].items()) or 'none'}), "
            f"{c['train_with_val_twin']:,} of {n_train:,} training rows a validation twin; "
            f"{c['hash_collisions']} hash collisions ({time.perf_counter() - t0:.1f} s)")
    return out


# ---------------------------------------------------------------- loading, with the cache
def _open_arrays(root: Path) -> tuple[Any, Any]:
    """``X.npy`` and ``y.npy`` memory-mapped (nothing is read here)."""
    if not (root / "X.npy").is_file():
        raise FileNotFoundError(f"{root}/X.npy not found; run `python -m higgs.data prepare` first")
    return np.load(root / "X.npy", mmap_mode="r"), np.load(root / "y.npy", mmap_mode="r")


def index_spec(cfg_data: dict, n_rows: int, root: Path) -> dict[str, Any]:
    """The fields that key an index: the data's manifest, the row count, the protocol's rows, the halves' seed."""
    manifest = root / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"{manifest} not found; run `python -m higgs.data prepare` first")
    train, val, test = protocol_rows(cfg_data, n_rows)
    spec = {"version": INDEX_VERSION, "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "file_rows": int(n_rows), "protocol": cfg_data.get("protocol", "paper"),
            "train_rows": [train.start, train.stop], "val_rows": [val.start, val.stop],
            "test_rows": None if test is None else [test.start, test.stop], "halves_seed": HALVES_SEED}
    spec["key"] = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
    return spec


def _read_cache(path: Path, spec: dict[str, Any]) -> TwinIndex | None:
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            arrays = {k: z[k] for k in ("val_twins", "train_twin_rows", "half")}
    except (OSError, KeyError, ValueError):
        return None
    if any(meta.get(k) != v for k, v in spec.items()):
        return None
    n_val = spec["val_rows"][1] - spec["val_rows"][0]
    n_train = spec["train_rows"][1] - spec["train_rows"][0]
    if arrays["val_twins"].shape != (n_val,) or arrays["half"].shape != (n_val,):
        return None
    rows = arrays["train_twin_rows"]
    if rows.size and (rows.min() < 0 or rows.max() >= n_train):
        return None
    return TwinIndex(arrays["val_twins"].astype(np.uint16), rows.astype(np.int64), arrays["half"].astype(np.int8),
                     n_train, meta, file=path)


def _write_cache(path: Path, idx: TwinIndex) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez_compressed(fh, val_twins=idx.val_twins, train_twin_rows=idx.train_twin_rows, half=idx.half,
                                meta=np.array(json.dumps(idx.meta, sort_keys=True)))
            fh.flush()
            os.fsync(fh.fileno())
        # mkstemp creates the file 0600: give it the mode open() would (0644 under the usual umask), so that whoever
        # can read the data folder can read its index too (a shared data folder on a cluster)
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp, 0o666 & ~umask)
        os.replace(tmp, path)  # atomic: a reader sees the old file or the new one, never a part
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load_index(cfg_data: dict, *, cache: bool | str | Path = True,
               log: Callable[[str], None] | None = None) -> TwinIndex:
    """The twin index of ``cfg_data``'s protocol (``data.root``, protocol, ranges, limits): read from the cache if its
    key matches, else built and (unless ``cache`` is False) written there; ``cache`` may also name the folder."""
    root = Path(cfg_data.get("root", "data/processed"))
    X, y = _open_arrays(root)
    if X.ndim != 2 or X.shape[1] != 28 or y.shape[0] != X.shape[0]:
        raise ValueError(f"{root}: X.npy {X.shape} and y.npy {y.shape} are not the 28-feature HIGGS arrays")
    spec = index_spec(cfg_data, int(X.shape[0]), root)
    folder = None if cache is False else (root / "twins" if cache is True else Path(cache))
    path = None if folder is None else folder / f"twins-{spec['protocol']}-{spec['key'][:12]}.npz"
    if path is not None and path.is_file():
        idx = _read_cache(path, spec)
        if idx is not None:
            return idx
        if log:
            log(f"[higgs] twin index: {path} does not match its key; rebuilding it")
    t0 = time.perf_counter()
    train, val = slice(*spec["train_rows"]), slice(*spec["val_rows"])
    out = build(X, y, train, val, log=log)
    idx = TwinIndex(out["val_twins"], out["train_twin_rows"], out["half"], out["n_train"],
                    {**spec, **out["counts"]}, file=path, built=True, seconds=time.perf_counter() - t0)
    if path is not None:
        _write_cache(path, idx)
        if log:
            log(f"[higgs] twin index written to {path}")
    return idx
