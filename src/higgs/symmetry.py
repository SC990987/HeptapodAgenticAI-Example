"""Collider symmetries of the HIGGS inputs: an 8-element group acting on the angle columns, labels unchanged.

Columns, from the feature names in ``higgs.data.FEATURE_NAMES`` (the schema of the prepared arrays and of
``manifest.json``): six azimuthal angles (``*_phi``: lepton, missing energy, jets 1-4) and five pseudorapidities
(``*_eta``: lepton, jets 1-4). The other 17 columns (transverse momenta, the missing-energy magnitude, b-tags, the seven
masses) are invariant and never change.

The physics of an event does not change under a common rotation of all azimuthal angles about the beam, under a
reflection of the azimuthal angles, or under reversing the beam direction (pseudorapidities negated). Three
generators, which commute and are each their own inverse, give the group:

* ``ROTATE`` (bit 0): rotation by pi, every azimuthal value shifted by its column's half-period with wrap-around
  inside the column's range;
* ``REFLECT_AZIMUTH`` (bit 1): every azimuthal value reflected about its column's centre;
* ``REFLECT_ETA`` (bit 2): every pseudorapidity reflected about its column's centre.

Element ``k`` (0-7) applies the generators whose bits are set in ``k``; 0 is the identity, and elements compose as
``k1 ^ k2`` (modulo the period, and up to float32 rounding).

Units. The UCI data rescale each angle column on its own, x = (angle - m) / s, not by one common factor. Over the
training rows [0, 10M) (``analysis/i002_symmetry_check.py``) the object azimuths sit on a 1 mrad grid of 6284 values
whose step gives each column its own scale, and the largest |x| of the six azimuthal columns runs from 1.7414538
(jet 1) to 1.7439436 (missing energy), 2.5e-3 apart; the column centres lie between -3.4e-4 and +4.1e-4. Each angle
column therefore uses its own measured range [lo, hi] (min and max over the training rows): half-period
h = (hi - lo) / 2 and centre c = (lo + hi) / 2. In these units

    rotation:    x -> x - h * sigma(x),  sigma(x) = +1 if x >= c else -1     (stays inside [lo, hi])
    reflection:  x -> (lo + hi) - x                                         (maps [lo, hi] onto itself)

With zero centres and one common h this is the textbook form (x -> x -/+ h, x -> -x). ``h`` is rounded down to
float32, so that every element maps [lo, hi] into [lo, hi] exactly when lo < 0 < hi and |lo|, |hi| are within a
factor of 2 of each other (as for these columns: then lo + hi is exact in float32).

Each element is an affine map per column, ``out = A * x + B * sigma(x) + C``, stored as an (8, 3, d) table; a batch
with one element per row costs one gather and five elementwise kernels (``SymmetryGroup.apply``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from higgs.data import FEATURE_NAMES

N_ELEMENTS = 8
ROTATE, REFLECT_AZIMUTH, REFLECT_ETA = 1, 2, 4
ELEMENT_NAMES = ("identity", "rotate", "reflect_azimuth", "rotate+reflect_azimuth", "reflect_eta",
                 "rotate+reflect_eta", "reflect_azimuth+reflect_eta", "rotate+reflect_azimuth+reflect_eta")


def angle_columns(start: int = 0, stop: int | None = None) -> tuple[list[int], list[int]]:
    """(azimuthal, pseudorapidity) column indices within the feature slice ``[start, stop)`` of FEATURE_NAMES."""
    names = FEATURE_NAMES[start:stop]
    return ([i for i, n in enumerate(names) if n.endswith("_phi")],
            [i for i, n in enumerate(names) if n.endswith("_eta")])


def column_ranges(X: Any, chunk_rows: int = 1_000_000) -> tuple[np.ndarray, np.ndarray]:
    """Per-column (min, max) of ``X`` (a torch tensor, or an array or memmap read in chunks), as float32."""
    if isinstance(X, torch.Tensor):
        return X.amin(0).cpu().numpy().astype(np.float32), X.amax(0).cpu().numpy().astype(np.float32)
    lo = hi = None
    for i in range(0, X.shape[0], chunk_rows):
        block = np.asarray(X[i:i + chunk_rows])
        bl, bh = block.min(0), block.max(0)
        lo = bl if lo is None else np.minimum(lo, bl)
        hi = bh if hi is None else np.maximum(hi, bh)
    return lo.astype(np.float32), hi.astype(np.float32)


def _half_period(lo: np.float32, hi: np.float32) -> np.float32:
    """(hi - lo) / 2 in float32, rounded toward zero (exact in float64, then never rounded up)."""
    exact = (float(hi) - float(lo)) / 2.0
    h = np.float32(exact)
    return np.nextafter(h, np.float32(0.0)) if float(h) > exact else h


class SymmetryGroup:
    """The 8-element group on the columns of one feature slice, with each angle column's measured range."""

    def __init__(self, lo: Any, hi: Any, azimuthal: list[int], pseudorapidity: list[int],
                 names: list[str] | None = None):
        lo = np.asarray(lo, dtype=np.float32).reshape(-1)
        hi = np.asarray(hi, dtype=np.float32).reshape(-1)
        if lo.shape != hi.shape:
            raise ValueError("lo and hi must have one value per column")
        self.n_features = d = lo.size
        self.names = list(names) if names is not None else [f"x{j}" for j in range(d)]
        if len(self.names) != d:
            raise ValueError(f"{len(self.names)} names for {d} columns")
        self.azimuthal, self.pseudorapidity = list(azimuthal), list(pseudorapidity)
        moved = self.azimuthal + self.pseudorapidity
        if not self.azimuthal and not self.pseudorapidity:
            raise ValueError("no azimuthal or pseudorapidity column in this feature set")
        if len(set(moved)) != len(moved) or min(moved) < 0 or max(moved) >= d:
            raise ValueError(f"bad angle columns {moved} for {d} features")
        bad = [j for j in moved if not lo[j] < hi[j]]
        if bad:
            raise ValueError(f"angle columns {bad} have an empty range")
        self.lo, self.hi = lo.copy(), hi.copy()
        self.half_period = np.zeros(d, np.float32)
        self.centre = np.zeros(d, np.float32)
        span_sum = np.zeros(d, np.float32)  # lo + hi: the reflections map x to lo + hi - x
        for j in moved:
            span_sum[j] = np.float32(float(lo[j]) + float(hi[j]))
            self.centre[j] = np.float32(float(lo[j]) + float(hi[j])) / np.float32(2.0)
            if j in self.azimuthal:
                self.half_period[j] = _half_period(lo[j], hi[j])
        table = np.zeros((N_ELEMENTS, 3, d), np.float32)  # [A, B, C]: out = A * x + B * sigma(x) + C
        table[:, 0, :] = 1.0
        for k in range(N_ELEMENTS):
            rot, flip_phi, flip_eta = k & ROTATE, k & REFLECT_AZIMUTH, k & REFLECT_ETA
            for j in self.azimuthal:
                a = -1.0 if flip_phi else 1.0
                table[k, 0, j] = a
                table[k, 1, j] = -a * self.half_period[j] if rot else 0.0  # F(R(x)) = s - (x - h sigma(x))
                table[k, 2, j] = span_sum[j] if flip_phi else 0.0
            for j in self.pseudorapidity:
                table[k, 0, j] = -1.0 if flip_eta else 1.0
                table[k, 2, j] = span_sum[j] if flip_eta else 0.0
        self._table = torch.from_numpy(table)
        self._angle = torch.zeros(d, dtype=torch.bool)
        self._angle[moved] = True
        self._centre = torch.from_numpy(self.centre.copy())
        self._on: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    @classmethod
    def from_data(cls, X: Any, start: int = 0, stop: int | None = None) -> "SymmetryGroup":
        """The group on the feature slice ``[start, stop)`` with the ranges measured on ``X`` (the training rows)."""
        stop = len(FEATURE_NAMES) if stop is None else stop
        if X.shape[1] != stop - start:
            raise ValueError(f"X has {X.shape[1]} columns, the feature slice [{start}, {stop}) has {stop - start}")
        lo, hi = column_ranges(X)
        return cls(lo, hi, *angle_columns(start, stop), names=FEATURE_NAMES[start:stop])

    def _tensors(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if device not in self._on:
            self._on[device] = (self._table.to(device), self._centre.to(device), self._angle.to(device))
        return self._on[device]

    def apply(self, x: torch.Tensor, elements: int | torch.Tensor) -> torch.Tensor:
        """``x`` (n, d) transformed by one element for all rows (an int) or one per row (an int64 tensor (n,))."""
        table, centre, angle = self._tensors(x.device)
        if isinstance(elements, (int, np.integer)):
            elements = int(elements)
            if not 0 <= elements < N_ELEMENTS:
                raise ValueError(f"group element {elements} is not in 0..{N_ELEMENTS - 1}")
            a, b, c = table[elements].unbind(0)
        else:
            a, b, c = table.index_select(0, elements).unbind(1)
        sigma = torch.where(x >= centre, 1.0, -1.0)
        out = torch.addcmul(torch.addcmul(c, a, x), b, sigma)
        return torch.where(angle, out, x)  # the invariant columns are returned bit for bit

    def largest_abs(self) -> np.ndarray:
        """max(|lo|, |hi|) per column: the half-period of the textbook form, which assumes zero centres."""
        return np.maximum(np.abs(self.lo), np.abs(self.hi))

    def describe(self) -> dict[str, Any]:
        """Measured ranges, half-periods and centres of the angle columns (for run events and reports)."""
        def cols(idx: list[int], with_h: bool) -> dict[str, dict[str, float]]:
            out = {}
            for j in idx:
                rec = {"index": j, "lo": float(self.lo[j]), "hi": float(self.hi[j]), "centre": float(self.centre[j])}
                if with_h:
                    rec["half_period"] = float(self.half_period[j])
                out[self.names[j]] = rec
            return out

        h = [float(self.half_period[j]) for j in self.azimuthal]
        return {"azimuthal": cols(self.azimuthal, True), "pseudorapidity": cols(self.pseudorapidity, False),
                "half_period_spread": (max(h) - min(h)) if h else None}
