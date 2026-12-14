"""Training-batch augmentation (``train.augment``), off by default: symmetry copies (E017) and cut-out (E018).

    train:
      augment:
        symmetry: true                     # each row, each epoch: a uniformly random element of the 8-element
                                           # symmetry group (higgs.symmetry), labels unchanged
        cutout: {prob: 0.5, features: 6}   # each row, each epoch, with probability `prob`: `features` of its columns,
                                           # drawn uniformly without replacement, replaced by their training means
                                           # (manifest.json, train_feature_stats; higgs.data.train_feature_means)

``train.augment`` absent, ``symmetry: false`` and ``cutout: null`` mean off, and off is the code's default: no key is
added to ``configs/base.yaml``, so existing configs keep their run ids, and with the switches off training runs exactly
the code it ran before (no generator is created and no random number is drawn). With both on, the symmetry element is
applied first, then the cut-out mask.

Only training batches are augmented (``higgs.train``, right after a batch's rows are gathered). Validation, the test
evaluation (``higgs.evaluate``) and any evaluation of a model on training rows read the stored features.

The symmetry group uses each angle column's range as measured on the run's own training rows when the run starts
(rows [0, 10M) for the paper protocol, as in ``analysis/i002_symmetry_check.py``), recorded in the run's ``augment``
event.

Randomness. A dedicated ``torch.Generator`` on the device of the training data, reseeded at the start of every epoch
from (run seed, epoch) through numpy's ``SeedSequence`` (a stream separate from the data order's generator, seeded
with ``seed * 1_000_003 + epoch``). Every batch draws in a fixed order: the symmetry elements ``randint(0, 8, (n,))``,
then the cut-out coin flips ``rand(n)`` and feature keys ``rand(n, d)``. The draws of batch ``b`` of epoch ``e`` are
therefore a function of (seed, e, b): a run resumed inside an epoch replays the draws of the batches already done
(every batch of an epoch has the same size: ``train.py`` drops the incomplete last batch), so it is bit-identical to an
uninterrupted run on the CPU. The global torch and numpy generators are never used, so the initial weights, dropout
masks and data order are those of the same config without augmentation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from higgs.data import feature_columns, train_feature_means
from higgs.symmetry import N_ELEMENTS, SymmetryGroup

STREAM_TAG = 0x1002  # names this stream in the SeedSequence; any constant other than the data order's scheme works
_SEED_MASK = (1 << 63) - 1
KEYS = ("symmetry", "cutout")
CUTOUT_KEYS = ("prob", "features")


def epoch_seed(seed: int, epoch: int) -> int:
    """Seed of the augmentation stream of one epoch (63 bits, from numpy's SeedSequence of (seed, epoch, tag))."""
    state = np.random.SeedSequence([int(seed) & _SEED_MASK, int(epoch), STREAM_TAG]).generate_state(1, np.uint64)
    return int(state[0]) & _SEED_MASK


def parse_settings(cfg_augment: Any) -> dict[str, Any] | None:
    """Validated ``train.augment`` settings, or None when every switch is off."""
    if cfg_augment is None:
        return None
    if not isinstance(cfg_augment, dict):
        raise ValueError(f"train.augment must be a mapping with keys {KEYS}, not {cfg_augment!r}")
    unknown = sorted(set(cfg_augment) - set(KEYS))
    if unknown:
        raise ValueError(f"train.augment has unknown keys {unknown}; known: {list(KEYS)}")
    symmetry = cfg_augment.get("symmetry", False)
    if not isinstance(symmetry, bool):
        raise ValueError(f"train.augment.symmetry must be true or false, not {symmetry!r}")
    cutout = cfg_augment.get("cutout")
    if cutout is not None:
        if not isinstance(cutout, dict) or set(cutout) != set(CUTOUT_KEYS):
            raise ValueError(f"train.augment.cutout must be null or a mapping with exactly the keys {CUTOUT_KEYS}, "
                             f"not {cutout!r}")
        prob, n = cutout["prob"], cutout["features"]
        if isinstance(prob, bool) or not isinstance(prob, (int, float)) or not 0.0 < float(prob) <= 1.0:
            raise ValueError(f"train.augment.cutout.prob must be in (0, 1], not {prob!r} (null switches cut-out off)")
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError(f"train.augment.cutout.features must be a positive integer, not {n!r}")
        cutout = {"prob": float(prob), "features": n}
    if not symmetry and cutout is None:
        return None
    return {"symmetry": symmetry, "cutout": cutout}


class CutOut:
    """Per row, with probability ``prob``: ``n_features`` columns drawn without replacement set to ``means``."""

    def __init__(self, prob: float, n_features: int, means: torch.Tensor):
        if not 1 <= n_features <= means.numel():
            raise ValueError(f"cut-out of {n_features} features needs 1 to {means.numel()}")
        self.prob, self.n_features, self.means = float(prob), int(n_features), means

    def draw(self, gen: torch.Generator, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(coin flips (n,), feature keys (n, d)), drawn in this order."""
        device = self.means.device
        return (torch.rand(n, generator=gen, device=device),
                torch.rand(n, self.means.numel(), generator=gen, device=device))

    def apply(self, x: torch.Tensor, flips: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        # the n_features smallest of d i.i.d. uniform keys are a uniformly random subset of that size
        chosen = keys.topk(self.n_features, dim=1, largest=False, sorted=False).indices
        mask = torch.zeros_like(x, dtype=torch.bool).scatter_(1, chosen, True)
        mask &= (flips < self.prob).unsqueeze(1)
        return torch.where(mask, self.means, x)


class BatchAugmenter:
    """Augments training batches; ``augmenter(x, epoch, batch)`` returns the augmented copy of batch ``batch``."""

    def __init__(self, seed: int, device: torch.device | str, symmetry: SymmetryGroup | None = None,
                 cutout: CutOut | None = None):
        if symmetry is None and cutout is None:
            raise ValueError("nothing to augment")
        self.seed, self.device = int(seed), torch.device(device)
        self.symmetry, self.cutout = symmetry, cutout
        self.gen = torch.Generator(device=self.device)
        self._next: tuple[int, int] | None = None  # (epoch, batch) of the next draw in the stream

    def _draw(self, n: int) -> tuple[torch.Tensor | None, tuple[torch.Tensor, torch.Tensor] | None]:
        elements = None
        if self.symmetry is not None:
            elements = torch.randint(0, N_ELEMENTS, (n,), generator=self.gen, device=self.device)
        return elements, (self.cutout.draw(self.gen, n) if self.cutout is not None else None)

    def _seek(self, epoch: int, batch: int, n: int) -> None:
        if self._next == (epoch, batch):
            return
        self.gen.manual_seed(epoch_seed(self.seed, epoch))
        for _ in range(batch):  # a resumed epoch: replay the draws of the batches already trained on
            self._draw(n)
        self._next = (epoch, batch)

    def __call__(self, x: torch.Tensor, epoch: int, batch: int) -> torch.Tensor:
        n = x.shape[0]
        self._seek(epoch, batch, n)
        elements, flips_keys = self._draw(n)
        self._next = (epoch, batch + 1)
        if elements is not None:
            x = self.symmetry.apply(x, elements)
        if flips_keys is not None:
            x = self.cutout.apply(x, *flips_keys)
        return x

    def describe(self) -> dict[str, Any]:
        out: dict[str, Any] = {"device": str(self.device),
                               "stream": f"SeedSequence([seed, epoch, {STREAM_TAG:#x}]) per epoch on the device"}
        if self.symmetry is not None:
            out["symmetry"] = {"elements": N_ELEMENTS, **self.symmetry.describe()}
        if self.cutout is not None:
            out["cutout"] = {"prob": self.cutout.prob, "features": self.cutout.n_features,
                             "means": [round(float(v), 5) for v in self.cutout.means.cpu()]}
        return out

    def summary(self) -> str:
        parts = []
        if self.symmetry is not None:
            h = [float(self.symmetry.half_period[j]) for j in self.symmetry.azimuthal]
            parts.append(f"symmetry copies (8 elements; azimuthal half-periods {min(h):.7f}-{max(h):.7f})"
                         if h else "symmetry copies (8 elements; no azimuthal column)")
        if self.cutout is not None:
            parts.append(f"cut-out ({self.cutout.n_features} of {self.cutout.means.numel()} features to their "
                         f"training means in {self.cutout.prob:g} of the rows)")
        return ", ".join(parts)


def build_augmenter(cfg_augment: Any, X: torch.Tensor, cfg_data: dict, seed: int) -> BatchAugmenter | None:
    """The augmenter for ``train.augment`` on the training rows ``X`` (on their device), or None when it is off."""
    settings = parse_settings(cfg_augment)
    if settings is None:
        return None
    start, stop = feature_columns(cfg_data)
    symmetry = SymmetryGroup.from_data(X, start, stop) if settings["symmetry"] else None
    cutout = None
    if settings["cutout"] is not None:
        means = torch.from_numpy(train_feature_means(cfg_data)).to(X.device)
        cutout = CutOut(settings["cutout"]["prob"], settings["cutout"]["features"], means)
    return BatchAugmenter(seed, X.device, symmetry, cutout)
