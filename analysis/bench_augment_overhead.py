"""Per-batch cost of ``train.augment`` (higgs.augment) at batch 1024, for queue q009's estimate. CPU only.

    python analysis/bench_augment_overhead.py [--threads 1] [--seconds 2]

1. CPU microbenchmark: time per call of the augmenter on a (1024, 28) batch (symmetry copies, cut-out, both), and of
   one training step of the 5x512 SiLU AdamW network at batch 1024 on the CPU, for the CPU ratio.
2. Operations per call: ATen operations as dispatched below autograd (a TorchDispatchMode, so the backward pass and
   the optimizer count too; views and bare allocations excluded), counted the same way for the augmenter and for one
   paper-protocol training step (4x300 tanh, SGD with momentum and weight decay, batch 100).
3. Scaling to MPS. Tiny operations on MPS cost their launch overhead, not their arithmetic, so the CPU ratio does not
   carry over. The overhead per operation is calibrated on the batch-100 step, which is overhead-bound on MPS (lesson
   batch-100-sgd-is-overhead-bound-on-apple-m5, synthetic timing of 2026-12-09: 0.529 ms per step at batch 100 and
   0.855 ms at batch 1024): its fixed cost per step, 0.529 - 100 * (0.855 - 0.529) / 924 ms, divided by its operation
   count. The augmenter's MPS cost per batch is then its operation count times that. It can be lower when the step is
   GPU-bound (5x512 at batch 1024: 2.854 ms per step, 358,738 samples/s in the same lesson), since host-side launches
   then overlap the GPU's work.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from higgs.augment import BatchAugmenter, CutOut
from higgs.data import FEATURE_NAMES
from higgs.model import build_model
from higgs.symmetry import SymmetryGroup, angle_columns

MPS_B100_MS, MPS_B1024_MS = 0.529, 0.855  # 4x300 tanh SGD step on MPS (lesson, synthetic timing)
MPS_5X512_MS = 1024 / 358_738 * 1e3  # 5x512 SiLU AdamW step at batch 1024 on MPS (lesson, synthetic timing)
STEPS_PER_SEED = 40 * (10_000_000 // 1024)  # 40 epochs of 9765 steps
NOT_KERNELS = {"empty", "empty_like", "empty_strided", "lift_fresh", "detach", "_local_scalar_dense", "set_"}


class OpCounter(TorchDispatchMode):
    """Names of the ATen operations dispatched while active, views and bare allocations excluded."""

    def __init__(self):
        super().__init__()
        self.ops: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func.overloadpacket.__name__
        if not func.is_view and name not in NOT_KERNELS:
            self.ops.append(name)
        return func(*args, **(kwargs or {}))


def count_ops(fn) -> list[str]:
    with OpCounter() as counter:
        fn()
    return counter.ops


def per_call_us(fn, seconds: float) -> float:
    for _ in range(20):
        fn()
    times = []
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        t0 = time.perf_counter()
        for _ in range(50):
            fn()
        times.append((time.perf_counter() - t0) / 50)
    return float(np.median(times)) * 1e6


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=2.0, help="timing per case")
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    phi, eta = angle_columns()
    lo, hi = np.zeros(28, np.float32), np.full(28, 10.0, np.float32)
    lo[phi], hi[phi], lo[eta], hi[eta] = -1.7425, 1.7432, -2.4972, 2.4980
    group = SymmetryGroup(lo, hi, phi, eta, names=FEATURE_NAMES)
    means = torch.linspace(0.0, 1.0, 28)
    x = torch.rand(1024, 28) * 3.4 - 1.7
    cases = {"symmetry": BatchAugmenter(1, "cpu", group, None),
             "cutout": BatchAugmenter(1, "cpu", None, CutOut(0.5, 6, means)),
             "both": BatchAugmenter(1, "cpu", group, CutOut(0.5, 6, means))}

    def stepper(widths, activation, batch, optim):
        model = build_model(28, {"widths": widths, "activation": activation, "init": "torch"})
        opt = optim(model.parameters())
        xb, yb = torch.rand(batch, 28), torch.randint(0, 2, (batch,)).float()
        acc = torch.zeros(())

        def step():
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            acc.add_(loss.detach())
        return step

    dn = stepper([300] * 4, "tanh", 100, lambda p: torch.optim.SGD(p, lr=0.05, momentum=0.9, weight_decay=2e-5))
    mlp = stepper([512] * 5, "silu", 1024, lambda p: torch.optim.AdamW(p, lr=4e-3, weight_decay=1e-4))
    dn(), mlp()  # optimizer state exists before counting
    n_dn = len(count_ops(dn))
    n_mlp = len(count_ops(mlp))
    fixed_ms = MPS_B100_MS - 100 * (MPS_B1024_MS - MPS_B100_MS) / 924
    per_op_us = fixed_ms / n_dn * 1e3
    t_mlp = per_call_us(mlp, args.seconds)
    print(f"torch {torch.__version__}, CPU, {args.threads} thread(s)")
    print(f"paper-protocol step (4x300 tanh, SGD, batch 100): {n_dn} operations; MPS fixed cost {fixed_ms:.3f} ms per "
          f"step -> {per_op_us:.1f} us per operation on MPS")
    print(f"5x512 SiLU AdamW step at batch 1024: {n_mlp} operations, {t_mlp / 1e3:.1f} ms on this CPU, "
          f"{MPS_5X512_MS:.3f} ms on MPS")
    print(f"{'augmentation':10s} {'ops':>4s} {'CPU us':>8s} {'CPU ratio':>10s} {'MPS us (est.)':>14s} "
          f"{'MPS ratio':>10s} {'h per 40-epoch seed':>20s}")
    for name, aug in cases.items():
        state = {"b": 0}

        def call():
            aug(x, 0, state["b"])
            state["b"] += 1
        call()  # first call of the epoch seeds the stream
        ops = count_ops(call)
        us = per_call_us(call, args.seconds)
        mps_us = len(ops) * per_op_us  # launch-bound on MPS: the CPU's arithmetic time does not carry over
        hours = STEPS_PER_SEED * mps_us * 1e-6 / 3600
        print(f"{name:10s} {len(ops):4d} {us:8.1f} {us / t_mlp:10.2%} {mps_us:14.1f} "
              f"{mps_us / (MPS_5X512_MS * 1e3):10.2%} {hours:20.4f}")
        print(f"{'':10s} ops: {', '.join(ops)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
